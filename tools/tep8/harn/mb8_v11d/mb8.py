#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""mb8.py <out dir>: one rank of mb8, the np8 mono-layer A/B microbench (HARN 12-24 v1). Launched by mb8.sh (4 a node,
one a GPU, one gloo world of 8); <out dir>/arms.tsv lists the arms (kit tag, arm, env JSON, layers cache) in order, the
first arm of each kit tag being that kit's base.

Every arm lives in THIS process, in a namespace of its own: while its Python runs (setup, warm, eager, capture, digest,
close) os.environ is the arm's (the env run_cyc8_np8.sh gives cyc8.py), sys.path starts with its cyc8 home / tree, and
sys.modules holds its own sgl_amd_mono / harness / cyc8_layers module objects (other arms' are swapped out). One thread
drives every arm, so two arms' kernels never run at once; the GPU sees one process, one gloo world, one fabric world, as
a cyc8 or lr8 run.

Per arm (cyc8_layers.py e1461bb3c061, imported, never edited; CYC8_LAYERS_N = MB8_N): one LayersSeg (its Chain: N + 1
layers at ctx MB8_CTX, the served page row 25600, picks s1b, ctx x of cyc8's seed), i.e. cyc8's layers segment cut to
model layers 1..N in served order. Graphs (the same Chain): mix<N> (served order: N/4 full, aux builds at 1, 16),
mix<N/2> (its first half: the same mix of kinds), sl<N> / sl<N/2> (every layer sliding), fu<N> / fu<N/2> (every layer
full); the pure graphs have their own copy of K1's scratch (its code prefetch table names the one next kernel).
us/layer: raw = graph(N) / N; net = (graph(N) - graph(N/2)) / (N/2) (the plan / K1 / graph-launch overhead cancels).
Steps: hit check (every launcher traced against the arm's cache under RUN_ONLY, no launch) -> warm (cyc8_layers' two
eager passes; the prefetch table from the code objects THIS arm loaded) -> per graph: eager pass (warm), eager pass
(digest), capture, one replay (digest) -> visits A B .. B A x MB8_ROUNDS: per graph a barrier, MB8_LEAD untimed replays,
MB8_REPS back-to-back replays timed by events (cyc8's form) -> rank 0: the slowest rank a replay, p50 / p90 a visit,
the median over visits an arm; D vs the kit's base; the base's A-A (first half of its visits vs the second).
Gates: KEYSRC / DIGEST_MISMATCH (vs the kit base, every graph) / EAGER_REPLAY_DIFF / digests not equal on every rank /
guard error words after any visit -> ARM_INVALID (a base: FAIL); arm trace keys == base's -> ARM_NOOP.
"""

import contextlib
import hashlib
import importlib
import json
import os
import re
import statistics as st
import sys
import time
import traceback
import types
from datetime import timedelta

KEEP = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "HIP_VISIBLE_DEVICES",
        "PYTHONHASHSEED", "PYTHONDONTWRITEBYTECODE", "HSA_DISABLE_COREDUMP_ON_EXCEPTION")  # fmt: skip
# env names an arm may set differently from the first arm (read by Python at import / call time, not by HIP at init)
SWITCH = re.compile(r"^(SGLANG_|AITER_|MUSE_|FLYDSL_|TPN_|KT_|VK_|CG_|CYC8_|AG_|LLVM_GFX1250_|COMPILE_|MB8_|NCCL_|XN1_"
                    r"|CFG_DIR$|PYTHONPATH$|TRITON_CACHE_DIR$|_$|SHLVL$|OLDPWD$)")  # fmt: skip
OWN_TOP = {"sgl_amd_mono", "cyc8_layers", "contract", "tpnpf", "fkp", "tpn_dist", "conftest", "tpnbud", "tpn_ex"}
OWN_PREFIX = ("test_muse_spark",)
ROWS, HIDDEN, PAGE_ROW, SEED = 8, 8192, 25600, 7
CYC8_LAYERS_MD5 = "e1461bb3c061"


def params():
    e = os.environ.get
    p = types.SimpleNamespace(
        N=int(e("MB8_N", "24")), reps=int(e("MB8_REPS", "100")), rounds=int(e("MB8_ROUNDS", "2")),
        lead=int(e("MB8_LEAD", "3")), ctx=int(e("MB8_CTX", "120720")), wall_s=float(e("MB8_WALL_S", "1500")),
        graphs=[g for g in e("MB8_GRAPHS", "mix,mxa,sl,fu").split(",") if g], min_free_gb=float(e("MB8_MIN_FREE_GB", "60")),
    )  # fmt: skip
    if p.N < 4 or p.N % 2 or p.N > 60:
        raise SystemExit(f"MB8 FAIL MB8_N={p.N}: even, 4..60")
    if "mix" not in p.graphs or set(p.graphs) - {"mix", "mxa", "alx", "sl", "fu"}:
        raise SystemExit(f"MB8 FAIL MB8_GRAPHS={p.graphs}: mix plus any of mxa, alx, sl, fu")
    return p


def gnames(A):
    """An arm's graphs: <kind><N> and <kind><N/2> for each of its kinds (cyc8 mode: mix / sl / fu; lr8 mode: sl or fu)."""
    return [f"{g}{n}" for g in A.kinds for n in (A.N, A.N // 2)]


def md5_12(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:12]


# ------------------------------------------------------------------ statistics (pure Python: --selftest on any box)
def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, max(0, int(round(q / 100.0 * (len(s) - 1)))))] if s else float("nan")


def slow_series(per_rank):
    """[ms a replay, the slowest rank] from every rank's list of replay ms (the same replays, in order)."""
    n = min(len(x) for x in per_rank)
    return [max(x[i] for x in per_rank) for i in range(n)]


def arm_table(every, A):
    """{graph: {"vp50": [p50 a visit], "vp90": [...]}} of one arm from every rank's times (slowest rank a replay)."""
    out = {}
    for g in gnames(A):
        pre = f"{A.i}|{g}|"
        vis = sorted({int(k.rsplit("|", 1)[1]) for k in every[0]["times"] if k.startswith(pre)})
        vp50, vp90 = [], []
        for v in vis:
            per = [d["times"].get(f"{pre}{v}") for d in every]
            if any(x is None or not x for x in per):
                continue
            s = slow_series(per)
            vp50.append(pct(s, 50))
            vp90.append(pct(s, 90))
        out[g] = {"vp50": vp50, "vp90": vp90}
    return out


def layer_numbers(tab, A):
    """{kind: {"raw": us/layer, "net": us/layer, "raw_v": [a visit], "net_v": [a visit], "p90_raw": us/layer}} from an
    arm's table: raw = graph(N) / N, net = (graph(N) - graph(N/2)) / (N/2), the median over visits."""
    N, H = A.N, A.N // 2
    out = {}
    for k in A.kinds:
        a, b = tab.get(f"{k}{N}", {}), tab.get(f"{k}{H}", {})
        av, bv = a.get("vp50", []), b.get("vp50", [])
        if not av:
            continue
        raw_v = [x * 1000.0 / N for x in av]
        net_v = [(x - y) * 1000.0 / (N - H) for x, y in zip(av, bv)]
        out[k] = {"raw": st.median(raw_v), "net": st.median(net_v) if net_v else float("nan"), "raw_v": raw_v,
                  "net_v": net_v, "p90_raw": st.median(a["vp90"]) * 1000.0 / N}  # fmt: skip
    return out


def aa(vals):
    """A-A of a base's visits: median(first half) - median(second half); None below 2 visits."""
    if len(vals) < 2:
        return None
    h = len(vals) // 2
    return st.median(vals[:h]) - st.median(vals[h:])


def spread(vals):
    return (max(vals) - min(vals)) if len(vals) >= 2 else 0.0


def judge(d, aa_b, sp_a, sp_b, twin=None):
    """(mb8 verdict, METHOD verdict, noise): beyond mb8's own noise max(2|A-A|, arm spread, base spread, |twin - base|:
    the placement term, the base loaded a second time); METHOD §5: beyond max(0.7 us/layer, 2|A-A|)."""
    a = abs(aa_b) if aa_b is not None else 0.0
    own = max(2 * a, sp_a, sp_b, abs(twin) if twin is not None else 0.0)
    meth = max(0.7, 2 * a)
    return ("BEYOND" if abs(d) > own else "within"), ("BEYOND" if abs(d) > meth else "within"), own


def visit_order(n_arms, rounds):
    """A B .. Z Z .. B A, ``rounds`` times."""
    one = list(range(n_arms)) + list(range(n_arms))[::-1]
    return one * rounds


# ------------------------------------------------------------------ the run (GPU)
class Arm:
    def __init__(self, i, tag, name, env_file, cache):
        self.i, self.tag, self.name, self.cache = i, tag, name, cache
        self.id = f"{tag}:{name}"
        with open(env_file) as f:
            self.env = json.load(f)
        self.tree, self.home = self.env["MB8_TREE"], self.env["MB8_CYC8_HOME"]
        self.mode = self.env.get("MB8_MODE", "cyc8")  # cyc8 (a cyc8 kit: cyc8_layers' served chain) | lr8 (an lr8 keys file)
        self.N, self.kinds = 0, []  # (set in main: cyc8 mode MB8_N / MB8_GRAPHS; lr8 mode the kit's CHAIN_LAYERS / KIND)
        self.paths = [self.home, os.path.join(self.tree, "test", "kernels"), self.tree, "/k/pylib"]
        self.mods = {}
        self.ok, self.why, self.flags = True, "", []
        self.seg, self.lists, self.bufs, self.graphs = None, {}, {}, {}
        self.dig, self.keysrc, self.objkeys, self.phase_s, self.pf, self.digf = {}, [], {}, {}, {}, {}
        self.objfiles, self.dign = {}, {}
        self.base = None

    def bad(self, why):
        if self.ok:
            self.ok, self.why = False, why


ROOTS = []  # every arm's tree, cyc8 home, plus the TP8K S4 module dir: a module file under one is an arm's
KEEPV = {}


def _owned(name, mod):
    top = name.split(".", 1)[0]
    if top in OWN_TOP or name.startswith(OWN_PREFIX):
        return True
    f = getattr(mod, "__file__", None) if mod is not None else None
    return bool(f) and any(f.startswith(r.rstrip("/") + "/") for r in ROOTS)


def _arm_path(p):
    return any(p == r.rstrip("/") or p.startswith(r.rstrip("/") + "/") for r in ROOTS)


def _evict():
    for n in list(sys.modules):
        if _owned(n, sys.modules.get(n)):
            del sys.modules[n]


@contextlib.contextmanager
def ns(A):
    """Arm A's namespace: its env, its sys.path head, its module objects (the modules it imports are kept for it)."""
    saved_env, saved_path = dict(os.environ), list(sys.path)
    _evict()
    sys.modules.update(A.mods)
    os.environ.clear()
    os.environ.update(A.env)
    os.environ.update(KEEPV)
    sys.path[:] = A.paths + [p for p in saved_path if not _arm_path(p) and p not in A.paths]
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for n, m in list(sys.modules.items()):
            if m is not None and _owned(n, m):
                A.mods[n] = m
        _evict()
        os.environ.clear()
        os.environ.update(saved_env)
        sys.path[:] = saved_path


class Run:
    def __init__(self, P):
        import torch
        import torch.distributed as dist

        self.torch, self.dist, self.P = torch, dist, P
        self.rank, self.local, self.world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
        torch.cuda.set_device(self.local)
        self.dev = torch.device("cuda", self.local)
        self.t0 = time.time()
        dist.init_process_group("gloo", rank=self.rank, world_size=self.world,
                                timeout=timedelta(seconds=float(os.environ.get("MUSE_GLOO_TIMEOUT_S", "240"))))  # fmt: skip
        self.group = dist.group.WORLD

    def say(self, msg, every=False):
        if self.rank == 0 or every:
            print(f"MB8 {'' if self.rank == 0 else f'r{self.rank} '}{time.strftime('%H:%M:%S', time.gmtime())} {msg}",
                  flush=True)  # fmt: skip

    def agree(self, ok):
        t = self.torch.tensor([1 if ok else 0], dtype=self.torch.int32)
        self.dist.all_reduce(t, op=self.dist.ReduceOp.MIN, group=self.group)
        return bool(t.item())

    def within(self, need_s):
        return self.agree(time.time() - self.t0 + need_s <= self.P.wall_s)

    def sync_barrier(self):
        self.torch.cuda.synchronize()
        self.dist.barrier(group=self.group)

    def gather(self, obj):
        every = [None] * self.world
        self.dist.all_gather_object(every, obj, group=self.group)
        return every


def guarded(fn, *a):
    try:
        fn(*a)
        return True, ""
    except KeyboardInterrupt:
        raise
    except BaseException as ex:  # noqa: BLE001  (SystemExit: the harness's host refusals)
        return False, f"{type(ex).__name__}: {ex}\n{traceback.format_exc()}"


def phase(R, A, name, fn):
    """Every rank runs fn in A's namespace; all agree. -> True iff it passed on every rank (else A is invalid)."""
    t = time.time()
    with ns(A):
        ok, why = guarded(fn)
    A.phase_s[name] = round(time.time() - t, 1)
    if not ok:
        # (an arm's own error: the arm is invalid and the step goes on; the hold's stop words are for real faults)
        R.say(f"ARM {A.id} {name} setup error on this rank: {why[-1500:]}".replace("Traceback", "PYTRACE"), every=True)
    if not R.agree(ok):
        A.bad(f"{name}: " + (why.splitlines()[0][:200] if not ok else "failed on another rank"))
        return False
    return True


def launch(R, seg, calls, stream):
    """cyc8_layers.LayersSeg.launch over ``calls``: the stream reset, the calls, the epoch bump. Capturable."""
    torch = R.torch
    C = seg.C
    with torch.cuda.stream(stream):
        C.res.copy_(C.res0)
        for fast, args in calls:
            fast(*args, stream=stream)
        seg.epoch[0].add_(1)


def eager(R, seg, calls):
    torch = R.torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    launch(R, seg, calls, s)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()


def capture(R, seg, calls):
    torch = R.torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            launch(R, seg, calls, s)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    return g


def record_pure(seg, kind, buf):
    """The chain's launches with every layer of ``kind``."""
    return record_kinds(seg, lambda li: kind, buf)


def all_aux(seg, calls, CL):
    """(alx) ``calls`` (a served-order record_kinds chain) with EVERY merged launch on its kind's aux build: a capture
    layer's arg_pad = its slot in the aux rows (as LayersSeg._record), every other layer's arg_pad = 0 (``ffn.store_aux``:
    "0: the layer captures nothing"). One code object a kind, so the served order switches objects only at kind changes
    (and not at all with a one-object dual build)."""
    n0 = len(calls) - seg.T.LAYERS
    out = list(calls[:n0])
    for li, (f, args) in enumerate(calls[n0:]):
        name = f.name + "_aux"
        fa = seg.L.get(name)
        if fa is None:
            raise RuntimeError(f"mb8 alx: no aux build {name} ({sorted(seg.L)})")
        names = fa.names()
        if len(names) != len(args):
            raise RuntimeError(f"mb8 alx: {name} takes {len(names)} args, {f.name} was recorded with {len(args)}")
        pad = names.index("arg_pad")
        if args[pad] != 0:
            raise RuntimeError(f"mb8 alx: layer {CL.FIRST + li} arg_pad {args[pad]:#x} already taken (fold?)")
        m = CL.FIRST + li
        at = seg.aux_buf.data_ptr() + seg.aux_all.index(m) * CL.HIDDEN * 2 if m in seg.aux else 0
        out.append((fa, args[:pad] + (at,) + args[pad + 1 :]))
    return out


def record_kinds(seg, kind_of, buf):
    """The chain's launches with chain layer li of kind ``kind_of(li)`` (li = 0 .. LAYERS: the last is the tail K1's
    target), every merged launch on its kind's plain build (no aux / capture builds), K1's scratch = ``buf`` (its own
    code prefetch table); the harness's own _plan / _k1 / _merged(split=True), as LayersSeg._record, against a
    recording table. -> [(_Fast, args)]"""
    T, C = seg.T, seg.C
    rec = []

    class _Rec:
        def __init__(self, name):
            self.name = name

        def __call__(self, *args, stream=None):
            rec.append((self.name, args))

    class _K(dict):
        def __missing__(self, k):
            return _Rec(k)

    K = _K()
    lk, k1s = T.lkind, C.scratch_k1
    T.lkind = kind_of
    C.scratch_k1 = buf
    try:
        if seg.opts["plan_in"]:
            T._plan(K, C, None)
        if seg.k1_first:
            T._k1(K, C, seg.x, C.layers[0], seg.epoch, T.LAYER0, None)
        for li in range(T.LAYERS):
            T._merged(K, C, li, seg.epoch, None, seg.pshard, split=True)
    finally:
        T.lkind, C.scratch_k1 = lk, k1s
    calls = []
    for name, args in rec:
        if name not in seg.L:
            raise RuntimeError(f"mb8: a recorded chain launched {name!r}, not built ({sorted(seg.L)})")
        f = seg.L[name]
        if len(args) != len(f.names()):
            raise RuntimeError(f"mb8: {name} recorded {len(args)} args, its launcher takes {len(f.names())}")
        calls.append((f, args))
    want = [f.name for f, _ in seg.calls[: len(calls) - T.LAYERS]] + [f"layer_{kind_of(li)[0]}" for li in range(T.LAYERS)]
    if [f.name for f, _ in calls] != want:
        raise RuntimeError(f"mb8: a recorded chain's launch order {[f.name for f, _ in calls][:6]}.. is not {want[:6]}..")
    return calls


def pf_real_own(R, seg, A, before, CL):
    """cyc8_layers' _pf_real with the lookup restricted to the code objects THIS arm loaded (the loaded list minus
    ``before``): with several arms in a process the same symbol is loaded once an arm, so the global lookup would
    find several and leave every entry on the stand-in. Also fills the pure graphs' tables (one next kernel)."""
    torch = R.torch
    from sgl_amd_mono.common.code_addr import all_kernels
    from sgl_amd_mono.muse_spark.gfx1250.layer import pf_entry

    new = {}
    for k, vs in all_kernels().items():
        v = [x for x in vs if tuple(x) not in before.get(k, set())]
        if v:
            new[k] = v
    code, why = {}, {}
    for name, f in seg.L.items():
        arts = list(getattr(f.launch, "_mem_cache", {}).values())
        m = re.search(r"(muse_spark_layer\w*)", getattr(arts[0], "_ir_text", "")) if arts else None
        hits = [v for k, v in new.items() if m and m.group(1) in k]
        if len(hits) == 1 and len(hits[0]) == 1:
            code[name] = f.code = tuple(hits[0][0])
        elif name.startswith("layer_"):
            why[name] = "no ir" if m is None else f"hits {[len(h) for h in hits]}"
    A.pf["code"] = {n: [hex(c[0]), c[1]] for n, c in code.items()}

    def put(buf, li, c):
        off = pf_entry(seg.S, CL.FIRST + li)
        buf[off : off + 16].copy_(torch.tensor([c[0], c[1]], dtype=torch.int64).view(torch.uint8).to(seg.dev))

    merged = [f for f, _ in seg.calls if f.name.startswith("layer_")]
    n = 0
    for li in range(len(merged) - 1):
        if merged[li + 1].name in code:
            put(seg.C.scratch_k1, li, code[merged[li + 1].name])
            n += 1
    seg.pf_mode = f"real {n}/{len(merged) - 1}" + ("" if n == len(merged) - 1 else f" (missing: {why})")
    A.pf["mix"] = seg.pf_mode
    for gk, buf in A.bufs.items():  # (sl / fu / mxa: their own tables, entry li = the plain build of layer li + 1's kind)
        k = 0
        for li in range(len(merged) - 1):
            c = code.get(f"layer_{A.kind_of[gk](li + 1)[0]}" + ("_aux" if gk == "alx" else ""))
            if c is not None:
                put(buf, li, c)
                k += 1
        A.pf[gk] = f"real {k}/{len(merged) - 1}"
    torch.cuda.synchronize()


class Fast:
    """A FlyDSL launcher run through its compiled fast path (cyc8_layers._Fast's form): the first call, eager and never
    under capture, loads it (RUN_ONLY) and runs; later calls pack pointers only (graph-capturable)."""

    def __init__(self, name, launch):
        self.name, self.launch, self.compiled = name, launch, None

    def __call__(self, *args, stream):
        if self.compiled is not None:
            self.compiled(*args, stream)
            return
        import torch

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"mb8: launcher {self.name} first reached inside a graph capture")
        import flydsl.compiler as flyc

        c = flyc.compile(self.launch, *args, stream)
        if c is not None:
            self.compiled = c

    def names(self):
        import inspect

        return [n for n in inspect.signature(self.launch.func).parameters if n != "stream"]


class L8Seg:
    """lr8 mode: the layer harness's bench chain as tpn_ex.py / lr8.sh run it (KIND of the key, CHAIN_LAYERS merged
    launches after layer 0's K1, every layer's own weights: Chain(clone_experts=True)), at CTX_<kind>; the harness's
    launchers (``_kernels`` form "layer") run through Fast."""

    def __init__(self, R, A):
        T = A.T
        T._router_cover()
        T._picks_cover()
        T._knob_echo(R.rank)
        self.T, self.S, self.dev = T, ROWS, R.dev
        self.pshard = os.environ.get("MUSE_PSHARD", "1") == "1" and not T.FOLD
        # (MB8_CLONE=0: every layer's experts generated, as lr8's chain / graph runs; default 1: the bench form)
        self.C = T.Chain(R.rank, R.dev, ROWS, 8, A.ctx, clone_experts=os.environ.get("MB8_CLONE", "1") == "1")
        self.K = T._kernels(ROWS, 8, self.pshard, "layer")
        self.epoch = T._epoch(R.dev, 5.0)
        self.units = T.LAYERS
        self.L, self.calls = {}, []

    def record(self, layers):
        """The bench chain's launches over the first ``layers`` layers (the harness's own _chain(merged=True), its
        LAYERS set to ``layers`` while it records against a recording table: K1, then the merged launches, or B1's
        head / mid / tail). -> [(Fast, args)]"""
        T, C = self.T, self.C
        rec = []

        class _Rec:
            def __init__(self, name):
                self.name = name

            def __call__(self, *args, stream=None):
                rec.append((self.name, args))

        class _K(dict):
            def __missing__(self, k):
                return _Rec(k)

        l0 = T.LAYERS
        T.LAYERS = layers
        try:
            T._chain(_K(), C, self.epoch, None, True, self.pshard)  # (its res reset / epoch bump run on the GPU: harmless)
        finally:
            T.LAYERS = l0
        for name, _ in rec:
            if name not in self.L:
                if name not in self.K:
                    raise RuntimeError(f"mb8: the chain launched {name!r}, not in the harness's kernels ({sorted(self.K)})")
                self.L[name] = Fast(name, self.K[name])
        calls = [(self.L[n], a) for n, a in rec]
        for f, a in calls:
            if len(a) != len(f.names()):
                raise RuntimeError(f"mb8: {f.name} recorded {len(a)} args, its launcher takes {len(f.names())}")
        if not layers + 1 <= len(calls) <= layers + 2 or calls[0][0].name != "k1":
            raise RuntimeError(f"mb8: {layers} layers recorded {len(calls)} launches {[f.name for f, _ in calls][:4]}..")
        return calls

    def digest(self):
        C, S = self.C, self.S
        return hashlib.sha1("".join(self.T._digest(t) for t in (C.res, C.ids[:S], C.scores[:S], C.attn_in[:S])).encode()).hexdigest()[:16]

    def errs(self):
        return self.T._errs(self.epoch)

    def close(self):
        if self.C is not None:
            self.C.close()
        self.C = None


def setup_lr8(R, A, P):
    torch = R.torch

    def imp():
        import test_muse_spark_tpn_layer_gfx1250 as T

        if os.path.dirname(os.path.abspath(T.__file__)) != os.path.join(A.tree, "test", "kernels"):
            raise RuntimeError(f"mb8: imported {T.__file__}, not {A.tree}'s harness")
        if T.TRACE:
            raise RuntimeError("mb8: MUSE_TRACE=1 (trace builds) is not an mb8 arm")
        bd = os.environ.get("MB8_BUD_DIR", "")
        if os.environ.get("MUSE_K3BUD", "0") == "1":  # (tpnbud_ex.py's order: FK3's tpnbud patches the harness first)
            if not bd:
                raise RuntimeError("mb8: MUSE_K3BUD=1 without the buddy rank script's dir (EX_<arm> tpnbud_ex.py)")
            sys.path.insert(0, bd)
            try:
                import tpnbud

                if not tpnbud.BUD:
                    raise RuntimeError("mb8: tpnbud.BUD false under MUSE_K3BUD=1")
            finally:
                sys.path.remove(bd)
        if os.environ.get("MUSE_PF", "0") == "1" or os.environ.get("KT_FKIND", "") == "full":  # (tpn_ex.py's S4 keys)
            sys.path.insert(0, "/k/tp8k/s4")
            try:
                if os.environ.get("MUSE_PF", "0") == "1":
                    import tpnpf  # noqa: F401
                if os.environ.get("KT_FKIND", "") == "full":
                    import fkp

                    fkp.apply("sgl_amd_mono.muse_spark.gfx1250")
            finally:
                sys.path.remove("/k/tp8k/s4")
        A.T = T

    def seg():
        A.seg = L8Seg(R, A)
        if A.seg.units != A.N:
            raise RuntimeError(f"mb8: the harness chain has {A.seg.units} layers, the kit's CHAIN_LAYERS {A.N}")

    def rec():
        k = A.kinds[0]
        A.glists = {f"{k}{A.N}": A.seg.record(A.N), f"{k}{A.N // 2}": A.seg.record(A.N // 2)}
        A.seg.calls = A.glists[f"{k}{A.N}"]

    def hit():
        for name in sorted(A.seg.L):
            f = A.seg.L[name]
            f.launch._compile_only(*([0] * len(f.names())))
            keys = list(getattr(f.launch, "_mem_cache", {}).keys())
            A.objkeys[name] = hashlib.sha1(repr(keys).encode()).hexdigest()[:12] if keys else "none"
            A.objfiles[name] = obj_file(f)

    def warm():
        """lr8's warm-up: two eager passes at the run's deadline (the first loads each launcher); every rank runs both
        whatever its guard words say."""
        bad = []
        for p in range(2):
            R.sync_barrier()
            eager(R, A.seg, A.seg.calls)
            e = A.seg.errs()
            if any(e):
                bad.append(f"guard errors {e} after warm pass {p}")
        A.pf["mix"] = "lr8 (tpnpf)" if os.environ.get("MUSE_PF", "0") == "1" else "off"
        if bad:
            raise RuntimeError("; ".join(bad))

    t0 = time.time()
    free = torch.cuda.mem_get_info()[0] / 2**30
    if not R.agree(free >= P.min_free_gb):
        A.bad(f"nomem: {free:.0f} GiB free < {P.min_free_gb:.0f} on some rank")
        return
    for name, fn in (("import", imp), ("seg", seg), ("record", rec), ("hit", hit), ("warm", warm),
                     ("graphs", lambda: make_graphs(R, A)), ("dign", lambda: digest_sweep(R, A))):  # fmt: skip
        if not phase(R, A, name, fn):
            return
    A.phase_s["total"] = round(time.time() - t0, 1)


def digest_sweep(R, A):
    """MB8_DIGEST_NS="n1,n2,..": eager passes of the chain cut at n layers (lr8 mode: re-recorded at n; cyc8 mode: the
    mix list's prefix), one digest each (lrcmp's fields), no graph and no timing: where along the chain an arm first
    differs from its base. -> A.dign {n: {field: 12 hex}}"""
    ns = [int(x) for x in os.environ.get("MB8_DIGEST_NS", "").split(",") if x.strip()]
    seg = A.seg
    bad = []
    for n in ns:
        if not 1 <= n <= A.N:
            continue
        cl = seg.record(n) if A.mode == "lr8" else A.lists["mix"][: A.n0 + n]
        R.sync_barrier()
        eager(R, seg, cl)
        T_, C_, S_ = seg.T, seg.C, seg.S
        A.dign[n] = {f: T_._digest(t)[:12] for f, t in (("attn_in", C_.attn_in[:S_]), ("ids", C_.ids[:S_]),
                                                       ("res", C_.res), ("scores", C_.scores[:S_]))}  # fmt: skip
        e = seg.errs()
        if any(e):
            bad.append(f"guard errors {e} after the {n}-layer digest pass")
    if bad:
        raise RuntimeError("; ".join(bad[:4]))


def make_graphs(R, A):
    """Per graph (each kind's N and N/2 launches): an eager pass (warm), an eager pass (digest), the capture, one replay
    (digest: the combined one and lrcmp's fields). Every rank runs every graph's passes whatever its guard words say (a
    raise mid-phase on one rank would leave the others launching alone); the errors are raised after the last graph."""
    torch = R.torch
    seg, H = A.seg, A.N // 2
    bad = []
    for gk in A.kinds:
        for n in (A.N, H):
            gname = f"{gk}{n}"
            gl = getattr(A, "glists", None)
            cl = gl[gname] if gl else A.lists[gk][: A.n0 + n]  # (lr8 mode: each length recorded; cyc8: a prefix)
            R.sync_barrier()
            eager(R, seg, cl)
            R.sync_barrier()
            eager(R, seg, cl)
            de = seg.digest()
            e = seg.errs()
            if any(e):
                bad.append(f"guard errors {e} after the eager pass of {gname}")
            R.sync_barrier()
            g = capture(R, seg, cl)
            R.sync_barrier()
            g.replay()
            torch.cuda.synchronize()
            dr = seg.digest()
            T_, C_, S_ = seg.T, seg.C, seg.S  # (lr8 / lrcmp's strict form, from the same first replay: 12 hex a field)
            A.digf[gname] = {n_: T_._digest(t)[:12] for n_, t in (("attn_in", C_.attn_in[:S_]), ("ids", C_.ids[:S_]),
                                                                    ("res", C_.res), ("scores", C_.scores[:S_]))}  # fmt: skip
            e = seg.errs()
            if any(e):
                bad.append(f"guard errors {e} after the first replay of {gname}")
            A.graphs[gname] = g
            A.dig[gname] = [de, dr]
    if bad:
        raise RuntimeError("; ".join(bad[:4]))


def obj_file(f):
    """(cache file, md5 12) of the artifact a launcher's hit check loaded: <FLYDSL_RUNTIME_CACHE_DIR>/<kernel>/<disk
    key>.pkl, i.e. the kit's cache entry (kc.sh's cache digest hashes these files). ("?", why) if not resolvable."""
    try:
        from flydsl.compiler import jit_function as JF

        keys = list(getattr(f.launch, "_mem_cache", {}).keys())
        cm = getattr(f.launch, "cache_manager", None)
        if len(keys) != 1 or cm is None:
            return ("?", f"keys {len(keys)} manager {cm is not None}")
        path = cm._cache_file(JF._disk_cache_key(keys[0]))
        return (f"{os.path.basename(os.path.dirname(str(path)))}/{os.path.basename(str(path))}", md5_12(str(path)))
    except Exception as ex:  # noqa: BLE001  (a report only: never fails the arm)
        return ("?", f"{type(ex).__name__}: {ex}"[:80])


def setup_arm(R, A, P):
    torch = R.torch

    def imp():
        os.environ["CYC8_LAYERS_N"] = str(A.N)
        import cyc8_layers as CL

        if os.path.dirname(os.path.abspath(CL.__file__)) != os.path.abspath(A.home) or md5_12(CL.__file__) != CYC8_LAYERS_MD5:
            raise RuntimeError(f"mb8: imported {CL.__file__} (md5 {md5_12(CL.__file__)}), want {A.home} {CYC8_LAYERS_MD5}")
        A.CL = CL
        log0 = CL._log

        def _log(rank, msg, all_ranks=False):
            if "KEYSRC" in msg:
                A.keysrc.append(msg[:300])
            log0(rank, msg, all_ranks)

        CL._log = _log

    def seg():
        CL = A.CL
        os.environ["CYC8_LAYERS_N"] = str(A.N)
        g = torch.Generator(device=R.dev).manual_seed(SEED * 1000 + 11)  # (cyc8's ctx x: the same on every rank)
        x = torch.randn(ROWS, HIDDEN, device=R.dev, generator=g).to(torch.bfloat16).contiguous()
        ctx = {
            "rank": R.rank, "world": R.world, "local_rank": R.local, "device": R.dev, "group": R.group, "tp": 8, "ep": 8,
            "npes": 8, "rows": ROWS, "ctx_len": P.ctx, "seed": SEED, "deadline_s": 5.0,
            "picks": os.environ.get("MUSE_PICKS_HOT") or "/k/picks_s1b.npz", "x": x, "segs": ["layers"],
            "segs_live": {}, "page_row": PAGE_ROW, "point": "mb8",
        }  # fmt: skip
        A.seg = CL.LayersSeg(ctx)
        A.x = x
        if A.seg.units != A.N:
            raise RuntimeError(f"mb8: LayersSeg units {A.seg.units} != MB8_N {A.N}")

    def hit():
        """Every launcher traced against the arm's cache, RUN_ONLY, no engine / launch: a miss raises here on every
        rank alike, before any kernel of the arm runs. Records each launcher's trace key (ARM_NOOP check)."""
        seen = set()
        for name in sorted(A.seg.L):
            f = A.seg.L[name]
            if id(f) in seen:
                continue
            seen.add(id(f))
            f.launch._compile_only(*([0] * len(f.names())))
            keys = list(getattr(f.launch, "_mem_cache", {}).keys())
            A.objkeys[name] = hashlib.sha1(repr(keys).encode()).hexdigest()[:12] if keys else "none"
            A.objfiles[name] = obj_file(f)

    def rec():
        seg = A.seg
        A.n0 = len(seg.calls) - seg.T.LAYERS
        A.lists = {"mix": seg.calls}
        A.bufs, A.kind_of = {}, {}
        served = {li: k for li, _, k in A.CL.served_order()}  # (li 0 .. N: the tail K1's target included)
        A.kind_of["mxa"] = lambda li: served[li]
        A.kind_of["sl"] = lambda li: "sliding"
        A.kind_of["fu"] = lambda li: "full"
        A.kind_of["alx"] = A.kind_of["mxa"]
        for gk, kind in (("mxa", None), ("alx", None), ("sl", "sliding"), ("fu", "full")):
            if gk in A.kinds:
                buf = seg.C.scratch_k1.clone()  # (before any launch: zeros + the stand-in prefetch entries)
                A.bufs[gk] = buf
                A.lists[gk] = record_kinds(seg, A.kind_of[gk], buf)
                if gk == "alx":
                    A.lists[gk] = all_aux(seg, A.lists[gk], A.CL)

    def warm():
        from sgl_amd_mono.common.code_addr import all_kernels

        before = {k: {tuple(x) for x in v} for k, v in all_kernels().items()}
        seg = A.seg
        seg._pf_real = types.MethodType(lambda self: pf_real_own(R, self, A, before, A.CL), seg)
        seg.warm()

    t0 = time.time()
    free = torch.cuda.mem_get_info()[0] / 2**30
    if not R.agree(free >= P.min_free_gb):
        A.bad(f"nomem: {free:.0f} GiB free < {P.min_free_gb:.0f} on some rank")
        return
    for name, fn in (("import", imp), ("seg", seg), ("hit", hit), ("record", rec), ("warm", warm),
                     ("graphs", lambda: make_graphs(R, A)), ("dign", lambda: digest_sweep(R, A))):  # fmt: skip
        if not phase(R, A, name, fn):
            return
    A.phase_s["total"] = round(time.time() - t0, 1)
    if A.keysrc:
        A.flags.append("KEYSRC")


def timed(R, g, reps, lead):
    torch = R.torch
    for _ in range(lead):
        g.replay()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(reps + 1)]
    ev[0].record()
    for i in range(reps):
        g.replay()
        ev[i + 1].record()
    ev[-1].synchronize()
    return [round(ev[i].elapsed_time(ev[i + 1]), 5) for i in range(reps)]


def teardown(R, arms):
    torch = R.torch
    for A in arms:
        A.graphs.clear()
    guarded(torch.cuda.synchronize)
    guarded(R.dist.barrier)
    mask = sum(1 << A.i for A in arms if A.seg is not None)
    t = torch.tensor([mask, -mask], dtype=torch.int64)
    R.dist.all_reduce(t, op=R.dist.ReduceOp.MIN, group=R.group)
    same = int(t[0]) == -int(t[1])  # (every rank holds the same live arms: their closes are collective)
    for A in reversed(arms):  # (every rank, every arm, the same order: release_fabric is collective)
        with ns(A):
            if same and A.seg is not None:
                ok, why = guarded(A.seg.close)
                if not ok:
                    R.say(f"close {A.id}: {why[-400:]}", every=True)
            ok, why = guarded(lambda: __import__("sgl_amd_mono.common.peer", fromlist=["peer"]).release_fabric(R.group))
            if not ok:
                R.say(f"release_fabric {A.id}: {why[-400:]}", every=True)
        A.seg = None


def summarize(R, every, arms, P, setup_s, measure_s):
    """Rank 0: the lines and result.json. -> rc (0 unless a base is invalid or missing)."""
    by_rank = sorted(every, key=lambda d: d["rank"])
    out = {"params": vars(P), "arms": [], "setup_s": setup_s, "measure_s": measure_s}
    nums, rc = {}, 0
    for A in arms:
        mine = [d["arms"][A.i] for d in by_rank]
        ok = all(m["ok"] for m in mine)
        why = next((m["why"] for m in mine if m["why"]), "")
        flags = sorted({f for m in mine for f in m["flags"]})
        dig = mine[0]["dig"]
        req = {g: len({json.dumps(m["dig"].get(g)) for m in mine}) == 1 for g in dig}
        eer = {g: all((m["dig"].get(g) or [0, 1])[0] == (m["dig"].get(g) or [0, 1])[1] for m in mine) for g in dig}
        if ok and not all(req.values()):
            ok, why = False, f"digests not equal on every rank: {[g for g, v in req.items() if not v]}"
        if ok and not all(eer.values()):
            ok, why = False, f"eager != first replay on {[g for g, v in eer.items() if not v]}"
        tab = arm_table(by_rank, A) if ok or mine[0]["measured"] else {}
        ln = layer_numbers(tab, A) if tab else {}
        nums[A.i] = ln
        digf = mine[0].get("digf", {})
        req.update({g: req.get(g, True) and len({json.dumps(m.get("digf", {}).get(g), sort_keys=True) for m in mine}) == 1
                    for g in digf})  # fmt: skip
        if ok and not all(req.values()):
            ok, why = False, f"digests not equal on every rank: {[g for g, v in req.items() if not v]}"
        rec = {"id": A.id, "ok": ok, "why": why, "flags": flags, "dig": dig, "digf": digf, "req": req, "eer": eer,
               "phase_s": mine[0]["phase_s"],
               "objkeys": mine[0]["objkeys"], "objfiles": mine[0].get("objfiles", {}), "pf": mine[0]["pf"], "keysrc": mine[0]["keysrc"][:4], "tab": tab,
               "layers": ln}  # fmt: skip
        A.res = rec
        out["arms"].append(rec)
    for A in arms:  # vs the kit base: digests, trace keys
        B = A.base
        if A is B:
            continue
        if A.name == B.name + "~2":  # (the twin: digests must equal, the objects are the base's by construction)
            bad = [g for g in A.res["digf"] if A.res["digf"][g] != B.res["digf"].get(g)]
            if bad and A.res["ok"]:
                A.res["ok"], A.res["why"] = False, f"twin digests differ from {B.id} on {bad}"
            continue
        if A.res["ok"] and B.res["ok"]:
            bad = [g for g in A.res["dig"] if (A.res["dig"][g] or [None, None])[1] != (B.res["dig"].get(g) or [None, None])[1]
                   or A.res["digf"].get(g) != B.res["digf"].get(g)]
            if bad:
                A.res["ok"], A.res["why"] = False, f"strict digest differs from {B.id} on {bad}"
        lk = {n: k for n, k in A.res["objkeys"].items() if n.startswith("layer_")}
        lo = {n: k[1] for n, k in A.res["objfiles"].items() if n.startswith("layer_") and k[0] != "?"}
        if lk and (lk == {n: k for n, k in B.res["objkeys"].items() if n.startswith("layer_")}
                   or (lo and lo == {n: k[1] for n, k in B.res["objfiles"].items() if n.startswith("layer_") and k[0] != "?"})):
            A.res["flags"].append("ARM_NOOP")
    for A in arms:  # mxa / alx run the same arithmetic as mix (the capture only writes the aux rows): digests equal
        df = A.res.get("digf", {})
        for g in [g for g in df if g[:3] in ("mxa", "alx")]:
            ref = df.get("mix" + g[3:])
            if ref is not None and df[g] != ref:
                A.res["flags"].append(f"AUXEQ_DIFF:{g}")
    for A in arms:
        r = A.res
        st_ = "ok" if r["ok"] else "ARM_INVALID"
        R.say(f"SETUP {A.id} {st_} phase_s {json.dumps(r['phase_s'])} pf {json.dumps({k: v for k, v in r['pf'].items() if k != 'code'})} "
              f"keys {json.dumps(r['objkeys'], sort_keys=True)}{' flags ' + ','.join(r['flags']) if r['flags'] else ''}"
              f"{' why ' + r['why'][:200] if r['why'] else ''}")  # fmt: skip
        dn = by_rank[0]["arms"][A.i].get("dign", {})
        if dn:
            bn = by_rank[0]["arms"][A.base.i].get("dign", {})
            first = next((n for n in sorted(dn, key=int) if A is not A.base and bn.get(n) is not None and dn[n] != bn[n]), None)
            R.say(f"DIGN {A.id} " + " ".join(f"n{n}={'same' if bn.get(n) == dn[n] else 'differs'}" for n in sorted(dn, key=int))
                  + (f" first_differs_at {first} layers" if first else ""))  # fmt: skip
        if r.get("objfiles"):
            R.say(f"OBJ {A.id} cache {A.cache} " + " ".join(f"{n}={v[0]}:{v[1]}" for n, v in sorted(r["objfiles"].items())))
        if r["dig"]:
            R.say(f"DIGEST {A.id} " + " ".join(f"{g}={(d or [None, None])[1]}" for g, d in sorted(r["dig"].items())))
        for g, d in sorted(r.get("digf", {}).items()):
            R.say(f"DIGEST {A.id} {g} first_replay digest={json.dumps(d, sort_keys=True)} eager_eq={r['eer'].get(g)} "
                  f"digests_equal={r['req'].get(g)}")  # fmt: skip
        for k, v in r["layers"].items():
            R.say(f"ARM {A.id} {k} us_per_layer net {v['net']:.2f} raw {v['raw']:.2f} p90raw {v['p90_raw']:.2f} "
                  f"net_visits {[round(x, 2) for x in v['net_v']]} raw_visits {[round(x, 2) for x in v['raw_v']]}")  # fmt: skip
    twins = {}  # base id -> {kind form: twin - base} (the twin: the base's env loaded again, last: another placement)
    for A in arms:
        B = A.base
        if A.name == B.name + "~2" and A.res["layers"] and B.res["layers"]:
            twins[B.id] = {f"{k}_{f}": A.res["layers"][k][f] - B.res["layers"][k][f]
                           for k in A.kinds if k in A.res["layers"] and k in B.res["layers"] for f in ("raw", "net")}  # fmt: skip
            ok_t = A.res["ok"]
            R.say(f"TWIN {B.id} vs {A.id} (same objects, another placement) us_per_layer "
                  + " | ".join(f"{k} {twins[B.id][k + '_raw']:+.2f} (net {twins[B.id][k + '_net']:+.2f})" for k in A.kinds
                               if k + "_raw" in twins[B.id])
                  + ("" if ok_t else f" | twin invalid: {A.res['why'][:120]}"))  # fmt: skip
    for A in arms:
        B, r = A.base, A.res
        if A is B:
            if not r["ok"] or not r["layers"]:
                R.say(f"BASE_INVALID {A.id} (the step fails: RESULT ... FAIL): {r['why'][:300]}")
                rc = 1
            continue
        if A.name == B.name + "~2":
            continue
        if not r["layers"] or not B.res["layers"]:
            R.say(f"ARM_INVALID {A.id}: {r['why'][:300] or 'not measured'}")
            continue
        parts = []
        for k in A.kinds:
            a, b = r["layers"].get(k), B.res["layers"].get(k)
            if not a or not b:
                continue
            for form in ("net", "raw"):
                d = a[form] - b[form]
                aa_b = aa(b[f"{form}_v"])
                v_own, v_meth, noise = judge(d, aa_b, spread(a[f"{form}_v"]), spread(b[f"{form}_v"]),
                                             twins.get(B.id, {}).get(f"{k}_{form}"))  # fmt: skip
                if form == "raw":  # (calibration mb8cal2_2140: raw = graph(N) / N tracks cyc8's per-layer deltas; net is noisier)
                    tw = twins.get(B.id, {}).get(f"{k}_raw")
                    parts.append(f"{k} {d:+.2f} (net {a['net'] - b['net']:+.2f}) A-A {aa_b if aa_b is None else round(aa_b, 2)} "
                                 f"twin {'n/a' if tw is None else f'{tw:+.2f}'} noise {noise:.2f} {v_own} method {v_meth}")  # fmt: skip
                r.setdefault("D", {})[f"{k}_{form}"] = {"d": d, "aa": aa_b, "noise": noise, "mb8": v_own, "method": v_meth}
        tag = "D" if r["ok"] else "D_INVALID"
        R.say(f"{tag} {A.id} - {B.id} us_per_layer | " + " | ".join(parts) + (f" | why {r['why'][:160]}" if not r["ok"] else "")
              + (f" | flags {','.join(r['flags'])}" if r["flags"] else ""))  # fmt: skip
        if not r["ok"]:
            R.say(f"ARM_INVALID {A.id}: {r['why'][:300]}")
    for A in arms:  # the base's A-A lines
        if A is A.base and A.res["layers"]:
            R.say(f"AA {A.id} us_per_layer " + " | ".join(f"{k} net {aa(v['net_v']) if aa(v['net_v']) is None else round(aa(v['net_v']), 3)} "
                                             f"raw {aa(v['raw_v']) if aa(v['raw_v']) is None else round(aa(v['raw_v']), 3)}"
                                             for k, v in A.res["layers"].items()))  # fmt: skip
    out["rc"] = rc
    path = os.path.join(sys.argv[1], "result.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1, default=str)
    os.replace(path + ".tmp", path)
    nbad = sum(1 for A in arms if not A.res["ok"])
    geo = sorted({f"{A.mode}:N{A.N}:{'/'.join(A.kinds)}:ctx{A.ctx}" for A in arms})
    R.say(f"RESULT mb8 arms={len(arms)} invalid={nbad} geometry={','.join(geo)} reps={P.reps} rounds={P.rounds} "
          f"setup_s={setup_s} measure_s={measure_s} out={path} {'PASS' if rc == 0 else 'FAIL'}")  # fmt: skip
    return rc


def load_arms(outd):
    arms = []
    with open(os.path.join(outd, "arms.tsv")) as f:
        for line in f:
            if line.strip():
                tag, name, env_file, cache = line.rstrip("\n").split("\t")
                arms.append(Arm(len(arms), tag, name, env_file, cache))
    first = {}
    for A in arms:
        A.base = first.setdefault(A.tag, A)
    return arms


def main():
    outd = sys.argv[1]
    P = params()
    arms = load_arms(outd)
    if not arms:
        raise SystemExit("MB8 FAIL no arms")
    for A in arms:
        ROOTS.extend([A.tree, A.home] + ([A.env["MB8_BUD_DIR"]] if A.env.get("MB8_BUD_DIR") else []))
        if A.mode == "lr8":
            A.N, A.ctx = int(A.env["MB8_CL"]), int(A.env["MB8_CTX"])
            A.kinds = ["sl" if A.env["MB8_KIND"] == "sliding" else "fu"]
        else:
            A.N, A.kinds, A.ctx = P.N, list(P.graphs), P.ctx
            A.env["CYC8_LAYERS_N"] = str(P.N)  # (cyc8_layers reads it at call time: part of the arm's env)
    for A in arms:
        B = A.base
        if (A.mode, A.N, A.kinds, A.ctx) != (B.mode, B.N, B.kinds, B.ctx):
            A.bad(f"geometry {A.mode} N {A.N} {A.kinds} ctx {A.ctx} != its base {B.id}'s {B.mode} N {B.N} {B.kinds} ctx {B.ctx}")
    ROOTS.append("/k/tp8k/s4")
    KEEPV.update({k: os.environ[k] for k in KEEP if k in os.environ})
    KEEPV["MUSE_LOCAL_RANK"] = os.environ.get("LOCAL_RANK", "0")
    # the process env: the first arm's (HIP / HSA read theirs at init); an arm whose other env differs is refused
    env0 = arms[0].env
    os.environ.clear()
    os.environ.update(env0)
    os.environ.update(KEEPV)
    sys.path[:] = [p for p in sys.path if not _arm_path(p)]
    if "/k/pylib" not in sys.path:
        sys.path.insert(0, "/k/pylib")
    R = Run(P)
    R.say(f"start world {R.world} rank {R.rank} host {os.uname().nodename} arms "
          f"{[f'{A.id}({A.mode} N{A.N} {A.kinds} ctx {A.ctx})' for A in arms]} reps {P.reps} rounds {P.rounds} "
          f"mb8.py {md5_12(__file__)}")  # fmt: skip
    for A in arms:
        diff = sorted(k for k in set(A.env) | set(env0) if not SWITCH.match(k) and k not in KEEP and A.env.get(k) != env0.get(k))
        if diff:
            A.bad(f"envproc: process-level env differs from {arms[0].id}: {diff[:8]}")
    cd = R.gather({A.i: A.env.get("MB8_CDIG", "") for A in arms})
    for A in arms:
        if len({d[A.i] for d in cd}) != 1:
            A.bad(f"cache digests differ across ranks / nodes: {sorted({d[A.i] for d in cd})}")
    t0 = time.time()
    for A in arms:
        if not A.ok:
            R.say(f"ARM {A.id} skipped: {A.why}")
            continue
        if not R.within(120.0):
            A.bad("wallcap before setup")
            continue
        (setup_lr8 if A.mode == "lr8" else setup_arm)(R, A, P)
        R.say(f"ARM {A.id} set up {'ok' if A.ok else 'INVALID ' + A.why[:200]} in {A.phase_s} pf {A.pf.get('mix')}")
    setup_s = round(time.time() - t0, 1)
    # ---- the visits: A B .. B A x rounds, each graph a barrier + lead + reps replays
    live = [A for A in arms if A.ok and A.graphs]
    times = {}
    t1 = time.time()
    seq = visit_order(len(live), P.rounds)
    nvis = {}
    for j in seq:
        A = live[j]
        if not A.ok:
            continue
        if not R.within(30.0):
            R.say("wallcap: the visits stop here")
            break
        v = nvis.get(A.i, 0)
        nvis[A.i] = v + 1
        for g in gnames(A):
            R.sync_barrier()
            times[f"{A.i}|{g}|{v}"] = timed(R, A.graphs[g], P.reps, P.lead)
        R.torch.cuda.synchronize()
        errs = []
        with ns(A):
            ok, why = guarded(lambda: errs.extend(A.seg.errs()))
        if not R.agree(ok and not any(errs)):
            A.bad(f"guard errors after visit {v}: {errs} {why[:200]}")
    measure_s = round(time.time() - t1, 1)
    mine = {"rank": R.rank, "times": times, "arms": {A.i: {
        "ok": A.ok, "why": A.why, "flags": A.flags, "dig": A.dig, "digf": A.digf, "phase_s": A.phase_s, "objkeys": A.objkeys,
        "objfiles": A.objfiles, "dign": {str(k): v for k, v in A.dign.items()},
        "pf": A.pf, "keysrc": A.keysrc, "measured": A.i in nvis} for A in arms}}  # fmt: skip
    every = R.gather(mine)
    teardown(R, arms)
    rc, rcs = 0, []
    if R.rank == 0:
        ok, why = guarded(lambda: rcs.append(summarize(R, every, arms, P, setup_s, measure_s)))
        rc = rcs[0] if ok else 2
        if not ok:
            R.say(f"SUMMARY_ERROR (rc 2): {why[-2000:]}")
            with open(os.path.join(outd, "every.json"), "w") as f:  # (the raw numbers survive a summary bug)
                json.dump(every, f, default=str)
    t = R.torch.tensor([rc], dtype=R.torch.int32)
    R.dist.broadcast(t, src=0, group=R.group)
    R.dist.barrier(group=R.group)
    R.dist.destroy_process_group()
    return int(t.item())


def selftest():
    """CPU: the statistics on synthetic numbers (no torch)."""
    P = types.SimpleNamespace(N=24, graphs=["mix", "sl", "fu"])
    A0 = types.SimpleNamespace(i=0, N=24, kinds=["mix", "sl", "fu"])
    A1 = types.SimpleNamespace(i=1, N=24, kinds=["mix", "sl", "fu"])
    # arm 0 (base) mix24 = 1.760 ms, mix12 = 0.890 ms; arm 1 + 6.2 us a layer net; rank 3 the slow one
    every = []
    for r in range(8):
        t = {}
        for ai, add in ((0, 0.0), (1, 0.0062)):
            for v in range(4):
                for g, base, n in (("mix24", 1.760, 24), ("mix12", 0.890, 12), ("sl24", 1.6, 24), ("sl12", 0.81, 12),
                                   ("fu24", 2.2, 24), ("fu12", 1.11, 12)):  # fmt: skip
                    x = base + add * n + (0.002 if r == 3 else 0.0) + 0.0005 * v
                    t[f"{ai}|{g}|{v}"] = [x + 0.0001 * (i % 5) for i in range(100)]
        every.append({"rank": r, "times": t})
    tab0, tab1 = arm_table(every, A0), arm_table(every, A1)
    l0, l1 = layer_numbers(tab0, A0), layer_numbers(tab1, A1)
    d = l1["mix"]["net"] - l0["mix"]["net"]
    assert abs(d - 6.2) < 1e-6, d
    assert abs(l0["mix"]["raw"] - (1.762 + 0.0002 + 0.00075) * 1000 / 24) < 0.05, l0["mix"]
    assert visit_order(3, 2) == [0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0]
    assert aa([1.0, 2.0, 3.0, 4.0]) == -2.0
    print(judge(6.2, 0.05, 0.1, 0.1), judge(0.3, 0.05, 0.1, 0.1))
    assert judge(6.2, 0.05, 0.1, 0.1)[0] == "BEYOND" and judge(0.3, 0.05, 0.1, 0.1)[1] == "within"
    assert _owned("sgl_amd_mono.common.peer", None) and not _owned("contextlib", None) and _owned("test_muse_spark_k3_gfx1250", None)
    assert SWITCH.match("SGLANG_AMD_MONO_UNP_FULL") and not SWITCH.match("HSA_XNACK") and SWITCH.match("CFG_DIR")
    print("selftest ok", round(d, 3), {k: round(v["net"], 3) for k, v in l0.items()})


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
        sys.exit(0)
    sys.exit(main())
