# SPDX-License-Identifier: Apache-2.0
"""Fabric collectives (``common/xfab.py``) on P ranks: correctness, graph == eager, the deadline, timing.

    torchrun --nproc-per-node P [--nnodes 2 --node-rank R --master-addr A --master-port M] \\
        test/kernels/xfab_probe.py [check] [graph] [skew] [time] [eager] [deadline]

Every rank builds the communicator on a gloo group (``build_communicator``: peer handshake, compile,
barrier, self-test), then runs the named phases in order ("deadline" poisons the communicator, so it
runs last). One GPU a rank; XF_LOOPBACK=1 puts every local rank on cuda:0 (the 1-GPU functional run,
with SGLANG_AMD_MONO_PEER_MEM=ipc). Refuses to run without HIP_VISIBLE_DEVICES (gpulock sets it).

- check: all-reduce one-shot and two-shot, reduce-scatter, all-gather (one hop and big), all-to-all, sizes from
  16 B up to XF_MAX_MB (default 16), 3 rounds a case (both copies), bitwise against the reference
  (inputs rebuilt for every rank from per-rank seeds: the kernels' numerics on the same device).
  With XF_RCCL=1 also RCCL (an NCCL group) on the same inputs and the fp64 judge for both.
- graph: one CUDA graph holding every op, replayed on new inputs, bitwise == eager and == reference.
- skew: rank 0 enters 0.3 s late (host sleep); every rank must still pass.
- time: per op and size (XF_SIZES_KB or the default sweep up to 128 MB), a graph of XF_N calls
  replayed XF_R times; us a call, p50 / min over replays, max over ranks. XF_RCCL=1 adds RCCL rows.
- eager: an EAGER all-gather's wall time a call, host dispatch included (XF_EAGER_KB gathered sizes, default
  8,64; XF_N calls then one sync, XF_R rounds); XF_RCCL=1 adds RCCL's. A served step's between-launch gathers
  are eager, so this, not "time" (graph replay), is their cost.
- deadline (needs SGLANG_AMD_MONO_XFAB_STOP=0 and a short SGLANG_AMD_MONO_XFAB_DEADLINE_S): every
  rank but 0 runs a one-shot all-reduce that rank 0 skips; they must set their deadline word within
  the deadline + 2 s, and flag rank 0.

Prints RESULT lines, then XF_PASS or XF_FAIL on rank 0. Never waits forever: every kernel wait is
guarded, and the whole run is bounded by XF_TIMEOUT_S (default 280 s, then the process exits).
"""

import os
import sys
import threading
import time
from datetime import timedelta

if not os.environ.get("HIP_VISIBLE_DEVICES"):
    sys.exit("refusing to touch a GPU outside gpulock (HIP_VISIBLE_DEVICES unset)")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from sgl_amd_mono.common import xfab  # noqa: E402
from sgl_amd_mono.common.xfab_layout import AG_LIMIT, ONESHOT_LIMIT  # noqa: E402

SENT_NAN = xfab.SENT_NAN


def _watchdog(seconds: float, what: list) -> None:
    def run():
        time.sleep(seconds)
        print(f"XF_STUCK rank={os.environ.get('RANK')} phase={what[0]} after {seconds} s: exiting", flush=True)
        os._exit(3)

    threading.Thread(target=run, daemon=True).start()


def gen_bf16(n: int, seed: int, dev) -> torch.Tensor:
    g = torch.Generator(device=dev).manual_seed(seed)
    return (torch.randn(n, generator=g, device=dev) * 3).to(torch.bfloat16)


def gen_i32(n: int, seed: int, dev) -> torch.Tensor:
    g = torch.Generator(device=dev).manual_seed(seed)
    v = torch.randint(-(1 << 31), (1 << 31) - 1, (n,), generator=g, device=dev, dtype=torch.int64).to(torch.int32)
    v[::97] = -1
    return v


def coded(x: torch.Tensor) -> torch.Tensor:
    w = x.contiguous().view(torch.int32)
    return torch.where(w == -1, torch.full_like(w, SENT_NAN), w).view(torch.bfloat16)


def ref_sum(xs):
    acc = None
    for x in xs:
        v = coded(x).float()
        acc = v if acc is None else acc + v
    return coded(acc.to(torch.bfloat16))


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.numel() == b.numel() and torch.equal(a.contiguous().view(torch.int8), b.contiguous().view(torch.int8))


def ulps(out: torch.Tensor, exact: torch.Tensor) -> tuple[float, float]:
    """|out - exact| in units of the bf16 spacing at |exact| (max, mean)."""
    e = exact.abs().clamp_min(1e-30)
    ulp = torch.exp2(torch.floor(torch.log2(e)) - 7)
    d = (out.double() - exact).abs() / ulp
    return float(d.max()), float(d.mean())


class Probe:
    def __init__(self):
        self.rank, self.world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", "0"))
        self.dev = torch.device("cuda", 0 if os.environ.get("XF_LOOPBACK") == "1" else local)
        torch.cuda.set_device(self.dev)
        dist.init_process_group("gloo", rank=self.rank, world_size=self.world, timeout=timedelta(seconds=120))
        self.g = dist.group.WORLD
        self.nccl = None
        if os.environ.get("XF_RCCL") == "1":
            self.nccl = dist.new_group(backend="nccl")
        t0 = time.time()
        self.comm = xfab.build_communicator(self.g, self.dev, self.rank, self.world)
        self.build_s = time.time() - t0
        self.ok = self.comm is not None
        self.say(f"RESULT build rank={self.rank}/{self.world} host={os.uname().nodename} gpu={self.dev} "
                 f"ok={self.ok} s={self.build_s:.1f} info={getattr(getattr(self.comm, 'pb', None), 'info', None)} "
                 f"fabric_type={getattr(self.comm, 'fabric_type', None)}")

    def say(self, msg: str) -> None:
        print(msg, flush=True)

    def agree(self, ok: bool) -> bool:
        t = torch.tensor([int(ok)], dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.g)
        return bool(t.item())

    # -------------------------------------------------------------- cases
    def cases(self, max_bytes: int):
        W = self.world
        ar = [16, 48, 4096, 16 << 10, 128 << 10, ONESHOT_LIMIT, ONESHOT_LIMIT + 16, 1 << 20, (4 << 20) + 16 * 37, 16 << 20]
        out = []
        for nb in ar:
            if nb <= max_bytes:
                if nb <= ONESHOT_LIMIT:
                    out.append(("ar_os", nb))
                out.append(("ar_ts", nb))
        # the two-shot with its grid cut to 8 CTAs: every CTA loops >= 3 steps, so each slot copy is reused within
        # one launch (the full grid takes 1-2 steps a CTA at these sizes)
        for nb in [(1 << 20) + 16 * 5, min(4 << 20, max_bytes)]:
            out.append(("ar_tsc", nb))
        for nb in [16, 4096 + 16 * 5, 128 << 10, (1 << 20) + 16 * 3, 4 << 20]:
            if nb <= max_bytes:
                out.append(("rs", nb))
        for nb in [8, 8 * 1001, 16 << 10, AG_LIMIT]:
            out.append(("ag", nb))
        for nb in [16, 16 * 257, AG_LIMIT + 16, (2 << 20) + 16 * 3, 8 << 20]:
            if nb <= max_bytes:
                out.append(("bg", nb))
        for nb in [16, 16 * 257, (1 << 20) + 16 * 3, 2 << 20]:  # bytes a block
            if W * nb <= max_bytes:
                out.append(("a2a", nb))
        return out

    def run_case(self, kind: str, nb: int, seed: int):
        """(ours, want, rccl or None, exact or None) for one call of ``kind`` at ``nb`` bytes."""
        W, r, dev = self.world, self.rank, self.dev
        if kind in ("ar_os", "ar_ts", "ar_tsc"):
            n = nb // 2
            xs = [gen_bf16(n, seed + q, dev) for q in range(W)]
            y = torch.empty_like(xs[r])
            cap = self.comm.grid_cap
            if kind == "ar_tsc":
                self.comm.grid_cap = 8  # (every rank alike)
            try:
                self.comm.all_reduce_into(xs[r], y, force=kind[3:5])
            finally:
                self.comm.grid_cap = cap
            want = ref_sum(xs)
            rc = ex = None
            if self.nccl is not None:
                rc = xs[r].clone()
                dist.all_reduce(rc, group=self.nccl)
                ex = sum(x.double() for x in xs)
            return y, want, rc, ex
        if kind == "rs":
            m = nb // 2
            xs = [gen_bf16(W * m, seed + q, dev) for q in range(W)]
            y = torch.empty(m, dtype=torch.bfloat16, device=dev)
            self.comm.reduce_scatter(xs[r], y)
            return y, ref_sum([x[r * m : (r + 1) * m] for x in xs]), None, None
        n = nb // 4
        if kind == "a2a":
            gs = [gen_i32(W * n, seed + q, dev) for q in range(W)]
            out = torch.empty(W * n, dtype=torch.int32, device=dev)
            self.comm.all_to_all(gs[r], out)
            return out, torch.cat([g[r * n : (r + 1) * n] for g in gs]), None, None
        gs = [gen_i32(n, seed + q, dev) for q in range(W)]
        out = torch.empty(W * n, dtype=torch.int32, device=dev)
        self.comm.all_gather(gs[r], out, force=kind)
        return out, torch.cat(gs), None, None

    def check(self) -> bool:
        max_b = int(float(os.environ.get("XF_MAX_MB", "16")) * (1 << 20))
        ok = True
        for i, (kind, nb) in enumerate(self.cases(max_b)):
            good = True
            for rnd in range(3):
                t0 = time.time()
                ours, want, rc, ex = self.run_case(kind, nb, 100_000 * i + 1000 * rnd)
                torch.cuda.synchronize(self.dev)
                dt = time.time() - t0
                eq = same(ours, want)
                errs = self.comm.error_words()
                if not eq or any(errs):
                    a, b = ours.contiguous().view(torch.int32), want.contiguous().view(torch.int32)
                    bad = (a != b).nonzero().flatten() if a.numel() == b.numel() else None
                    first = int(bad[0]) if bad is not None and bad.numel() else -1
                    self.say(f"RESULT diag {kind} bytes={nb} round={rnd} rank={self.rank} s={dt:.2f} error_words={errs} "
                             f"bad_words={None if bad is None else bad.numel()}/{a.numel()} first_bad_word={first}")
                good &= eq
                if rc is not None and rnd == 0:
                    om, oa = ulps(ours, ex)
                    rm, ra = ulps(rc, ex)
                    self.say(f"RESULT judge {kind} bytes={nb} rank={self.rank} ours_ulp_max={om:.3f} "
                             f"mean={oa:.4f} rccl_ulp_max={rm:.3f} mean={ra:.4f} bitwise_vs_rccl={same(ours, rc)}")
            errs = self.comm.error_words()
            good &= not any(errs)
            good = self.agree(good)
            ok &= good
            if self.rank == 0:
                self.say(f"RESULT check {kind} bytes={nb} {'PASS' if good else 'FAIL'}")
            if not good:  # a failed wait leaves sticky error words and stale slots: later cases would only echo it
                break
        return ok

    def graph(self) -> bool:
        W, r, dev = self.world, self.rank, self.dev
        n_os, n_ts, m_rs, n_ag, n_bg = (128 << 10) // 2, (2 << 20) // 2, (1 << 20) // 2, (16 << 10) // 4, (1 << 20) // 4
        n_a2 = (256 << 10) // 4  # int32 words a block
        x_a2 = torch.empty(W * n_a2, dtype=torch.int32, device=dev)
        y_a2 = torch.empty_like(x_a2)
        x_os = torch.empty(n_os, dtype=torch.bfloat16, device=dev)
        x_ts = torch.empty(n_ts, dtype=torch.bfloat16, device=dev)
        x_rs = torch.empty(W * m_rs, dtype=torch.bfloat16, device=dev)
        x_ag = torch.empty(n_ag, dtype=torch.int32, device=dev)
        x_bg = torch.empty(n_bg, dtype=torch.int32, device=dev)
        y_os, y_ts = torch.empty_like(x_os), torch.empty_like(x_ts)
        y_rs = torch.empty(m_rs, dtype=torch.bfloat16, device=dev)
        y_ag = torch.empty(W * n_ag, dtype=torch.int32, device=dev)
        y_bg = torch.empty(W * n_bg, dtype=torch.int32, device=dev)

        def body():
            self.comm.all_reduce_into(x_os, y_os, force="os")
            self.comm.all_reduce_into(x_ts, y_ts, force="ts")
            self.comm.reduce_scatter(x_rs, y_rs)
            self.comm.all_gather(x_ag, y_ag, force="ag")
            self.comm.all_gather(x_bg, y_bg, force="bg")
            self.comm.all_to_all(x_a2, y_a2)

        def fill(seed):
            ins = {
                "os": [gen_bf16(n_os, seed + q, dev) for q in range(W)],
                "ts": [gen_bf16(n_ts, seed + 100 + q, dev) for q in range(W)],
                "rs": [gen_bf16(W * m_rs, seed + 200 + q, dev) for q in range(W)],
                "ag": [gen_i32(n_ag, seed + 300 + q, dev) for q in range(W)],
                "bg": [gen_i32(n_bg, seed + 400 + q, dev) for q in range(W)],
                "a2": [gen_i32(W * n_a2, seed + 500 + q, dev) for q in range(W)],
            }
            x_a2.copy_(ins["a2"][r])
            x_os.copy_(ins["os"][r])
            x_ts.copy_(ins["ts"][r])
            x_rs.copy_(ins["rs"][r])
            x_ag.copy_(ins["ag"][r])
            x_bg.copy_(ins["bg"][r])
            return ins

        def outs():
            return [t.clone() for t in (y_os, y_ts, y_rs, y_ag, y_bg, y_a2)]

        def wants(ins):
            return [
                ref_sum(ins["os"]), ref_sum(ins["ts"]),
                ref_sum([x[r * m_rs : (r + 1) * m_rs] for x in ins["rs"]]),
                torch.cat(ins["ag"]), torch.cat(ins["bg"]),
                torch.cat([g[r * n_a2 : (r + 1) * n_a2] for g in ins["a2"]]),
            ]  # fmt: skip

        fill(7)
        body()  # warm (eager), then capture
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.g)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.g)
        ok = True
        for it in range(20):
            ins = fill(1000 + 10 * it)
            torch.cuda.synchronize(dev)
            graph.replay()
            torch.cuda.synchronize(dev)
            g_out = outs()
            body()
            torch.cuda.synchronize(dev)
            e_out = outs()
            w = wants(ins)
            ok &= all(same(a, b) for a, b in zip(g_out, e_out)) and all(same(a, b) for a, b in zip(g_out, w))
        ok &= not any(self.comm.error_words())
        ok = self.agree(ok)
        if self.rank == 0:
            self.say(f"RESULT graph_eq_eager replays=20 ops=6 {'PASS' if ok else 'FAIL'}")
        self._graph = graph  # (keeps the captured launches' code alive while the graph exists)
        return ok

    def skew(self) -> bool:
        ok = True
        for kind, nb in (("ar_os", 128 << 10), ("ar_ts", 2 << 20), ("ag", 16 << 10), ("a2a", 64 << 10)):
            self.run_case(kind, nb, 76)  # (the first call of a size has a host barrier: warm it)
            torch.cuda.synchronize(self.dev)
            dist.barrier(group=self.g)
            if self.rank == 0:
                time.sleep(0.3)
            ours, want, _, _ = self.run_case(kind, nb, 77)
            torch.cuda.synchronize(self.dev)
            ok &= same(ours, want) and not any(self.comm.error_words())
        ok = self.agree(ok)
        if self.rank == 0:
            self.say(f"RESULT skew rank0_late=0.3s {'PASS' if ok else 'FAIL'}")
        return ok

    def time_ops(self) -> bool:
        W, dev = self.world, self.dev
        N, R = int(os.environ.get("XF_N", "10")), int(os.environ.get("XF_R", "20"))
        kbs = os.environ.get("XF_SIZES_KB")
        sizes = [int(k) << 10 for k in kbs.split(",")] if kbs else [
            16 << 10, 64 << 10, 128 << 10, 256 << 10, 512 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 128 << 20,
        ]  # fmt: skip
        ops = os.environ.get("XF_OPS", "ar,rs,ag,a2a,rccl").split(",")
        for nb in sizes:
            rows = []
            if "ar" in ops:
                x = gen_bf16(nb // 2, 5 + self.rank, dev)
                y = torch.empty_like(x)
                for force in (["os"] if nb <= ONESHOT_LIMIT else []) + ["ts"]:
                    rows.append((f"ar_{force}", lambda x=x, y=y, f=force: self.comm.all_reduce_into(x, y, force=f)))
            if "rs" in ops:
                xr = gen_bf16(nb // 2, 9 + self.rank, dev)
                yr = torch.empty(nb // 2 // W, dtype=torch.bfloat16, device=dev)
                if (nb // W) % 16 == 0:
                    rows.append(("rs", lambda x=xr, y=yr: self.comm.reduce_scatter(x, y)))
            if "ag" in ops:  # nb = the gathered output, as RCCL's all_gather_into_tensor size
                xa = gen_i32(nb // 4 // W, 3 + self.rank, dev)
                ya = torch.empty(nb // 4, dtype=torch.int32, device=dev)
                if nb // W <= AG_LIMIT:
                    rows.append(("ag", lambda x=xa, y=ya: self.comm.all_gather(x, y, force="ag")))
                if (nb // W) % 16 == 0:
                    rows.append(("bg", lambda x=xa, y=ya: self.comm.all_gather(x, y, force="bg")))
            if "a2a" in ops and (nb // W) % 16 == 0:  # nb = a rank's input
                x2 = gen_i32(nb // 4, 17 + self.rank, dev)
                y2 = torch.empty_like(x2)
                rows.append(("a2a", lambda x=x2, y=y2: self.comm.all_to_all(x, y)))
            if "rccl" in ops and self.nccl is not None:  # the same sizes, as ours above: ar nb, rs input nb,
                # ag gathered nb, a2a a rank's nb
                xc = gen_bf16(nb // 2, 11 + self.rank, dev)
                rows.append(("rccl_ar", lambda x=xc: dist.all_reduce(x, group=self.nccl)))
                xg = gen_bf16(nb // 2 // W, 13, dev)
                yg = torch.empty(nb // 2, dtype=torch.bfloat16, device=dev)
                rows.append(("rccl_ag", lambda x=xg, y=yg: dist.all_gather_into_tensor(y, x, group=self.nccl)))
                ys = torch.empty(nb // 2 // W, dtype=torch.bfloat16, device=dev)
                rows.append(("rccl_rs", lambda x=xc, y=ys: dist.reduce_scatter_tensor(y, x, group=self.nccl)))
                ya = torch.empty_like(xc)
                rows.append(("rccl_a2a", lambda x=xc, y=ya: dist.all_to_all_single(y, x, group=self.nccl)))
            for name, fn in rows:
                fn()
                torch.cuda.synchronize(dev)
                dist.barrier(group=self.g)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(N):
                        fn()
                torch.cuda.synchronize(dev)
                dist.barrier(group=self.g)
                g.replay()
                torch.cuda.synchronize(dev)
                ts = []
                for _ in range(R):
                    dist.barrier(group=self.g)
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    g.replay()
                    b.record()
                    torch.cuda.synchronize(dev)
                    ts.append(a.elapsed_time(b) * 1000 / N)
                ts.sort()
                p50, mn = ts[len(ts) // 2], ts[0]
                t = torch.tensor([p50, mn], dtype=torch.float64)
                dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.g)
                if self.rank == 0:
                    gbs = nb / (t[0].item() * 1e-6) / 1e9
                    self.say(f"RESULT time op={name} bytes={nb} us_p50={t[0].item():.2f} us_min={t[1].item():.2f} "
                             f"algbw_GBs={gbs:.1f} N={N} R={R} W={W}")
                del g
        ok = self.agree(not any(self.comm.error_words()))
        return ok

    def eager(self) -> bool:
        """Wall time of an EAGER all-gather call (host dispatch included), as a served step's between-launch
        gathers run: XF_N calls back to back, then one sync; us a call, p50 / max over XF_R rounds, max over
        ranks. With XF_RCCL=1 also RCCL's all_gather_into_tensor on the same sizes."""
        W, dev = self.world, self.dev
        N, R = int(os.environ.get("XF_N", "10")), int(os.environ.get("XF_R", "20"))
        sizes = [int(k) << 10 for k in os.environ.get("XF_EAGER_KB", "8,64").split(",")]  # the gathered bytes
        for nb in sizes:
            xa = gen_i32(nb // 4 // W, 3 + self.rank, dev)
            ya = torch.empty(nb // 4, dtype=torch.int32, device=dev)
            rows = [("ag", lambda x=xa, y=ya: self.comm.all_gather(x, y))]
            if self.nccl is not None:
                rows.append(("rccl_ag", lambda x=xa, y=ya: dist.all_gather_into_tensor(y, x, group=self.nccl)))
            for name, fn in rows:
                for _ in range(3):  # past the size's first-call host barrier and any first-call compile
                    fn()
                torch.cuda.synchronize(dev)
                ts = []
                for _ in range(R):
                    dist.barrier(group=self.g)
                    t0 = time.perf_counter()
                    for _ in range(N):
                        fn()
                    torch.cuda.synchronize(dev)
                    ts.append((time.perf_counter() - t0) * 1e6 / N)
                ts.sort()
                t = torch.tensor([ts[len(ts) // 2], ts[-1]], dtype=torch.float64)
                dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.g)
                if self.rank == 0:
                    self.say(f"RESULT eager op={name} bytes={nb} us_call_p50={t[0].item():.1f} "
                             f"us_call_max={t[1].item():.1f} N={N} R={R} W={W}")
        return self.agree(not any(self.comm.error_words()))

    def deadline(self) -> bool:
        if self.comm.stop:
            self.say("RESULT deadline SKIP (needs SGLANG_AMD_MONO_XFAB_STOP=0)")
            return True
        n = (128 << 10) // 2
        x = gen_bf16(n, 1, self.dev)
        y = torch.empty_like(x)
        self.comm.all_reduce_into(x, y, force="os")  # every rank: past the size's first-call host barrier
        torch.cuda.synchronize(self.dev)
        dist.barrier(group=self.g)
        t0 = time.time()
        if self.rank != 0:
            self.comm.all_reduce_into(x, y, force="os")
        torch.cuda.synchronize(self.dev)
        dt = time.time() - t0
        errs = self.comm.error_words()
        dist.barrier(group=self.g)
        lay = self.comm.lay
        flags = self.comm.pb.bytes[lay["flags"] : lay["flags"] + 4 * self.world].view(torch.int32).cpu().tolist()
        if self.rank == 0:
            good = any(flags)
        else:
            # its own deadline word, or the peer word when another rank's flag came first
            good = any(errs) and dt <= self.comm.deadline_s + 2.0
        self.say(f"RESULT deadline rank={self.rank} wait_s={dt:.2f} error_words={errs} flags={flags} "
                 f"{'PASS' if good else 'FAIL'}")
        return self.agree(good)


def main() -> int:
    phase = ["build"]
    _watchdog(float(os.environ.get("XF_TIMEOUT_S", "280")), phase)
    p = Probe()
    if not p.agree(p.ok):
        if p.rank == 0:
            p.say("XF_FAIL build")
        return 1
    ok = True
    for name in sys.argv[1:] or ["check", "graph", "skew"]:
        phase[0] = name
        ok &= getattr(p, {"time": "time_ops"}.get(name, name))()
        if not ok:  # (the communicator's state is poisoned after a failed wait)
            break
    if p.rank == 0:
        p.say(f"XF_{'PASS' if ok else 'FAIL'} phases={sys.argv[1:] or ['check', 'graph', 'skew']}")
    dist.barrier(group=p.g)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
