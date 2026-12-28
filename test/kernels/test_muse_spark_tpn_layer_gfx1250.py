# SPDX-License-Identifier: Apache-2.0
"""The Muse Spark layer chain on ``config.TP`` gfx1250 GPUs (a TP / EP group, one process a
GPU, a gloo group for the peer buffer), every rank its own q / k / v / gate rows and o_proj
K shard, its KV caches and its EP experts (``local_start`` = rank EXPERTS / NP: ``local_start_of``), the
router, pooler, unpooler and norms the same on every rank. Two forms:
- ``layer``: K1 of layer 0, then ``LAYERS`` merged launches (attention, K2, K3 and the next
  layer's K1);
- ``loop`` (the runner's default with the layer kernels: SGLANG_AMD_MONO_MUSE_LOOP=1): the plan launch, K1
  of layer 0, then ONE persistent launch over the ``LAYERS`` layers (``build_layer_loop``, a descriptor a
  layer, ``plan_in``); ``chain`` checks it against the merged launches bit for bit;
- ``moe`` (the runner's MoE-half form: SGLang's attention, then K2 and K3): a layer is K2 on
  that layer's attention output (o, gate: random, the rank's own) and K3 on K2's MX FP8
  expert input blocks.

Checks, every rank:
- ``chain``: ``layer``: the merged launches against the four launches of each layer (K-attn,
  K2, K3, the next K1; each checked against the ops' math by its own test) on the same
  inputs: the routing equal, every output equal to the attention partition merge's bf16 ulp.
  ``moe``: two eager steps equal bit for bit, the last layer's K2 blocks equal to K3's own
  quantization of K2's bf16 expert input (the K3 test's input; K2 and K3 are each checked
  against the ops' math at TP ranks by ``test_muse_spark_tp8_gfx1250``). Both: the stream,
  the routing and the next attention input the same bits on every rank.
- ``graph``: the merged chain captured once and replayed on new inputs (new x, stream,
  positions) equals an eager run of the same new inputs bit for bit (no stale captured state).
- ``stress``: the captured chain replayed until ``MUSE_STRESS_CALLS`` layer calls ran
  (default 100000) with the guard's deadline armed: no wait fails, no NaN, the output of
  the last replay equals an eager run on the same inputs.

The builds are the server's: K3 is the ``xq_pre`` build (run with SGLANG_AMD_MONO_K3_WAVE=2),
the pooler row-sharded (MUSE_PSHARD=0: the whole pooler on every rank).

``python test/kernels/test_muse_spark_tpn_layer_gfx1250.py layer|moe chain|graph|stress [rows] [ctx]``
"""

import hashlib
import os
import struct
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sgl_amd_mono.muse_spark.gfx1250.config import FP8R, K1W, TP  # noqa: E402

NP = int(os.environ.get("MUSE_NPES", TP))  # ranks (MUSE_NPES=1: one GPU, the TP shapes; no peers, the pooler whole)


def local_start_of(rank: int) -> int:
    """A rank's first expert (its launches' ``local_start``): rank EXPERTS / NP, so the NP ranks' router slices cover
    every expert once also at NP < TP (rank LOCAL_EXPERTS there left experts with no router: a route-task fail-stop);
    rank LOCAL_EXPERTS at NP == TP. K3 runs the LOCAL_EXPERTS from it (at NP < TP not every expert has a home)."""
    from sgl_amd_mono.muse_spark.gfx1250.config import EXPERTS

    return rank * (EXPERTS // NP)
LAYERS = int(os.environ.get("MUSE_CHAIN_LAYERS", "3"))  # merged launches a chain (the stress graph repeats it)
# MUSE_STEP_SKIP=k (default 0): each chain pass bumps the step k more times after its layers, as served steps that move
# the step counter without running these layers do (with MUSE_GRAPH_ROUNDS: a replay that reads a slot an earlier pass
# on other inputs left shows as a difference; ATTNX_OROT's stale-slot check)
STEP_SKIP = int(os.environ.get("MUSE_STEP_SKIP", "0"))
MAX_BLOCKS = 22528  # a page table row: 360448 keys (a 350K full layer)
POSITIONS = 4096
THETA = 500000.0
LAYER0 = 3  # the chain's first layer index (mailbox tags: step * LAYER_SLOTS + layer + 1)
# the layers' kind: "full" (no window, no RoPE, the general build) or "sliding" (the 2047-key window, RoPE, the
# sliding layers' own build), as the runner builds them
KIND = os.environ.get("MUSE_KIND", "full")
assert KIND in ("full", "sliding"), KIND
# the merged builds' kind: a full chain on the general build (""), or with MUSE_KFULL=1 on the runner's full-only split build
BKIND = KIND if KIND == "sliding" or os.environ.get("MUSE_KFULL", "0") == "1" else ""
# MUSE_L0T=1 (the layer form): the step's first K1 is the table-front launch (k1_table.build_k1t, the runner's
# SGLANG_AMD_MONO_L0_TABLE) instead of the standalone K1. Each pass builds the tables of a vocabulary of S ids (token t
# = id t) the runner's way (the standalone K1 on x0 with use_rope 0 and no cache slot, in its own scratch and epoch;
# the embedding rows = res0 as bf16), then runs the table front on them. Its stream rows (res0 rounded to bf16) replace
# res0: L0T digests compare with L0T digests only. For F-d / BND-XS with the table front (k1_done, the x re-arm).
L0T = os.environ.get("MUSE_L0T", "0") == "1"
# MUSE_HM=<rows> (kind full, the layer form): the full layers' KV caches head-major ([head][row][dim], the same values
# as the NHD caches), and K1 / K-attn / the merged layer built with kv_rows = <rows> (key "hm"). <rows> must be the
# chain's pool rows (16 x its pages: 164864 at ctx 163840 with one request); the precompile has no ctx, so it is given
HM_ROWS = int(os.environ.get("MUSE_HM", "0"))
# (KIND sliding: the runner builds every layer with kv_rows under hm; a sliding chain's pool is the SWA pool, NHD, so
# its caches stay NHD and kv_rows is only in the builds' keys: the digests must equal the chain's without MUSE_HM)
assert not HM_ROWS or KIND in ("full", "sliding"), "MUSE_HM: kind full, or sliding (kv_rows in the keys only)"
HMK = {"kv_rows": HM_ROWS} if HM_ROWS else {}
WINDOW_ = 2047 if KIND == "sliding" else 0
ROPE, USE_SWA = (1, 1) if KIND == "sliding" else (0, 0)
# MUSE_FKIND=full (the layer form's full arm): build the full layers as the runner's split "full" build (kind "full")
# instead of the general one (kind ""); the served full key. Unset: unchanged.
# (merge) the C1 base's MUSE_KFULL=1 (BKIND) is the same switch: either one picks the split "full" build
LKIND = "sliding" if KIND == "sliding" else ("full" if os.environ.get("MUSE_FKIND", "") == "full" or os.environ.get("MUSE_KFULL", "0") == "1" else "")
# MUSE_KINDS (the loop form's bench): the chain's layers of both kinds, as the model interleaves them: "model" = model
# layer LAYER0 + li full iff its index is 1 mod 4 (16 full of 62), or one f / s a layer. Every layer's window, RoPE
# and SWA (attention, K1, the loop's descriptors) follow its kind; the bench adds the "split" variant: the merged
# launches with the served split builds (kind "sliding" / "full" by the layer; the "layer" variant is the general
# build, the loop's reference). The layer form (bench / graph / stress): the split builds by the layer, the runner's
# per-layer order; with MUSE_L0T=1 the verify step's launches as served.
KINDS = os.environ.get("MUSE_KINDS", "")
# MUSE_PLAN=0 (the loop form): the loop form's builds without plan_in (the runner's SGLANG_AMD_MONO_ATTN_PLAN=0: the
# attention plans its partitions itself), no plan launch
PLAN_IN = os.environ.get("MUSE_PLAN", "1") == "1"
# MUSE_SLOOP=1 (the loop form, with MUSE_KINDS): also the "sloop" chain, the runner's LOOP_SPLIT order: each run of
# >= 2 sliding layers one loop launch on the split sliding build's attention (LayerLoopBuild.kind "sliding"), every
# other layer a split merged launch; the chain test compares it with the general merged chain bit for bit, the bench
# times it against the split merged chain (A B B A)
SLOOP = os.environ.get("MUSE_SLOOP", "0") == "1"
DUAL = os.environ.get("MUSE_DUAL", "0") == "1"  # the loop with both kinds' attention (LayerLoopBuild.dual)


def lkind(li):
    """Chain layer ``li``'s kind: "full" or "sliding"."""
    if not KINDS:
        return KIND
    if KINDS == "model":
        return "full" if (LAYER0 + li) % 4 == 1 else "sliding"
    return "full" if KINDS[li % len(KINDS)] == "f" else "sliding"


def sloop_segs():
    """(the runner's LOOP_SPLIT order) [(a, b, loop)]: a run of >= 2 sliding chain layers [a, b) as one sliding loop
    launch, every other layer [a, a + 1) a split merged launch."""
    segs, li = [], 0
    while li < LAYERS:
        j = li
        while j < LAYERS and lkind(j) == "sliding":
            j += 1
        if j - li >= 2:
            segs.append((li, j, True))
            li = j
        else:
            segs.append((li, li + 1, False))
            li += 1
    return segs


def lwin(li):
    return 2047 if lkind(li) == "sliding" else 0


def lrope(li):
    """(use_rope, use_swa) of chain layer ``li``."""
    return (1, 1) if lkind(li) == "sliding" else (0, 0)
UG_DYN = os.environ.get("MUSE_UG_DYN", "1") == "1"  # the runner's default
# MUSE_STRESS_EACH=1: stress checks every replay against an eager pass of the same inputs (exact)
STRESS_EACH = os.environ.get("MUSE_STRESS_EACH", "0") == "1"
SENT_O = os.environ.get("MUSE_SENT_O", "0") == "1"  # every build's o all-reduce as sentinel words (sent_o)
RLOCAL = int(os.environ.get("MUSE_RLOCAL", "0"))  # every build's router on every rank (K2Build.rlocal: 16 or 32)


def router_cover(npes: int, starts, rl: int = 0) -> None:
    """Host check before any launch: the experts the ranks' routers compute (rank r: the ``EXPERTS // npes`` experts
    from ``starts[r]``, its launches' ``local_start``: ``post_attn.router_slices`` slices of R32_LOCAL) cover every
    expert exactly once; else the route tasks wait on logits no rank pushes until the guard's deadline (a fail-stop
    on every rank). K2Build.rlocal: every rank computes every expert's logits itself."""
    from sgl_amd_mono.muse_spark.gfx1250.config import EXPERTS
    from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import R32_LOCAL

    if rl:
        return
    n = EXPERTS // (npes * R32_LOCAL) * R32_LOCAL
    cnt = [0] * EXPERTS
    for s in starts:
        for e in range(s, s + n):
            assert 0 <= e < EXPERTS, f"router: rank slice {s} .. {s + n} past the {EXPERTS} experts (npes {npes})"
            cnt[e] += 1
    bad = [e for e in range(EXPERTS) if cnt[e] != 1]
    assert len(starts) == npes and not bad, (
        f"router slices from local_start {list(starts)} (npes {npes}, {n} experts a rank) cover experts "
        f"{bad[:3]}.. {len(bad)} of them not exactly once: the route tasks would wait for logits no rank pushes"
    )


router_cover(NP, [local_start_of(r) for r in range(NP)], RLOCAL)  # at import: a bad config never reaches a launch
# the optional build fields, passed only when set (a tree without the field still builds)
RSKIP = os.environ.get("MUSE_RSKIP", "0") == "1"  # every build: CTAs without a router job skip its weight loads
RW_EARLY = os.environ.get("MUSE_RW_EARLY", "0") == "1"  # every build: the router weights loaded before the x wait
PFIRST = os.environ.get("MUSE_PFIRST", "0") == "1"  # every build: the pooler groups before the router job
OG_SKEW = os.environ.get("MUSE_OG_SKEW", "0") == "1"  # every build: the og rows' LDS token pitch skewed by 16 B
BFREE = os.environ.get("MUSE_BFREE", "0") == "1"  # every build: the boundary CTAs without a router / pooler job
# every build: the pooler / router folded into the o all-reduce (K2Build.fold; TP4 / TP8 at npes = TP, 2 .. 16 rows;
# the pooler whole)
FOLD = os.environ.get("MUSE_FOLD", "0") == "1"
OG_TAG = os.environ.get("MUSE_OG_TAG", "0") == "1"  # merged builds: the merge -> K2 og words as tagged pairs
MSPLIT = int(os.environ.get("MUSE_MSPLIT", "1"))  # merged builds: merge jobs a row tile (1, 2, 4)
SO = {**({"sent_o": True} if SENT_O else {}), **({"rlocal": RLOCAL} if RLOCAL else {}), **({"rskip": True} if RSKIP else {}),
      **({"rw_early": True} if RW_EARLY else {}), **({"pfirst": True} if PFIRST else {}),
      **({"og_skew": True} if OG_SKEW else {}), **({"bfree": True} if BFREE else {}),
      **({"fold": True} if FOLD else {})}  # fmt: skip
# (merged builds only: K2Build gets these from LayerBuild / LayerLoopBuild)
PART_K2 = os.environ.get("MUSE_PART_K2", "0") == "1"  # merged sliding builds: K2 merges the TGP partials (S3)
SO_L = {**({"og_tag": True} if OG_TAG else {}), **({"msplit": MSPLIT} if MSPLIT != 1 else {}),
        **({"part_k2": True} if PART_K2 else {})}  # fmt: skip
# MUSE_LOOP_LEAN=1: the loop builds take the runner's ``LOOP_LEAN`` options, the merged builds keep theirs; or a comma list
# of the options to drop (rskip, bfree, og_tag, msplit, pfx)
LOOP_LEAN_ = os.environ.get("MUSE_LOOP_LEAN", "0")
_LEAN = {"rskip": False, "bfree": False, "og_tag": False, "msplit": 1, "pfx": False}
LOOP_O = {**SO, **SO_L, **({k: v for k, v in _LEAN.items() if LOOP_LEAN_ == "1" or k in LOOP_LEAN_.split(",")})}
# (bench) merged builds with the ring-buddy experts (K3Build.buddy): the copies are clones of the rank's OWN experts, so
# the timing is the buddy build's (plan, balanced loads, separate memory) but the values are not a served step's
BUDDY = os.environ.get("MUSE_BUDDY", "0") == "1"
TRACE = os.environ.get("MUSE_TRACE", "0") == "1"  # (bench) the trace builds: every stage's stamps of a middle layer
# (R3 arm 2, B1: LayerBuild.cut) the "layer" chain as cut launches: K1 of layer 0, head (layer 0's attention and o
# stages), mid li = 0 .. LAYERS - 2 (layer li's K2 rest, K3, layer li + 1's K1, attention and o stages), tail (the last
# layer's K2 rest, K3, the next K1). Bitwise the merged chain's ("chain" checks it, b1_*)
# MUSE_B1=2: the mid launches with LayerBuild.b1_hoist (the next attention's prologue before the K1 wait; sliding)
B1 = os.environ.get("MUSE_B1", "0") in ("1", "2")
B1H = os.environ.get("MUSE_B1", "0") == "2"
# (bench, SGLANG_AMD_MONO_MUSE_ROT=w builds) the layer chain's us a layer under each CTA role rotation (_rot_sweep)
ROTSWEEP = os.environ.get("MUSE_ROTSWEEP", "0") == "1"
# MUSE_PICKS_HOT=<picks.npz>[:step] (any check): chain layer li's router bias lifts (+1, above any sigmoid score) the
# experts the served K2 picked at model layer LAYER0 + li in that step of a routing log (``muse_spark.picks``, 8 live
# rows): every row routes among that layer's real expert set, so the ranks' expert loads (EP skew) are the served
# ones' sets; the random logits choose within it. The same bias on every rank.
PICKS_HOT = os.environ.get("MUSE_PICKS_HOT", "")
# MUSE_PICKS_ROW0=1 (with MUSE_PICKS_HOT): the bias lifts (+2) only the logged step's row 0 picks of each layer, so every
# row routes to exactly those 8 experts whatever the logits: forced, work-matched routing for A/Bs of numerics forms
PICKS_ROW0 = os.environ.get("MUSE_PICKS_ROW0", "0") == "1"
KEEP_CKPT = [False]  # (``judgem``: set before the chain is built) LayerW keeps its checkpoint-layout experts


def _hot_experts(li):
    """The expert ids chain layer ``li``'s bias lifts (MUSE_PICKS_HOT), or None."""
    if not PICKS_HOT:
        return None
    import numpy as np

    path, _, step = PICKS_HOT.partition(":")
    ids = np.load(path)["ids"]  # [steps, layers, rows, top_k] uint8, 255 = none
    v = ids[int(step or 0), (LAYER0 + li) % ids.shape[1]]
    v = v[:1].reshape(-1) if PICKS_ROW0 else v.reshape(-1)
    return sorted(set(int(e) for e in v if e != 255))


def _epoch(device, deadline_s):
    from sgl_amd_mono.common import guard

    e = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
    ticks = guard.deadline_ticks(deadline_s)
    lo = ticks & 0xFFFFFFFF
    e[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    e[guard.GUARD_DEADLINE + 1] = ticks >> 32
    return e


def _cos_sin(dev):
    from sgl_amd_mono.muse_spark.gfx1250.config import HEAD_DIM

    inv = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    f = torch.arange(POSITIONS, dtype=torch.float32)[:, None] * inv[None, :]
    return torch.cat([f.cos(), f.sin()], dim=-1).to(dev).contiguous()


class LayerW:
    """One layer's tensors on this rank: the replicated ones from ``seed``, the rank's own from ``seed`` and the
    rank; the KV caches with every request's keys (``lens``) at random pages."""

    def __init__(self, rank, dev, seed, lens, table, pages, experts_of=None):
        import test_muse_spark_k3_gfx1250 as T3

        from sgl_amd_mono.muse_spark.gfx1250.config import (
            EXPERTS,
            HEAD_DIM,
            HIDDEN,
            INTER,
            LOCAL_EXPERTS,
            LOCAL_KV_HEADS,
            MOE_HIDDEN,
            Q_K,
            QKVG_ROWS,
        )

        bf = torch.bfloat16
        g = torch.Generator(device=dev).manual_seed(seed)  # replicated
        gr = torch.Generator(device=dev).manual_seed(seed * 1000 + 17 + rank)  # the rank's own

        def rn(*shape, gen=g):
            return torch.randn(*shape, device=dev, generator=gen)

        def ru(*shape, gen=g):
            return torch.rand(*shape, device=dev, generator=gen)

        self.w_qkvg = (rn(QKVG_ROWS, HIDDEN, gen=gr) * 0.02).to(bf)
        if K1W:  # (FP8QKV) the packed copy K1 reads, as the runner makes it
            from sgl_amd_mono.muse_spark import fp8_quant as fq
            from sgl_amd_mono.muse_spark.gfx1250.layout import K_PER_WAVE

            pack = fq.pack_fp8_qkv_gfx1250
            self.w_qkvg_k = pack(self.w_qkvg, slice_k=K_PER_WAVE)
        else:
            self.w_qkvg_k = self.w_qkvg
        self.k_cache = (rn(pages * 16, LOCAL_KV_HEADS, HEAD_DIM, gen=gr) * 2).to(torch.float8_e4m3fn)
        self.v_cache = rn(pages * 16, LOCAL_KV_HEADS, HEAD_DIM, gen=gr).to(torch.float8_e4m3fn)
        if HM_ROWS and KIND == "full":  # (MUSE_HM) the same values head-major: [head][row][dim]
            self.k_cache = self.k_cache.permute(1, 0, 2).contiguous()
            self.v_cache = self.v_cache.permute(1, 0, 2).contiguous()
        self.w_o = (rn(HIDDEN, Q_K, gen=gr) * 0.02).to(bf)
        self.alpha = ru(HIDDEN) * 0.5 + 0.5
        self.beta = ru(HIDDEN) * 0.5
        self.pre_w = (1.0 + 0.1 * rn(HIDDEN)).to(bf)
        self.router = (rn(HIDDEN, EXPERTS) * 0.02).contiguous()
        self.bias = rn(EXPERTS) * 0.01
        hot = _hot_experts(seed - 100)  # (MUSE_PICKS_HOT; Chain builds chain layer li with seed 100 + li)
        if hot is not None:
            self.bias[hot] += 2.0 if PICKS_ROW0 else 1.0
        elif _yd_local_routing():
            # (K3_YD at NP < TP, no picks file) every pick on an expert a running rank computes (``_yd_local_routing``)
            for r in range(NP):
                self.bias[_local_start(r) : _local_start(r) + LOCAL_EXPERTS] += 1.0
        self.w_pool = (rn(MOE_HIDDEN, HIDDEN) * 0.02).to(bf)
        pr = MOE_HIDDEN // NP
        self.pool_rows = self.w_pool[rank * pr : (rank + 1) * pr]  # the sharded pooler: a view of the rank's rows
        self.xn_w = (1.0 + 0.1 * rn(MOE_HIDDEN)).to(bf)
        if FOLD:  # the layer's fold weights, composed as the runner composes them at load
            from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import fold_weights

            self.fold_w = fold_weights(self.w_o, self.w_pool, self.router, self.pre_w, self.beta, rank, NP)
        self.local_start = _local_start(rank)
        if experts_of is not None:  # (the bench) copies of another layer's experts: their own memory, cold
            src = experts_of
            self.w13, self.w2, self.s13, self.s2 = (src.w13.clone(), src.w2.clone(), src.s13.clone(), src.s2.clone())
        else:
            w13, s13, _ = T3._fp4_weight(LOCAL_EXPERTS, 2 * INTER, MOE_HIDDEN, dev, gr)
            w2, s2, _ = T3._fp4_weight(LOCAL_EXPERTS, MOE_HIDDEN, INTER, dev, gr)
            self.w13, self.w2, self.s13, self.s2 = T3.gfx1250_experts(w13, s13, w2, s2, self.local_start)
            if KEEP_CKPT[0]:  # (``judgem``) the checkpoint-layout experts for the fp64 MoE reference
                self.ckpt = (w13, s13, w2, s2)
            del w13, s13, w2, s2
        self.pen_w = (1.0 + 0.1 * rn(MOE_HIDDEN)).to(bf)
        self.pfw = (1.0 + 0.1 * rn(HIDDEN)).to(bf)
        self.alpha2 = ru(HIDDEN) * 0.5 + 0.5
        self.beta2 = ru(HIDDEN) * 0.5
        self.npw = (1.0 + 0.1 * rn(HIDDEN)).to(bf)
        self.w_unpool = (rn(HIDDEN, MOE_HIDDEN) * 0.02).to(bf)
        if FP8R:  # (SGLANG_AMD_MONO_MUSE_FP8R) the packed W8A16 copies the kernels read, as weights.py makes them
            from sgl_amd_mono.muse_spark import fp8_quant as fq

            self.w_pool_k = fq.pack_fp8_pool_gfx1250(self.w_pool)
            self.w_unpool_k = fq.pack_fp8_unpool_gfx1250(self.w_unpool)
            self.router_k = fq.pack_router_gfx1250(self.router)  # (the router's packed copy, as weights.py makes it)
        else:
            self.w_pool_k, self.w_unpool_k, self.router_k = self.w_pool, self.w_unpool, self.router


class Chain:
    """A step's shared inputs (requests, pages, positions), ``LAYERS + 1`` layers (the last only for the final
    merged launch's K1), the step buffers and the peer buffer."""

    def __init__(self, rank, dev, S, ql, ctx, seed=7, clone_experts=False):
        from sgl_amd_mono.common.peer import PeerBuffer
        from sgl_amd_mono.muse_spark.gfx1250.config import (
            HIDDEN,
            KV_K,
            MAX_TOKENS,
            MOE_HIDDEN,
            Q_K,
            SOFTMAX_SCALE,
            TOP_K,
        )
        from sgl_amd_mono.muse_spark.gfx1250.layout import (
            k1_scratch_layout,
            kattn_scratch_layout,
            scratch_bytes,
        )
        from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_scratch_layout, k3_sym_bytes
        from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import k2_scratch_layout, sym_init

        import torch.distributed as dist

        self.S, self.ql, self.dev, self.rank = S, ql, dev, rank
        bf = torch.bfloat16
        R = S // ql
        g = torch.Generator(device=dev).manual_seed(seed)
        self.lens = [ctx + 997 * r for r in range(R)]
        pages = sum((n + 15) // 16 for n in self.lens) + 64
        assert not HM_ROWS or KIND != "full" or HM_ROWS == pages * 16, f"MUSE_HM={HM_ROWS}: this chain's pool has {pages * 16} rows"
        perm = torch.randperm(pages - 1, device=dev, generator=g) + 1
        self.table = torch.zeros(R, MAX_BLOCKS, dtype=torch.int32, device=dev)
        slots, at = [], 0
        for r, n in enumerate(self.lens):
            np_ = (n + 15) // 16
            self.table[r, :np_] = perm[at : at + np_].to(torch.int32)
            at += np_
            for j in range(ql):
                p = n - ql + j
                slots.append(int(self.table[r, p // 16]) * 16 + p % 16)
        self.slots = torch.tensor(slots, dtype=torch.int64, device=dev)
        self.seq_lens = torch.tensor(self.lens, dtype=torch.int32, device=dev)
        self.prefix = (self.seq_lens - ql).contiguous()
        self.swa_map = torch.arange(pages * 16, device=dev, dtype=torch.int64)  # (no sliding layer here)
        self.cos_sin = _cos_sin(dev)
        self.positions = torch.randint(0, POSITIONS, (S,), device=dev, dtype=torch.int64, generator=g)
        self.x0 = torch.randn(S, HIDDEN, device=dev, generator=g).to(bf)
        self.res0 = torch.randn(S, HIDDEN, device=dev, generator=g)
        self.scale_bits = struct.unpack("i", struct.pack("f", SOFTMAX_SCALE))[0]
        self.layers = []
        for li in range(LAYERS + 1):
            ex = self.layers[0] if (clone_experts and li > 0) else None
            self.layers.append(LayerW(rank, dev, 100 + li, self.lens, self.table, pages, ex))
        if PICKS_HOT and rank == 0:
            from sgl_amd_mono.muse_spark.gfx1250.config import EXPERTS

            sets = [_hot_experts(li) for li in range(LAYERS)]
            busiest = [max(sum(1 for e in h if e * NP // EXPERTS == r) for r in range(NP)) for h in sets]
            print(f"PICKS_HOT {PICKS_HOT}: experts a layer {[len(h) for h in sets]}, busiest rank's {busiest}", flush=True)
        for li, Lw in enumerate(self.layers):  # the MoE form's attention output, the rank's own
            ga = torch.Generator(device=dev).manual_seed(5000 + 37 * li + rank)
            Lw.o_in = torch.randn(S, Q_K, device=dev, generator=ga).to(bf)
            Lw.g_in = torch.randn(S, Q_K, device=dev, generator=ga).to(bf)
        nan = float("nan")
        self.q = torch.full((MAX_TOKENS, Q_K), nan, device=dev, dtype=bf)
        self.k = torch.full((MAX_TOKENS, KV_K), nan, device=dev, dtype=bf)
        self.v = torch.full_like(self.k, nan)
        self.g = torch.full_like(self.q, nan)
        self.o = torch.full_like(self.q, nan)
        self.ids = torch.full((MAX_TOKENS, TOP_K), -7, dtype=torch.int32, device=dev)
        self.scores = torch.full((MAX_TOKENS, TOP_K), nan, device=dev)
        self.xin = torch.full((MAX_TOKENS, MOE_HIDDEN), nan, device=dev, dtype=bf)
        self.attn_in = torch.full((MAX_TOKENS, HIDDEN), nan, device=dev, dtype=bf)
        self.res = torch.zeros(S, HIDDEN, device=dev)
        self.scratch_k1 = torch.zeros(scratch_bytes(k1_scratch_layout()), dtype=torch.uint8, device=dev)
        from sgl_amd_mono.common.sync import arm_sent_regions

        arm_sent_regions(self.scratch_k1, k1_scratch_layout())  # (NEXTL_XS: the sentinel x words; else no region)
        if L0T:
            # (MUSE_L0T) the table build's own K1 state and outputs, the tables (V = S ids + the zero rows), the ids
            self.l0t_scratch = torch.zeros(scratch_bytes(k1_scratch_layout()), dtype=torch.uint8, device=dev)
            arm_sent_regions(self.l0t_scratch, k1_scratch_layout())
            self.l0t_epoch = _epoch(dev, float(os.environ.get("MUSE_DEADLINE_S", "5")))
            self.l0t_noslot = torch.full((S,), -1, dtype=torch.int64, device=dev)
            self.l0t_q, self.l0t_k = torch.zeros_like(self.q), torch.zeros_like(self.k)
            self.l0t_v, self.l0t_g = torch.zeros_like(self.v), torch.zeros_like(self.g)
            self.l0t_tq = torch.zeros(S + 8, Q_K, device=dev, dtype=bf)
            self.l0t_tk = torch.zeros(S + 8, KV_K, device=dev, dtype=bf)
            self.l0t_tv = torch.zeros(S + 8, KV_K, device=dev, dtype=bf)
            self.l0t_tg = torch.zeros(S + 8, Q_K, device=dev, dtype=bf)
            self.l0t_embed = torch.zeros(S + 8, HIDDEN, device=dev, dtype=bf)
            self.l0t_ids = torch.arange(S, dtype=torch.int32, device=dev)
        self.scratch_a = torch.zeros(scratch_bytes(kattn_scratch_layout(S, ql)), dtype=torch.uint8, device=dev)
        self.scratch_k2 = torch.zeros(scratch_bytes(k2_scratch_layout()), dtype=torch.uint8, device=dev)
        self.scratch_k3 = torch.zeros(scratch_bytes(k3_scratch_layout()), dtype=torch.uint8, device=dev)
        self.k2_lay = k2_scratch_layout()
        self.peers = PeerBuffer(k3_sym_bytes(NP), dist.group.WORLD, rank, NP, dev)
        self.peers.bytes.zero_()
        sym_init(self.peers.bytes, NP)
        torch.cuda.synchronize()
        dist.barrier()

    def close(self):
        self.peers.close()


def _kernels(S, ql, pshard, form="layer"):
    from sgl_amd_mono.muse_spark.gfx1250.build_k2 import K2Build, build_k2
    from sgl_amd_mono.muse_spark.gfx1250.build_k3 import K3Build, build_k3
    from sgl_amd_mono.muse_spark.gfx1250.layer import (
        K1Build,
        KAttnBuild,
        LayerBuild,
        build_k1,
        build_kattn,
        build_layer,
    )

    assert not HM_ROWS or form == "layer", "MUSE_HM: the layer form only"
    if form == "moe":
        return {
            "k2": build_k2(K2Build(tokens=S, npes=NP, xq_pre=True, pshard=pshard, trace=TRACE, **SO)),
            "k3": build_k3(K3Build(tokens=S, npes=NP, xq_pre=True, trace=TRACE)),
        }
    if form == "loop":
        from sgl_amd_mono.muse_spark.gfx1250.layer import LayerLoopBuild, PlanBuild, build_attn_plan, build_layer_loop

        return {
            "k1": build_k1(K1Build(tokens=S)),
            "plan": build_attn_plan(PlanBuild(tokens=S, q_len=ql)),
            "layer": build_layer(  # the loop's reference: a merged launch a layer, as the loop builds them
                LayerBuild(tokens=S, q_len=ql, npes=NP, next_k1=True, pshard=pshard, ug_dyn=UG_DYN, plan_in=PLAN_IN,
                           **SO, **SO_L)  # fmt: skip
            ),
            "loop": build_layer_loop(
                LayerLoopBuild(tokens=S, q_len=ql, npes=NP, pshard=pshard, ug_dyn=UG_DYN, plan_in=PLAN_IN,
                               trace=TRACE, **({"dual": True} if DUAL else {}), **LOOP_O)  # fmt: skip
            ),
            **({
                "loop_s": build_layer_loop(  # the sliding loop (the runner's LOOP_SPLIT segments)
                    LayerLoopBuild(tokens=S, q_len=ql, npes=NP, pshard=pshard, ug_dyn=UG_DYN, plan_in=PLAN_IN,
                                   trace=TRACE, kind="sliding", **LOOP_O)  # fmt: skip
                ),
            } if KINDS and SLOOP else {}),
            **({
                f"layer_{k[0]}": build_layer(  # the served split builds (runner._kind at 8 rows a request)
                    LayerBuild(tokens=S, q_len=ql, npes=NP, next_k1=True, pshard=pshard, ug_dyn=UG_DYN,
                               plan_in=PLAN_IN, kind=k, **SO, **SO_L)  # fmt: skip
                )
                for k in ("sliding", "full")
            } if KINDS else {}),
        }
    return {
        "k1": build_k1(K1Build(tokens=S, **HMK)),
        "ka": build_kattn(KAttnBuild(tokens=S, q_len=ql, **HMK)),
        "k2": build_k2(K2Build(tokens=S, npes=NP, xq_pre=True, pshard=pshard, **SO)),
        "k3": build_k3(K3Build(tokens=S, npes=NP, xq_pre=True)),
        "layer": build_layer(
            LayerBuild(
                tokens=S, q_len=ql, npes=NP, next_k1=True, pshard=pshard, ug_dyn=UG_DYN,
                kind=LKIND, trace=TRACE, **({"buddy": True} if BUDDY else {}), **SO, **SO_L, **HMK,
            )  # fmt: skip
        ),
        **({
            f"b1{c[0]}": build_layer(
                LayerBuild(
                    tokens=S, q_len=ql, npes=NP, next_k1=c != "head", pshard=pshard, ug_dyn=UG_DYN,
                    kind=LKIND, trace=TRACE, cut=c, b1_hoist=B1H and c == "mid",
                    **SO, **SO_L,
                )  # fmt: skip
            )
            for c in ("head", "mid", "tail")
        } if B1 else {}),
        **({"k1t": _k1t_build(S)} if L0T else {}),
        **({
            f"layer_{k[0]}": build_layer(  # (MUSE_KINDS) the served split builds, a merged launch a layer by its kind
                LayerBuild(tokens=S, q_len=ql, npes=NP, next_k1=True, pshard=pshard, ug_dyn=UG_DYN, kind=k, trace=TRACE,
                           **({"buddy": True} if BUDDY else {}), **SO, **SO_L, **HMK)  # fmt: skip
            )
            for k in ("sliding", "full")
        } if KINDS else {}),
    }


class _Fast:
    """A FlyDSL launcher run as the runner's ``_go`` runs it: the first call compiles its CompiledFunction, later
    calls take the positional fast path (``@flyc.jit`` re-traces on every call: ~1 s an eager layer launch)."""

    def __init__(self, launch):
        self.launch, self.compiled = launch, None

    def __call__(self, *args, stream):
        if self.compiled is not None:
            self.compiled(*args, stream)
            return
        import flydsl.compiler as flyc

        self.compiled = flyc.compile(self.launch, *args, stream)

def _load_buddy(C):
    """(MUSE_BUDDY) every chain layer's buddy copies and their addresses in ``k3_budtab`` (the runner's _write_budtab)."""
    from sgl_amd_mono.muse_spark.gfx1250.config import LAYER_SLOTS
    from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_scratch_layout

    off, _ = k3_scratch_layout()["k3_budtab"]
    tab, C.buddy = torch.zeros(LAYER_SLOTS * 4, dtype=torch.int64), []
    for li in range(LAYERS):
        w = [getattr(C.layers[li], n).clone() for n in ("w13", "s13", "w2", "s2")]
        C.buddy.append(w)
        row = (LAYER0 + li) % LAYER_SLOTS * 4
        tab[row : row + 4] = torch.tensor([x.data_ptr() for x in w], dtype=torch.int64)
    C.scratch_k3[off : off + tab.numel() * 8].copy_(tab.view(torch.uint8).to(C.dev))
    torch.cuda.synchronize()


def _k1t_build(S):
    from sgl_amd_mono.muse_spark.gfx1250.k1_table import K1TBuild, build_k1t

    assert not B1, "MUSE_L0T: the merged layer form"
    return build_k1t(K1TBuild(tokens=S, **HMK))  # (MUSE_HM: the table front writes the head-major pool too)


def _l0t(K, C, epoch, stream):
    """(MUSE_L0T) The tables of this pass's x0 / res0 (the runner's table build: the standalone K1 with use_rope 0 and
    no cache slot, its own scratch and epoch), then the table front of layer 0 (the step's first K1)."""
    from sgl_amd_mono.muse_spark.gfx1250.k1_table import k1t_takes_k1_state

    S, Lw = C.S, C.layers[0]
    K["k1"](
        C.x0.data_ptr(), Lw.w_qkvg_k.data_ptr(), C.cos_sin.data_ptr(), C.positions.data_ptr(), C.l0t_noslot.data_ptr(),
        C.swa_map.data_ptr(), Lw.k_cache.data_ptr(), Lw.v_cache.data_ptr(), C.l0t_q.data_ptr(), C.l0t_k.data_ptr(),
        C.l0t_v.data_ptr(), C.l0t_g.data_ptr(), C.l0t_scratch.data_ptr(), C.l0t_epoch.data_ptr(), LAYER0, 0, 0, 1, 1,
        stream=stream,
    )  # fmt: skip
    # the table build's own step: a new tag every pass, as the runner's build_l0_table bumps its epoch after each K1
    # (with one tag, a pass's head tasks can take the previous pass's split-K partials: graph replays on new inputs)
    C.l0t_epoch[0] += 1
    C.l0t_tq[:S].copy_(C.l0t_q[:S])
    C.l0t_tk[:S].copy_(C.l0t_k[:S])
    C.l0t_tv[:S].copy_(C.l0t_v[:S])
    C.l0t_tg[:S].copy_(C.l0t_g[:S])
    C.l0t_embed[:S].copy_(C.res0.to(C.l0t_embed.dtype))
    K["k1t"](
        C.l0t_ids.data_ptr(), C.l0t_tq.data_ptr(), C.l0t_tk.data_ptr(), C.l0t_tv.data_ptr(), C.l0t_tg.data_ptr(),
        C.l0t_embed.data_ptr(), C.res.data_ptr(), C.cos_sin.data_ptr(), C.positions.data_ptr(), C.slots.data_ptr(),
        C.swa_map.data_ptr(), Lw.k_cache.data_ptr(), Lw.v_cache.data_ptr(), C.q.data_ptr(), C.k.data_ptr(),
        C.v.data_ptr(), C.g.data_ptr(), S, *lrope(0), 1, 1, 0,
        *((C.scratch_k1.data_ptr(), epoch.data_ptr(), LAYER0) if k1t_takes_k1_state() else ()),
        stream=stream,
    )  # fmt: skip


def _k1(K, C, x, Lw, epoch, layer, stream):
    K["k1"](
        x.data_ptr(), Lw.w_qkvg_k.data_ptr(), C.cos_sin.data_ptr(), C.positions.data_ptr(), C.slots.data_ptr(),
        C.swa_map.data_ptr(), Lw.k_cache.data_ptr(), Lw.v_cache.data_ptr(), C.q.data_ptr(), C.k.data_ptr(),
        C.v.data_ptr(), C.g.data_ptr(), C.scratch_k1.data_ptr(), epoch.data_ptr(), layer, *lrope(layer - LAYER0), 1, 1,
        stream=stream,
    )  # fmt: skip


def _attn_args(C, Lw, li=None):
    return (
        C.q.data_ptr(), C.o.data_ptr(), Lw.k_cache.data_ptr(), Lw.v_cache.data_ptr(), C.table.data_ptr(),
        MAX_BLOCKS, C.table.numel() * 4, C.prefix.data_ptr(), 0, C.ql, WINDOW_ if li is None else lwin(li), 0,
        C.scale_bits, C.scratch_a.data_ptr(),
    )  # fmt: skip


def _k2_args(C, Lw, pshard, g=None):
    return (
        (C.g if g is None else g).data_ptr(), C.res.data_ptr(), Lw.w_o.data_ptr(), Lw.alpha.data_ptr(), Lw.beta.data_ptr(),
        Lw.pre_w.data_ptr(), (Lw.router if FOLD else Lw.router_k).data_ptr(), Lw.fold_w.data_ptr() if FOLD else 0, Lw.bias.data_ptr(),
        (Lw.pool_rows if pshard else Lw.w_pool_k).data_ptr(), Lw.xn_w.data_ptr(), C.ids.data_ptr(),
        C.scores.data_ptr(), C.xin.data_ptr(), C.scratch_k2.data_ptr(),
    )  # fmt: skip


def _k3_args(C, Lw):
    return (
        Lw.local_start, Lw.w13.data_ptr(), Lw.s13.data_ptr(), Lw.w2.data_ptr(), Lw.s2.data_ptr(),
        Lw.pen_w.data_ptr(), Lw.pfw.data_ptr(), Lw.alpha2.data_ptr(), Lw.beta2.data_ptr(), Lw.npw.data_ptr(),
        Lw.w_unpool_k.data_ptr(), C.attn_in.data_ptr(), C.scratch_k3.data_ptr(),
    )  # fmt: skip


def _k1_next_args(C, Ln, ln=None):
    return (
        Ln.w_qkvg_k.data_ptr(), C.cos_sin.data_ptr(), C.positions.data_ptr(), C.slots.data_ptr(),
        C.swa_map.data_ptr(), Ln.k_cache.data_ptr(), Ln.v_cache.data_ptr(), C.k.data_ptr(), C.v.data_ptr(),
        C.scratch_k1.data_ptr(), *((ROPE, USE_SWA) if ln is None else lrope(ln)), 1, 1,
    )  # fmt: skip


def _four(K, C, li, epoch, stream, pshard):
    """Layer ``li``'s four launches: attention, K2, K3 (standalone: the expert input as K2's MX FP8 blocks),
    the next layer's K1 on K3's attention input."""
    Lw, Ln = C.layers[li], C.layers[li + 1]
    layer = LAYER0 + li
    pe = (C.peers.local, C.peers.addresses.data_ptr(), C.rank)
    K["ka"](*_attn_args(C, Lw, li), epoch.data_ptr(), layer, stream=stream)
    K["k2"](C.o.data_ptr(), *_k2_args(C, Lw, pshard), *pe, epoch.data_ptr(), layer, stream=stream)
    xinq = C.scratch_k2.data_ptr() + C.k2_lay["k2_xinq"][0]
    a3 = _k3_args(C, Lw)
    K["k3"](xinq, C.ids.data_ptr(), C.scores.data_ptr(), a3[0], *a3[1:5], a3[5], C.res.data_ptr(), *a3[6:],
            *pe, epoch.data_ptr(), layer, 0, stream=stream)  # fmt: skip
    _k1(K, C, C.attn_in, Ln, epoch, layer + 1, stream)


def _moe(K, C, li, epoch, stream, pshard):
    """Layer ``li`` in the MoE-half form: K2 on the layer's attention output, K3 on K2's MX FP8 blocks."""
    Lw = C.layers[li]
    layer = LAYER0 + li
    pe = (C.peers.local, C.peers.addresses.data_ptr(), C.rank)
    K["k2"](Lw.o_in.data_ptr(), *_k2_args(C, Lw, pshard, Lw.g_in), *pe, epoch.data_ptr(), layer, stream=stream)
    xinq = C.scratch_k2.data_ptr() + C.k2_lay["k2_xinq"][0]
    a3 = _k3_args(C, Lw)
    K["k3"](xinq, C.ids.data_ptr(), C.scores.data_ptr(), a3[0], *a3[1:5], a3[5], C.res.data_ptr(), *a3[6:],
            *pe, epoch.data_ptr(), layer, 0, stream=stream)  # fmt: skip


def _merged(K, C, li, epoch, stream, pshard, split=False):
    Lw, Ln = C.layers[li], C.layers[li + 1]
    K[f"layer_{lkind(li)[0]}" if split else "layer"](
        *_attn_args(C, Lw, li), *_k2_args(C, Lw, pshard), *_k3_args(C, Lw), *_k1_next_args(C, Ln, li + 1),
        C.peers.local, C.peers.addresses.data_ptr(), C.rank, epoch.data_ptr(), LAYER0 + li, 0, stream=stream,
    )  # fmt: skip


def _b1(K, C, li, epoch, stream, pshard, cut):
    """(B1) Chain layer ``li``'s cut launch (``LayerBuild.cut``): "head" (layer li's attention and o stages), "mid"
    (layer li's K2 rest and K3, layer li + 1's K1, attention and o stages: the attention slots and w_o are layer
    li + 1's), "tail" (layer li's K2 rest and K3, layer li + 1's K1)."""
    Lw, Ln = C.layers[li], C.layers[li + 1]
    a_att = _attn_args(C, Ln, li + 1) if cut == "mid" else _attn_args(C, Lw, li)
    a_k2 = list(_k2_args(C, Lw, pshard))
    if cut == "mid":
        a_k2[2] = Ln.w_o.data_ptr()  # (g, res, w_o, ...) the o stages' weights: layer li + 1's
    K[f"b1{cut[0]}"](
        *a_att, *a_k2, *_k3_args(C, Lw), *_k1_next_args(C, Ln, li + 1),
        C.peers.local, C.peers.addresses.data_ptr(), C.rank, epoch.data_ptr(), LAYER0 + li, 0, stream=stream,
    )  # fmt: skip


def _desc(C, pshard):
    """The loop's descriptor table: layer LAYER0 + li's pointers at row LAYER0 + li (rows before: unused)."""
    if getattr(C, "desc", None) is None:
        from sgl_amd_mono.muse_spark.gfx1250.config import WINDOW
        from sgl_amd_mono.muse_spark.gfx1250.layer import pack_layer_desc

        rows = [None] * LAYER0
        for li in range(LAYERS):
            Lw, Ln = C.layers[li], C.layers[li + 1]
            # what LayerLoopBuild.dual's split attention assumes of a descriptor: is_swa iff a window, and a
            # sliding layer's window the build's WINDOW (a full one's 0)
            assert (lrope(li)[1] != 0) == (lwin(li) > 0) and lwin(li) in (0, WINDOW), (li, lwin(li), lrope(li))
            rows.append({
                "k_cache": Lw.k_cache.data_ptr(), "v_cache": Lw.v_cache.data_ptr(), "page_table": 0,
                "w_o": Lw.w_o.data_ptr(), "alpha": Lw.alpha.data_ptr(), "beta": Lw.beta.data_ptr(),
                "pre_w": Lw.pre_w.data_ptr(), "w_router": Lw.router_k.data_ptr(), "bias": Lw.bias.data_ptr(),
                "w_pool": (Lw.pool_rows if pshard else Lw.w_pool_k).data_ptr(), "xn_w": Lw.xn_w.data_ptr(),
                "w13": Lw.w13.data_ptr(), "s13": Lw.s13.data_ptr(), "w2": Lw.w2.data_ptr(), "s2": Lw.s2.data_ptr(),
                "pen_w": Lw.pen_w.data_ptr(), "pfw": Lw.pfw.data_ptr(), "alpha2": Lw.alpha2.data_ptr(),
                "beta2": Lw.beta2.data_ptr(), "npw": Lw.npw.data_ptr(), "w_unpool": Lw.w_unpool_k.data_ptr(),
                "w1": Ln.w_qkvg_k.data_ptr(), "cos_sin1": C.cos_sin.data_ptr(), "k_cache1": Ln.k_cache.data_ptr(),
                "v_cache1": Ln.v_cache.data_ptr(), "window": lwin(li), "is_swa": lrope(li)[1],
                "scale_bits": C.scale_bits, "last_in": 0, "use_rope1": lrope(li + 1)[0], "use_swa1": lrope(li + 1)[1],
                **({"fold_w": Lw.fold_w.data_ptr()} if FOLD else {}),
            })  # fmt: skip
        C.desc = pack_layer_desc(rows, C.dev)
    return C.desc


def _plan(K, C, stream):
    """The step's attention plan (the runner's SGLANG_AMD_MONO_MUSE_ATTN_PLAN=1): both kinds' partitions."""
    from sgl_amd_mono.muse_spark.gfx1250.config import WINDOW

    K["plan"](C.prefix.data_ptr(), 0, C.ql, WINDOW, 0, C.scratch_a.data_ptr(), stream=stream)


def _loop(K, C, epoch, stream, pshard):
    """The step as the runner runs it with the persistent loop: the attention plan, K1 of layer 0, one launch."""
    if PLAN_IN:
        _plan(K, C, stream)
    _loop_seg(K, C, epoch, stream, pshard, 0, LAYERS, k1=True)


def _loop_seg(K, C, epoch, stream, pshard, a, b, k1=True, build="loop"):
    """One loop launch over chain layers [a, b) (the runner's ``run_loop``): K1 of layer a first unless the
    previous merged launch ran it (``k1=False``); the launch ends with layer b's K1. ``build``: "loop" (general)
    or "loop_s" (sliding)."""
    desc = _desc(C, pshard)
    if k1:
        _k1(K, C, C.x0, C.layers[a], epoch, LAYER0 + a, stream)
    K[build](
        epoch.data_ptr(), desc.data_ptr(), C.q.data_ptr(), C.o.data_ptr(), C.g.data_ptr(), C.prefix.data_ptr(),
        C.scratch_a.data_ptr(), C.scratch_k1.data_ptr(), C.table.data_ptr(), C.table.data_ptr(), C.peers.local,
        C.peers.addresses.data_ptr(), C.res.data_ptr(), C.ids.data_ptr(), C.scores.data_ptr(), C.xin.data_ptr(),
        C.scratch_k2.data_ptr(), C.attn_in.data_ptr(), C.scratch_k3.data_ptr(), C.positions.data_ptr(),
        C.slots.data_ptr(), C.swa_map.data_ptr(), C.k.data_ptr(), C.v.data_ptr(), LAYER0 + a, LAYER0 + b, C.rank,
        C.layers[a].local_start, MAX_BLOCKS, C.table.numel() * 4, MAX_BLOCKS, C.table.numel() * 4, 0, C.ql, 0, 1, 1,
        stream=stream,
    )  # fmt: skip


def _chain(K, C, epoch, stream, merged, pshard, reps=1, form="layer"):
    """One step of the chain (``reps`` times over the layers: the stress graph's length): the stream from
    res0, (``layer``) K1 of layer 0 on x0, then each layer's launches; the epoch bumped once a pass (a
    pass's layers have their own tags). Under MUSE_B1 the merged "layer" chain is the cut one ("b1"; "layerref":
    the merged chain whatever B1)."""
    if form == "layer" and B1 and merged:
        form = "b1"
    for _ in range(reps):
        C.res.copy_(C.res0)
        if form == "moe":
            for li in range(LAYERS):
                _moe(K, C, li, epoch, stream, pshard)
        elif form == "loop":
            _loop(K, C, epoch, stream, pshard)
        elif form == "sloop":
            # the runner's LOOP_SPLIT order: K1 of layer 0, then the sliding runs as loop launches and every other
            # layer split merged (each launch ends with the next layer's K1)
            if PLAN_IN:
                _plan(K, C, stream)
            _k1(K, C, C.x0, C.layers[0], epoch, LAYER0, stream)
            for a, b, lp in sloop_segs():
                if lp:
                    _loop_seg(K, C, epoch, stream, pshard, a, b, k1=False, build="loop_s")
                else:
                    _merged(K, C, a, epoch, stream, pshard, split=True)
        elif form == "mixed":
            # the runner's DFlash-verify order (LOOP_VERIFY): split merged launches for the first and last two
            # layers, one general loop launch between (merged -> loop -> merged hand-offs through K1 and state)
            if PLAN_IN:
                _plan(K, C, stream)
            _k1(K, C, C.x0, C.layers[0], epoch, LAYER0, stream)
            for li in range(2):
                _merged(K, C, li, epoch, stream, pshard, split=True)
            _loop_seg(K, C, epoch, stream, pshard, 2, LAYERS - 2, k1=False)
            for li in range(LAYERS - 2, LAYERS):
                _merged(K, C, li, epoch, stream, pshard, split=True)
        elif form == "b1":
            _k1(K, C, C.x0, C.layers[0], epoch, LAYER0, stream)
            _b1(K, C, 0, epoch, stream, pshard, "head")
            for li in range(LAYERS - 1):
                _b1(K, C, li, epoch, stream, pshard, "mid")
            _b1(K, C, LAYERS - 1, epoch, stream, pshard, "tail")
        else:
            if form in ("loopref", "split") and PLAN_IN:  # the loop's reference (split: the split builds): the
                _plan(K, C, stream)  # plan, then a merged launch a layer
            if L0T and form == "layer":
                _l0t(K, C, epoch, stream)  # (MUSE_L0T) the table front as layer 0's K1
            else:
                _k1(K, C, C.x0, C.layers[0], epoch, LAYER0, stream)
            for li in range(LAYERS):
                if merged:
                    _merged(K, C, li, epoch, stream, pshard, split=form == "split" or (form == "layer" and bool(KINDS)))
                else:
                    _four(K, C, li, epoch, stream, pshard)
        epoch[0] += 1 + STEP_SKIP


def _outs(C):
    S = C.S
    return {
        "res": C.res.clone(), "ids": C.ids[:S].clone(), "scores": C.scores[:S].clone(), "xin": C.xin[:S].clone(),
        "attn_in": C.attn_in[:S].clone(), "q": C.q[:S].clone(), "k": C.k[:S].clone(), "v": C.v[:S].clone(),
        "g": C.g[:S].clone(),
    }  # fmt: skip


def _errs(epoch):
    from sgl_amd_mono.common import guard

    return [int(x) for x in epoch[list(guard.ERROR_WORDS)].tolist()]


def _diff(a, b, tol):
    """(max abs difference, exact share, ok) of two outputs; ``tol``: the relative + absolute bound."""
    a, b = a.float(), b.float()
    if a.isnan().any() or b.isnan().any():
        return float("nan"), 0.0, False
    err = (a - b).abs()
    return err.max().item(), (a == b).float().mean().item(), bool((err <= tol * b.abs() + tol).all())


def _new_inputs(C, seed):
    g = torch.Generator(device=C.dev).manual_seed(seed * 10 + C.rank)
    C.x0.copy_(torch.randn(C.x0.shape, device=C.dev, generator=g).to(C.x0.dtype))
    gs = torch.Generator(device=C.dev).manual_seed(seed)  # the stream: the same on every rank
    C.res0.copy_(torch.randn(C.res0.shape, device=C.dev, generator=gs))
    C.positions.copy_(torch.randint(0, POSITIONS, C.positions.shape, device=C.dev, generator=gs))
    for Lw in C.layers:
        Lw.o_in.copy_(torch.randn(Lw.o_in.shape, device=C.dev, generator=g).to(Lw.o_in.dtype))
        Lw.g_in.copy_(torch.randn(Lw.g_in.shape, device=C.dev, generator=g).to(Lw.g_in.dtype))


JUDGE_SEEDS = [int(s) for s in os.environ.get("MUSE_JUDGE_SEEDS", "1,2,3,4").split(",") if s]


def _judge(K, C, epoch, stream, pshard):
    """(``judge``: an arm not bit for bit the reference chain) each seed: new inputs and new KV caches (K at scale 2
    for odd seeds, 4 for even: a flatter and a sharper softmax), one merged chain, and every layer's og rows (``C.o``
    after its launch) against the fp64 reference of the q / g rows its attention read (``C.q`` / ``C.g`` before its
    launch) and its caches (``muse_fp64_judge``). Run the reference arm and the candidate the same way: the candidate
    passes when its error is no larger. ``in_digest``: layer 0's q / g and caches, the same in both arms.
    Routing (main 00:5xZ): each layer's picks (``C.ids`` after its launch) against the routing K2's math gives for the
    correctly rounded fp64 og (``route_ref`` on the stream the layer read): mismatched picks, the flips' reference margins
    (near-tie: below ``TIE_TOL``), and (diagnostic) the picks against the same math on the arm's own og."""
    import torch.distributed as dist

    from muse_fp64_judge import TIE_TOL, og_err, og_err_sum, og_ref64, og_vr_emul, route_cmp, route_ref

    S, cells, per = C.S, [], []
    vcells, v1cells = [], []  # (ATTNX) VR's served form emulated (two roundings) and VR's geometry with md3's one
    dig = hashlib.sha256()
    for si, seed in enumerate(JUDGE_SEEDS):
        _new_inputs(C, seed)
        for li, Lw in enumerate(C.layers):
            gk = torch.Generator(device=C.dev).manual_seed(seed * 7919 + 31 * li + C.rank)
            ks = 2.0 if seed % 2 else 4.0
            Lw.k_cache.copy_((torch.randn(Lw.k_cache.shape, device=C.dev, generator=gk) * ks).to(Lw.k_cache.dtype))
            Lw.v_cache.copy_(torch.randn(Lw.v_cache.shape, device=C.dev, generator=gk).to(Lw.v_cache.dtype))
        torch.cuda.synchronize()
        dist.barrier()
        C.res.copy_(C.res0)
        _k1(K, C, C.x0, C.layers[0], epoch, LAYER0, stream)
        snaps, ogs, idss = [], [], []
        for li in range(LAYERS):
            snaps.append((C.q[:S].clone(), C.g[:S].clone(), C.res.clone()))
            _merged(K, C, li, epoch, stream, pshard)
            ogs.append(C.o[:S].clone())
            idss.append(C.ids[:S].clone())
        epoch[0] += 1
        torch.cuda.synchronize()
        q0, g0, _ = snaps[0]
        for t in (q0, g0, C.layers[0].k_cache, C.layers[0].v_cache):
            dig.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        for li in range(LAYERS):
            Lw = C.layers[li]
            q, g, res = snaps[li]
            ref = og_ref64(q, g, Lw.k_cache, Lw.v_cache, C.table, C.lens, C.ql, lwin(li))
            e = og_err(ogs[li], ref)
            if lwin(li):  # (ATTNX) the VR-form envelope on the same inputs: sliding layers
                vcells.append(og_err(og_vr_emul(q, g, Lw.k_cache, Lw.v_cache, C.table, C.lens, C.ql, lwin(li)), ref))
                v1cells.append(og_err(og_vr_emul(q, g, Lw.k_cache, Lw.v_cache, C.table, C.lens, C.ql, lwin(li), False), ref))
            w = {"w_o": Lw.w_o, "alpha": Lw.alpha, "beta": Lw.beta, "pre_w": Lw.pre_w, "router": Lw.router, "bias": Lw.bias}
            rid, rb = route_ref(ref.to(torch.bfloat16), res, w)
            nm, mg = route_cmp(idss[li], rid, rb)
            sid, sb = route_ref(ogs[li], res, w)
            ns, _ = route_cmp(idss[li], sid, sb)
            e.update(route_mism=nm, route_margin_max=max(mg) if mg else None, route_flips_tie=sum(m < TIE_TOL for m in mg),
                     route_mism_selfref=ns)  # fmt: skip
            cells.append(e)
            per.append({"seed": seed, "layer": li, **e})
    return {"errs": _errs(epoch), "routing_equal": True, "checks": {}, "same_on_ranks": {}, "finite": all(
        c["finite"] for c in cells), "judge": og_err_sum(cells), "judge_cells": per, "in_digest": dig.hexdigest()[:16],
        **({"judge_vr": og_err_sum(vcells), "judge_vr1": og_err_sum(v1cells)} if vcells else {})}  # fmt: skip


def _judge_qkv(K, C, epoch, stream, pshard):
    """(``judgeq``: K1's q / k / v / gate numerics, e.g. SGLANG_AMD_MONO_MUSE_FP8QKV's W8A16 form against the bf16 one)
    Each seed: new inputs and caches as ``_judge``, one merged chain; for every chain layer, its K1's outputs against
    fp64 on the x that K1 read (``muse_fqkv_judge.qkv_cells``: q / k / v / g relative L2; pc_* the per-channel FP8
    fp8_per_channel form and bf_* the bf16 weights' form on the same cells; under FP8QKV *_q against the arm's own
    dequantized weights; K1's share of routing flips, route_mism / pc_route_mism / bf_route_mism). Run the base arm and
    the candidate the same way (``in_digest``: their inputs agree)."""
    import torch.distributed as dist

    from muse_fqkv_judge import NAMES, qkv_cells, summarize

    assert not HM_ROWS and not L0T, "judgeq: NHD caches (og_ref64), the standalone first K1"
    S, cells = C.S, []
    dig = hashlib.sha256()
    w_arm = {}
    if K1W == 2:
        from sgl_amd_mono.muse_spark.fp8_quant import dequantize_fp8_rows, quantize_fp8_rows

        w_arm = {li: dequantize_fp8_rows(*quantize_fp8_rows(C.layers[li].w_qkvg)) for li in range(LAYERS)}
    for seed in JUDGE_SEEDS:
        _new_inputs(C, seed)
        for li, Lw in enumerate(C.layers):
            gk = torch.Generator(device=C.dev).manual_seed(seed * 7919 + 31 * li + C.rank)
            ks = 2.0 if seed % 2 else 4.0
            Lw.k_cache.copy_((torch.randn(Lw.k_cache.shape, device=C.dev, generator=gk) * ks).to(Lw.k_cache.dtype))
            Lw.v_cache.copy_(torch.randn(Lw.v_cache.shape, device=C.dev, generator=gk).to(Lw.v_cache.dtype))
        torch.cuda.synchronize()
        for t in (C.x0, C.res0, C.layers[0].k_cache, C.layers[0].v_cache, C.positions):
            dig.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        dist.barrier()
        C.res.copy_(C.res0)
        _k1(K, C, C.x0, C.layers[0], epoch, LAYER0, stream)
        snaps = []
        for li in range(LAYERS):
            x = C.x0 if li == 0 else C.attn_in[:S]
            snaps.append((x.clone(), C.q[:S].clone(), C.k[:S].clone(), C.v[:S].clone(), C.g[:S].clone(), C.res.clone()))
            _merged(K, C, li, epoch, stream, pshard)
        epoch[0] += 1
        torch.cuda.synchronize()
        for li in range(LAYERS):
            x, q, k, v, g, res = snaps[li]
            e = qkv_cells(x, (q, k, v, g), C.layers[li], C, li, bool(lrope(li)[0]), lwin(li), res, w_arm.get(li))
            cells.append({"seed": seed, "layer": li, **e})
    names = tuple(f"{p}{n}" for p in ("", "pc_", "bf_") for n in NAMES) + (tuple(f"{n}_q" for n in NAMES) if K1W == 2 else ())
    summ = {**summarize(cells, names), "k1w": K1W}
    return {"errs": _errs(epoch), "routing_equal": True, "checks": {}, "same_on_ranks": {}, "finite": summ["finite"],
            "judgeq": summ, "judgeq_cells": cells, "in_digest": dig.hexdigest()[:16]}  # fmt: skip


def _pair_words(t, off, n):
    """The data words of ``n`` tagged pairs (a data word, then its tag word) from byte ``off`` of uint8 buffer ``t``."""
    return t[off : off + 8 * n].view(torch.int32).view(n, 2)[:, 0]


def _judge_moe(K, C, epoch, stream, pshard):
    """(``judgem``: the pooler / unpooler numerics, e.g. SGLANG_AMD_MONO_MUSE_FP8R's W8A16 form against the bf16 one)
    each seed: new inputs and KV caches (as ``_judge``), one merged chain, and after every layer's launch its
    outputs against an fp64 reference of that layer from its own inputs (the stream it read, its og rows ``C.o``)
    with the ORIGINAL bf16 weights (``ref64.k2_64`` / ``moe64``; the experts dequantized from the checkpoint layout).
    Cells (relL2, ``ref64.stats``):
      pooled  the pooled row before the pre-expert norm: the kernel's K-part fp32 partials (``k2_pool``) summed in part
              order, times the row scales under FP8R, rounded to bf16 (``stage_xn``'s own steps) vs x W_pool^T;
      xin     the expert input (bf16) vs the reference's pre-expert-normed pooled row;
      unp_loc the unpooled rows vs fp64(the kernel's own MoE result ``k3_fbuf`` W_unpool^T): the unpooler GEMV alone;
      unp     the unpooled rows vs the reference chain's (its routing), unp_own: the kernel's picks, the reference's
              scores of them;
      out     the layer's output stream (fp32) vs the reference FFN boundary (alpha2 stream' + beta2 nb), out_own: as
              unp_own, out_loc: the boundary on fp64(``k3_fbuf`` W_unpool^T) (the unpooler and boundary alone);
      (FP8R) pooled_q / xin_q / unp_loc_q: pooled / xin / unp_loc against fp64 with the arm's own dequantized FP8
              weights (the W8A16 GEMVs' implementation error, apart from the weights' quantization).
      pc_pooled / pc_xin / pc_unp_loc / pc_out_loc: the per-channel FP8 fp8_per_channel form (``muse_fp8r_pc``) on the same
              cells, pc_route_mism its routing flips: FP8R's numerics bar.
    route_mism: the kernel's picks against the reference's (``muse_fp64_judge.route_cmp``), with the flips' margins.
    Run the base arm and the candidate the same way (``in_digest``: their inputs agree)."""
    import torch.distributed as dist

    from muse_fp64_judge import TIE_TOL, route_cmp
    from muse_fp8r_pc import PC_NAMES, pc_cells
    from sgl_amd_mono.muse_spark import ref64
    from sgl_amd_mono.muse_spark.gfx1250.config import (
        HIDDEN,
        MAX_TOKENS,
        MOE_HIDDEN,
        POST_EPS,
        RMS_EPS,
        ROUTE_EPS,
        ROUTE_SCALE,
        ROUTER_MULT,
    )
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn
    from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import P_PARTS, sym_layout

    S, D = C.S, torch.float64
    k3l = ffn.k3_scratch_layout()
    p_off = C.k2_lay["k2_pool"][0]
    f_off = k3l["k3_fbuf"][0]
    if ffn.UNP_FULL:
        u_buf, u_off = C.scratch_k3, k3l["k3_unpl"][0]
    else:
        assert not ffn.K3_SENT & 2, "judgem: the unpooled rows as tagged pairs (K3_SENT bit 2 off)"
        u_buf, u_off = C.peers.bytes, sym_layout(NP)["unp"][0]
    cells, dig = [], hashlib.sha256()
    for seed in JUDGE_SEEDS:
        _new_inputs(C, seed)
        for li, Lw in enumerate(C.layers):
            gk = torch.Generator(device=C.dev).manual_seed(seed * 7919 + 31 * li + C.rank)
            ks = 2.0 if seed % 2 else 4.0
            Lw.k_cache.copy_((torch.randn(Lw.k_cache.shape, device=C.dev, generator=gk) * ks).to(Lw.k_cache.dtype))
            Lw.v_cache.copy_(torch.randn(Lw.v_cache.shape, device=C.dev, generator=gk).to(Lw.v_cache.dtype))
        torch.cuda.synchronize()
        dist.barrier()
        C.res.copy_(C.res0)
        _k1(K, C, C.x0, C.layers[0], epoch, LAYER0, stream)
        torch.cuda.synchronize()
        for t in (C.x0, C.res0, C.layers[0].k_cache, C.layers[0].v_cache):
            dig.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        for li in range(LAYERS):
            Lw = C.layers[li]
            res_in = C.res.clone()
            _merged(K, C, li, epoch, stream, pshard)
            torch.cuda.synchronize()
            og, ids_k, xin_k, out_k = C.o[:S].clone(), C.ids[:S].clone(), C.xin[:S].clone(), C.res.clone()
            scores_k = C.scores[:S].clone()
            part = _pair_words(C.scratch_k2, p_off, P_PARTS * MAX_TOKENS * MOE_HIDDEN).view(P_PARTS, MAX_TOKENS, MOE_HIDDEN)
            part = part[:, :S].contiguous().view(torch.float32)
            pk = part[0].clone()
            for p in range(1, P_PARTS):  # (stage_xn's order: part 0 + part 1 + .., fp32)
                pk = pk + part[p]
            if FP8R:
                pk = pk * Lw.w_pool_k[MOE_HIDDEN * HIDDEN :].view(torch.float32)[None, :]
            pooled_k = pk.to(torch.bfloat16)
            fbuf_k = C.scratch_k3[f_off : f_off + S * MOE_HIDDEN * 2].view(torch.bfloat16).view(S, MOE_HIDDEN).clone()
            unp_k = _pair_words(u_buf, u_off, S * HIDDEN // 2).contiguous().view(torch.bfloat16).view(S, HIDDEN)
            # the fp64 reference from the layer's own inputs, the original bf16 weights
            r = ref64.k2_64(og, None, res_in, Lw.w_o, Lw.alpha, Lw.beta, Lw.pre_w, Lw.router, Lw.bias, Lw.w_pool,
                            Lw.xn_w, og=True)  # fmt: skip
            pooled_r = r.x @ Lw.w_pool.to(D).T
            sig = torch.sigmoid((r.x @ Lw.router.to(D)) * ROUTER_MULT)
            ex = ref64.CheckpointExperts(*Lw.ckpt)

            def chain(ids, scores):
                moe = ref64.moe64(r.xin, ids, scores, ex, Lw.local_start, Lw.pen_w, POST_EPS)
                unp = moe @ Lw.w_unpool.to(D).T
                pi = unp * Lw.pfw.to(D)
                nb = pi * torch.rsqrt(pi.pow(2).mean(-1, keepdim=True) + POST_EPS)
                return unp, Lw.alpha2.to(D) * r.stream + Lw.beta2.to(D) * nb

            unp_r, out_r = chain(r.ids, r.scores)
            sp = torch.gather(sig, 1, ids_k.long())
            unp_o, out_o = chain(ids_k.long(), sp / (sp.sum(-1, keepdim=True) + ROUTE_EPS) * ROUTE_SCALE)
            unp_l = fbuf_k.to(D) @ Lw.w_unpool.to(D).T
            pi_l = unp_l * Lw.pfw.to(D)
            out_l = Lw.alpha2.to(D) * r.stream + Lw.beta2.to(D) * pi_l * torch.rsqrt(pi_l.pow(2).mean(-1, keepdim=True) + POST_EPS)
            nm, mg = route_cmp(ids_k, r.ids, sig + Lw.bias.to(D))
            e = {"seed": seed, "layer": li}
            cmp = [("pooled", pooled_k, pooled_r), ("xin", xin_k, r.xin), ("unp_loc", unp_k, unp_l), ("unp", unp_k, unp_r),
                   ("unp_own", unp_k, unp_o), ("out", out_k, out_r), ("out_own", out_k, out_o), ("out_loc", out_k, out_l)]  # fmt: skip
            # the per-channel FP8 fp8_per_channel form on the same cells (FP8R's numerics bar: no worse than it)
            vcmp, (vnm, vmg) = pc_cells(r, Lw, fbuf_k, pooled_r, unp_l, out_l, sig, ids_k, scores_k)
            cmp += vcmp
            if FP8R:
                # (the arm's own weights) fp64 with the dequantized FP8 copies: the W8A16 GEMVs' implementation error alone
                from sgl_amd_mono.muse_spark.fp8_quant import dequantize_fp8_rows, quantize_fp8_rows

                wq_p = dequantize_fp8_rows(*quantize_fp8_rows(Lw.w_pool)).to(D)
                wq_u = dequantize_fp8_rows(*quantize_fp8_rows(Lw.w_unpool)).to(D)
                pq = r.x @ wq_p.T
                xq = pq * torch.rsqrt(pq.pow(2).mean(-1, keepdim=True) + RMS_EPS) * Lw.xn_w.to(D)
                cmp += [("pooled_q", pooled_k, pq), ("xin_q", xin_k, xq), ("unp_loc_q", unp_k, fbuf_k.to(D) @ wq_u.T)]
                del wq_p, wq_u, pq, xq
            for name, got, ref in cmp:
                st = ref64.stats(got, ref)
                e[name] = st["rel"]
                e[name + "_cos"] = st["cos"]
                if not st["finite"]:
                    e["finite"] = False
            e["pooled_bf16_floor"] = ref64.bf16_floor(pooled_r)
            e.update(route_mism=nm, route_margin_max=max(mg) if mg else None,
                     route_flips_tie=sum(m < TIE_TOL for m in mg), finite=e.get("finite", True))  # fmt: skip
            e.update(pc_route_mism=vnm, pc_route_flips_tie=sum(m < TIE_TOL for m in vmg))
            cells.append(e)
        epoch[0] += 1
    names = ("pooled", "xin", "unp_loc", "unp", "unp_own", "out", "out_own", "out_loc") + PC_NAMES + (
        ("pooled_q", "xin_q", "unp_loc_q") if FP8R else ())
    summ = {"n": len(cells), "finite": all(c["finite"] for c in cells),
            **{f"{k}_mean": sum(c[k] for c in cells) / len(cells) for k in names},
            **{f"{k}_max": max(c[k] for c in cells) for k in names},
            "route_mism": sum(c["route_mism"] for c in cells),
            "route_flips_tie": sum(c["route_flips_tie"] for c in cells),
            "pc_route_mism": sum(c["pc_route_mism"] for c in cells),
            "pc_route_flips_tie": sum(c["pc_route_flips_tie"] for c in cells),
            "fp8r": int(FP8R), "unp_full": int(ffn.UNP_FULL)}  # fmt: skip
    return {"errs": _errs(epoch), "routing_equal": True, "checks": {}, "same_on_ranks": {}, "finite": summ["finite"],
            "judgem": summ, "judgem_cells": cells, "in_digest": dig.hexdigest()[:16]}  # fmt: skip


def _leaf_check(C, rank):
    """(``K3_LEAF`` = 3) the last K3's leaf words read back against stage_bnd's sum of squares over pp = bf16(u fw),
    bit for bit: u = this rank's ``k3_unpl`` rows (the bf16 the unpool stored), fw = the last layer's pfw; a tile's
    leaf sums pp_k pp_k in row order (separate IEEE f32 multiply and add); ``k3_leaf`` pair 64 s + t holds slot
    s = 16 w + l: leaf(32 w + l) + leaf(32 w + l + 16); every copy of ``k3_leafw`` (pair 1024 d + 64 w + t) the
    wave sum, stage_bnd's xor 8 / 4 / 2 / 1 levels (own + partner) over the slots, lane 0's. Checks:
    {name: (words that differ, share equal, ok)}; the tags must be the unpool rows' tag."""
    from sgl_amd_mono.muse_spark.gfx1250.config import HIDDEN, MAX_TOKENS
    from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import K3_LEAF, LEAF_GROUPS, LEAF_SIB, k3_scratch_layout

    if K3_LEAF != 3:
        return {}
    S, lay = C.S, k3_scratch_layout()

    def words(name, n):
        off = lay[name][0]
        return C.scratch_k3[off : off + 4 * n].view(torch.int32).cpu()

    un = words("k3_unpl", S * HIDDEN).view(S, HIDDEN)
    tag = int(un[0, 1])
    u = un[:, 0::2].contiguous().view(torch.bfloat16).float()  # (S, HIDDEN): a word's low half is the even row
    fw = C.layers[LAYERS - 1].pfw.float().cpu()
    pp = (u * fw).to(torch.bfloat16).float().view(S, HIDDEN // 16, 16)  # bf16 x bf16: exact in f32, then RNE
    leaf = pp[..., 0] * pp[..., 0]
    for k in range(1, 16):
        leaf = leaf + pp[..., k] * pp[..., k]
    lv = leaf.view(S, LEAF_GROUPS, 2 * LEAF_SIB)
    a = lv[..., :LEAF_SIB] + lv[..., LEAF_SIB:]  # (S, w, l): xor 16, low + high
    v = a
    for off in (8, 4, 2, 1):
        v = v + v[..., torch.arange(LEAF_SIB) ^ off]
    want_a = a.contiguous().view(torch.int32)
    want_s = v[..., 0].contiguous().view(torch.int32)  # (S, w)
    lw = words("k3_leaf", LEAF_GROUPS * LEAF_SIB * MAX_TOKENS * 2).view(LEAF_GROUPS, LEAF_SIB, MAX_TOKENS, 2)
    got_a = lw[:, :, :S, 0].permute(2, 0, 1)
    DIES = lay["k3_leafw"][1] // (LEAF_GROUPS * MAX_TOKENS * 8)  # (the region's copies: 1, or one a die)
    ww = words("k3_leafw", DIES * LEAF_GROUPS * MAX_TOKENS * 2).view(DIES, LEAF_GROUPS, MAX_TOKENS, 2)
    got_s = ww[:, :, :S, 0].permute(0, 2, 1)  # (die copy, S, w)
    tags_ok = bool((un[:, 1::2] == tag).all() and (lw[:, :, :S, 1] == tag).all() and (ww[:, :, :S, 1] == tag).all())
    bad_a = int((got_a != want_a).sum())
    bad_s = int((got_s != want_s.unsqueeze(0)).sum())
    out = {
        "k3_leaf": (float(bad_a), 1.0 - bad_a / want_a.numel(), bad_a == 0 and tags_ok),
        "k3_leafw": (float(bad_s), 1.0 - bad_s / (DIES * want_s.numel()), bad_s == 0 and tags_ok),
    }
    if rank == 0:
        print(
            f"LEAFCHK k3_leaf {want_a.numel() - bad_a}/{want_a.numel()} equal, k3_leafw {DIES} copies "
            f"{DIES * want_s.numel() - bad_s}/{DIES * want_s.numel()} equal, tags_ok={tags_ok} tag={tag} "
            f"wave_sums_t0={[round(x, 4) for x in v[0, :, 0].tolist()[:4]]}",
            flush=True,
        )
    return out


def _digest(t):
    return hashlib.sha1(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


DIGESTS: dict = {}

# (attention lv bit 39, HC: R3 form H) the merged layers' K1 writes no q / o_gate rows: the attention and its merges
# build them on chip from the K1 partials, so the q and g scratch buffers are not outputs of those launches. They are
# left out of the reference checks; every other buffer, the layer digests and graph == eager stay bit for bit.
HC_NO_QG = bool(int(os.environ.get("SGLANG_AMD_MONO_ATTN_LV", "0") or "0") & (1 << 39))


def _unchecked(form):
    """The ``_outs`` buffers a form does not produce (the MoE form runs no K1; HC no q / o_gate rows)."""
    out = ("ids", "q", "k", "v", "g") if form == "moe" else ("ids",)
    return out + (("q", "g") if HC_NO_QG and form != "moe" else ())


def _same_on_every_rank(outs):
    """{name: the bits equal on every rank} of the outputs every rank must hold alike."""
    import torch.distributed as dist

    mine = {n: _digest(outs[n]) for n in ("res", "ids", "scores", "attn_in")}
    alls = [None] * NP
    dist.all_gather_object(alls, mine)
    DIGESTS.update({n: d[:12] for n, d in mine.items()})  # (reported: a run's bits against another build's)
    return {n: all(a[n] == mine[n] for a in alls) for n in mine}


def _bench(K, C, epoch, form, pshard, reps=40):
    """us a layer, cold (every layer its own weights and caches; LAYERS of them), from one graph over the layers
    replayed: graph time / LAYERS, median and best of ``reps`` replays. Variants: ``moe``: k2+k3, k2 alone, k3
    alone (on the last K2's routing and blocks); ``layer``: K1 + merged launches. ``base``: the per-graph extras
    alone (the stream reset and the epoch bump)."""
    import torch.distributed as dist

    def k2_only(s):
        C.res.copy_(C.res0)
        pe = (C.peers.local, C.peers.addresses.data_ptr(), C.rank)
        for li in range(LAYERS):
            Lw = C.layers[li]
            K["k2"](Lw.o_in.data_ptr(), *_k2_args(C, Lw, pshard, Lw.g_in), *pe, epoch.data_ptr(), LAYER0 + li, stream=s)
        epoch[0] += 1

    def k3_only(s):
        C.res.copy_(C.res0)
        pe = (C.peers.local, C.peers.addresses.data_ptr(), C.rank)
        xinq = C.scratch_k2.data_ptr() + C.k2_lay["k2_xinq"][0]
        for li in range(LAYERS):
            a3 = _k3_args(C, C.layers[li])
            K["k3"](xinq, C.ids.data_ptr(), C.scores.data_ptr(), a3[0], *a3[1:5], a3[5], C.res.data_ptr(), *a3[6:],
                    *pe, epoch.data_ptr(), LAYER0 + li, 0, stream=s)  # fmt: skip
        epoch[0] += 1

    def base(s):
        C.res.copy_(C.res0)
        epoch[0] += 1

    variants = {"base": base}
    if form == "moe":
        variants["moe"] = lambda s: _chain(K, C, epoch, s, True, pshard, form="moe")
        if not TRACE:  # (trace builds: the combined graph runs last, its stamps are the ones read)
            if not (FOLD and LAYERS % 2):  # the fold's partials alternate by layer parity and back-to-back K2
                # launches have no K3 between them: an odd chain wraps onto the copy the last launch's readers re-arm
                variants["k2"] = k2_only
            variants["k3"] = k3_only
    elif form == "loop":
        variants["layer"] = lambda s: _chain(K, C, epoch, s, True, pshard, form="loopref")
        variants["loop"] = lambda s: _chain(K, C, epoch, s, True, pshard, form="loop")
        if KINDS:
            variants["split"] = lambda s: _chain(K, C, epoch, s, True, pshard, form="split")
        if KINDS and SLOOP:  # A B B A against the served split chain
            variants["sloop"] = lambda s: _chain(K, C, epoch, s, True, pshard, form="sloop")
            variants["sloop2"] = variants["sloop"]
            variants["split2"] = variants["split"]
    else:
        variants["layer"] = lambda s: _chain(K, C, epoch, s, True, pshard)
    out = {}
    for name, fn in variants.items():
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                torch.cuda.synchronize()
                dist.barrier()
                fn(st)
            torch.cuda.synchronize()
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=st):
                fn(st)
        torch.cuda.synchronize()
        dist.barrier()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        dist.barrier()
        if ROTSWEEP and name == "layer" and (
            os.environ.get("SGLANG_AMD_MONO_MUSE_ROT") == "x" or os.environ.get("SGLANG_AMD_MONO_MUSE_CREC") == "1"
        ):
            # (probe "x": unrotated roles) this graph's us a layer and the set of c its launches saw, then the same on
            # MUSE_ROTSWEEP_STREAMS - 1 further capture streams
            from sgl_amd_mono.muse_spark.gfx1250.device import ROT_SEEN

            for si in range(int(os.environ.get("MUSE_ROTSWEEP_STREAMS", "1"))):
                if si:
                    st = torch.cuda.Stream()
                    st.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(st):
                        for _ in range(2):
                            torch.cuda.synchronize()
                            dist.barrier()
                            fn(st)
                        torch.cuda.synchronize()
                        dist.barrier()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=st):
                            fn(st)
                    torch.cuda.synchronize()
                    dist.barrier()
                    for _ in range(3):
                        g.replay()
                    torch.cuda.synchronize()
                    dist.barrier()
                epoch[ROT_SEEN] = 0
                ts = []
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for _ in range(reps):
                    e0.record()
                    g.replay()
                    e1.record()
                    e1.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1e3 / LAYERS)
                ts.sort()
                m = int(epoch[ROT_SEEN].item())
                out[f"us_layer_s{si}"] = (round(ts[len(ts) // 2], 2), round(ts[0], 2))
                out[f"rot_cset_s{si}"] = [c for c in range(8) if m >> c & 1]
                del g
            continue
        if ROTSWEEP and name == "layer":
            out.update(_rot_sweep(C, epoch, g))
            del g
            # (MUSE_ROTSWEEP_STREAMS=n) the same sweep on graphs captured on n - 1 further streams (other hardware
            # queues: other launch rotations c), each its own c and per-r times
            for si in range(1, int(os.environ.get("MUSE_ROTSWEEP_STREAMS", "1"))):
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(2):
                        torch.cuda.synchronize()
                        dist.barrier()
                        fn(st)
                    torch.cuda.synchronize()
                    dist.barrier()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=st):
                        fn(st)
                torch.cuda.synchronize()
                dist.barrier()
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                dist.barrier()
                r2 = _rot_sweep(C, epoch, g)
                out.update({f"{k}_s{si}": v for k, v in r2.items() if k != "rot_rounds"})
                del g
            continue
        ts = []
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(reps):
            e0.record()
            g.replay()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3 / LAYERS)
        ts.sort()
        out[f"us_{name}"] = (round(ts[len(ts) // 2], 2), round(ts[0], 2))
        del g
    out["bench_errs"] = _errs(epoch)
    o_ = _outs(C)  # (the last replay's outputs: an arm's bits against another's on the same inputs)
    out["bench_digest"] = {n: _digest(o_[n])[:12] for n in ("res", "ids", "scores", "attn_in")}
    out["layers"] = LAYERS
    if TRACE:
        # the stamps of the last replay of the combined graph (it ran last)
        torch.cuda.synchronize()
        out["trace"] = _trace(C, form, LAYERS // 2)
        if os.environ.get("MUSE_TRACE_DUMP") and os.environ.get("MUSE_TRACE_ALL", "0") == "1":  # (tg_crit.py: a dump a layer)
            for li in range(LAYERS - 1):
                _trace(C, form, li, dump=f"L{li:02d}_")
        try:
            out.update(_leaf_trace(C))  # (K3_LEAF = 3) the wave-group combiners' cycle stamps, every layer
        except Exception as ex:
            print(f"LEAFT error {type(ex).__name__}: {ex}", flush=True)
    return out


def _leaf_trace(C):
    """(``K3_LEAF`` = 3, trace builds) the wave-group combiners' cycle stamps of the chain's layers (``k3_leaft``
    [layer % TRACE_LAYERS][w][16] int64): 0 poll start, 1 every pair seen, 2 the wave sums' puts issued, 3 / 9 the
    combiner CTA's own leaf puts issued (threads 0 / 32), 4 / 5 and 6 / 7 realtime / cycle pairs (100 MHz; the CU's
    clock rate from their deltas), 8 the CTA. ns {wait: poll start -> last pair seen, put: last seen -> sums' puts
    issued, own: own puts -> last seen}: (min, p50, max), samples a group a layer."""
    from sgl_amd_mono.muse_spark.gfx1250.layout import TRACE_LAYERS
    from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import K3_LEAF, LEAF_GROUPS, LEAF_TS, k3_scratch_layout

    if K3_LEAF != 3:
        return {}
    off, nb = k3_scratch_layout()["k3_leaft"]
    t = C.scratch_k3[off : off + nb].view(torch.int64)[: TRACE_LAYERS * LEAF_GROUPS * LEAF_TS]
    t = t.view(TRACE_LAYERS, LEAF_GROUPS, LEAF_TS).cpu().double()
    rows = t.reshape(-1, LEAF_TS)  # (every layer row a launch stamped: each holds its layer's last launch)
    rows = rows[(rows[:, 0] > 0) & (rows[:, 6] > rows[:, 4])]
    if not rows.numel():
        return {"leaft": "no stamps"}
    ghz = (rows[:, 7] - rows[:, 5]) / ((rows[:, 6] - rows[:, 4]) * 10.0)
    own = torch.maximum(rows[:, 3], rows[:, 9])
    ns = {"wait": (rows[:, 1] - rows[:, 0]) / ghz, "put": (rows[:, 2] - rows[:, 1]) / ghz,
          "own": (rows[:, 1] - own) / ghz}  # fmt: skip
    out = {f"leaft_{k}_ns": (round(v.min().item(), 1), round(v.median().item(), 1), round(v.max().item(), 1))
           for k, v in ns.items()}  # fmt: skip
    out["leaft_ghz"] = (round(ghz.min().item(), 3), round(ghz.median().item(), 3), round(ghz.max().item(), 3))
    out["leaft_n"] = int(rows.shape[0])
    out["leaft_layers"] = int(((t[:, :, 0] > 0).any(dim=1)).sum())
    out["leaft_own_after_start"] = int((own > rows[:, 0]).sum())  # (own puts issued after the poll began)
    print("LEAFT " + " ".join(f"{k}={v}" for k, v in out.items()), flush=True)
    return out


def _rot_sweep(C, epoch, g):
    """(SGLANG_AMD_MONO_MUSE_ROT=w, MUSE_ROTSWEEP=1) the captured layer chain replayed under each role rotation r
    (epoch word ROT_WORD, read by every merged launch: role R runs on XCD (R - r) & 7 on every rank, whatever the
    queue's c), MUSE_ROTSWEEP_ROUNDS rounds of r = 0..7, every other round reversed (drift cancels): us a layer per
    r (median, best), the c values the launches reported (word ROT_SEEN), and each r's output bits (the same for every
    r: each role computes what it always did)."""
    import torch.distributed as dist

    from sgl_amd_mono.muse_spark.gfx1250.device import ROT_SEEN, ROT_WORD

    rounds = int(os.environ.get("MUSE_ROTSWEEP_ROUNDS", "24"))
    rots = list(range(8))
    ts = {r: [] for r in rots}
    seen, dg = set(), {}
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(rounds):
        for r in rots if i % 2 == 0 else rots[::-1]:
            epoch[ROT_WORD] = r
            torch.cuda.synchronize()
            dist.barrier()
            e0.record()
            g.replay()
            e1.record()
            e1.synchronize()
            ts[r].append(e0.elapsed_time(e1) * 1e3 / LAYERS)
            seen.add(int(epoch[ROT_SEEN].item()) - 16)
            if i == rounds - 1:
                dg[r] = _digest(torch.cat([C.res.view(torch.uint8).reshape(-1), C.attn_in[: C.S].view(torch.uint8).reshape(-1),
                                           C.ids[: C.S].view(torch.uint8).reshape(-1)]))[:12]  # fmt: skip
    epoch[ROT_WORD] = 0
    out = {}
    for r in rots:
        t = sorted(ts[r])
        out[f"us_r{r}"] = (round(t[len(t) // 2], 2), round(t[0], 2))
    med = [out[f"us_r{r}"][0] for r in rots]
    out["us_layer"] = (round(sorted(med)[len(med) // 2], 2), min(out[f"us_r{r}"][1] for r in rots))
    out["us_rspread"] = (round(max(med) - min(med), 2), rots[med.index(min(med))])
    out["rot_c"] = sorted(seen)
    out["rot_dg_equal"] = len(set(dg.values())) == 1
    out["rot_dg"] = dg[0]
    out["rot_rounds"] = rounds
    return out


def _trace(C, form, li, dump=""):
    """Every stage's stamps of layer ``li`` (trace builds): {region: {stamp: (p50, max) us from the layer's
    first stamp, CTAs}}."""
    from sgl_amd_mono.common.plan import BLOCKS
    from sgl_amd_mono.muse_spark.gfx1250.layout import (
        TRACE_LAYERS,
        TRACE_SLOTS,
        k1_scratch_layout,
        kattn_scratch_layout,
    )
    from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_scratch_layout

    regions = [("k2", C.scratch_k2, C.k2_lay["k2_trace"]), ("k3", C.scratch_k3, k3_scratch_layout()["k3_trace"])]
    if form != "moe":
        regions = [("attn", C.scratch_a, kattn_scratch_layout(C.S, C.ql)["attn_trace"])] + regions
        regions.append(("k1", C.scratch_k1, k1_scratch_layout()["k1_trace"]))
    lay = (LAYER0 + li) % TRACE_LAYERS
    ts = {}
    for name, scr, (off, nb) in regions:
        t = scr[off : off + nb].view(torch.int64).reshape(-1)[: TRACE_LAYERS * BLOCKS * TRACE_SLOTS]
        ts[name] = t.reshape(TRACE_LAYERS, BLOCKS, TRACE_SLOTS)[lay].cpu().double()
    if form != "moe":
        # the K1 stamps of this layer's merged launch are the NEXT layer's (its slot): take them from there
        t = regions[-1][1][regions[-1][2][0] : regions[-1][2][0] + regions[-1][2][1]].view(torch.int64).reshape(-1)
        ts["k1"] = t[: TRACE_LAYERS * BLOCKS * TRACE_SLOTS].reshape(TRACE_LAYERS, BLOCKS, TRACE_SLOTS)[
            (lay + 1) % TRACE_LAYERS].cpu().double()  # fmt: skip
        # the next layer's attention (the transition: this launch's K1 done -> the next layer's first stamps)
        a_off, a_nb = regions[0][2]
        t = C.scratch_a[a_off : a_off + a_nb].view(torch.int64).reshape(-1)[: TRACE_LAYERS * BLOCKS * TRACE_SLOTS]
        ts["attn_next"] = t.reshape(TRACE_LAYERS, BLOCKS, TRACE_SLOTS)[(lay + 1) % TRACE_LAYERS].cpu().double()
    t0 = min(v[:, 0][v[:, 0] > 0].min().item() for v in ts.values() if (v[:, 0] > 0).any())
    if os.environ.get("MUSE_TRACE_DUMP"):
        # raw clocks (100 MHz ticks) a region [CTA, slot] of this layer, for cross-rank timelines
        torch.save({k: v.to(torch.int64) for k, v in ts.items()},
                   f"{os.environ['MUSE_TRACE_DUMP']}{dump and '_' + dump.rstrip('_')}_{form}_{KIND}_r{torch.cuda.current_device()}.pt")  # fmt: skip
    out = {}
    for name, v in ts.items():
        cells = {}
        for i in range(TRACE_SLOTS):
            col = v[:, i]
            col = col[col > 0]
            if col.numel():
                us = (col - t0) / 100.0
                cells[i] = (round(us.median().item(), 1), round(us.max().item(), 1), int(col.numel()))
        out[name] = cells
    return out


def _local_start(rank):
    """The rank's first expert. The router covers EXPERTS // NP experts from it (router_slices: EXPERTS // (W
    R32_LOCAL) slices), so with fewer ranks than TP (MUSE_NPES < TP) a rank's slice is EXPERTS // NP wide, not
    LOCAL_EXPERTS; K3 then computes the first LOCAL_EXPERTS of it (the TP shapes' count). rank * LOCAL_EXPERTS at
    NP == TP."""
    from sgl_amd_mono.muse_spark.gfx1250.config import EXPERTS

    return rank * (EXPERTS // NP)


def _router_cover():
    """On the host, before any launch: every expert's router logits have exactly one producer among the NP ranks'
    slices (with MUSE_RLOCAL every rank routes every expert itself, once). An expert no slice covers is a route wait
    that can only end at its deadline (a guard fail-stop on every rank), so refuse here instead."""
    from sgl_amd_mono.muse_spark.gfx1250.config import EXPERTS
    from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import R32_LOCAL, R32_Q

    if RLOCAL:
        spans = [[(vr * RLOCAL * R32_Q, (vr + 1) * RLOCAL * R32_Q) for vr in range(EXPERTS // (RLOCAL * R32_Q))]]
    else:
        width = EXPERTS // (NP * R32_LOCAL) * R32_LOCAL
        spans = [[(_local_start(r), _local_start(r) + width)] for r in range(NP)]
    for group in spans if RLOCAL else [sum(spans, [])]:
        count = [0] * EXPERTS
        for a, b in group:
            for e in range(a, b):
                assert 0 <= e < EXPERTS, f"router slice {a}..{b} runs past the {EXPERTS} experts (NP={NP}, TP={TP})"
                count[e] += 1
        bad = [e for e, n in enumerate(count) if n != 1]
        assert not bad, (
            f"router slices (NP={NP}, TP={TP}, rlocal={RLOCAL}) cover {len(bad)} experts not exactly once, "
            f"e.g. {bad[:4]} x{[count[e] for e in bad[:4]]}: those route waits could only end at their deadline"
        )


def _picks_cover():
    """On the host, before any launch: no routed slot may lack a running producer. With MUSE_PICKS_HOT each chain
    layer's hot set (the experts its bias lifts) must hold at least TOP_K experts (the top-k stays inside it) and
    every one of them must be computed by a running rank (rank r computes LOCAL_EXPERTS experts from
    ``_local_start(r)``): a picks file must match MUSE_NPES (picks_n1 at npes 1). Without MUSE_PICKS_HOT at NP < TP the
    router picks experts no running rank computes, which a fin that polls every slot (``K3_YD``) waits on until its
    deadline (a guard stop): refused. Every violation exits here, rc != 0, before any allocation or launch."""
    from sgl_amd_mono.muse_spark.gfx1250.config import LOCAL_EXPERTS, TOP_K
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn

    computed = {e for r in range(NP) for e in range(_local_start(r), _local_start(r) + LOCAL_EXPERTS)}
    if PICKS_HOT:
        for li in range(LAYERS):
            hot = _hot_experts(li)
            out = [e for e in hot if e not in computed]
            if len(hot) < TOP_K or out:
                raise SystemExit(
                    f"PICKS_COVER FAIL {PICKS_HOT} chain layer {li}: {len(hot)} hot experts (need >= {TOP_K}), "
                    f"{len(out)} not computed at npes {NP} (e.g. {out[:4]}): refusing before any launch"
                )
    elif NP < TP and getattr(ffn, "K3_YD", False) and not _yd_local_routing():
        raise SystemExit(f"PICKS_COVER FAIL npes {NP} < TP {TP} with K3_YD and no MUSE_PICKS_HOT: refusing before any launch")


def _yd_local_routing():
    """K3_YD at NP < TP without MUSE_PICKS_HOT (a one-GPU smoke of a K3_YD build): the router bias lifts (+1, above any
    sigmoid score) exactly the experts the running ranks compute, so every pick has a running producer and K3_YD's fin
    (which polls every slot's y row) never waits on a rank that does not run. The synthetic routing stays random within
    that set; MUSE_YD_LOCAL=0 turns it off (the precondition then refuses)."""
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn

    return (
        not PICKS_HOT
        and NP < TP
        and getattr(ffn, "K3_YD", False)
        and os.environ.get("MUSE_YD_LOCAL", "1") == "1"
    )


def _knob_echo(rank):
    """Rank 0's echo of the knobs the run actually read (kab.sh checks each against the arm's env)."""
    if rank != 0:
        return
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn

    print(
        f"KNOBS npes={NP} kind={KINDS or KIND} picks_hot={PICKS_HOT or '-'} k3_yd={int(getattr(ffn, 'K3_YD', False))} "
        f"k3_ydbm={int(getattr(ffn, 'K3_YDBM', False))} k3_ydiw={int(getattr(ffn, 'K3_YDIW', False))} "
        f"yd_local={int(_yd_local_routing())} trace={int(TRACE)} b1={int(B1) + int(B1H)}",
        flush=True,
    )


def _worker_body(rank, which, S, ctx, q, form="layer"):
    import torch.distributed as dist

    from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import K3_WAVE

    dev = torch.device("cuda", int(os.environ.get("MUSE_LOCAL_RANK", rank)))  # (tpn_dist.py: the node-local GPU)
    _router_cover()  # every rank alike, before any allocation or launch
    _picks_cover()  # (the same: a routed slot without a running producer refuses here)
    _knob_echo(rank)
    ql = 8
    pshard = os.environ.get("MUSE_PSHARD", "1") == "1" and not FOLD  # the pooler row-sharded (npes 4 and 8)
    assert not (FP8R and pshard), "SGLANG_AMD_MONO_MUSE_FP8R: the replicated pooler (MUSE_PSHARD=0)"
    deadline = float(os.environ.get("MUSE_DEADLINE_S", "5"))
    KEEP_CKPT[0] = which == "judgem"
    t0 = time.time()
    C = Chain(rank, dev, S, ql, ctx, clone_experts=which == "bench")
    if BUDDY:
        assert which == "bench" and form == "layer", "MUSE_BUDDY: the layer bench only"
        _load_buddy(C)
    K = {n: _Fast(f) for n, f in _kernels(S, ql, pshard, form).items()}
    from sgl_amd_mono.muse_spark.gfx1250.device import PEER_GAP

    res = {"rank": rank, "form": form, "kind": KINDS or KIND, "plan_in": PLAN_IN, "ctx": ctx, "pshard": pshard, "k3_wave": K3_WAVE, "peer_gap": PEER_GAP, "sent_o": SENT_O, "rlocal": RLOCAL, "rskip": RSKIP, "rw_early": RW_EARLY, "pfirst": PFIRST, "og_skew": OG_SKEW, "bfree": BFREE, "fold": FOLD, "og_tag": OG_TAG, "msplit": MSPLIT, "hm": HM_ROWS, "b1": int(B1) + int(B1H), "deadline_s": deadline,
           "setup_s": round(time.time() - t0, 1)}  # fmt: skip
    if HC_NO_QG:
        res["hc_unchecked"] = ["q", "g"]  # (HC) declared: not outputs of the merged layers
    stream = torch.cuda.current_stream()
    epoch = _epoch(dev, deadline)
    try:
        if which == "chain" and form == "moe":
            outs = []
            for _ in range(2):  # the second step's tags differ from the first's
                torch.cuda.synchronize()
                dist.barrier()
                _chain(K, C, epoch, stream, False, pshard, form=form)
                torch.cuda.synchronize()
                outs.append(_outs(C))
            res["errs"] = _errs(epoch)
            a, b = outs
            res["routing_equal"] = bool((a["ids"] == b["ids"]).all())
            names = ("res", "scores", "xin", "attn_in")
            res["checks"] = {n: _diff(b[n], a[n], 0.0) for n in names}
            from test_muse_spark_k2_gfx1250 import _xq_ref

            off = C.k2_lay["k2_xinq"][0]
            want = _xq_ref(C.xin[:S]).contiguous().view(torch.uint8).reshape(-1)
            got_q = C.scratch_k2[off : off + want.numel()]
            res["xinq_equal"] = bool((got_q == want).all())
            res["same_on_ranks"] = _same_on_every_rank(b)
        elif which == "chain" and form == "loop":
            outs = {}
            # with MUSE_KINDS (LAYERS >= 5): also the split merged chain and the mixed one (merged -> loop -> merged)
            forms = ("loopref", "loop") + (("split", "mixed") if KINDS and LAYERS >= 5 else ()) + (
                ("sloop",) if KINDS and SLOOP else ())  # fmt: skip
            for f in forms:
                for _ in range(2):  # the second step's tags differ from the first's
                    torch.cuda.synchronize()
                    dist.barrier()
                    _chain(K, C, epoch, stream, True, pshard, form=f)
                torch.cuda.synchronize()
                outs[f] = _outs(C)
            res["errs"] = _errs(epoch)
            a, b = outs["loopref"], outs["loop"]
            res["routing_equal"] = all(bool((a["ids"] == outs[f]["ids"]).all()) for f in forms[1:])
            res["checks"] = {n: _diff(b[n], a[n], 0.0) for n in a if n not in _unchecked(form)}
            for f in forms[2:]:
                res["checks"].update({f"{f}_{n}": _diff(outs[f][n], a[n], 0.0) for n in a if n not in _unchecked(form)})
            res["same_on_ranks"] = _same_on_every_rank(b)
        elif which == "chain":
            outs = {}
            for merged in (False, True):
                for _ in range(2):  # the second step's tags differ from the first's
                    torch.cuda.synchronize()
                    dist.barrier()
                    _chain(K, C, epoch, stream, merged, pshard)
                torch.cuda.synchronize()
                outs[merged] = _outs(C)
            res["errs"] = _errs(epoch)
            a, b = outs[False], outs[True]
            res["routing_equal"] = bool((a["ids"] == b["ids"]).all())
            res["checks"] = {n: _diff(b[n], a[n], 1 / 128) for n in a if n not in _unchecked(form)}
            res["same_on_ranks"] = _same_on_every_rank(b)
            if B1:
                # (b = the cut chain) against the merged one, bit for bit (the same arithmetic in other launches)
                for _ in range(2):
                    torch.cuda.synchronize()
                    dist.barrier()
                    _chain(K, C, epoch, stream, True, pshard, form="layerref")
                torch.cuda.synchronize()
                c = _outs(C)
                res["errs"] = _errs(epoch)
                res["routing_equal"] = res["routing_equal"] and bool((c["ids"] == b["ids"]).all())
                res["checks"].update({f"b1_{n}": _diff(b[n], c[n], 0.0) for n in b if n != "ids"})
        elif which == "judge":
            res.update(_judge(K, C, epoch, stream, pshard))
        elif which == "judgem":
            res.update(_judge_moe(K, C, epoch, stream, pshard))
        elif which == "judgeq":
            res.update(_judge_qkv(K, C, epoch, stream, pshard))
        elif which == "bench":
            res.update(_bench(K, C, epoch, form, pshard))
            # the chain's last layer's picks (each row's sorted ids): arms on the same seeds route alike unless their logits
            # differ at a near tie (a work confound for an A/B of numerics forms; MUSE_PICKS_ROW0 forces them)
            res["ids_last"] = ";".join(",".join(str(int(e)) for e in sorted(r)) for r in C.ids[:S].tolist())
            try:
                res["leaf_checks"] = _leaf_check(C, rank)  # (K3_LEAF = 3) the last K3's leaf words, bit for bit
            except Exception as ex:
                print(f"LEAFCHK error {type(ex).__name__}: {ex}", flush=True)
            if PICKS_HOT:  # the last layer's picks as routed: distinct experts, the busiest rank's
                from sgl_amd_mono.muse_spark.gfx1250.config import EXPERTS

                u = sorted(set(int(e) for e in C.ids[:S].reshape(-1).tolist()))
                res["hot_routed"] = [len(u), max(sum(1 for e in u if e * NP // EXPERTS == r) for r in range(NP))]
                if rank == 0:
                    print(f"PICKS_HOT routed (last layer): distinct, busiest rank's {res['hot_routed']}", flush=True)
        elif which in ("graph", "stress"):
            reps = 1
            if which == "stress":
                reps = max(1, int(os.environ.get("MUSE_STRESS_REPS", "20")))  # chain passes a replay
            # warm up eagerly (the tags move on), then capture
            for _ in range(2):
                torch.cuda.synchronize()
                dist.barrier()
                _chain(K, C, epoch, stream, True, pshard, form=form)
            torch.cuda.synchronize()
            dist.barrier()
            gr = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                with torch.cuda.graph(gr, stream=s):
                    _chain(K, C, epoch, s, True, pshard, reps, form=form)
            torch.cuda.synchronize()
            # (the capture ran nothing; the epoch keeps its count)
            n_rep = 1
            if which == "stress":
                calls = int(os.environ.get("MUSE_STRESS_CALLS", "100000"))
                n_rep = -(-calls // (reps * LAYERS))
            rounds_bad = {}
            if which == "graph":
                # MUSE_GRAPH_ROUNDS=R (default 0): R rounds before the check below, each a replay on other inputs,
                # then a replay on round k's inputs checked against an eager pass of them (bit for bit): every
                # checked replay reuses the mailbox slots a replay on different values wrote one pass before (a
                # stale read of the same layer's slot shows as a difference)
                for k in range(int(os.environ.get("MUSE_GRAPH_ROUNDS", "0"))):
                    _new_inputs(C, 5000 + k)
                    torch.cuda.synchronize()
                    dist.barrier()
                    gr.replay()
                    _new_inputs(C, 7000 + k)
                    torch.cuda.synchronize()
                    dist.barrier()
                    gr.replay()
                    torch.cuda.synchronize()
                    got_k = _outs(C)
                    dist.barrier()
                    _chain(K, C, epoch, stream, True, pshard, form=form)
                    torch.cuda.synchronize()
                    ref_k = _outs(C)
                    for n in ref_k:
                        if n not in _unchecked(form):
                            rounds_bad[f"round{k}_{n}"] = _diff(got_k[n], ref_k[n], 0.0)
                    if not torch.equal(got_k["ids"], ref_k["ids"]):
                        rounds_bad[f"round{k}_ids"] = (1.0, 0.0, False)
                res["graph_rounds"] = int(os.environ.get("MUSE_GRAPH_ROUNDS", "0"))
            _new_inputs(C, 1234)
            each = which == "stress" and STRESS_EACH
            if each:
                # every replay's outputs against one eager pass of the same inputs, bit for bit (a sporadic stale
                # read shows in the replay it happens in; every call of a replay reads data its predecessor rewrote)
                torch.cuda.synchronize()
                dist.barrier()
                _chain(K, C, epoch, stream, True, pshard, reps, form=form)
                torch.cuda.synchronize()
                ref_each = _outs(C)
                res["each_bad"], res["each_first_bad"] = 0, -1
            torch.cuda.synchronize()
            dist.barrier()
            t1 = time.time()
            # MUSE_SKEW_MS > 0: every replay from an idle GPU, each rank after its own random delay (0 .. that many ms), as
            # the first verify of a served request starts on two nodes (use MUSE_STRESS_REPS=1)
            skew, delay = float(os.environ.get("MUSE_SKEW_MS", "0")), __import__("random").Random(91 + rank)
            for i in range(n_rep):
                if skew:
                    torch.cuda.synchronize()
                    time.sleep(delay.random() * skew / 1000)
                gr.replay()
                if each:
                    got_i = _outs(C)
                    bad = [n for n in ref_each if not torch.equal(got_i[n], ref_each[n])]
                    if bad:
                        res["each_bad"] += 1
                        if res["each_first_bad"] < 0:
                            res["each_first_bad"], res["each_bad_names"] = i, bad
                if i % 200 == 199:
                    torch.cuda.synchronize()
                    e = _errs(epoch)
                    if any(e):
                        res["fail_at_replay"] = i
                        break
            torch.cuda.synchronize()
            res["replays"] = n_rep
            res["layer_calls"] = n_rep * reps * LAYERS
            res["replay_s"] = round(time.time() - t1, 2)
            got = _outs(C)
            # the same new inputs eagerly (the caches' step rows are rewritten with the same values)
            dist.barrier()
            _chain(K, C, epoch, stream, True, pshard, form=form)
            torch.cuda.synchronize()
            ref = _outs(C)
            res["errs"] = _errs(epoch)
            unused = _unchecked(form)  # (the MoE form runs no K1; HC writes no q / o_gate rows)
            res["checks"] = {n: _diff(got[n], ref[n], 0.0) for n in ref if n not in unused}
            res["checks"].update(rounds_bad)
            try:
                res["checks"].update(_leaf_check(C, rank))  # (K3_LEAF = 3) the last K3's leaf words, bit for bit
            except Exception as ex:  # (the check's own failure: reported, the run's other checks kept)
                print(f"LEAFCHK error {type(ex).__name__}: {ex}", flush=True)
                res["checks"]["leaf_check_error"] = (float("nan"), 0.0, False)
            res["routing_equal"] = bool((got["ids"] == ref["ids"]).all())
            res["finite"] = bool(torch.isfinite(got["res"]).all())
            res["same_on_ranks"] = _same_on_every_rank(got)
            if which == "stress":
                res["us_per_layer_call"] = round(res["replay_s"] * 1e6 / res["layer_calls"], 2)
        if DIGESTS:
            res["digest"] = dict(DIGESTS)
        q.put(res)
    finally:
        C.close()


def _worker(rank, which, S, ctx, port, q, form="layer"):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=NP)
    try:
        _worker_body(rank, which, S, ctx, q, form)
    except Exception as ex:  # report, do not hang the others' queue reads
        import traceback

        q.put({"rank": rank, "error": f"{ex}\n{traceback.format_exc()}"})
    finally:
        from sgl_amd_mono.common import peer

        if peer._LIVE:  # fabric peer memory: no rank frees what a peer still maps
            peer.release_fabric(dist.group.WORLD)
        dist.destroy_process_group()


def run(which, S=8, ctx=32768, form="layer"):
    import torch.multiprocessing as mp

    ctx_ = mp.get_context("spawn")
    q = ctx_.Queue()
    port = 29500 + (os.getpid() % 2000)
    procs = [ctx_.Process(target=_worker, args=(r, which, S, ctx, port, q, form)) for r in range(NP)]
    for p in procs:
        p.start()
    res = [q.get(timeout=3000) for _ in range(NP)]
    for p in procs:
        p.join(timeout=120)
    return sorted(res, key=lambda d: d["rank"])


def _assert_ok(res, exact=False):
    for d in res:
        assert "error" not in d, d.get("error")
        if "bench_errs" in d:
            assert not any(d["bench_errs"]), f"rank {d['rank']}: a wait failed {d['bench_errs']}"
            continue
        assert not any(d["errs"]), f"rank {d['rank']}: a wait failed {d['errs']}"
        assert d["routing_equal"], f"rank {d['rank']}: the routing differs"
        assert "fail_at_replay" not in d, d
        assert d.get("finite", True), f"rank {d['rank']}: NaN / inf"
        assert d.get("xinq_equal", True), f"rank {d['rank']}: K2's MX FP8 blocks differ from K3's quantization"
        assert all(d["same_on_ranks"].values()), f"rank {d['rank']}: ranks differ {d['same_on_ranks']}"
        for n, (err, ex, ok) in d["checks"].items():
            assert ok and (not exact or ex == 1.0), f"rank {d['rank']} {n}: max err {err}, exact {ex:.2%}"


tp_gpus = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.device_count() >= NP), reason=f"needs {NP} GPUs"
)


@tp_gpus
@pytest.mark.parametrize("S", [8, 16])
def test_merged_chain_matches_the_four_launches(S):
    _assert_ok(run("chain", S))


@tp_gpus
def test_graph_replay_on_new_inputs_equals_eager():
    _assert_ok(run("graph", 8), exact=True)


@tp_gpus
@pytest.mark.parametrize("S", [8, 16])
def test_moe_chain_is_deterministic_and_hands_off_k2_blocks(S):
    _assert_ok(run("chain", S, form="moe"), exact=True)


@tp_gpus
@pytest.mark.parametrize("S", [8, 16])
def test_moe_graph_replay_on_new_inputs_equals_eager(S):
    _assert_ok(run("graph", S, form="moe"), exact=True)


@tp_gpus
@pytest.mark.parametrize("S", [8, 16])
def test_loop_matches_the_merged_launches(S):
    _assert_ok(run("chain", S, form="loop"), exact=True)


@tp_gpus
def test_loop_graph_replay_on_new_inputs_equals_eager():
    _assert_ok(run("graph", 8, form="loop"), exact=True)


def report(res):
    for d in res:
        if "error" in d:
            print(f"rank {d['rank']}: ERROR {d['error']}")
            continue
        cells = " ".join(
            f"{n}:{'ok' if ok else 'BAD'}({ex:.0%},{err:.2g})" for n, (err, ex, ok) in d.get("checks", {}).items()
        )
        extra = {k: v for k, v in d.items() if k not in ("checks", "rank", "error", "trace", "judge_cells", "judge_vr", "judge_vr1",
                                                         "judgem", "judgem_cells", "judgeq", "judgeq_cells")}  # fmt: skip
        print(f"rank {d['rank']}: {extra} | {cells}")
        if "judge" in d:  # one line a rank for the arms' comparison, then every (seed, layer) cell
            import json

            print(f"JUDGE rank {d['rank']} {d['in_digest']} {json.dumps(d['judge'])}")
            for k in ("judge_vr", "judge_vr1"):
                if k in d:
                    print(f"{k.upper()} rank {d['rank']} {d['in_digest']} {json.dumps(d[k])}")
            for c in d["judge_cells"]:
                print(f"   JCELL {json.dumps(c)}")
        if "judgem" in d:  # (``judgem``) one summary line a rank, then every (seed, layer) cell
            import json

            print(f"JUDGEM rank {d['rank']} {d['in_digest']} {json.dumps(d['judgem'])}")
            for c in d["judgem_cells"]:
                print(f"   JMCELL {json.dumps(c)}")
        if "judgeq" in d:  # (``judgeq``) one summary line a rank, then every (seed, layer) cell
            import json

            print(f"JUDGEQ rank {d['rank']} {d['in_digest']} {json.dumps(d['judgeq'])}")
            for c in d["judgeq_cells"]:
                print(f"   JQCELL {json.dumps(c)}")
        for name, st in d.get("trace", {}).items():
            print(f"   {name}: " + " ".join(f"s{i}={p}/{m}({n})" for i, (p, m, n) in st.items()))


if __name__ == "__main__":
    form = sys.argv[1] if len(sys.argv) > 1 else "layer"
    which = sys.argv[2] if len(sys.argv) > 2 else "chain"
    S = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    ctx = int(sys.argv[4]) if len(sys.argv) > 4 else 32768
    res = run(which, S, ctx, form)
    report(res)
    _assert_ok(res, exact=which != "chain" or form in ("moe", "loop"))
    print("PASS")
