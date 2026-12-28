# SPDX-License-Identifier: Apache-2.0
"""One rank's Muse Spark launches on gfx1250.

A decoder layer with MXFP4 experts runs as K1 (``stages/pre_attn``: the fused
projection, the q / k norms and query scale, RoPE, the fp8 cache write), K-attn
(``stages/attention``: the verify attention over the cache), K2
(``stages/post_attn``: o-norm-gate, o_proj with the attention all-reduce, the
attention boundary, router / pooler, top-8, the pre-expert norm) and K3
(``stages/ffn``: the experts, finalize with the EP all-reduce, the sharded
unpooler, the FFN boundary). The bf16-expert layers (0 and 61) run K1, K-attn and
K2, then their bf16 experts (``tpx_bf16`` under TP experts) and SGLang's fused
unpooler + FFN boundary (SGLANG_AMD_MONO_MUSE_BF16_K2=0: SGLang's own decoder
layer, as the stage-0 plugin did). A launch takes ``(stream, attn_input)``,
the fp32 residual stream (updated in place) and the layer's bf16 attention input,
and hands on the next pair.

Everything but the caches is allocated at construction, before SGLang sizes the
KV cache. The caches, the SWA slot table and the attention backend are bound at
the first forward (``bind``). Word 0 of the epoch buffer is the step: the host
moves it on after a step's last launch, which keeps a layer's mailbox tags
distinct from the same layer's one step earlier; words 1-5 are the guard block.
"""

from __future__ import annotations

import logging
import os
import struct
from pathlib import Path

import torch

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import XNACK_CODEGEN
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.common.precompile import compile_only
from sgl_amd_mono.muse_spark import TP
from sgl_amd_mono.muse_spark.gfx1250.config import (
    FP8R,
    HEAD_DIM,
    HIDDEN,
    INTER,
    K1W,
    KV_K,
    LAYER_SLOTS,
    LOCAL_KV_HEADS,
    LOCAL_Q_HEADS,
    MAX_TOKENS,
    MOE_HIDDEN,
    PAGE,
    Q_K,
    TOP_K,
    WINDOW,
)
from sgl_amd_mono.muse_spark.gfx1250.layout import (
    K_PER_WAVE,
    TRACE_LAYERS,
    TRACE_SLOTS,
    k1_scratch_layout,
    kattn_scratch_layout,
    scratch_bytes,
)

# The SGLang names the runner reads, by file under the sglang package;
# test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/layers/attention/aiter_backend.py": (
        "AiterAttnBackend",
        "page_size",
        "kv_cache_dtype",
        "use_triton_unified_attention",
        "use_sliding_window_kv_pool",
        "token_to_kv_pool",
        "forward_metadata",
        "swa_page_table",
        "kv_indices",
        "k_scale",
        "v_scale",
    ),
    "srt/runtime_context.py": ("get_parallel",),
    "kernels/ops/gemm/unpool_gemm_norm_residual.py": ("unpool_gemm_norm_residual",),
    "srt/distributed/parallel_state.py": ("get_tp_group",),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_reduce",),
    "srt/mem_cache/swa_memory_pool.py": (
        "SWAKVPool",
        "layers_mapping",
        "get_kv_buffer",
        "full_to_swa_index_mapping",
    ),
    "srt/rocm_muse_spark/model.py": (
        "forward(attn_input)",
        "forward(ffn_boundary)",
        "forward(pre_norm_dtype)",
        "self_attn",
        "attn",
        "mlp",
        "local_expert_start",
        "router",  # (FOLD_KINDS) the router Parameter the fold's router part follows (``FoldRouterSync.track``)
        # the "moe" cover's attention (``_stock_attention``)
        "_USE_FUSED_QK_NORM",
        "qkv_proj",
        "q_size",
        "kv_size",
        "qk_norm_rope",
    ),
    # (BUDDY, FOLD_KINDS) the post-placement callbacks: the buddy copies' refresh (``BuddySync``) and the fold's
    # router part recomposed after a layer's renumbering
    "srt/rocm_muse_spark/expert_placement.py": ("register_post_placement",),
    "srt/rocm_muse_spark/attention_kv_write.py": (
        "FUSED_QKV_CACHE",
        "QK_ROPE_CACHE",
        "qkv_proj_norm_rope_kv_write",
        "qk_norm_rope_kv_write",
    ),
    "srt/layers/radix_attention.py": ("sliding_window_size", "layer_id", "scaling"),
    "srt/model_executor/forward_batch_info.py": (
        "out_cache_loc",
        "seq_lens",
        "forward_mode",
    ),
    # ForwardMode and CaptureHiddenMode, in forward_batch_info.py before forward_mode.py
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_target_verify",
    ),
}

FP8_CACHE = torch.float8_e4m3fn
PAGE5 = 64  # keys a page of the bf16 vectorized_5d caches (``MuseMonoRunner.kv5d``)
# SGLANG_AMD_MONO_MUSE_KERNELS=0: every layer on SGLang's modules (the stage-0 plugin)
USE_KERNELS = os.environ.get("SGLANG_AMD_MONO_MUSE_KERNELS", "1") == "1"
# an MXFP4 layer's attention, K2, K3 and the next layer's K1 as one launch (the
# default); SGLANG_AMD_MONO_MUSE_LAYER=0: the four launches
USE_LAYER = os.environ.get("SGLANG_AMD_MONO_MUSE_LAYER", "1") == "1"
# contiguous MXFP4 layers (1..60) in one persistent multi-layer launch for plain decode (q_len == 1);
# SGLANG_AMD_MONO_MUSE_LOOP=0: fall back to one launch per layer
USE_LOOP = os.environ.get("SGLANG_AMD_MONO_MUSE_LOOP", "1") == "1"
# SGLANG_AMD_MONO_MUSE_LOOP_VERIFY=1 (opt-in, default 0): the loop in DFLASH verify too (q_len 8, the general build
# for its layers, not the split sliding / full ones): spec.py ends each segment at a DFlash aux-capture layer (the
# stream is copied to aux after it); the layers outside a segment of >= 2 stay merged launches
LOOP_VERIFY = os.environ.get("SGLANG_AMD_MONO_MUSE_LOOP_VERIFY", "0") == "1"
# SGLANG_AMD_MONO_MUSE_LOOP_SPLIT=1 (opt-in, default 0): DFLASH verify's runs of sliding layers (q_len 8, at most 7
# requests: the split builds) as one loop launch each on the split sliding build's attention
# (``LayerLoopBuild.kind`` "sliding"); the full layers stay merged launches. With LOOP_VERIFY=1 too, the steps of
# more than 7 requests take the general loop as LOOP_VERIFY alone does
LOOP_SPLIT = os.environ.get("SGLANG_AMD_MONO_MUSE_LOOP_SPLIT", "0") == "1"
# SGLANG_AMD_MONO_MUSE_AUX_FOLD=1 (opt-in, default 0): DFLASH verify's merged launches store the aux capture in their
# FFN boundary (``LayerBuild.aux_ld``, ``ffn.store_aux``: the bits of the copy) instead of a copy after the launch;
# a capture layer's merged verify launch takes the aux build (``set_aux``), the slot address in its ``arg_pad``; the
# other layers keep their builds
AUX_FOLD = os.environ.get("SGLANG_AMD_MONO_MUSE_AUX_FOLD", "0") == "1"
# SGLANG_AMD_MONO_MUSE_ONEOBJ=1 (opt-in, default 0; with AUX_FOLD; bit-identical): every MXFP4 layer's merged verify
# launch takes the aux build, ``arg_pad`` 0 off the capture layers (``ffn.store_aux`` stores at a nonzero slot only),
# so a verify step runs one build a kind (no aux / non-aux alternation). Not with FOLD_KINDS (a fold build's arg_pad
# holds its fold weights)
ONEOBJ = AUX_FOLD and os.environ.get("SGLANG_AMD_MONO_MUSE_ONEOBJ", "0") == "1"
# SGLANG_AMD_MONO_MUSE_SKIP=1: a timing diagnostic, the MXFP4 layers skipped (garbage
# output): the step's cost outside the kernel layers
SKIP_LAYERS = os.environ.get("SGLANG_AMD_MONO_MUSE_SKIP", "0") == "1"
# SGLANG_AMD_MONO_MUSE_TRACE=<dir>: the kernels stamp their stages (``device.stamp``, a slot
# set a layer) and a thread snapshots the stamps to <dir>/rank<r>.pt every few seconds
# (``test/kernels/report_muse_spark_trace.py``). A diagnostic: the stamps cost a little.
TRACE_DIR = os.environ.get("SGLANG_AMD_MONO_MUSE_TRACE", "")
# SGLANG_AMD_MONO_MUSE_CREC=1 (observe-only): the merged layer records its launches' dispatch rotation c (device.CREC)
# and the runner logs per rank the c sets of sampled steps ("[muse c-record]", _start_crec_thread)
CREC = os.environ.get("SGLANG_AMD_MONO_MUSE_CREC", "0") == "1"
# TP experts (every rank working its slices of every expert) are not built on gfx1250: the slices would be a copy
# of every layer's experts. The experts are read in place, expert-parallel.
TPX = False
# the merged launch's next K1 folds the FFN boundary's norms itself (no wait on the boundary's x)
DEFER_K1 = os.environ.get("SGLANG_AMD_MONO_MUSE_DEFER_K1", "0") == "1"
# K2 hands K3 the expert input pre-quantized, staged once a CTA (S <= 16); =0 restages a tile's columns
XQ_PRE = os.environ.get("SGLANG_AMD_MONO_MUSE_XQ_PRE", "1") == "1"
# K3's ug items past the first from a launch-wide queue (with XQ_PRE)
UG_DYN = os.environ.get("SGLANG_AMD_MONO_MUSE_UG_DYN", "1") == "1"
# the pooler sharded by rows over the 8 ranks (Kimi-K3's latent projection): 8.4 MB a layer a rank instead of 67;
# the partial pooled rows go to every rank (=0: the replicated pooler)
PSHARD = os.environ.get("SGLANG_AMD_MONO_MUSE_PSHARD", "1") == "1"
# the TP sizes K2's sharded pooler is built for (``layer.LayerBuild.pshard``); other TP sizes read the whole pooler
PSHARD_NPES = (4, 8)
# K3's ring buddy (opt-in, EP4 and EP8): rank r also holds rank r - 1's whole MXFP4 experts (the same aiter A8W4
# layout, ~1.6 GiB a layer at EP4, half that at EP8), copied once at build from the ring neighbour; SGLang then sizes
# the KV cache around them
BUDDY = os.environ.get("SGLANG_AMD_MONO_MUSE_K3_BUDDY", "0") == "1"
# (test hook, default off) after each post-placement refresh of the buddy copies, the byte-exact check of that layer's
# copies against rank r - 1's live experts (``BuddySync``): logs "BUDDY_SYNC OK layers=<n> moved=<m>" or raises
BUDDY_CHECK = os.environ.get("SGLANG_AMD_MONO_MUSE_K3_BUDDY_CHECK", "0") == "1"
# K2's router options (K2Build / LayerBuild / LayerLoopBuild), widths of 16 rows or fewer:
#   SGLANG_AMD_MONO_MUSE_K2_RLOCAL (0, 16 or 32): every rank computes every expert's router logits, on this many
#     router CTAs a K part (0: each rank its own experts' logits, exchanged);
#   SGLANG_AMD_MONO_MUSE_K2_RSKIP (default 1 at every TP size; bit-identical): CTAs without a router job skip the
#     router weight loads;
#   SGLANG_AMD_MONO_MUSE_K2_RW_EARLY (default 1 at every TP size; bit-identical to 0): the router weights' loads
#     issued before the x wait.
#   (config.FP8R sets 32: the replicated W8A16 pooler leaves no K2 round)
K2_RLOCAL = 32 if FP8R else int(os.environ.get("SGLANG_AMD_MONO_MUSE_K2_RLOCAL", "0"))
K2_RSKIP = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_RSKIP", "1") == "1"
K2_RW_EARLY = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_RW_EARLY", "1") == "1"
assert K2_RLOCAL in (0, 16, 32), K2_RLOCAL


def k2_router_opts(rows: int) -> dict:
    """K2's router build options at ``rows`` (K2Build.rlocal needs 16 rows or fewer)."""
    return {"rlocal": K2_RLOCAL if rows <= 16 else 0, "rskip": K2_RSKIP, "rw_early": K2_RW_EARLY}


# The merged launch's attention -> K2 o hand-off (LayerBuild / LayerLoopBuild; both halves of the launch from these):
#   SGLANG_AMD_MONO_MUSE_OG_TAG (default 1): the merge writes its og words as tagged pairs that K2 polls
#     (bit-identical);
#   SGLANG_AMD_MONO_MUSE_MSPLIT (1, 2 or 4; default 2): merge jobs a row tile, K2 polls that many o flags a tile
#     (bit-identical);
#   SGLANG_AMD_MONO_MUSE_OG_SKEW (default 1; bit-identical): K2's og rows at a 16 B-skewed LDS token pitch.
# (The same defaults at every TP size: TP8's merged builds hold them at 255 VGPRs, no spill; its loop: ``LOOP_LEAN``.)
OG_TAG = os.environ.get("SGLANG_AMD_MONO_MUSE_OG_TAG", "1") == "1"
MSPLIT = int(os.environ.get("SGLANG_AMD_MONO_MUSE_MSPLIT", "2"))
OG_SKEW = os.environ.get("SGLANG_AMD_MONO_MUSE_OG_SKEW", "1") == "1"
# SGLANG_AMD_MONO_MUSE_K2_BFREE (default 1; bit-identical; merged builds with pshard only): K2's boundary CTAs take no
# router / pooler job (their tiles spread over the other CTAs)
K2_BFREE = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_BFREE", "1") == "1"
assert MSPLIT in (1, 2, 4), MSPLIT
# SGLANG_AMD_MONO_L0_TABLE (default 0; bit-identical): the first kernel layer's _embed_norm + standalone K1 as one
# table-front launch (k1_table.build_k1t) over per-token tables the served K1 builds at bind (+~1.9 GB a rank)
L0_TABLE = os.environ.get("SGLANG_AMD_MONO_L0_TABLE", "0") == "1"
L0_TABLE_MARGIN = 8 << 30  # device memory the table build leaves free (the graphs' pool is allocated after it)


def merged_handoff_opts() -> dict:
    """The merged launch's o hand-off build options (LayerBuild / LayerLoopBuild only: K2Build's og_tag / msplit /
    og_skew are set by the merged builds)."""
    return {"og_tag": OG_TAG, "msplit": MSPLIT, "og_skew": OG_SKEW}


# The layer loop (LayerLoopBuild) from TP 8 fills its 256 VGPRs with no headroom: rskip + bfree (4 VGPRs spilled),
# og_tag + msplit 2 (1 spilled) or K3_PFX 2's order (1 spilled) alone push it to scratch (FlyDSL 0.5.0, 8 rows, q_len 1
# and 8), so its builds there take rw_early and og_skew only and K3's plain order (``LayerLoopBuild.pfx`` False: 0
# spilled). The merged layer builds keep every option (255 VGPRs, no spill).
LOOP_LEAN = TP >= 8


def loop_opts(rows: int, pshard: bool) -> dict:
    """K2's router and o hand-off options and K3's order of a layer-loop build (``LOOP_LEAN``: the ones its registers
    hold)."""
    opts = {**k2_router_opts(rows), **merged_handoff_opts(), "bfree": K2_BFREE and pshard}
    if LOOP_LEAN:
        opts.update(rskip=False, bfree=False, og_tag=False, msplit=1, pfx=False)
    return opts


# What a covered layer runs on the kernels (a staged rollout):
#   "layer" (default): the attention front (K1), the attention, K2 and K3, merged into one launch a layer;
#   "moe": SGLang's attention front and attention (MuseSpark1xAttention.forward up to the o norm-gate), then the K2
#          and K3 launches (the o norm-gate and o_proj with the attention all-reduce through the FFN boundary).
COVER = os.environ.get("SGLANG_AMD_MONO_MUSE_COVER", "layer")
assert COVER in ("layer", "moe"), COVER


def _layer_set(spec: str, n: int) -> frozenset:
    """``"a-b,c"`` -> {a..b, c} (inclusive ranges); empty: every layer of ``n``."""
    if not spec.strip():
        return frozenset(range(n))
    out = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return frozenset(i for i in out if 0 <= i < n)


# SGLANG_AMD_MONO_MUSE_LAYERS="a-b,c": the layers that take the kernels (default: every layer); the others run SGLang's
# own decoder layer inside the routed step (the merged launch then leaves out the next layer's K1)
LAYERS = os.environ.get("SGLANG_AMD_MONO_MUSE_LAYERS", "")
# the bf16-expert layers (0 and 61) on K1 / the attention / K2, then SGLang's bf16 experts and FFN boundary
# (=0: SGLang's whole layer)
BF16_K2 = os.environ.get("SGLANG_AMD_MONO_MUSE_BF16_K2", "1") == "1"
# the bf16-expert layers (0 and 61) as a full merged mono launch (attention + K2 + bf16 K3 + next K1) for S <= 16
BF16_MONO = os.environ.get("SGLANG_AMD_MONO_MUSE_BF16_MONO", "1") == "1"
# (12-25) SGLANG_AMD_MONO_MUSE_K3_BUDDY_BF16=1 (with K3_BUDDY and BF16_MONO; default 0): the bf16-expert layers
# (0 and 61) take ring-buddy copies too (+6.4 GB a GPU at TP8: 2 layers x 32 experts x 100.7 MB). Off: the buddy covers
# the MXFP4 layers only, as c1_opt serves it.
BUDDY_BF16 = BF16_MONO and os.environ.get("SGLANG_AMD_MONO_MUSE_K3_BUDDY_BF16", "0") == "1"
# with BF16_K2 and TP experts, the bf16-expert layers' slices as FP8 with power-of-two group scales (a numerics
# change; =0: bf16 slices)
# gfx1250: off (TP-expert FP8 slices are copies and a numerics change)
BF16_FP8 = False


def _ptr(t: torch.Tensor) -> int:
    return t.data_ptr()


def _sums4(ts: list) -> torch.Tensor:
    """A layer's buddy byte sums as 4 int64 (w13, s13, w2, s2; a bf16-expert layer's 2 tensors padded with zeros)."""
    v = [t.sum(dtype=torch.int64) for t in ts]
    return torch.stack(v + [torch.zeros((), dtype=torch.int64, device=ts[0].device)] * (4 - len(v)))


def no_capture(what: str) -> None:
    """Raise inside a CUDA graph capture: builds, binds and allocations run eagerly."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"Muse Spark monokernels: {what} inside a graph capture")


def _require_no_xnack_replay() -> None:
    """Fail at startup unless page faults are never replayed: the amdgpu driver with retry off (noretry 1) and
    HSA_XNACK unset or 0. The FlyDSL LLVM that builds these gfx1250 kernels does not track async-LDS accesses for
    XNACK replay (no ``s_wait_xcnt`` before such a register is reused), which is only safe when a fault is fatal."""
    path = "/sys/module/amdgpu/parameters/noretry"
    try:
        with open(path) as f:
            noretry = f.read().strip()
    except OSError as e:
        noretry = f"unreadable ({e})"
    xnack = os.environ.get("HSA_XNACK")
    if noretry != "1" or xnack not in (None, "", "0"):
        raise RuntimeError(
            f"Muse Spark gfx1250 monokernels need XNACK replay off: {path} = {noretry!r} (need '1'), "
            f"HSA_XNACK = {xnack!r} (need unset or '0'). Their FlyDSL builds lack async-LDS XCNT tracking, so a "
            "replayed page fault could reuse a register an in-flight load still writes."
        )
    # the build recipe's XNACK codegen (common/arch.py: SGLANG_AMD_MONO_NO_XCNT; checked against the driver at import)
    logging.getLogger(__name__).info(
        "Muse Spark gfx1250: XNACK codegen %s (SGLANG_AMD_MONO_NO_XCNT), %s = %s", XNACK_CODEGEN, path, noretry
    )


def _ensure_writable_flydsl_cache() -> None:
    """Point FlyDSL at a writable cache (aiter sets a read-only one), one a TP size: the kernels' shapes are module
    constants of ``muse_spark.TP`` that the build keys' source digests do not see, so a TP 4 and a TP 8 build of the
    same sources must not share a cache entry."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    sub = f"muse_tp{TP}"
    if cur and os.access(cur, os.W_OK):
        if Path(cur).name == sub:
            return
        path = Path(cur) / sub
    else:
        path = Path.home() / ".flydsl" / "cache" / sub
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def _f32_bits(value: float) -> int:
    return struct.unpack("i", struct.pack("f", value))[0]


# per-layer-kind builds: the sliding layers launch their own build (attention.run_kattn's SL: the full
# layers' paths compiled out); SGLANG_AMD_MONO_SPLIT_BUILDS=0 puts every layer on the one build
SPLIT_BUILDS = os.environ.get("SGLANG_AMD_MONO_SPLIT_BUILDS", "1") == "1"
# SGLANG_AMD_MONO_MUSE_FOLD (default "": off): the split build kinds ("sliding", "full"; comma-separated) whose merged
# launches fold the pooler and router into K2's o all-reduce (LayerBuild.fold; ``post_attn.fold_ok``: TP4 / TP8, 2 .. 16
# rows; the pooler whole, not row-sharded; no bf16-expert or aux build). Their layers' fold weights
# (``post_attn.fold_weights``, FOLD_BYTES a layer a rank) are composed at load, and ``post_attn.FoldRouterSync``
# recomposes a layer's router part after SGLang's expert placement renumbers it (``register_post_placement``). Changes
# the arithmetic on purpose (``post_attn.fold_weights``). Off: no fold build, no copy, the T3 peer layout
# (``ffn.FOLD_SYM``)
FOLD_KINDS = frozenset(k for k in os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD", "").split(",") if k)
assert FOLD_KINDS <= {"sliding", "full"}, FOLD_KINDS
# the merged launches warm L2 with the next layer's kernel code before their K1 (layer.prefetch_code): the sliding /
# full builds alternate, and a switch otherwise waits for the other build's instructions; SGLANG_AMD_MONO_CODE_PREFETCH=0: off
CODE_PREFETCH = os.environ.get("SGLANG_AMD_MONO_CODE_PREFETCH", "1") == "1"
# SGLANG_AMD_MONO_ATTN_PLAN (default 1; 0: every attention launch plans itself): the attention's partition plan
# (the same in every layer of a kind of a step) is computed once a step by a one-wave launch ahead of the step's
# first kernel launch (``layer.build_attn_plan``) and loaded by the attention launches (``plan_in`` builds).
ATTN_PLAN = os.environ.get("SGLANG_AMD_MONO_ATTN_PLAN", "1") == "1"


def kv_head_major_rows(t) -> int:
    """A [rows, heads, dim] KV buffer stored head-major ([heads][rows][dim]: strides (dim, rows dim, 1)):
    its rows; 0 for any other layout."""
    if (
        t.dim() != 3
        or t.stride(2) != 1
        or t.stride(0) != t.shape[2]
        or t.stride(1) != t.shape[0] * t.shape[2]
    ):
        return 0
    return int(t.shape[0])


class RouterKSync:
    """(FP8R) Keeps K2's packed router copy in step with the live router. SGLang's expert placement permutes the
    router's columns in place, so this callback (``register_post_placement``) re-packs the changed layers in place,
    keeping the addresses that captured graphs use, and checks each against a fresh pack. ``sync()`` does the same for tests."""

    refreshes = ("muse_fp8r_router",)  # (SGLang's stale-copy guard: the copy this callback refreshes)

    def __init__(self, rank: int, log: bool = True):
        self.rank = rank
        self.log = log
        self.layers = {}  # i -> [router Parameter, packed copy, version]
        self.checks = []  # (layer, was stale, fresh-equal) a re-pack

    def track(self, i: int, router_param, out) -> None:
        self.layers[i] = [router_param, out, router_param._version]

    def on_placement(self, *_args, **_kw) -> list:
        return self.sync()

    __call__ = on_placement

    def sync(self) -> list:
        from sgl_amd_mono.muse_spark.fp8_quant import pack_router_gfx1250

        done = []
        for i, e in self.layers.items():
            p, out, ver = e
            if p._version == ver:
                continue
            with torch.no_grad():
                fresh = pack_router_gfx1250(p.detach().float())
                stale = not torch.equal(out, fresh)
                out.copy_(fresh)
                ok = torch.equal(out, fresh)
            self.checks.append((i, stale, ok))
            if self.log:
                print(f"[muse mono] FP8R rank {self.rank} layer {i}: packed router re-packed after placement "
                      f"(was stale {stale}, fresh-equal {ok})", flush=True)  # fmt: skip
            if not ok:
                raise RuntimeError(f"Muse Spark FP8R layer {i}: the packed router differs from a fresh pack after re-pack")
            e[2] = p._version
            done.append(i)
        return done


class BuddySync:
    """Host: keeps K3's ring-buddy copies (rank r - 1's MXFP4 experts on rank r, ``MuseMonoRunner._load_buddy``) in
    step with SGLang's expert placement, which moves a layer's experts between slots and ranks in place
    (``expert_placement._move_experts``) while the copies, taken once at load, keep the old placement. SGLang calls
    it on its post-placement hook (``register_post_placement``: ``fn(moe, src)`` after each re-placed layer, on every
    rank with the same swaps, outside any graph); it copies that layer's predecessor experts again into the same
    tensors (same addresses: ``k3_budtab`` and the captured graphs stay valid), byte sums checked as at load.
    ``refreshes``: the load-time copy it keeps in step (SGLang's placement guard reads it). ``stale()``: the layers
    whose copies differ in any byte from rank r - 1's live experts (collective; the refresh's gate)."""

    refreshes = ("k3_buddy",)

    def __init__(self, runner, check: bool = False):
        self.runner = runner
        self.check = check  # (BUDDY_CHECK) each refreshed layer's copies checked byte for byte
        self.layer_of = {id(runner.modules[i].mlp): i for i in runner.buddy_w}
        self.addrs = {i: [0 if t is None else t.data_ptr() for t in w] for i, w in runner.buddy_w.items()}  # (k3_budtab's entries)
        self.done = []  # the layers refreshed, in order
        self.moved = 0  # the experts the refreshed layers' placements moved (any rank's)

    def __call__(self, moe, src=None) -> list:
        i = self.layer_of.get(id(moe))
        if i is None:  # (no buddy copies of this layer: the same on every rank)
            return []
        self.runner._buddy_copy([i])
        self.done.append(i)
        self.moved += 0 if src is None else sum(s != p for p, s in enumerate(src))
        if self.check:
            if [0 if t is None else t.data_ptr() for t in self.runner.buddy_w[i]] != self.addrs[i]:
                raise RuntimeError(f"Muse Spark K3 buddy: layer {i}'s copies moved (k3_budtab holds the load-time addresses)")
            if bad := self.runner._buddy_stale([i]):
                raise RuntimeError(f"Muse Spark K3 buddy: rank {self.runner.rank}'s copies of layer(s) {bad} differ from rank r - 1's experts after the refresh")
            if self.runner.rank == 0:
                print(f"BUDDY_SYNC OK layers={len(set(self.done))} moved={self.moved}", flush=True)
        return [i]

    def stale(self, layers=None) -> list:
        return self.runner._buddy_stale(layers)


class MuseMonoRunner:
    """The buffers, kernels and launches of one TP rank's Muse Spark layers."""

    def __init__(
        self,
        *,
        views,
        modules,
        boundaries,
        rank: int,
        npes: int,
        cpu_group,
        device,
        kv5d: bool = False,
    ):
        _require_no_xnack_replay()
        _ensure_writable_flydsl_cache()
        assert len(views) == len(modules) == len(boundaries) <= LAYER_SLOTS
        if npes != TP or LOCAL_Q_HEADS * TP != 128 or LOCAL_KV_HEADS * TP != 16:
            raise RuntimeError(
                f"Muse Spark monokernels: a TP {npes} group, the kernels' shapes are TP {TP} "
                f"({LOCAL_Q_HEADS} q / {LOCAL_KV_HEADS} kv heads a rank; SGLANG_AMD_MONO_MUSE_TP)"
            )
        self.views, self.modules, self.boundaries = (
            list(views),
            list(modules),
            list(boundaries),
        )
        # the server's KV caches: bf16 in SGLang's vectorized_5d layout with 64-key pages, else
        # fp8 NHD with 16-key pages; known before the caches exist (the kernels are built for it), checked at bind
        self.kv5d = bool(kv5d)
        self.tpx = TPX and USE_KERNELS
        self.tpx_w = None  # the TP-experts slices: built at bind, after SGLang sized the KV cache
        self.pool_rows = None  # the sharded pooler's row slices a layer: built at bind
        self.rank, self.npes, self.device = rank, npes, torch.device(device)
        self.use_kernels = USE_KERNELS
        self.cover = COVER
        self.use_layer = USE_LAYER and COVER == "layer" and USE_KERNELS
        self.use_loop = USE_LOOP and self.use_layer
        # (spec.py takes the loop path in verify when this is set; ``_loop_kind`` picks the layers and the build)
        self.loop_verify = (LOOP_VERIFY or LOOP_SPLIT) and self.use_loop
        self.loop_split = LOOP_SPLIT and self.use_loop
        self.aux_ld = 0  # (AUX_FOLD) the verify launches' aux row stride, bf16 elements (``set_aux``); 0: copies
        # the layers that take the kernels; the others run SGLang's decoder layer (``launch``)
        self.covered = _layer_set(LAYERS, len(self.views))
        # the pooler / unpooler as FP8 copies when every kernel layer carries them
        self.fp8_dense = all(
            v.w_pool_fp8 is not None and v.w_unpool_fp8 is not None
            for v in views
            if v.kind == "mxfp4"
        )
        self.pshard = self.use_kernels and PSHARD and npes in PSHARD_NPES and not self.fp8_dense
        if FP8R and self.use_kernels:
            self._fp8r_check_and_log()
        # (FP8QKV) the packed qkv_proj copy of each covered layer, by layer id
        self.k1_w = self._build_k1_weights() if K1W and self.use_kernels else {}
        self._k1_done = -1  # the layer whose K1 the previous merged launch ran
        self._plan: dict = {}
        self._compiled: dict = {}  # id(launch) -> (launch, its CompiledFunction): ``_go``
        self.k2_tap = None  # check mode: a dict that takes layer -> the stream right after K2 (``moe_ref.K2Ref``)
        self._plan_layer = -1  # the step's first layer on the kernels: its launch begins with the plan (ATTN_PLAN)
        self._trace_shape = None  # (rows, q_len) of the last launch, for the attention trace region's offset
        self.fault_site, self.fault_after = guard.fault_injection(rank) or (0, 0)
        dev, bf16 = self.device, torch.bfloat16
        self.deadline_s = None
        self.epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=dev)
        self._pf_filled = set()  # the (rows, layer) entries written
        self._pf_code = {}  # kernel symbol -> (code address, bytes)
        self._pf_prev = None  # (rows, layer) of the last eager merged launch
        if not self.use_kernels:
            # stage 0 (every layer on SGLang's modules): no kernel module is imported and no kernel buffer is made;
            # the peer handshake still runs (the guard's flags only), as the plumbing's check
            self.scratch_k1 = self.scratch_attn = self.scratch_k2 = self.scratch_k3 = None
            self.peers = PeerBuffer(guard.FLAG_BYTES, cpu_group, rank, npes, dev)
            self.peers.bytes.zero_()
            self.tpx_fused = None
        else:
            self._alloc_kernel_buffers(cpu_group)
        # row k = token k of the step
        self.q = torch.empty(MAX_TOKENS, Q_K, dtype=bf16, device=dev)
        self.k = torch.empty(MAX_TOKENS, KV_K, dtype=bf16, device=dev)
        self.v = torch.empty(MAX_TOKENS, KV_K, dtype=bf16, device=dev)
        self.g = torch.empty(MAX_TOKENS, Q_K, dtype=bf16, device=dev)
        self.o = torch.empty(MAX_TOKENS, Q_K, dtype=bf16, device=dev)
        self.ids = torch.empty(MAX_TOKENS, TOP_K, dtype=torch.int32, device=dev)
        self.scores = torch.empty(MAX_TOKENS, TOP_K, dtype=torch.float32, device=dev)
        self.xin = torch.empty(MAX_TOKENS, MOE_HIDDEN, dtype=bf16, device=dev)
        self.attn_in = torch.empty(MAX_TOKENS, HIDDEN, dtype=bf16, device=dev)
        # K3's ring buddy: layer -> rank (r - 1)'s (w13, s13, w2, s2), or None
        self.buddy_w = self._load_buddy() if BUDDY and self.use_kernels and not self.tpx and npes > 1 else None
        self.buddy_sync = None
        if self.buddy_w is not None:
            self._write_budtab()
            self.buddy_sync = self._register_buddy_sync()
        # K1 reads the cos / sin table of every token: a NoPE layer takes any table
        tables = [L.cos_sin for L in self.views if L.cos_sin is not None]
        if not tables:
            raise RuntimeError("Muse Spark monokernels: no rotary table")
        self.any_cos_sin = tables[0]
        self._k1: dict = {}
        self._k1t: dict = {}
        self.l0t = None  # the table front's state (``build_l0_table``): None until built, False when off
        self._kattn: dict = {}
        self._k2: dict = {}
        self._k3: dict = {}
        self._layer: dict = {}
        self._layer_loop: dict = {}
        self._desc_table_pshard = None
        self._desc_table_full = None
        self.backend = None
        self.pool = None
        self.caches = None  # per layer: (k cache ptr, v cache ptr, is a sliding layer)
        self.kv_rows = (
            0  # the full layers' pool rows when it is head-major (``bind``), else 0
        )
        self.swa_rows = 0  # the sliding layers' (SWA) pool rows when it is head-major (``bind``), else 0
        self.swa_map = None
        self.windows = None
        # (FOLD_KINDS) per layer: its fold weights (``post_attn.fold_weights``) or None; the router sync
        self.fold_kinds = FOLD_KINDS if self.use_kernels and self.use_layer else frozenset()
        self.fold_w = [None] * len(self.views)
        self.fold_sync = None
        if self.fold_kinds:
            self._build_fold()


    def _fp8r_check_and_log(self) -> None:
        """(FP8R) Check that every kernel layer has its packed W8A16 copies and the replicated form; rank 0 logs it."""
        from sgl_amd_mono.muse_spark.gfx1250.stages import ffn

        if not self.fp8_dense:
            raise RuntimeError("Muse Spark SGLANG_AMD_MONO_MUSE_FP8R=1: a kernel layer without its FP8 pooler / unpooler copy")
        assert not self.pshard and ffn.UNP_FULL and not ffn.K3_UP3 and K2_RLOCAL in (16, 32), (
            self.pshard, ffn.UNP_FULL, ffn.K3_UP3, K2_RLOCAL)  # fmt: skip
        # K2 reads the router's packed copy (``_router_w``): keep it current across SGLang's expert placement
        try:
            from sglang.srt.rocm_muse_spark.expert_placement import register_post_placement
        except ImportError as exc:
            raise RuntimeError(
                "Muse Spark SGLANG_AMD_MONO_MUSE_FP8R=1: SGLang has no expert_placement.register_post_placement "
                "(the packed router's post-placement re-pack)"
            ) from exc
        self.router_k_sync = RouterKSync(self.rank)
        for i, L in enumerate(self.views):
            if L.w_router_k is None:
                continue
            router = self.modules[i].mlp.router.weight
            if router.data_ptr() != L.w_router.data_ptr():
                raise RuntimeError(f"Muse Spark layer {i}: the kernels' router is not the module's router Parameter")
            self.router_k_sync.track(i, router, L.w_router_k)
        register_post_placement(self.router_k_sync)  # (callable; ``refreshes`` names the copy for SGLang's guard)
        if self.rank == 0:
            nbytes = sum(
                v.w_pool_fp8.numel() * v.w_pool_fp8.element_size() + v.w_unpool_fp8.numel() * v.w_unpool_fp8.element_size()
                for v in self.views
                if v.w_pool_fp8 is not None
            )  # fmt: skip
            print(
                f"[muse mono] FP8R: pooler + unpooler W8A16 replicated (PSHARD off, RLOCAL {K2_RLOCAL}, UNP_FULL), "
                f"+{nbytes / 2**30:.2f} GiB of FP8 copies; packed router post-placement sync registered "
                f"({len(self.router_k_sync.layers)} layers)",
                flush=True,
            )

    def _build_k1_weights(self) -> dict:
        """(config.FP8QKV) Every covered layer's qkv_proj as E4M3 blocks and fp32 row scales, made once at load."""
        from sgl_amd_mono.muse_spark import fp8_quant as fq

        with torch.no_grad():
            out = {L.layer_id: fq.pack_fp8_qkv_gfx1250(L.w_qkvg, slice_k=K_PER_WAVE) for i, L in enumerate(self.views) if i in self.covered}
        if self.rank == 0:
            nbytes = sum(t.numel() * t.element_size() for t in out.values())
            print(f"[muse mono] FP8QKV: K1's qkv_proj W8A16 (E4M3, a scale a row), {len(out)} layers, +{nbytes / 2**30:.2f} GiB of copies", flush=True)
        return out

    def _k1_w(self, L):
        """The qkv_proj weight K1 reads for layer view ``L``: its K1W copy (``_build_k1_weights``), else the model's."""
        return self.k1_w[L.layer_id] if K1W else L.w_qkvg

    def _build_fold(self) -> None:
        """(FOLD_KINDS) At load: the fold weights of every covered MXFP4 layer of a fold kind (a copy each, composed
        from the model's tensors in float64), each tracked by a ``FoldRouterSync`` registered on SGLang's
        post-placement hook (every rank, the same swaps, outside any graph: same addresses, captured graphs stay
        valid). Refuses the setups the fold builds do not cover."""
        from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import FOLD_SYM
        from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import (
            FOLD_BYTES,
            FoldRouterSync,
            fold_weights,
        )

        why = []
        if self.npes not in (4, 8):
            why.append(f"a TP {self.npes} group (the fold is built for TP 4 and TP 8)")
        if not SPLIT_BUILDS:
            why.append("SGLANG_AMD_MONO_SPLIT_BUILDS=0 (the fold builds are the split sliding / full ones)")
        if self.loop_verify:
            why.append("SGLANG_AMD_MONO_MUSE_LOOP_VERIFY / LOOP_SPLIT (verify on the loop builds, which carry no fold)")
        # (AUX_FOLD composes: a capture layer's verify launch takes its aux build, never a fold build (``_fold_build``),
        # so a launch's ``arg_pad`` holds either the aux slot or the fold weights)
        if self.fp8_dense:
            why.append("FP8 pooler copies (the fold reads the bf16 pooler whole)")
        if not FOLD_SYM:
            why.append("no fold regions in the peer layout (ffn.FOLD_SYM)")
        try:
            from sglang.srt.rocm_muse_spark.expert_placement import register_post_placement
        except ImportError:
            register_post_placement = None
            why.append("SGLang has no expert_placement.register_post_placement (the router sync's hook)")
        if why:
            raise RuntimeError(f"Muse Spark SGLANG_AMD_MONO_MUSE_FOLD={','.join(sorted(self.fold_kinds))}: " + "; ".join(why))
        self.fold_sync = FoldRouterSync(self.rank)
        for i, L in enumerate(self.views):
            if not (i in self.covered and L.kind == "mxfp4" and ("sliding" if L.is_swa else "full") in self.fold_kinds):
                continue
            router = self.modules[i].mlp.router.weight
            if router.data_ptr() != L.w_router.data_ptr():
                raise RuntimeError(f"Muse Spark layer {i}: the kernels' router is not the module's router Parameter")
            self.fold_w[i] = fold_weights(L.w_o, L.w_pool, L.w_router, L.pre_w, L.beta, self.rank, self.npes)
            self.fold_sync.track(i, router, self.fold_w[i], L.w_o, L.pre_w, L.beta)
        register_post_placement(self.fold_sync)  # (callable; ``refreshes`` names the copy for SGLang's guard)
        n = len(self.fold_sync.layers)
        print(f"[muse mono] rank {self.rank}: fold weights ({','.join(sorted(self.fold_kinds))}) {n} layers, "
              f"{n * FOLD_BYTES / 2**30:.2f} GiB of copies; post-placement router sync registered", flush=True)  # fmt: skip

    def _fold_build(self, rows: int, kind: str, bf16_exp: bool, aux_ld: int) -> bool:
        """(FOLD_KINDS) Whether a merged build at this shape is a fold build (the same on every rank)."""
        if not self.fold_kinds or kind not in self.fold_kinds or bf16_exp or aux_ld:
            return False
        from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import fold_ok

        return fold_ok(rows, self.npes)

    def _alloc_kernel_buffers(self, cpu_group) -> None:
        """The launches' scratch and peer buffers (collective: every rank allocates them in the same order)."""
        from sgl_amd_mono.muse_spark.gfx1250.layer import (
            pf_table_bytes,
            pf_table_offset,
        )
        from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_scratch_layout, k3_sym_bytes
        from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import (
            k2_scratch_layout,
            sym_init,
        )

        dev = self.device
        # K1's scratch, then the code prefetch's table (entry (rows, layer): the next layer's kernel code)
        self.scratch_k1 = torch.zeros(
            pf_table_offset() + pf_table_bytes(), dtype=torch.uint8, device=dev
        )
        from sgl_amd_mono.common.sync import arm_sent_regions

        arm_sent_regions(self.scratch_k1, k1_scratch_layout())  # (NEXTL_XS: the sentinel x words; else no region)
        self.scratch_attn = torch.zeros(
            max(scratch_bytes(kattn_scratch_layout(MAX_TOKENS, q)) for q in (1, 8)),
            dtype=torch.uint8, device=dev,
        )  # fmt: skip
        self.scratch_k2 = torch.zeros(
            scratch_bytes(k2_scratch_layout()), dtype=torch.uint8, device=dev
        )
        # the standalone K3's input: the expert input's MX FP8 blocks K2 stores in its scratch
        self.xinq = _ptr(self.scratch_k2) + k2_scratch_layout()["k2_xinq"][0]
        self.scratch_k3 = torch.zeros(
            scratch_bytes(k3_scratch_layout()), dtype=torch.uint8, device=dev
        )
        # the peers' error flags follow the partial-row regions (Guard's flags_offset), the fold's
        # regions follow the flags (ffn.k3_sym_layout); the handshake is collective: every rank gets here
        # (attach agreed first)
        self.peers = PeerBuffer(k3_sym_bytes(self.npes), cpu_group, self.rank, self.npes, dev)
        self.peers.bytes.zero_()
        sym_init(self.peers.bytes, self.npes)
        # one line a rank: the peer memory the handshake built (SGLANG_AMD_MONO_PEER_MEM, ipc by default)
        logging.getLogger(__name__).info(
            "monokernel: muse_spark peer memory %s (rank %d of %d)", self.peers.mode, self.rank, self.npes
        )
        # layers 0 / 61's FP8 TP-expert FFN as one launch (tpx_fp8x.build_fused): its gathered mids / y
        # (tagged pairs) and the plain y it leaves in their own peer buffer (sized for the largest step it
        # serves, 16 rows)
        self.tpx_fused = None
        if self.tpx and self.npes > 1:
            from sgl_amd_mono.muse_spark.tpx_bf16 import _BM
            from sgl_amd_mono.muse_spark.tpx_fp8x import fused_layout

            nb = fused_layout(_BM, TOP_K, INTER // self.npes, MOE_HIDDEN // self.npes, self.npes)[
                "bytes"
            ]
            self.tpx_fused = PeerBuffer(nb, cpu_group, self.rank, self.npes, dev)
            self.tpx_fused.bytes.zero_()

    def set_deadline(self, seconds: float) -> None:
        """Every wait's deadline, as the guard block's clock ticks."""
        from sgl_amd_mono.muse_spark import WAIT_DEADLINE_MAX_S

        self.deadline_s = min(float(seconds), WAIT_DEADLINE_MAX_S)
        ticks = guard.deadline_ticks(self.deadline_s)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    # ---------------------------------------------------------------- kernels
    def plan_kernel(self, rows: int, q_len: int):
        if (rows, q_len) not in self._plan:
            from sgl_amd_mono.muse_spark.gfx1250.layer import PlanBuild, build_attn_plan

            no_capture(f"the {rows}-row attention plan first reached")
            self._plan[(rows, q_len)] = build_attn_plan(
                PlanBuild(tokens=rows, q_len=q_len)
            )
        return self._plan[(rows, q_len)]

    def k1_kernel(self, rows: int):
        if (rows, self.kv_rows, self.swa_rows) not in self._k1:
            from sgl_amd_mono.muse_spark.gfx1250.layer import K1Build, build_k1

            no_capture(f"the {rows}-row K1 first reached")
            self._k1[(rows, self.kv_rows, self.swa_rows)] = build_k1(K1Build(tokens=rows, fault_site=self.fault_site, fault_after=self.fault_after, trace=bool(TRACE_DIR), kv_rows=self.kv_rows, swa_rows=self.swa_rows, kv5d=self.kv5d))  # fmt: skip
        return self._k1[(rows, self.kv_rows, self.swa_rows)]

    def k1t_kernel(self, rows: int):
        key = (rows, self.kv_rows, self.swa_rows)
        if key not in self._k1t:
            from sgl_amd_mono.muse_spark.gfx1250.k1_table import K1TBuild, build_k1t

            no_capture(f"the {rows}-row table front first reached")
            self._k1t[key] = build_k1t(K1TBuild(tokens=rows, kv_rows=self.kv_rows, swa_rows=self.swa_rows, kv5d=self.kv5d))  # fmt: skip
        return self._k1t[key]

    def build_l0_table(self, *, embed_norm, embed: torch.Tensor, widths) -> set:
        """(SGLANG_AMD_MONO_L0_TABLE) The table front's per-token tables for the first kernel layer, built by the
        served launches themselves: ``embed_norm(ids)`` (the prologue's bf16 attention input of ``ids``) and this
        runner's K1 of ``k1_table.TABLE_TOKENS`` rows with RoPE off and no cache slot, over every id of ``embed``
        (then the zero row). Then each width of ``widths`` whose own K1 build gives the same pre-RoPE rows bit for
        bit on a probe of ids (edge ids, an out-of-range id, random ids). Returns the widths the front serves (empty:
        not built). Eager only, once."""
        from sgl_amd_mono.muse_spark.gfx1250.config import QKVG_ROWS
        from sgl_amd_mono.muse_spark.gfx1250.k1_table import TABLE_TOKENS, table_rows

        no_capture("the L0 table build")
        i0 = next((j for j in range(len(self.views)) if self._runs(j)), None)
        if (
            i0 != 0  # (the prologue is layer 0's: its norm, then its K1)
            or self.cover == "moe"
            or self.caches is None
            or embed.dim() != 2
            or embed.dtype != torch.bfloat16
            or embed.shape[1] != HIDDEN
            or not embed.is_contiguous()
        ):
            return set()
        dev, bf16 = self.device, torch.bfloat16
        vocab = int(embed.shape[0])
        n = table_rows(vocab)
        need = n * QKVG_ROWS * 2
        free, _ = torch.cuda.mem_get_info(dev)
        if free < need + L0_TABLE_MARGIN:
            logging.getLogger(__name__).info("Muse Spark L0 table: %.2f GB free, %.2f GB needed (+%d GB margin): off", free / 2**30, need / 2**30, L0_TABLE_MARGIN >> 30)  # fmt: skip
            return set()
        L = self.views[i0]
        k_cache, v_cache, is_swa = self.caches[i0]
        m = self.swa_map
        cos_sin = L.cos_sin if L.cos_sin is not None else self.any_cos_sin
        flat = torch.empty(n * QKVG_ROWS, dtype=bf16, device=dev)
        tq = flat[: n * Q_K].view(n, Q_K)
        tg = flat[n * Q_K : 2 * n * Q_K].view(n, Q_K)
        tk = flat[2 * n * Q_K : 2 * n * Q_K + n * KV_K].view(n, KV_K)
        tv = flat[2 * n * Q_K + n * KV_K :].view(n, KV_K)
        # the build's own K1 state: its mailbox tags never meet the steps'
        scratch = torch.zeros(scratch_bytes(k1_scratch_layout()), dtype=torch.uint8, device=dev)
        from sgl_amd_mono.common.sync import arm_sent_regions

        arm_sent_regions(scratch, k1_scratch_layout())  # (NEXTL_XS)
        epoch = self.epoch.clone()
        epoch[0] = 0
        cur = torch.cuda.current_stream()

        def pre_rope(ids, q, k, v, g, rows):
            x = embed_norm(ids)
            pos = torch.zeros(rows, dtype=torch.int64, device=dev)
            none = torch.full((rows,), -1, dtype=torch.int64, device=dev)
            self._go(
                self.k1_kernel(rows),
                _ptr(x), _ptr(self._k1_w(L)), _ptr(cos_sin), _ptr(pos), _ptr(none), _ptr(m),
                k_cache, v_cache, _ptr(q), _ptr(k), _ptr(v), _ptr(g),
                _ptr(scratch), _ptr(epoch), i0, 0, int(is_swa), 1, int(m.dtype == torch.int64), stream=cur,
            )  # fmt: skip
            epoch[0] += 1

        import time

        t0 = time.perf_counter()
        all_ids = torch.cat(
            [torch.arange(vocab, dtype=torch.int64, device=dev), torch.full((n - vocab,), -1, dtype=torch.int64, device=dev)]
        )  # fmt: skip
        for c0 in range(0, n, TABLE_TOKENS):
            pre_rope(all_ids[c0 : c0 + TABLE_TOKENS], tq[c0], tk[c0], tv[c0], tg[c0], TABLE_TOKENS)
        torch.cuda.synchronize(dev)
        t_build = time.perf_counter() - t0
        # each width's K1 against the table, on a probe of ids
        served = set()
        gen = torch.Generator(device="cpu").manual_seed(1234)
        for w in sorted({int(x) for x in widths}):
            if not (1 <= w <= MAX_TOKENS):
                continue
            edge = torch.tensor([0, 1, vocab - 1, vocab - 2, -1, vocab], dtype=torch.int64)
            ok = True
            for rep in range(2):
                ids = torch.cat([edge, torch.randint(0, vocab, (max(w, 8),), generator=gen)])[:w] if rep == 0 else torch.randint(0, vocab, (w,), generator=gen)  # fmt: skip
                ids = ids.to(dev)
                q = torch.empty(w, Q_K, dtype=bf16, device=dev)
                k = torch.empty(w, KV_K, dtype=bf16, device=dev)
                v = torch.empty(w, KV_K, dtype=bf16, device=dev)
                g = torch.empty(w, Q_K, dtype=bf16, device=dev)
                pre_rope(ids, q, k, v, g, w)
                rows = torch.where((ids >= 0) & (ids < vocab), ids, torch.full_like(ids, vocab))
                for got, tab in ((q, tq), (k, tk), (v, tv), (g, tg)):
                    if not torch.equal(got.view(torch.int16), tab[rows].view(torch.int16)):
                        ok = False
            if ok:
                served.add(w)
        torch.cuda.synchronize(dev)
        self.l0t = {
            "layer": i0,
            "vocab": vocab,
            "tq": tq,
            "tk": tk,
            "tv": tv,
            "tg": tg,
            "embed": embed,
            "widths": frozenset(served),
            # the K1 binary the tables came from (``_go``'s CompiledFunction of the TABLE_TOKENS-row build)
            "k1": self._compiled.get(id(self.k1_kernel(TABLE_TOKENS)), (None, None))[1],
        }
        if self.rank == 0:
            logging.getLogger(__name__).info(
                "Muse Spark L0 table: layer %d, %d rows, %.2f GB, built in %.2f s; widths served %s (probed %s)",
                i0, n, need / 2**30, t_build, sorted(served), sorted({int(x) for x in widths}),
            )  # fmt: skip
        return served

    def l0_table_front(self, *, ids: torch.Tensor, positions: torch.Tensor, forward_batch, stream: torch.Tensor) -> bool:
        """(SGLANG_AMD_MONO_L0_TABLE) The first kernel layer's prologue and K1 as the table-front launch: ``stream``
        (fp32 [rows, HIDDEN]) gets the embedding rows of ``ids``, q / k / v / gate and the layer's K / V cache rows
        what ``_embed_norm`` + K1 write. False (nothing launched) where the tables do not serve this step."""
        from sgl_amd_mono.muse_spark.gfx1250.k1_table import k1t_takes_k1_state

        t = self.l0t
        rows = int(stream.shape[0])
        if not t or rows not in t["widths"] or SKIP_LAYERS:
            return False
        from sgl_amd_mono.muse_spark.gfx1250.k1_table import TABLE_TOKENS

        if t["k1"] is not self._compiled.get(id(self.k1_kernel(TABLE_TOKENS)), (None, None))[1]:
            return False  # (the K1 binary the tables came from is no longer the runner's)
        slots = forward_batch.out_cache_loc
        if (
            ids.dim() != 1
            or ids.numel() < rows
            or ids.dtype not in (torch.int32, torch.int64)
            or not ids.is_contiguous()
            or positions.dtype != torch.int64
            or slots.dtype not in (torch.int32, torch.int64)
            or slots.numel() < rows
        ):
            return False
        i0 = t["layer"]
        L = self.views[i0]
        k_cache, v_cache, is_swa = self.caches[i0]
        m = self.swa_map
        cos_sin = L.cos_sin if L.cos_sin is not None else self.any_cos_sin
        self._go(
            self.k1t_kernel(rows),
            _ptr(ids), _ptr(t["tq"]), _ptr(t["tk"]), _ptr(t["tv"]), _ptr(t["tg"]), _ptr(t["embed"]), _ptr(stream),
            _ptr(cos_sin), _ptr(positions), _ptr(slots), _ptr(m), k_cache, v_cache,
            _ptr(self.q), _ptr(self.k), _ptr(self.v), _ptr(self.g),
            t["vocab"], int(L.use_rope), int(is_swa), int(slots.dtype == torch.int64), int(m.dtype == torch.int64),
            int(ids.dtype == torch.int64),
            # (NEXTL F-d / BND-XS) the table front is then the step's first K1: its k1_done flags and the x re-arm,
            # in the K1 scratch under layer i0's step tag (k1_table.build_k1t)
            *((_ptr(self.scratch_k1), _ptr(self.epoch), i0) if k1t_takes_k1_state() else ()),
            stream=torch.cuda.current_stream(),
        )  # fmt: skip
        self._k1_done = i0
        return True

    def kattn_kernel(self, rows: int, q_len: int):
        if (rows, q_len, self.kv_rows, self.swa_rows) not in self._kattn:
            from sgl_amd_mono.muse_spark.gfx1250.layer import KAttnBuild, build_kattn

            no_capture(f"the {rows}-row K-attn first reached")
            self._kattn[(rows, q_len, self.kv_rows, self.swa_rows)] = build_kattn(
                KAttnBuild(
                    tokens=rows,
                    q_len=q_len,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    trace=bool(TRACE_DIR),
                    kv_rows=self.kv_rows,
                    swa_rows=self.swa_rows,
                    kv5d=self.kv5d,
                    plan_in=ATTN_PLAN,
                )  # fmt: skip
            )
        return self._kattn[(rows, q_len, self.kv_rows, self.swa_rows)]

    def k3_fbuf(self, rows: int) -> torch.Tensor:
        """K3's reduced MoE output of its last launch (``k3_fbuf``: the experts' finalized rows summed over
        the ranks, the unpooler's input), bf16 [rows, MOE_HIDDEN]: a view of the scratch (check mode)."""
        from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_scratch_layout

        off, _ = k3_scratch_layout()["k3_fbuf"]
        n = rows * MOE_HIDDEN * 2
        return self.scratch_k3[off : off + n].view(torch.bfloat16).view(rows, MOE_HIDDEN)

    def _go(self, launch, *args, stream) -> None:
        """Run a FlyDSL launch. FlyDSL 0.5 traces a ``@flyc.jit`` launcher on every call before
        its cache lookup (about half a second a K2 / K3 launch: an eager step, check mode's or a
        width without a graph, took about a minute), so the first call of a launch compiles its
        ``CompiledFunction`` (``flyc.compile``, which also runs that call) and later calls take its
        positional fast path, which only packs the arguments (every launch argument here is a
        runtime value: no ``Constexpr`` to freeze). A graph capture records the same launch."""
        hit = self._compiled.get(id(launch))
        if hit is not None:
            hit[1](*args, stream)
            return
        import flydsl.compiler as flyc

        compiled = flyc.compile(launch, *args, stream)
        if compiled is not None:  # None: FlyDSL's COMPILE_ONLY mode (nothing ran)
            self._compiled[id(launch)] = (launch, compiled)

    def k2_kernel(self, rows: int):
        if rows not in self._k2:
            from sgl_amd_mono.muse_spark.gfx1250.build_k2 import K2Build, build_k2

            no_capture(f"the {rows}-row K2 first reached")
            self._k2[rows] = build_k2(
                K2Build(
                    tokens=rows,
                    npes=self.npes,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    trace=bool(TRACE_DIR),
                    fp8_pool=self.fp8_dense,
                    xq_pre=True,  # also the expert input's MX FP8 blocks (k2_xinq), K3's input
                    pshard=self._pshard(rows),
                    **k2_router_opts(rows),
                )
            )
        return self._k2[rows]

    def k3_kernel(self, rows: int):
        if rows not in self._k3:
            from sgl_amd_mono.muse_spark.gfx1250.build_k3 import K3Build, build_k3

            no_capture(f"the {rows}-row K3 first reached")
            self._k3[rows] = build_k3(
                K3Build(
                    tokens=rows,
                    npes=self.npes,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    trace=bool(TRACE_DIR),
                    fp8_unpool=self.fp8_dense,
                    tpx=self.tpx,
                    xq_pre=True,  # reads K2's k2_xinq blocks (K3_WAVE 2 builds no other form)
                    buddy=self.buddy_w is not None,  # (the copies loaded and k3_budtab written: BUDDY)
                )
            )
        return self._k3[rows]

    def layer_kernel(
        self,
        rows: int,
        q_len: int,
        next_k1: bool,
        kind: str = "",
        bf16_exp: bool = False,
        aux_ld: int = 0,
    ):
        key = (rows, q_len, next_k1, kind, bf16_exp, self.kv_rows, self.swa_rows, aux_ld)
        if key not in self._layer:
            from sgl_amd_mono.muse_spark.gfx1250.layer import LayerBuild, build_layer

            no_capture(f"the {rows}-row layer launch first reached")
            fold = self._fold_build(rows, kind, bf16_exp, aux_ld)  # (the pooler whole: no pshard / bfree)
            self._layer[key] = build_layer(
                LayerBuild(
                    tokens=rows,
                    q_len=q_len,
                    npes=self.npes,
                    next_k1=next_k1,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    trace=bool(TRACE_DIR),
                    fp8_dense=self.fp8_dense,
                    tpx=self.tpx,
                    defer_k1=DEFER_K1,
                    xq_pre=XQ_PRE,
                    ug_dyn=UG_DYN,
                    pshard=self._pshard(rows) and not fold,
                    kind=kind,
                    kv_rows=self.kv_rows,
                    swa_rows=self.swa_rows,
                    kv5d=self.kv5d,
                    pf=CODE_PREFETCH,
                    plan_in=ATTN_PLAN,
                    bf16_exp=bf16_exp,
                    buddy=self.buddy_w is not None and (not bf16_exp or BUDDY_BF16),  # (bf16 copies: BUDDY_BF16)
                    **k2_router_opts(rows),
                    **merged_handoff_opts(),
                    bfree=K2_BFREE and self._pshard(rows) and not fold,
                    **({"aux_ld": aux_ld} if aux_ld else {}),
                    **({"fold": True} if fold else {}),
                )  # fmt: skip
            )
            if self.kv_rows or self.swa_rows:  # (a head-major pool: these builds' symbols carry _hm<rows> / _hs<rows>)
                logging.getLogger(__name__).info(
                    "Muse Spark layer build: %d rows, kind %r, kv_rows %d, swa_rows %d", rows, kind, self.kv_rows,
                    self.swa_rows,
                )  # fmt: skip
        return self._layer[key]

    def layer_loop_kernel(self, rows: int, q_len: int, kind: str = ""):
        key = (rows, q_len, self.kv_rows, self.swa_rows, kind)
        if key not in self._layer_loop:
            from sgl_amd_mono.muse_spark.gfx1250.layer import (
                LayerLoopBuild,
                build_layer_loop,
            )

            no_capture(f"the {rows}-row persistent layer loop first reached")
            self._layer_loop[key] = build_layer_loop(
                LayerLoopBuild(
                    tokens=rows,
                    q_len=q_len,
                    npes=self.npes,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    trace=bool(TRACE_DIR),
                    fp8_dense=self.fp8_dense,
                    tpx=self.tpx,
                    defer_k1=DEFER_K1,
                    xq_pre=XQ_PRE,
                    ug_dyn=UG_DYN,
                    pshard=self._pshard(rows),
                    kv_rows=self.kv_rows,
                    swa_rows=self.swa_rows,
                    kv5d=self.kv5d,
                    plan_in=ATTN_PLAN,
                    buddy=self.buddy_w is not None,  # (the loop runs MXFP4 layers only)
                    **loop_opts(rows, self._pshard(rows)),
                    **({"kind": kind} if kind else {}),
                )
            )
        return self._layer_loop[key]

    def _loop_kind(self, i: int, rows: int, q_len: int):
        """The loop build layer ``i`` would run in (``LayerLoopBuild.kind``), None: no loop at this shape. LOOP_SPLIT:
        the sliding layers of a split-build step take the sliding loop and its full layers none (a segment is a run
        of sliding layers); the wider steps take the general loop under LOOP_VERIFY only. Else LOOP_VERIFY's (and
        q_len 1's) general loop for every layer."""
        if q_len == 1:
            return ""
        if not (q_len == 8 and self.loop_verify):
            return None
        kind = self._kind(i, rows, q_len)
        if not self.loop_split:
            return ""
        if kind == "sliding":
            return "sliding"
        return "" if kind == "" and LOOP_VERIFY else None

    def can_loop_layer(self, i: int, rows: int, q_len: int) -> bool:
        """Whether layer ``i`` can participate in a persistent multi-layer loop launch (a segment's layers share
        one ``_loop_kind``: a step's layers are all "" or all split, the full ones outside every loop)."""
        return (
            self.use_loop
            and self.use_kernels
            and self._loop_kind(i, rows, q_len) is not None
            and i < len(self.modules) - 1
            and self.views[i].kind == "mxfp4"
            and self.merged(i, rows, q_len)
            and self._next_k1(i)
        )

    def _pf_note(self, i: int, rows: int, kernel) -> None:
        """After an EAGER merged launch of layer i (its kernel now loaded): if layer i - 1 was a merged launch, its
        table entry gets this kernel's code range (a host write once per (rows, layer), never under capture: the
        captured graphs read the table the warm-up runs wrote)."""
        if torch.cuda.is_current_stream_capturing():
            return
        prev, self._pf_prev = self._pf_prev, (rows, i)
        if prev != (rows, i - 1) or prev in self._pf_filled:
            return
        import re

        from sgl_amd_mono.common.code_addr import all_kernels
        from sgl_amd_mono.muse_spark.gfx1250.layer import pf_entry

        arts = list(getattr(kernel, "_mem_cache", {}).values())
        if not arts:
            return
        m = re.search(r"(muse_spark_layer\w*)", arts[0]._ir_text)
        if m is None:
            return
        name = m.group(1)
        if name not in self._pf_code:
            hits = [v for k, v in all_kernels().items() if name in k]
            if len(hits) != 1 or len(hits[0]) != 1:
                self._pf_filled.add(
                    prev
                )  # not found or ambiguous: leave the entry 0 (no prefetch)
                return
            self._pf_code[name] = hits[0][0]
        addr, nbytes = self._pf_code[name]
        off = pf_entry(rows, i - 1)
        e = torch.tensor([addr, nbytes], dtype=torch.int64)
        self.scratch_k1[off : off + 16].copy_(e.view(torch.uint8), non_blocking=False)
        self._pf_filled.add(prev)

    def _kind(self, i: int, rows: int, q_len: int) -> str:
        """Layer i's build kind at 8 rows a request and at most 7 requests: "sliding" (its own build:
        the full layers' attention paths compiled out) or "full" (the sliding paths out, the job mapping
        in whole groups of 8 partitions); else "" (one build for every layer)."""
        if not SPLIT_BUILDS or q_len != 8 or rows // q_len > 7 or self.caches is None:
            return ""
        return "sliding" if self.caches[i][2] else "full"

    def _build_tpx(self) -> None:
        """The TP-experts slices (``weights.tp_expert_copies``, ~0.8 GB a layer): taken
        here, at the first bind (an eager forward every rank runs: the all-to-alls are
        collective), from the memory SGLang leaves outside its static fraction once the
        KV cache is sized -- the static fraction has no room for them before."""
        import time

        from sglang.srt.runtime_context import get_parallel

        from sgl_amd_mono.muse_spark.weights import tp_expert_copies

        t0 = time.time()
        free0 = torch.cuda.mem_get_info(self.device)[0]
        group = get_parallel().tp_group.device_group if self.npes > 1 else None
        self.tpx_w = tp_expert_copies(
            self.views,
            self.modules,
            self.rank,
            self.npes,
            group,
            bf16=BF16_K2 or BF16_MONO,
            bf16_fp8=BF16_FP8,
        )
        torch.cuda.synchronize(self.device)
        gb = sum(sum(t.numel() for t in w) for w in self.tpx_w if w is not None) / 2**30
        free1 = torch.cuda.mem_get_info(self.device)[0]
        print(f"[muse mono] rank {self.rank}: TP experts slices {gb:.1f} GiB in {time.time() - t0:.1f} s; device free {free0 / 2**30:.1f} -> {free1 / 2**30:.1f} GiB", flush=True)  # fmt: skip

    def _pshard(self, rows: int) -> bool:
        """The sharded pooler at this width: S <= 16 only (with the boundary split, a 64-row
        launch's waits never complete at TP 8 -- under investigation; 32 / 64 rows keep the
        replicated pooler)."""
        return self.pshard and rows <= 16

    def _router_w(self, i: int):
        """Layer i's router for K2: under FP8R its packed copy (``fp8_quant.pack_router_gfx1250``: every FP8R K2 build
        reads that layout), else the model's weight."""
        L = self.views[i]
        return L.w_router_k if self.fp8_dense else L.w_router

    def _pool_w(self, i: int, rows: int):
        """Layer i's pooler for K2: the rank's row slice (sharded: a view of the model's weight), or the weight."""
        L = self.views[i]
        if self._pshard(rows):
            return self.pool_rows[i]
        return L.w_pool_fp8 if self.fp8_dense else L.w_pool

    def _experts(self, i: int) -> tuple:
        """Layer ``i``'s w13, s13, w2, s2 pointers: EP's whole local experts, or under TP
        experts the rank's slices of every expert."""
        if self.tpx:
            w = self.tpx_w[i] if self.tpx_w is not None else None
            if w is None:
                raise RuntimeError(
                    f"Muse Spark layer {i}: TP-experts launch without its slices"
                )
            return tuple(_ptr(t) for t in w)
        L = self.views[i]
        return (
            _ptr(L.w13),
            0 if L.s13 is None else _ptr(L.s13),
            _ptr(L.w2),
            0 if L.s2 is None else _ptr(L.s2),
        )

    def _load_buddy(self) -> dict:
        """Every MXFP4 layer's experts of the ring predecessor (rank r - 1), copied once: each rank sends its own
        (w13, s13, w2, s2) to rank r + 1 over the TP group's device communicator; a byte sum of every tensor checks
        each copy against its owner's. The bf16-expert layers K3 runs (``BUDDY_BF16``: layers 0 and 61) take copies of
        their (w13, w2) too (no scales: their ``k3_budtab`` scale entries are 0, which the bf16 path never reads)."""
        import time

        t0, out = time.time(), {}
        self._buddy_raw = {}  # layer -> the copies' bytes (uint8, the owner's shapes): ``BuddySync`` refills these
        for i, L in enumerate(self.views):
            if L.kind == "bf16":
                if not BUDDY_BF16:
                    continue
            elif L.kind != "mxfp4" or L.s13 is None or L.s2 is None:
                continue
            got = [torch.empty_like(t) for t in self._buddy_own(i)]
            self._buddy_raw[i] = got
            it = iter(got)
            out[i] = tuple(
                None if o is None else next(it).view(o.dtype).view(o.shape) for o in self._buddy_src(i)
            )
        self._buddy_copy(list(out))
        if self.rank == 0:
            total = sum(g.numel() for got in self._buddy_raw.values() for g in got)
            print(
                f"[muse mono] K3 buddy: every rank holds its ring predecessor's experts too ({len(out)} layers, "
                f"{total / 2**30:.1f} GiB a rank, {time.time() - t0:.1f} s, byte sums checked)",
                flush=True,
            )
        return out

    def _buddy_src(self, i: int) -> tuple:
        """Layer ``i``'s own (w13, s13, w2, s2); a bf16-expert layer's scales are None."""
        L = self.views[i]
        if L.kind == "bf16":
            return (L.w13, None, L.w2, None)
        return (L.w13, L.s13, L.w2, L.s2)

    def _buddy_own(self, i: int) -> list:
        """Layer ``i``'s own expert tensors as bytes (the scales of an MXFP4 layer too): the live expert tensors
        SGLang's placement moves in place."""
        return [t.view(torch.uint8) for t in self._buddy_src(i) if t is not None]

    def _buddy_ring(self):
        """(TP device group, rank r + 1, rank r - 1) as global ranks: the buddy copies' ring."""
        import torch.distributed as dist
        from sglang.srt.distributed import get_tp_group

        group = get_tp_group().device_group
        n, me = self.npes, self.rank
        return group, dist.get_global_rank(group, (me + 1) % n), dist.get_global_rank(group, (me - 1) % n)

    def _buddy_copy(self, layers: list) -> None:
        """Copy the ring predecessor's experts of ``layers`` (the same list on every rank) into this rank's buddy
        tensors, in place: each rank sends its own (w13, s13, w2, s2) to rank r + 1 over the TP group's device
        communicator; a byte sum of every tensor checks each copy against its owner's."""
        import torch.distributed as dist

        group, nxt, prv = self._buddy_ring()
        n, me = self.npes, self.rank
        sums_own, sums_got = [], []
        for i in layers:
            own, got = self._buddy_own(i), self._buddy_raw[i]
            ops = []
            for a, b in zip(own, got):
                ops += [dist.P2POp(dist.isend, a.contiguous(), nxt, group), dist.P2POp(dist.irecv, b, prv, group)]
            for w in dist.batch_isend_irecv(ops):
                w.wait()
            sums_own.append(_sums4(own))
            sums_got.append(_sums4(got))
        own_s = torch.stack(sums_own) if sums_own else torch.zeros(0, 4, dtype=torch.int64, device=self.device)
        got_s = torch.stack(sums_got) if sums_got else own_s.clone()
        every = [torch.empty_like(own_s) for _ in range(n)]
        dist.all_gather(every, own_s, group=group)
        if not torch.equal(every[(me - 1) % n], got_s):
            raise RuntimeError(f"Muse Spark K3 buddy: rank {me}'s copies of rank {(me - 1) % n}'s experts differ")

    def _buddy_stale(self, layers=None, chunk: int = 64 << 20) -> list:
        """The layers (``layers``, the same list on every rank; None: all) whose buddy copies differ in any byte from
        rank r - 1's live experts (collective: every rank sends its own experts again, ``chunk`` bytes at a time, and
        compares what it receives with its copies)."""
        import torch.distributed as dist

        group, nxt, prv = self._buddy_ring()
        stale = []
        for i in sorted(self._buddy_raw) if layers is None else layers:
            same = True
            for a, b in zip(self._buddy_own(i), self._buddy_raw[i]):
                a, b = a.contiguous().view(-1), b.view(-1)
                tmp = torch.empty(min(chunk, b.numel()), dtype=torch.uint8, device=b.device)
                for s in range(0, b.numel(), chunk):
                    e = min(s + chunk, b.numel())
                    ops = [dist.P2POp(dist.isend, a[s:e], nxt, group), dist.P2POp(dist.irecv, tmp[: e - s], prv, group)]
                    for w in dist.batch_isend_irecv(ops):
                        w.wait()
                    same = same and torch.equal(tmp[: e - s], b[s:e])
            if not same:
                stale.append(i)
        return stale

    def _register_buddy_sync(self):
        """SGLang's expert placement moves a layer's experts between ranks in place, which leaves the buddy copies
        in the old placement: ``BuddySync`` on its post-placement hook copies a re-placed layer's predecessor
        experts again."""
        try:
            from sglang.srt.rocm_muse_spark.expert_placement import register_post_placement
        except ImportError as e:
            raise RuntimeError(
                "Muse Spark K3 buddy: SGLang has no expert_placement.register_post_placement (the buddy copies' "
                "refresh after an expert placement); unset SGLANG_AMD_MONO_MUSE_K3_BUDDY"
            ) from e
        sync = BuddySync(self, check=BUDDY_CHECK)
        register_post_placement(sync)
        if self.rank == 0:
            print(f"[muse mono] K3 buddy: post-placement refresh registered ({len(sync.layer_of)} layers)", flush=True)
        return sync

    def _write_budtab(self) -> None:
        """K3's buddy table (``k3_budtab`` in K3's scratch, read by every K3 build with ``K3Build.buddy``): row
        ``layer % LAYER_SLOTS`` holds the int64 addresses of rank r - 1's w13, s13, w2, s2 copies of that layer.
        Written once, before any launch or capture."""
        from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_scratch_layout

        off, _ = k3_scratch_layout()["k3_budtab"]  # (every TP size)
        tab = torch.zeros(LAYER_SLOTS * 4, dtype=torch.int64)
        for i, w in self.buddy_w.items():
            tab[(i % LAYER_SLOTS) * 4 : (i % LAYER_SLOTS) * 4 + 4] = torch.tensor(
                [0 if t is None else _ptr(t) for t in w], dtype=torch.int64
            )
        self.scratch_k3[off : off + tab.numel() * 8].copy_(tab.view(torch.uint8).to(self.device))
        torch.cuda.synchronize(self.device)

    def experts_buddy(self, i: int) -> tuple:
        """Layer ``i``'s ring-predecessor w13, s13, w2, s2 pointers (K3's buddy arguments)."""
        if self.buddy_w is None or i not in self.buddy_w:
            raise RuntimeError(f"Muse Spark layer {i}: no K3 buddy copies (SGLANG_AMD_MONO_MUSE_K3_BUDDY)")
        return tuple(0 if t is None else _ptr(t) for t in self.buddy_w[i])

    @staticmethod
    def _k2_layer(view) -> bool:
        """Whether a layer's K2 runs as a launch (MXFP4 layers, and the bf16-expert ones under BF16_K2 / BF16_MONO)."""
        return view.kind == "mxfp4" or BF16_K2 or BF16_MONO

    def _runs(self, i: int) -> bool:
        """Whether layer ``i`` takes the kernels (a covered layer K2 runs as a launch); else SGLang's layer."""
        return self.use_kernels and i in self.covered and self._k2_layer(self.views[i])

    def merged(self, i: int, rows: int, q_len: int) -> bool:
        """Layer ``i`` runs as one launch (the attention, K2, K3 and, when the next
        layer takes the kernels too, its K1)."""
        L = self.views[i]
        return (
            self.use_layer
            and i in self.covered
            and (L.kind == "mxfp4" or (BF16_MONO and not self.tpx and rows <= 16))
            and rows % q_len == 0
        )

    def _next_k1(self, i: int) -> bool:
        return i + 1 < len(self.views) and self._runs(i + 1)

    def precompile(self, rows: int, q_len: int = 8) -> None:
        """Compile every launch of a width (FlyDSL's disk cache then serves the
        other ranks and the next start)."""
        if not self.use_kernels or not any(self._runs(i) for i in range(len(self.views))):
            return
        if self.cover == "moe":
            # SGLang's attention, then K2 and K3 (the bf16-expert layers: K2, then SGLang's experts)
            compile_only(self.k2_kernel(rows))
            if any(self._runs(i) and v.kind == "mxfp4" for i, v in enumerate(self.views)):
                compile_only(self.k3_kernel(rows))
            return
        compile_only(self.k1_kernel(rows))
        if rows % q_len == 0:
            if ATTN_PLAN:
                compile_only(self.plan_kernel(rows, q_len))
            compile_only(self.kattn_kernel(rows, q_len))
            if self.use_layer:
                for next_k1, kind, bf16_exp in {
                    (
                        self._next_k1(i),
                        self._kind(i, rows, q_len),
                        self.views[i].kind == "bf16",
                    )
                    for i in range(len(self.views))
                    if self.merged(i, rows, q_len)
                }:
                    compile_only(
                        self.layer_kernel(rows, q_len, next_k1, kind, bf16_exp=bf16_exp)
                    )
                if self.use_loop:
                    for kind in sorted(
                        {
                            self._loop_kind(i, rows, q_len)
                            for i in range(len(self.views))
                            if self.can_loop_layer(i, rows, q_len)
                        }
                    ):
                        compile_only(self.layer_loop_kernel(rows, q_len, kind))
        if not (self.use_layer and rows % q_len == 0):
            compile_only(self.k2_kernel(rows))
            compile_only(self.k3_kernel(rows))
        elif any(
            not self.merged(i, rows, q_len) and self._runs(i)
            for i in range(len(self.views))
        ):
            compile_only(self.k2_kernel(rows))

    def set_aux(self, layers, widths, q_len: int) -> None:
        """(AUX_FOLD) The DFlash aux capture after ``layers``, packed [rows, len(layers) x HIDDEN] bf16: those layers'
        merged verify launches store it in their FFN boundary, their aux builds compiled here. Called at bind (the
        first routed step, eager, before any capture: the capture layers are set after the build)."""
        layers = sorted(int(i) for i in layers)
        if not (AUX_FOLD and q_len == 8 and layers and self.use_kernels and self.use_layer):
            return
        self.aux_ld = len(layers) * HIDDEN
        # (ONEOBJ) every MXFP4 layer's verify launch takes the aux build: compile those keys too
        built = layers
        if ONEOBJ and not self.fold_kinds:
            built = sorted(set(layers) | {i for i, v in enumerate(self.views) if v.kind == "mxfp4"})
        # (each rank starts at its own share of the widths, as the build's precompile does)
        widths = list(widths)
        start = len(widths) * self.rank // max(self.npes, 1)
        for rows in widths[start:] + widths[:start]:
            if rows % q_len:
                continue
            for next_k1, kind, bf16_exp in {
                (self._next_k1(i), self._kind(i, rows, q_len), self.views[i].kind == "bf16")
                for i in built
                if i < len(self.views) and self._runs(i) and self.merged(i, rows, q_len)
            }:
                compile_only(self.layer_kernel(rows, q_len, next_k1, kind, bf16_exp=bf16_exp, aux_ld=self.aux_ld))

    # ---------------------------------------------------------------- caches
    def cache_reasons(self, backend, pool) -> list[str]:
        """Why the kernels cannot read this backend's caches (empty: they can)."""
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

        if not isinstance(backend, AiterAttnBackend):
            return [
                f"attention backend {type(backend).__name__}, the kernels read the aiter backend's caches"
            ]
        why = []
        page, cache_dtype = (PAGE5, torch.bfloat16) if self.kv5d else (PAGE, FP8_CACHE)
        if backend.page_size != page:
            why.append(f"page size {backend.page_size}, built for {page}")
        if backend.kv_cache_dtype != cache_dtype:
            why.append(f"KV cache {backend.kv_cache_dtype}, built for {cache_dtype}")
        if not backend.use_triton_unified_attention:
            why.append("the kernels mirror aiter's unified attention")
        if not backend.use_sliding_window_kv_pool or type(pool).__name__ != "SWAKVPool":
            return why + [
                f"KV pool {type(pool).__name__}, the kernels read the sliding-window pool"
            ]
        m = pool.full_to_swa_index_mapping
        if (
            m is None
            or m.dtype not in (torch.int32, torch.int64)
            or not m.is_contiguous()
        ):
            why.append("no contiguous int32 / int64 full-to-SWA slot table")
        for name in ("k_scale", "v_scale"):
            s = getattr(backend, name, None)
            if s is not None and (
                not isinstance(s, torch.Tensor) or s.numel() != 1 or float(s) != 1.0
            ):
                why.append(
                    f"backend {name} {s}: the kernels write the cache at unit scale"
                )
        for i, layer in enumerate(self.modules):
            attn = layer.self_attn.attn
            if attn.k_scale is not None or attn.v_scale is not None:
                why.append(f"layer {i}: a per-layer K / V scale")
            _, is_swa = pool.layers_mapping[attn.layer_id]
            if is_swa != (attn.sliding_window_size == WINDOW):
                why.append(
                    f"layer {i}: pool {'sliding' if is_swa else 'full'} vs window {attn.sliding_window_size}"
                )
            k, v = pool.get_kv_buffer(attn.layer_id)
            if self.kv5d:
                # SGLang's vectorized_5d: K [page][head][dim / 8][key][8], V [page][head][key / 8][dim][8]
                want = {
                    "K": (LOCAL_KV_HEADS, HEAD_DIM // 8, PAGE5, 8),
                    "V": (LOCAL_KV_HEADS, PAGE5 // 8, HEAD_DIM, 8),
                }
                for t, what in ((k, "K"), (v, "V")):
                    if not (
                        t.dtype == torch.bfloat16
                        and t.is_contiguous()
                        and t.dim() == 5
                        and tuple(t.shape[1:]) == want[what]
                    ):
                        why.append(f"layer {i} {what} cache: {t.dtype} {tuple(t.shape)}, want contiguous bfloat16 [pages, {', '.join(map(str, want[what]))}] (SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d)")  # fmt: skip
                continue
            for t, what in ((k, "K"), (v, "V")):
                hm = (
                    t.dim() == 3 and kv_head_major_rows(t) > 0
                )  # (a full or a sliding pool head-major)
                if not (t.dtype == FP8_CACHE and (t.is_contiguous() or hm) and t.dim() == 3 and tuple(t.shape[-2:]) == (LOCAL_KV_HEADS, HEAD_DIM)):  # fmt: skip
                    why.append(f"layer {i} {what} cache: {t.dtype} {tuple(t.shape)} {t.stride()}, want contiguous (or a full layer's head-major) {FP8_CACHE} [*, {LOCAL_KV_HEADS}, {HEAD_DIM}]")  # fmt: skip
        return why

    def bind(self, backend, pool) -> None:
        """The layers' caches, windows and the SWA slot table, after SGLang sized them."""
        no_capture("the caches bound")
        hm_rows, hs_rows, all_rows = set(), set(), set()
        self.caches, self.windows = [], []
        for layer in self.modules:
            attn = layer.self_attn.attn
            _, is_swa = pool.layers_mapping[attn.layer_id]
            k, v = pool.get_kv_buffer(attn.layer_id)
            self.caches.append((_ptr(k), _ptr(v), bool(is_swa)))
            if self.kv5d:
                pass  # (one layout: no head-major planes)
            elif not is_swa:
                hm_rows |= {kv_head_major_rows(k), kv_head_major_rows(v)}
            else:
                hs_rows |= {kv_head_major_rows(k), kv_head_major_rows(v)}
            if not self.kv5d:
                all_rows |= {int(k.shape[0]), int(v.shape[0])}  # (fp8 [rows, heads, dim], either layout)
            w = int(attn.sliding_window_size or -1)
            self.windows.append(w if w > 0 else 0)
        # a head-major full pool ([head][row][dim] storage, seen as [row][head][dim]): its rows (the
        # kernels' plane), every full layer's alike; else NHD (0)
        if len(hm_rows) > 1:
            raise RuntimeError(
                f"Muse Spark: the full layers' KV buffers mix layouts / sizes {sorted(hm_rows)}"
            )
        self.kv_rows = hm_rows.pop() if hm_rows else 0
        if len(hs_rows) > 1:
            raise RuntimeError(
                f"Muse Spark: the sliding layers' KV buffers mix layouts / sizes {sorted(hs_rows)}"
            )
        self.swa_rows = hs_rows.pop() if hs_rows else 0
        # K1, K1T and the L0 table front store a layer's fp8 KV through one buffer resource at a u32 byte offset:
        # (head rows + slot) HEAD_DIM + d on a head-major pool, (slot heads + head) HEAD_DIM + d on NHD. A layer's
        # buffer past 2^32 bytes would wrap silently, so it is refused (TP 8: 2 heads x 64 B a row, at most 2^25 rows)
        rows_max = (1 << 32) // (LOCAL_KV_HEADS * HEAD_DIM)
        over = sorted(r for r in all_rows if r > rows_max)
        if over:
            raise RuntimeError(
                f"Muse Spark: KV buffers of {over} rows exceed the kernels' u32 byte offsets (at most {rows_max} rows "
                f"of {LOCAL_KV_HEADS} heads x {HEAD_DIM} B)"
            )
        if self.kv_rows or self.swa_rows:
            logging.getLogger(__name__).info(
                "Muse Spark KV head-major: full kv_rows %d, sliding swa_rows %d (at most %d rows)",
                self.kv_rows, self.swa_rows, rows_max,
            )  # fmt: skip
        self.swa_map = pool.full_to_swa_index_mapping
        self.backend, self.pool = backend, pool
        if self.tpx and self.tpx_w is None:
            self._build_tpx()
        if self.pshard and self.pool_rows is None:
            n = MOE_HIDDEN // self.npes
            self.pool_rows = [
                v.w_pool[self.rank * n : (self.rank + 1) * n].contiguous() if self._k2_layer(v) else None for v in self.views
            ]  # fmt: skip
        if self.use_loop:
            self._build_desc_tables()
        if CREC and self.use_kernels and getattr(self, "_crec_host", None) is None:
            # (CREC) the step's c set lands here (end_step); pinned before any capture
            from sgl_amd_mono.muse_spark.gfx1250.device import ROT_SEEN

            self._crec_word = ROT_SEEN
            self._crec_host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
            self._start_crec_thread()
        if TRACE_DIR and self.use_kernels:
            # the pinned host buffers before any capture (no host allocation inside
            # one); the save thread is CPU-only, so it may run through the captures
            regions = {
                "k1": self.scratch_k1,
                "attn": self.scratch_attn,
                "k2": self.scratch_k2,
                "k3": self.scratch_k3,
            }
            self._trace_host = {k: torch.empty(TRACE_LAYERS * BLOCKS * TRACE_SLOTS * 8, dtype=torch.uint8, pin_memory=True) for k in regions}  # fmt: skip
            self._trace_epoch_host = torch.empty_like(
                self.epoch, device="cpu", pin_memory=True
            )
            self._start_trace_thread()

    # ---------------------------------------------------------------- stage trace
    def _trace_regions(self):
        from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_scratch_layout
        from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import k2_scratch_layout

        rows, q_len = self._trace_shape

        def region(buf, layout, name):
            off, nbytes = layout[name]
            return buf[off : off + nbytes]

        return {
            "k1": region(self.scratch_k1, k1_scratch_layout(), "k1_trace"),
            "attn": region(
                self.scratch_attn, kattn_scratch_layout(rows, q_len), "attn_trace"
            ),
            "k2": region(self.scratch_k2, k2_scratch_layout(), "k2_trace"),
            "k3": region(self.scratch_k3, k3_scratch_layout(), "k3_trace"),
        }

    def _trace_copy_out(self) -> None:
        """Enqueue, in stream order after the step's last launch (inside the graph when
        capturing), the stamp regions' copies to pinned host buffers. A side thread's
        own device copies stalled the ranks' chains (blit kernels / the GIL) and
        skewed what they measured; these copies cost the step a little and nothing
        inside a launch."""
        if self._trace_shape is None:
            return
        for k, v in self._trace_regions().items():
            self._trace_host[k][: v.numel()].copy_(v, non_blocking=True)
        self._trace_epoch_host.copy_(self.epoch, non_blocking=True)

    def _start_crec_thread(self) -> None:
        """(SGLANG_AMD_MONO_MUSE_CREC) once a second the last step's c set (the host copy ``end_step`` enqueues,
        then cleared here); once a minute, when new steps were sampled, one line per rank: the sampled steps per c
        set. One c: the merged layer's placement class on this rank's graph stream (unrotated roles: (-c) & 3, best
        0); several: c changed within a step. A daemon thread that never touches the device."""
        import collections
        import threading
        import time

        def loop():
            hist, new, t0 = collections.Counter(), 0, time.time()
            while True:
                time.sleep(1.0)
                m = int(self._crec_host[0])
                if m:
                    self._crec_host[0] = 0
                    hist[m] += 1
                    new += 1
                if new and time.time() - t0 >= 60.0:
                    sets = {str([c for c in range(8) if k >> c & 1]): n for k, n in sorted(hist.items())}
                    print(f"[muse c-record] rank {self.rank}: sampled steps per c set {sets}", flush=True)
                    new, t0 = 0, time.time()

        threading.Thread(target=loop, name="muse-c-record", daemon=True).start()

    def _start_trace_thread(self) -> None:
        """Save the host copies of the stamps to ``TRACE_DIR/rank<r>.pt`` every two
        seconds (a daemon thread that never touches the device)."""
        import threading
        import time

        os.makedirs(TRACE_DIR, exist_ok=True)

        def loop():
            path = os.path.join(TRACE_DIR, f"rank{self.rank}.pt")
            while True:
                time.sleep(2.0)
                host = getattr(self, "_trace_host", None)
                if host is None or self._trace_shape is None:
                    continue
                rows, q_len = self._trace_shape
                try:
                    snap = {k: v.clone() for k, v in host.items()}
                    snap["epoch"] = self._trace_epoch_host.clone()
                    snap.update(
                        rank=self.rank, npes=self.npes, time=time.time(), rows=rows, q_len=q_len,
                        windows=list(self.windows), swa=[bool(c[2]) for c in self.caches],
                        kinds=[v.kind for v in self.views], use_layer=self.use_layer,
                    )  # fmt: skip
                    torch.save(snap, path + ".tmp")
                    os.replace(path + ".tmp", path)
                except Exception as e:  # noqa: BLE001 - a diagnostic thread never takes the server down
                    print(
                        f"[muse mono trace] rank {self.rank}: snapshot failed: {e!r}",
                        flush=True,
                    )
                    time.sleep(10.0)

        threading.Thread(
            target=loop, name=f"muse-mono-trace-{self.rank}", daemon=True
        ).start()

    # ---------------------------------------------------------------- launches
    def _attn_args(self, i: int, rows: int, forward_batch, q_len: int) -> tuple:
        """K-attn's arguments after q and o for layer ``i``: the cache, the page
        table, the lengths, the window, the scale, the scratch."""
        fwd = self.backend.forward_metadata
        k_cache, v_cache, is_swa = self.caches[i]
        table = fwd.swa_page_table if is_swa else fwd.kv_indices
        if (
            table is None
            or table.dtype != torch.int32
            or table.dim() != 2
            or not table.is_contiguous()
        ):
            raise RuntimeError(f"K-attn layer {i}: page table {None if table is None else (table.dtype, tuple(table.shape))}")  # fmt: skip
        lens = forward_batch.seq_lens
        if lens.dtype not in (torch.int32, torch.int64) or lens.numel() * q_len < rows:
            raise RuntimeError(f"K-attn: seq_lens {lens.dtype} {tuple(lens.shape)}")
        extra = q_len if forward_batch.forward_mode.is_target_verify() else 0
        scale = float(self.modules[i].self_attn.attn.scaling)
        return (
            k_cache, v_cache, _ptr(table), table.shape[1], table.numel() * 4, _ptr(lens),
            int(lens.dtype == torch.int64), extra, self.windows[i], 0, _f32_bits(scale),
            _ptr(self.scratch_attn),
        )  # fmt: skip

    def launch(
        self,
        *,
        i: int,
        rows: int,
        q_len: int,
        positions,
        forward_batch,
        stream,
        attn_input,
        pre_norm_dtype,
        aux=None,
        aux_slot: int = -1,
    ):
        """Layer ``i`` on ``rows`` rows (``q_len`` a request): (stream, next
        layer's attention input). With ``aux`` and ``aux_slot >= 0`` the layer's
        updated stream, rounded to bf16, also goes to ``aux[:, slot x HIDDEN:][:, :HIDDEN]``
        (the DFlash capture): stored by the launch's FFN boundary (AUX_FOLD), else copied."""
        stream, attn_input = self._launch(
            i=i, rows=rows, q_len=q_len, positions=positions, forward_batch=forward_batch, stream=stream,
            attn_input=attn_input, pre_norm_dtype=pre_norm_dtype, aux=aux, aux_slot=aux_slot,
        )  # fmt: skip
        if aux is not None and aux_slot >= 0 and not self._aux_stored:
            aux[:, aux_slot * HIDDEN : (aux_slot + 1) * HIDDEN].copy_(stream)
        return stream, attn_input

    def _launch(self, *, i, rows, q_len, positions, forward_batch, stream, attn_input, pre_norm_dtype, aux, aux_slot):
        L = self.views[i]
        self._aux_stored = False
        kernels = self.use_kernels and rows % q_len == 0
        if not (kernels and self._runs(i)):
            out = self.modules[i](
                positions, stream, forward_batch, attn_input=attn_input,
                ffn_boundary=self.boundaries[i], pre_norm_dtype=pre_norm_dtype,
            )  # fmt: skip
            # newer SGLang layers also return an FP8 copy of the next attention input
            return out[0], out[1]
        if self.pool is None:
            raise RuntimeError("Muse Spark monokernels: launch before bind")
        if not (
            stream.dtype == torch.float32
            and stream.is_contiguous()
            and tuple(stream.shape) == (rows, HIDDEN)
        ):
            raise RuntimeError(
                f"Muse Spark launch: stream {tuple(stream.shape)} {stream.dtype}"
            )
        if not (attn_input.dtype == torch.bfloat16 and attn_input.is_contiguous() and tuple(attn_input.shape) == (rows, HIDDEN)):  # fmt: skip
            raise RuntimeError(
                f"Muse Spark launch: attention input {tuple(attn_input.shape)} {attn_input.dtype}"
            )
        slots = forward_batch.out_cache_loc
        if slots.dtype not in (torch.int32, torch.int64) or slots.numel() < rows:
            raise RuntimeError(
                f"Muse Spark launch: out_cache_loc {slots.dtype} {tuple(slots.shape)}"
            )
        if SKIP_LAYERS:
            return stream, attn_input
        if TRACE_DIR:
            self._trace_shape = (rows, q_len)
        k_cache, v_cache, is_swa = self.caches[i]
        m = self.swa_map
        cur = torch.cuda.current_stream()
        cos_sin = L.cos_sin if L.cos_sin is not None else self.any_cos_sin
        if self.cover == "moe":
            o, gate = self._stock_attention(i, positions, attn_input, forward_batch)
            self.o[:rows].copy_(o)
            self.g[:rows].copy_(gate)
            return self._k2_k3(i, rows, stream, pre_norm_dtype, cur)
        if ATTN_PLAN:
            if self._plan_layer < 0:
                self._plan_layer = next(
                    j for j in range(len(self.views)) if self._runs(j)
                )
            if i == self._plan_layer:
                # the step's attention plan, ahead of its first kernel launch (every step reaches this layer once,
                # before any attention: no state to go stale)
                lens = forward_batch.seq_lens
                self._go(
                    self.plan_kernel(rows, q_len),
                    _ptr(lens), int(lens.dtype == torch.int64), q_len if forward_batch.forward_mode.is_target_verify() else 0,
                    max(self.windows), 0, _ptr(self.scratch_attn), stream=cur,
                )  # fmt: skip
        if self._k1_done != i:  # else the previous merged launch ran this layer's K1
            self._go(
                self.k1_kernel(rows),
                _ptr(attn_input), _ptr(self._k1_w(L)), _ptr(cos_sin), _ptr(positions), _ptr(slots), _ptr(m),
                k_cache, v_cache, _ptr(self.q), _ptr(self.k), _ptr(self.v), _ptr(self.g),
                _ptr(self.scratch_k1), _ptr(self.epoch), i, int(L.use_rope), int(is_swa),
                int(slots.dtype == torch.int64), int(m.dtype == torch.int64), stream=cur,
            )  # fmt: skip
        self._k1_done = -1
        last = i == len(self.modules) - 1
        if self.merged(i, rows, q_len):
            next_k1 = self._next_k1(i)
            bf16_exp = L.kind == "bf16"
            L1 = self.views[i + 1] if next_k1 else L
            k_cache1, v_cache1, is_swa1 = (
                self.caches[i + 1] if next_k1 else self.caches[i]
            )
            cos_sin1 = L1.cos_sin if L1.cos_sin is not None else self.any_cos_sin
            # (AUX_FOLD) a capture layer's verify launch takes the aux build, its slot address in ``arg_pad``; (ONEOBJ)
            # every MXFP4 layer's too, arg_pad 0 off the capture layers
            cap = aux is not None and aux_slot >= 0
            one = ONEOBJ and not bf16_exp and not self.fold_kinds
            aux_ld = self.aux_ld if q_len == 8 and (cap or one) else 0
            aux_at = 0
            if aux_ld and cap:
                if not (aux.dtype == torch.bfloat16 and aux.stride(1) == 1 and aux.stride(0) == aux_ld and aux.shape[0] >= rows):  # fmt: skip
                    raise RuntimeError(
                        f"Muse Spark launch: aux {tuple(aux.shape)} {aux.dtype} strides {aux.stride()}, "
                        f"the aux builds store rows {aux_ld} bf16 apart"
                    )
                aux_at = _ptr(aux) + aux_slot * HIDDEN * 2
            kind = self._kind(i, rows, q_len)
            # (FOLD_KINDS) a fold build: the layer's fold weights in ``arg_pad``, the pooler whole
            fold = self._fold_build(rows, kind, bf16_exp, aux_ld)
            if fold and self.fold_w[i] is None:
                raise RuntimeError(f"Muse Spark layer {i}: a {kind} fold build without the layer's fold weights")
            kern = self.layer_kernel(rows, q_len, next_k1, kind, bf16_exp=bf16_exp, aux_ld=aux_ld)
            self._go(
                kern,
                _ptr(self.q), _ptr(self.o), *self._attn_args(i, rows, forward_batch, q_len),
                _ptr(self.g), _ptr(stream), _ptr(L.w_o), _ptr(L.alpha), _ptr(L.beta), _ptr(L.pre_w),
                _ptr(L.w_router) if fold else _ptr(self._router_w(i)), _ptr(self.fold_w[i]) if fold else aux_at, _ptr(L.bias),
                _ptr(L.w_pool) if fold else _ptr(self._pool_w(i, rows)), _ptr(L.xn_w),
                _ptr(self.ids), _ptr(self.scores), _ptr(self.xin), _ptr(self.scratch_k2),
                int(self.modules[i].mlp.local_expert_start), *self._experts(i), _ptr(L.pen_w), _ptr(L.pfw), _ptr(L.alpha2), _ptr(L.beta2), _ptr(L.npw),
                _ptr(L.w_unpool_fp8 if self.fp8_dense else L.w_unpool), _ptr(self.attn_in), _ptr(self.scratch_k3),
                _ptr(self._k1_w(L1)), _ptr(cos_sin1), _ptr(positions), _ptr(slots), _ptr(m), k_cache1,
                v_cache1, _ptr(self.k), _ptr(self.v), _ptr(self.scratch_k1), int(L1.use_rope),
                int(is_swa1), int(slots.dtype == torch.int64), int(m.dtype == torch.int64),
                self.peers.local, _ptr(self.peers.addresses), self.rank, _ptr(self.epoch), i,
                int(last), stream=cur,
            )  # fmt: skip
            if next_k1:
                self._k1_done = i + 1
            if CODE_PREFETCH:
                self._pf_note(i, rows, kern)
            self._aux_stored = aux_at != 0
            return stream, self.attn_in[:rows]
        self._go(
            self.kattn_kernel(rows, q_len),
            _ptr(self.q), _ptr(self.o), *self._attn_args(i, rows, forward_batch, q_len),
            _ptr(self.epoch), i, stream=cur,
        )  # fmt: skip
        return self._k2_k3(i, rows, stream, pre_norm_dtype, cur)

    def _stock_attention(self, i: int, positions, attn_input, forward_batch):
        """The "moe" cover: layer ``i``'s attention front and attention on SGLang's modules, as
        ``MuseSpark1xAttention.forward`` runs them on a decode / verify step before its o norm-gate (the fused
        projection + q / k norms + RoPE + KV cache write where the model takes them, else the unfused ops): the
        attention output and the o_gate rows, bf16 [rows, Q_K] each (K2's inputs)."""
        from sglang.srt.rocm_muse_spark.attention_kv_write import (
            FUSED_QKV_CACHE,
            QK_ROPE_CACHE,
            qk_norm_rope_kv_write,
            qkv_proj_norm_rope_kv_write,
        )
        from sglang.srt.rocm_muse_spark.model import _USE_FUSED_QK_NORM

        a = self.modules[i].self_attn
        fused_qk = QK_ROPE_CACHE and _USE_FUSED_QK_NORM
        projected = (
            qkv_proj_norm_rope_kv_write(a, positions, attn_input, forward_batch)
            if FUSED_QKV_CACHE and fused_qk
            else None
        )
        if projected is not None:
            q, k, v, gate = projected
            written = True
        else:
            qkv, _ = a.qkv_proj(attn_input)
            q, k, v, gate = qkv.split([a.q_size, a.kv_size, a.kv_size, a.q_size], dim=-1)
            out = qk_norm_rope_kv_write(a, positions, q, k, v, forward_batch) if fused_qk else None
            written = out is not None
            q, k = out if written else a.qk_norm_rope(positions, q, k)
        return a.attn(q, k, v, forward_batch, save_kv_cache=not written), gate

    def _k2_k3(self, i: int, rows: int, stream, pre_norm_dtype, cur):
        """Layer ``i``'s K2 and K3 launches on the attention output ``self.o`` and gate ``self.g`` (the bf16-expert
        layers: K2, then SGLang's experts and FFN boundary on K2's bf16 ``xin``; the MXFP4 layers: K3 on K2's MX FP8
        blocks): (stream, next layer's attention input)."""
        L = self.views[i]
        last = i == len(self.modules) - 1
        self._go(
            self.k2_kernel(rows),
            _ptr(self.o), _ptr(self.g), _ptr(stream), _ptr(L.w_o), _ptr(L.alpha), _ptr(L.beta),
            _ptr(L.pre_w), _ptr(self._router_w(i)), 0, _ptr(L.bias), _ptr(self._pool_w(i, rows)),
            _ptr(L.xn_w), _ptr(self.ids), _ptr(self.scores), _ptr(self.xin), _ptr(self.scratch_k2),
            self.peers.local, _ptr(self.peers.addresses), self.rank, _ptr(self.epoch), i, stream=cur,
        )  # fmt: skip
        if self.k2_tap is not None:
            self.k2_tap[i] = stream[:rows].clone()
        if L.kind != "mxfp4":
            return self._bf16_experts(i, rows, stream, pre_norm_dtype)
        self._go(
            self.k3_kernel(rows),
            self.xinq, _ptr(self.ids), _ptr(self.scores), int(self.modules[i].mlp.local_expert_start),
            *self._experts(i), _ptr(L.pen_w), _ptr(stream), _ptr(L.pfw),
            _ptr(L.alpha2), _ptr(L.beta2), _ptr(L.npw), _ptr(L.w_unpool_fp8 if self.fp8_dense else L.w_unpool), _ptr(self.attn_in),
            _ptr(self.scratch_k3), self.peers.local, _ptr(self.peers.addresses), self.rank,
            _ptr(self.epoch), i, int(last), stream=cur,
        )  # fmt: skip
        return stream, self.attn_in[:rows]

    def _bf16_experts(self, i: int, rows: int, stream, pre_norm_dtype):
        """A bf16-expert layer's FFN (layers 0 and 61, whose experts stay bf16) after its
        K2, on K2's routed, normed input: under TP experts ``tpx_bf16`` (whole on every
        rank), else SGLang's bf16 experts and the expert-parallel all-reduce; then the
        unpooler fused into the FFN boundary, as the layer's own forward ends."""
        from sglang.kernels.ops.gemm.unpool_gemm_norm_residual import (
            unpool_gemm_norm_residual,
        )
        from sglang.srt.distributed import (
            get_tp_group,
            tensor_model_parallel_all_reduce,
        )

        from sgl_amd_mono.muse_spark.tpx_bf16 import tpx_moe

        moe, boundary = self.modules[i].mlp, self.boundaries[i]
        if self.tpx:
            w = self.tpx_w[i]
            w13, s13, w2, s2 = w if len(w) == 4 else (w[0], None, w[1], None)
            group = get_tp_group()
            if s13 is not None and self.tpx_fused is not None and rows <= 16:
                # FP8 slices: ug + the mids gather + dn + the y gather in one launch over peer stores
                # (bitwise tpx_moe's: the same GEMVs, torch.all_gather's layouts), then the same _fin
                from sgl_amd_mono.muse_spark import tpx_fp8x
                from sgl_amd_mono.muse_spark.tpx_bf16 import _fin

                pb = self.tpx_fused
                rs, cs = w13.shape[1] // 2, w2.shape[1]
                launch, lay = tpx_fp8x.build_fused(
                    rows, TOP_K, MOE_HIDDEN, rs, cs, self.npes
                )
                launch(
                    _ptr(self.xin), _ptr(self.ids), _ptr(w13), _ptr(s13), _ptr(w2), _ptr(s2), pb.local,
                    _ptr(pb.addresses), self.rank, _ptr(self.epoch), i, stream=torch.cuda.current_stream(),
                )  # fmt: skip
                np_ = rows * TOP_K
                ys = (
                    pb.bytes[lay["yout"] : lay["yout"] + self.npes * np_ * cs * 2]
                    .view(torch.bfloat16)
                    .view(self.npes * np_, cs)
                )
                out = torch.empty(
                    (rows, MOE_HIDDEN), dtype=torch.bfloat16, device=self.device
                )
                _fin[(rows,)](
                    ys,
                    self.scores[:rows],
                    self.views[i].pen_w,
                    out,
                    float(moe.post_expert_norm.eps),
                    MOE_HIDDEN,
                    cs,
                    np_,
                    TOP_K,
                    num_warps=8,
                )
            else:
                out = tpx_moe(
                    self.xin[:rows], self.scores[:rows], self.ids[:rows], w13, w2, self.views[i].pen_w,
                    float(moe.post_expert_norm.eps), lambda t: group.all_gather(t, dim=0), s13, s2,
                )  # fmt: skip
        else:
            out = moe.experts(
                self.xin[:rows],
                self.scores[:rows],
                self.ids[:rows],
                moe.local_expert_start,
                moe.post_expert_norm,
            )
            out = tensor_model_parallel_all_reduce(out)
        boundary._ensure_cached_weights(torch.bfloat16)
        attn_input, stream = unpool_gemm_norm_residual(
            out, moe.post_expert_proj.weight, stream, boundary._cc_post_weight, boundary._cc_pre_weight,
            boundary._cc_alpha, boundary._cc_beta, boundary._post_norm.eps, boundary._pre_norm.eps,
            block_n=64, block_k=128, split_k=4, pre_bf16=pre_norm_dtype is torch.bfloat16, num_warps=16,
        )  # fmt: skip
        return stream, attn_input

    def _build_desc_tables(self) -> None:
        """Build static per-layer descriptor tables on GPU once at ``bind`` (zero weight
        copies, ~16 KB per table; one for sharded pooler <= 16 rows, one for full pooler)."""
        from sgl_amd_mono.muse_spark.gfx1250.layer import pack_layer_desc

        def make_table(use_pshard: bool):
            entries = []
            last_idx = len(self.modules) - 1
            for i, L in enumerate(self.views):
                if L.kind != "mxfp4" or i not in self.covered or not self._next_k1(i):
                    entries.append(None)
                    continue
                k_cache, v_cache, is_swa = self.caches[i]
                L1 = self.views[i + 1]
                k_cache1, v_cache1, is_swa1 = self.caches[i + 1]
                cos_sin1 = L1.cos_sin if L1.cos_sin is not None else self.any_cos_sin
                w_pool = (
                    self.pool_rows[i]
                    if use_pshard
                    else (L.w_pool_fp8 if self.fp8_dense else L.w_pool)
                )
                w13, s13, w2, s2 = self._experts(i)
                scale = float(self.modules[i].self_attn.attn.scaling)
                entries.append(
                    {
                        "k_cache": k_cache,
                        "v_cache": v_cache,
                        "page_table": 0,  # selected dynamically from full_pt / swa_pt by is_swa
                        "w_o": _ptr(L.w_o),
                        "alpha": _ptr(L.alpha),
                        "beta": _ptr(L.beta),
                        "pre_w": _ptr(L.pre_w),
                        "w_router": _ptr(self._router_w(i)),
                        "bias": _ptr(L.bias),
                        "w_pool": _ptr(w_pool),
                        "xn_w": _ptr(L.xn_w),
                        "w13": w13,
                        "s13": s13,
                        "w2": w2,
                        "s2": s2,
                        "pen_w": _ptr(L.pen_w),
                        "pfw": _ptr(L.pfw),
                        "alpha2": _ptr(L.alpha2),
                        "beta2": _ptr(L.beta2),
                        "npw": _ptr(L.npw),
                        "w_unpool": _ptr(
                            L.w_unpool_fp8 if self.fp8_dense else L.w_unpool
                        ),
                        "w1": _ptr(self._k1_w(L1)),
                        "cos_sin1": _ptr(cos_sin1),
                        "k_cache1": k_cache1,
                        "v_cache1": v_cache1,
                        "window": self.windows[i],
                        "is_swa": int(is_swa),
                        "scale_bits": _f32_bits(scale),
                        "last_in": int(i == last_idx),
                        "use_rope1": int(L1.use_rope),
                        "use_swa1": int(is_swa1),
                    }
                )
            return pack_layer_desc(entries, self.device)

        if self.pshard:
            self._desc_table_pshard = make_table(True)
        self._desc_table_full = make_table(False)

    def launch_loop(
        self,
        *,
        start: int,
        end: int,
        rows: int,
        q_len: int,
        positions,
        forward_batch,
        stream,
        attn_input,
    ):
        """Execute contiguous MXFP4 layers ``[start .. end)`` in ONE persistent kernel launch."""
        if self.pool is None:
            raise RuntimeError("Muse Spark monokernels: launch_loop before bind")
        if not (
            stream.dtype == torch.float32
            and stream.is_contiguous()
            and tuple(stream.shape) == (rows, HIDDEN)
        ):
            raise RuntimeError(
                f"Muse Spark launch_loop: stream {tuple(stream.shape)} {stream.dtype}"
            )
        if not (
            attn_input.dtype == torch.bfloat16
            and attn_input.is_contiguous()
            and tuple(attn_input.shape) == (rows, HIDDEN)
        ):
            raise RuntimeError(
                f"Muse Spark launch_loop: attention input {tuple(attn_input.shape)} {attn_input.dtype}"
            )
        slots = forward_batch.out_cache_loc
        if slots.dtype not in (torch.int32, torch.int64) or slots.numel() < rows:
            raise RuntimeError(
                f"Muse Spark launch_loop: out_cache_loc {slots.dtype} {tuple(slots.shape)}"
            )
        if SKIP_LAYERS:
            return stream, attn_input
        if TRACE_DIR:
            self._trace_shape = (rows, q_len)
        cur = torch.cuda.current_stream()
        m = self.swa_map
        if ATTN_PLAN:
            if self._plan_layer < 0:
                self._plan_layer = next(
                    j for j in range(len(self.views)) if self._runs(j)
                )
            if start <= self._plan_layer < end:
                lens = forward_batch.seq_lens
                self._go(
                    self.plan_kernel(rows, q_len),
                    _ptr(lens), int(lens.dtype == torch.int64),
                    q_len if forward_batch.forward_mode.is_target_verify() else 0,
                    max(self.windows), 0, _ptr(self.scratch_attn), stream=cur,
                )  # fmt: skip
        if self._k1_done != start:
            L0 = self.views[start]
            k_cache0, v_cache0, is_swa0 = self.caches[start]
            cos_sin0 = L0.cos_sin if L0.cos_sin is not None else self.any_cos_sin
            self._go(
                self.k1_kernel(rows),
                _ptr(attn_input), _ptr(self._k1_w(L0)), _ptr(cos_sin0), _ptr(positions), _ptr(slots), _ptr(m),
                k_cache0, v_cache0, _ptr(self.q), _ptr(self.k), _ptr(self.v), _ptr(self.g),
                _ptr(self.scratch_k1), _ptr(self.epoch), start, int(L0.use_rope), int(is_swa0),
                int(slots.dtype == torch.int64), int(m.dtype == torch.int64), stream=cur,
            )  # fmt: skip
        self._k1_done = -1
        fwd = self.backend.forward_metadata
        full_table, swa_table = fwd.kv_indices, fwd.swa_page_table
        if swa_table is None and not any(self.caches[k][2] for k in range(start, end)):
            swa_table = full_table
        for tag_name, tbl in (
            ("kv_indices", full_table),
            ("swa_page_table", swa_table),
        ):
            if (
                tbl is None
                or tbl.dtype != torch.int32
                or tbl.dim() != 2
                or not tbl.is_contiguous()
            ):
                raise RuntimeError(
                    f"K-attn loop {tag_name}: {None if tbl is None else (tbl.dtype, tuple(tbl.shape))}"
                )
        lens = forward_batch.seq_lens
        if lens.dtype not in (torch.int32, torch.int64) or lens.numel() * q_len < rows:
            raise RuntimeError(
                f"K-attn loop: seq_lens {lens.dtype} {tuple(lens.shape)}"
            )
        extra = q_len if forward_batch.forward_mode.is_target_verify() else 0
        desc_table = (
            self._desc_table_pshard if self._pshard(rows) else self._desc_table_full
        )
        local_start = int(self.modules[start].mlp.local_expert_start)
        kind = self._loop_kind(start, rows, q_len)
        if kind is None or any(self._loop_kind(k, rows, q_len) != kind for k in range(start, end)):
            raise RuntimeError(f"Muse Spark launch_loop: layers [{start}, {end}) span loop builds")
        kern = self.layer_loop_kernel(rows, q_len, kind)
        self._go(
            kern,
            _ptr(self.epoch), _ptr(desc_table), _ptr(self.q), _ptr(self.o), _ptr(self.g),
            _ptr(lens), _ptr(self.scratch_attn), _ptr(self.scratch_k1),
            _ptr(full_table), _ptr(swa_table),
            self.peers.local, _ptr(self.peers.addresses),
            _ptr(stream), _ptr(self.ids), _ptr(self.scores), _ptr(self.xin), _ptr(self.scratch_k2),
            _ptr(self.attn_in), _ptr(self.scratch_k3),
            _ptr(positions), _ptr(slots), _ptr(m), _ptr(self.k), _ptr(self.v),
            start, end, self.rank, local_start,
            full_table.shape[1], full_table.numel() * 4,
            swa_table.shape[1], swa_table.numel() * 4,
            int(lens.dtype == torch.int64), extra, 0,
            int(slots.dtype == torch.int64), int(m.dtype == torch.int64),
            stream=cur,
        )  # fmt: skip
        self._k1_done = end
        return stream, self.attn_in[:rows]

    def end_step(self, defer_epoch: bool = False) -> None:
        """The next step's epoch, enqueued after this step's last launch. With ``defer_epoch`` (SGLang's VFOLD bit 4)
        the forward hands the add to SGLang's lm_head launch or does it itself after the logits."""
        if TRACE_DIR:
            self._trace_copy_out()  # captured into the graph with the step
        if CREC and getattr(self, "_crec_host", None) is not None:
            # (CREC) this step's c set to the host, then cleared for the next step (in stream order; captured)
            w = self._crec_word
            self._crec_host.copy_(self.epoch[w : w + 1], non_blocking=True)
            self.epoch[w : w + 1].zero_()
        if defer_epoch:
            self._epoch_owed = True
        else:
            self.epoch[0].add_(1)
        self._k1_done = -1
