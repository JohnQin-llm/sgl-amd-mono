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
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.common.precompile import compile_only
from sgl_amd_mono.muse_spark import TP
from sgl_amd_mono.muse_spark.gfx1250.config import (
    HEAD_DIM,
    HIDDEN,
    INTER,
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
        # the "moe" cover's attention (``_stock_attention``)
        "_USE_FUSED_QK_NORM",
        "qkv_proj",
        "q_size",
        "kv_size",
        "qk_norm_rope",
    ),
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
# SGLANG_AMD_MONO_MUSE_SKIP=1: a timing diagnostic, the MXFP4 layers skipped (garbage
# output): the step's cost outside the kernel layers
SKIP_LAYERS = os.environ.get("SGLANG_AMD_MONO_MUSE_SKIP", "0") == "1"
# SGLANG_AMD_MONO_MUSE_TRACE=<dir>: the kernels stamp their stages (``device.stamp``, a slot
# set a layer) and a thread snapshots the stamps to <dir>/rank<r>.pt every few seconds
# (``test/kernels/report_muse_spark_trace.py``). A diagnostic: the stamps cost a little.
TRACE_DIR = os.environ.get("SGLANG_AMD_MONO_MUSE_TRACE", "")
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
# K3's ring buddy (opt-in): rank r also holds rank r - 1's whole MXFP4 experts (the same aiter A8W4 layout, ~1.6 GiB
# a layer at EP4), copied once at build from the ring neighbour; SGLang then sizes the KV cache around them
BUDDY = os.environ.get("SGLANG_AMD_MONO_MUSE_K3_BUDDY", "0") == "1"
# K2's router options (K2Build / LayerBuild / LayerLoopBuild), widths of 16 rows or fewer:
#   SGLANG_AMD_MONO_MUSE_K2_RLOCAL (0, 16 or 32): every rank computes every expert's router logits, on this many
#     router CTAs a K part (0: each rank its own experts' logits, exchanged);
#   SGLANG_AMD_MONO_MUSE_K2_RSKIP (default 1 at TP 4, 0 at TP 8; bit-identical): CTAs without a router job skip the
#     router weight loads;
#   SGLANG_AMD_MONO_MUSE_K2_RW_EARLY (default 1 at TP 4, 0 at TP 8 so TP 8's ISA is unchanged; bit-identical to 0): the
#     router weights' loads issued before the x wait.
K2_RLOCAL = int(os.environ.get("SGLANG_AMD_MONO_MUSE_K2_RLOCAL", "0"))
K2_RSKIP = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_RSKIP", "1" if TP == 4 else "0") == "1"
K2_RW_EARLY = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_RW_EARLY", "1" if TP == 4 else "0") == "1"
assert K2_RLOCAL in (0, 16, 32), K2_RLOCAL


def k2_router_opts(rows: int) -> dict:
    """K2's router build options at ``rows`` (K2Build.rlocal needs 16 rows or fewer)."""
    return {"rlocal": K2_RLOCAL if rows <= 16 else 0, "rskip": K2_RSKIP, "rw_early": K2_RW_EARLY}


# The merged launch's attention -> K2 o hand-off (LayerBuild / LayerLoopBuild; both halves of the launch from these):
#   SGLANG_AMD_MONO_MUSE_OG_TAG (default 1 at TP 4, 0 at TP 8): the merge writes its og words as tagged pairs that K2
#     polls (bit-identical);
#   SGLANG_AMD_MONO_MUSE_MSPLIT (1, 2 or 4; default 2 at TP 4, 1 at TP 8): merge jobs a row tile, K2 polls that many o
#     flags a tile (bit-identical);
#   SGLANG_AMD_MONO_MUSE_OG_SKEW (default 1 at TP 4, 0 at TP 8; bit-identical): K2's og rows at a 16 B-skewed LDS
#     token pitch.
OG_TAG = os.environ.get("SGLANG_AMD_MONO_MUSE_OG_TAG", "1" if TP == 4 else "0") == "1"
MSPLIT = int(os.environ.get("SGLANG_AMD_MONO_MUSE_MSPLIT", "2" if TP == 4 else "1"))
OG_SKEW = os.environ.get("SGLANG_AMD_MONO_MUSE_OG_SKEW", "1" if TP == 4 else "0") == "1"
# SGLANG_AMD_MONO_MUSE_K2_BFREE (default 1 at TP 4, 0 at TP 8; bit-identical; merged builds with pshard only): K2's
# boundary CTAs take no router / pooler job (their tiles spread over the other CTAs)
K2_BFREE = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_BFREE", "1" if TP == 4 else "0") == "1"
assert MSPLIT in (1, 2, 4), MSPLIT


def merged_handoff_opts() -> dict:
    """The merged launch's o hand-off build options (LayerBuild / LayerLoopBuild only: K2Build's og_tag / msplit /
    og_skew are set by the merged builds)."""
    return {"og_tag": OG_TAG, "msplit": MSPLIT, "og_skew": OG_SKEW}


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
# with BF16_K2 and TP experts, the bf16-expert layers' slices as FP8 with power-of-two group scales (a numerics
# change; =0: bf16 slices)
# gfx1250: off (TP-expert FP8 slices are copies and a numerics change)
BF16_FP8 = False


def _ptr(t: torch.Tensor) -> int:
    return t.data_ptr()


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
        if self.buddy_w is not None:
            self._write_budtab()
        # K1 reads the cos / sin table of every token: a NoPE layer takes any table
        tables = [L.cos_sin for L in self.views if L.cos_sin is not None]
        if not tables:
            raise RuntimeError("Muse Spark monokernels: no rotary table")
        self.any_cos_sin = tables[0]
        self._k1: dict = {}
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


    def _alloc_kernel_buffers(self, cpu_group) -> None:
        """The launches' scratch and peer buffers (collective: every rank allocates them in the same order)."""
        from sgl_amd_mono.muse_spark.gfx1250.layer import (
            pf_table_bytes,
            pf_table_offset,
        )
        from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_scratch_layout
        from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import (
            k2_scratch_layout,
            sym_bytes,
            sym_init,
        )

        dev = self.device
        # K1's scratch, then the code prefetch's table (entry (rows, layer): the next layer's kernel code)
        self.scratch_k1 = torch.zeros(
            pf_table_offset() + pf_table_bytes(), dtype=torch.uint8, device=dev
        )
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
        # the peers' error flags follow the partial-row regions (Guard's flags_offset);
        # the handshake is collective: every rank gets here (attach agreed first)
        self.peers = PeerBuffer(
            sym_bytes(self.npes) + guard.FLAG_BYTES, cpu_group, self.rank, self.npes, dev
        )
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
        self.deadline_s = float(seconds)
        ticks = guard.deadline_ticks(seconds)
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
                    pshard=self._pshard(rows),
                    kind=kind,
                    kv_rows=self.kv_rows,
                    swa_rows=self.swa_rows,
                    kv5d=self.kv5d,
                    pf=CODE_PREFETCH,
                    plan_in=ATTN_PLAN,
                    bf16_exp=bf16_exp,
                    buddy=self.buddy_w is not None and not bf16_exp,  # (no buddy copies of bf16 experts)
                    **k2_router_opts(rows),
                    **merged_handoff_opts(),
                    bfree=K2_BFREE and self._pshard(rows),
                    **({"aux_ld": aux_ld} if aux_ld else {}),
                )  # fmt: skip
            )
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
                    **k2_router_opts(rows),
                    **merged_handoff_opts(),
                    bfree=K2_BFREE and self._pshard(rows),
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
        each copy against its owner's."""
        import time

        import torch.distributed as dist
        from sglang.srt.distributed import get_tp_group

        group = get_tp_group().device_group
        n, me = self.npes, self.rank
        nxt = dist.get_global_rank(group, (me + 1) % n)
        prv = dist.get_global_rank(group, (me - 1) % n)
        t0, total, out = time.time(), 0, {}
        sums_own, sums_got = [], []
        for i, L in enumerate(self.views):
            if L.kind != "mxfp4" or L.s13 is None or L.s2 is None:
                continue
            own = [t.view(torch.uint8) for t in (L.w13, L.s13, L.w2, L.s2)]
            got = [torch.empty_like(t) for t in own]
            ops = []
            for a, b in zip(own, got):
                ops += [dist.P2POp(dist.isend, a.contiguous(), nxt, group), dist.P2POp(dist.irecv, b, prv, group)]
            for w in dist.batch_isend_irecv(ops):
                w.wait()
            out[i] = tuple(
                g.view(o.dtype).view(o.shape) for g, o in zip(got, (L.w13, L.s13, L.w2, L.s2))
            )
            total += sum(g.numel() for g in got)
            sums_own.append(torch.stack([t.view(torch.uint8).sum(dtype=torch.int64) for t in own]))
            sums_got.append(torch.stack([g.sum(dtype=torch.int64) for g in got]))
        own_s = torch.stack(sums_own) if sums_own else torch.zeros(0, 4, dtype=torch.int64, device=self.device)
        got_s = torch.stack(sums_got) if sums_got else own_s.clone()
        every = [torch.empty_like(own_s) for _ in range(n)]
        dist.all_gather(every, own_s, group=group)
        if not torch.equal(every[(me - 1) % n], got_s):
            raise RuntimeError(f"Muse Spark K3 buddy: rank {me}'s copies of rank {(me - 1) % n}'s experts differ")
        if me == 0:
            print(
                f"[muse mono] K3 buddy: every rank holds its ring predecessor's experts too ({len(out)} layers, "
                f"{total / 2**30:.1f} GiB a rank, {time.time() - t0:.1f} s, byte sums checked)",
                flush=True,
            )
        return out

    def _write_budtab(self) -> None:
        """K3's buddy table (``k3_budtab`` in K3's scratch, read by every K3 build with ``K3Build.buddy``): row
        ``layer % LAYER_SLOTS`` holds the int64 addresses of rank r - 1's w13, s13, w2, s2 copies of that layer.
        Written once, before any launch or capture."""
        from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_scratch_layout

        lay = k3_scratch_layout()
        if "k3_budtab" not in lay:
            raise RuntimeError("Muse Spark K3 buddy: this K3 build has no k3_budtab region (TP 4 only)")
        off, _ = lay["k3_budtab"]
        tab = torch.zeros(LAYER_SLOTS * 4, dtype=torch.int64)
        for i, w in self.buddy_w.items():
            tab[(i % LAYER_SLOTS) * 4 : (i % LAYER_SLOTS) * 4 + 4] = torch.tensor([_ptr(t) for t in w], dtype=torch.int64)
        self.scratch_k3[off : off + tab.numel() * 8].copy_(tab.view(torch.uint8).to(self.device))
        torch.cuda.synchronize(self.device)

    def experts_buddy(self, i: int) -> tuple:
        """Layer ``i``'s ring-predecessor w13, s13, w2, s2 pointers (K3's buddy arguments)."""
        if self.buddy_w is None or i not in self.buddy_w:
            raise RuntimeError(f"Muse Spark layer {i}: no K3 buddy copies (SGLANG_AMD_MONO_MUSE_K3_BUDDY)")
        return tuple(_ptr(t) for t in self.buddy_w[i])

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
        # (each rank starts at its own share of the widths, as the build's precompile does)
        widths = list(widths)
        start = len(widths) * self.rank // max(self.npes, 1)
        for rows in widths[start:] + widths[:start]:
            if rows % q_len:
                continue
            for next_k1, kind, bf16_exp in {
                (self._next_k1(i), self._kind(i, rows, q_len), self.views[i].kind == "bf16")
                for i in layers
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
        hm_rows, hs_rows = set(), set()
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
                _ptr(attn_input), _ptr(L.w_qkvg), _ptr(cos_sin), _ptr(positions), _ptr(slots), _ptr(m),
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
            # (AUX_FOLD) a capture layer's verify launch takes the aux build, its slot address in ``arg_pad``
            aux_ld = self.aux_ld if q_len == 8 and aux is not None and aux_slot >= 0 else 0
            aux_at = 0
            if aux_ld:
                if not (aux.dtype == torch.bfloat16 and aux.stride(1) == 1 and aux.stride(0) == aux_ld and aux.shape[0] >= rows):  # fmt: skip
                    raise RuntimeError(
                        f"Muse Spark launch: aux {tuple(aux.shape)} {aux.dtype} strides {aux.stride()}, "
                        f"the aux builds store rows {aux_ld} bf16 apart"
                    )
                aux_at = _ptr(aux) + aux_slot * HIDDEN * 2
            kern = self.layer_kernel(
                rows, q_len, next_k1, self._kind(i, rows, q_len), bf16_exp=bf16_exp, aux_ld=aux_ld
            )
            self._go(
                kern,
                _ptr(self.q), _ptr(self.o), *self._attn_args(i, rows, forward_batch, q_len),
                _ptr(self.g), _ptr(stream), _ptr(L.w_o), _ptr(L.alpha), _ptr(L.beta), _ptr(L.pre_w),
                _ptr(L.w_router), aux_at, _ptr(L.bias), _ptr(self._pool_w(i, rows)), _ptr(L.xn_w),
                _ptr(self.ids), _ptr(self.scores), _ptr(self.xin), _ptr(self.scratch_k2),
                int(self.modules[i].mlp.local_expert_start), *self._experts(i), _ptr(L.pen_w), _ptr(L.pfw), _ptr(L.alpha2), _ptr(L.beta2), _ptr(L.npw),
                _ptr(L.w_unpool_fp8 if self.fp8_dense else L.w_unpool), _ptr(self.attn_in), _ptr(self.scratch_k3),
                _ptr(L1.w_qkvg), _ptr(cos_sin1), _ptr(positions), _ptr(slots), _ptr(m), k_cache1,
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
            _ptr(L.pre_w), _ptr(L.w_router), 0, _ptr(L.bias), _ptr(self._pool_w(i, rows)),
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
                        "w_router": _ptr(L.w_router),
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
                        "w1": _ptr(L1.w_qkvg),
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
                _ptr(attn_input), _ptr(L0.w_qkvg), _ptr(cos_sin0), _ptr(positions), _ptr(slots), _ptr(m),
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

    def end_step(self) -> None:
        """The next step's epoch, enqueued after this step's last launch."""
        if TRACE_DIR:
            self._trace_copy_out()  # captured into the graph with the step
        self.epoch[0].add_(1)
        self._k1_done = -1
