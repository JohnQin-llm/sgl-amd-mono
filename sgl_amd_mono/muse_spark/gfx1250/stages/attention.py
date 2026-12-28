# SPDX-License-Identifier: Apache-2.0
"""K-attn: one Muse Spark layer's attention over the fp8 KV cache, for S =
``tokens`` rows of R = S / QL requests, ``QL`` consecutive rows a request (a
DFlash verify's 8 draft tokens, or one for decode). Per request and KV head, the
rank's 8 query heads of each of its QL rows attend the request's keys, as the
ROCm model's verify kernels (``swa_verify_splitkv``, ``gqa_verify_splitkv_2kv``)
and aiter's unified attention compute them::

    S = scale log2(e) (q . k)   q bf16 (K1 already applied the query scale),
                                K E4M3 upcast to bf16, fp32
    masked: key < context + qpos + 1 (causal), context + qpos - key < window
    online softmax in the exp2 domain, P -> bf16, O += P V (V upcast)
    O / l -> bf16

gfx1250 (wave32, WMMA): every wave takes 32 keys of a chunk (two 16-key tiles,
one 32-key PV step), so a chunk is ``WAVES`` x 32 keys. K and V move by async
global -> LDS copies (``s_wait_asynccnt``); K is upcast fp8 -> bf16 exactly and
the scores come from ``v_wmma_f32_16x16x32_bf16`` (S^T = K Q^T: a lane holds one
row and keys 8 (lane / 16) .. + 7 of each key tile, which is the PV WMMA's A
operand as it stands); V^T comes from ``ds_load_tr8_b64`` (16 x 16 fp8 tiles),
upcast the same way.

Tasks. An attention task is one (request, KV head, ``nt`` row tiles, partition
of ``part`` keys; the partitions a sliding window masks whole are skipped): a
chunk's K / V loads and its V^T reads serve the task's tiles (QL = 8 is 64 rows
= four tiles). Each is a loop over chunks with the waves splitting the keys: QK
on wave-local key tiles, the row statistics, P in registers, V transposed from
LDS, PV; the waves' key splits merge in LDS; the partial (m, l, O) a row goes
out as plain fp32 words with one flag a task. The partitions are sized to at
most ``MAX_PARTS`` a request from the longest request's span (``part_in``
overrides); the partition grows with the step's total chunk work so a step
stays near one task a CTA whatever the request mix.

Merge. A (request, KV head, row tile) with at most ``DIRECT_MAX`` partitions
folds them in one job; a longer one in two levels: ``MERGE_GROUPS`` level-1 jobs
each fold a contiguous eighth of the partitions (a thread a (row, 8 dims,
partition lane), the lanes combined in LDS) into a level-2 partial, and the
level-2 job folds those. The merge jobs count down from below K2's chain CTAs
(the task loop's extra tasks fall on the first); a CTA runs all its level-1
jobs before its level-2 jobs, so every wait points to work that is already
running.
"""

import os
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_raw
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    clock,
    hw_exp2,
    hw_rsq,
    permlane_swap,
    read_lane_i32,
    rsrc,
    uniform,
    wmma_bf16,
    xshfl,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES
from sgl_amd_mono.common import sync as csync
from sgl_amd_mono.common.sync import _spin as sync_spin
from sgl_amd_mono.muse_spark.gfx1250.config import (
    G_OFF,
    HEAD_DIM,
    LOCAL_KV_HEADS,
    LOCAL_Q_HEADS,
    LOG2E,
    MAX_TOKENS,
    Q_K,
    QK_SCALE,
    QKVG_ROWS,
    RMS_EPS,
    WINDOW,
)
from flydsl._mlir import ir as mlir_ir
from sgl_amd_mono.muse_spark.gfx1250.device import ROT as D_ROT
from sgl_amd_mono.muse_spark.gfx1250.device import TRACE_WAITS
from sgl_amd_mono.muse_spark.gfx1250.device import TRACE_BLOCKS as W_TRACE_BLOCKS
from sgl_amd_mono.muse_spark.gfx1250.device import TRACE_LAYERS as W_TRACE_LAYERS
from sgl_amd_mono.muse_spark.gfx1250.device import TRACE_SLOTS as W_TRACE_SLOTS
from sgl_amd_mono.muse_spark.gfx1250.device import WTRACE0, WTRACE_BIDS, WTRACE_POINTS
from sgl_amd_mono.muse_spark.gfx1250.device import (
    DEV_GAP,
    FLAG_STRIDE,
    K2_OGR,
    MGAP,
    OG_COPY_BYTES,
    OG_ONCE,
    acquire_loads,
    async_copy16,
    lds_dma_16,
    pin_add,
    poll_flags,
    release_stores,
    stamp,
    wait_lds_dma,
)
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_CHUNK as CHUNK
from sgl_amd_mono.muse_spark.gfx1250.layout import GATE_TASKS, HEAD_TASKS, kvp_word
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_CHUNK_PAGES as PPC
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_IDS as IDS
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_IDS_CHUNKS as IDS_CHUNKS
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_KEY_SPLITS as KEY_SPLITS
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_KEY_TILES as KEY_TILES
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_KEYS_PER_WAVE as KEYS_PER_WAVE
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_MAX_PARTS as MAX_PARTS
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_MERGE_GROUPS as GROUPS
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_PART_ROW as PART_ROW
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_PRE_WORDS as PRE_WORDS
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_Q_PITCH as Q_PITCH
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_RING_DEPTH as RING_DEPTH
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_V_STEPS as V_STEPS
from sgl_amd_mono.muse_spark.gfx1250.layout import (
    GQA,
    PARTS as K1_PARTS,
)
from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import lds_barrier

TILE = 16  # keys a WMMA tile
NEG = -1.0e30  # a masked score, and "no key yet" of a row's running max
NO_MAX = -1.0e29  # a running max below this is "no key yet": exp2 then takes 0
O_OFF = 4  # a partial row: m, l, pad, pad, O[64] (O 16 B aligned)
COMB_ROW = PART_ROW  # a tile row's (m, l, pad, pad, O[64]) in the LDS tree
# the ring's wait at a chunk's head: chunk cc + 1's four DMAs may stay in flight
# (SGLANG_AMD_MONO_ATTN_RING_WAIT0=1: wait for both chunks, a diagnostic)
MERGE_TOP = (
    BLOCKS - MAX_TOKENS
)  # the merge jobs' CTAs count down from below this one (K2's chain CTAs)
# SGLANG_AMD_MONO_ATTN_EARLY (the bf16 5D cache, the general build): a task's first chunk is copied early (1 / 0;
# default auto: at <= 4 rows, where it gains at long contexts and costs nothing at short ones; at 8 rows it loses).
EARLY = os.environ.get("SGLANG_AMD_MONO_ATTN_EARLY", "auto")
assert EARLY in ("0", "1", "auto"), EARLY


def early_on(tokens: int) -> bool:
    return EARLY == "1" or (EARLY == "auto" and tokens <= 4)


# SGLANG_AMD_MONO_ATTN_FDIV (default 1; 0: integer divisions): the partition planning's divisions by run-time
# values (a few a request) through a float reciprocal instead of the integer division's expansion. Exact for the
# counts here: 0 <= n < 2^20, d >= 1, and (n + 0.5) / d lies at least 0.5 / d off every integer.
ATTN_FDIV = os.environ.get("SGLANG_AMD_MONO_ATTN_FDIV", "1") == "1"

# SGLANG_AMD_MONO_ATTN_A5 (default 0; R3's die-local merge placement, needs L3): the level-2 merge CTAs count down
# from below MERGE_TOP with the group order reversed, so a (request, KV head) group's block (G jobs sharing one
# partition-0 producer XCD) starts at the CTA XCD matching that producer rather than at the top of the countdown.
# A pure CTA <-> job relabel over the same merge-CTA set: bitwise identical (every job's fold, flag and stores keep
# their true (request, head, row tile)). SGLANG_AMD_MONO_ATTN_A5=1 turns it on (default: the plain MERGE_TOP - 1 - bid countdown).
ATTN_A5 = os.environ.get("SGLANG_AMD_MONO_ATTN_A5", "0") == "1"
# SGLANG_AMD_MONO_ATTN_QHV (default 0; with lv bit 24, QH): a part's 4 tagged pairs of this thread's dims in two b128
# loads (value words 0, 2 of each) instead of 4 dword loads of the value words: half the load instructions, the same
# lines, the same values (R3 H: the prologue's q fan-in cost)
ATTN_QHV = os.environ.get("SGLANG_AMD_MONO_ATTN_QHV", "0") == "1"


def _rcp(d):
    """1 / d as f32 (``_fdiv``'s reciprocal, made once a divisor)."""
    return fx.Float32(1.0) / fx.Float32(fx.Int32(d))


def _fdiv(n, d, r=None):
    """n // d for small non-negative n and positive d (``r`` = ``_rcp(d)``)."""
    if not ATTN_FDIV:
        return n // d
    return fx.Int32(
        (fx.Float32(fx.Int32(n)) + fx.Float32(0.5)) * (_rcp(d) if r is None else r)
    )


assert MERGE_TOP > 0, (BLOCKS, MAX_TOKENS)


def merge_ctas(s: int, ql: int) -> tuple:
    """The CTAs [lo, hi) of the level-2 merge jobs (``run_kattn``): they reach K2 last.
    More jobs than CTAs below ``MERGE_TOP``: the CTAs take them in rounds."""
    n_l2 = (s // ql) * LOCAL_KV_HEADS * ((ql * GQA + 15) // 16)
    return max(MERGE_TOP - n_l2, 0), MERGE_TOP


DMA_PER_PAGE = (
    16 * HEAD_DIM // (16 * WAVE)
)  # async 16 B copies a wave lands a 1 KB page with
DMA_PER_CHUNK = 2 * 2 * DMA_PER_PAGE  # a wave's chunk: K and V, two pages each
RING_WAIT = (
    0
    if os.environ.get("SGLANG_AMD_MONO_ATTN_RING_WAIT0", "0") == "1"
    else DMA_PER_CHUNK
)
MERGE_LANES = 4  # partitions folded side by side a (row, 8 dims): 16 x 8 x 4 = THREADS
PAGE_WORDS = (
    16 * HEAD_DIM // 4
)  # a 16-key fp8 page of one head in LDS: 1 KB, chunk-major (dims 16 c .., key)
V_SKEW = 16  # words between the two V pages beyond a page: the transposed reads of both hit distinct banks
SLOT_WORDS = (
    2 * KEY_TILES * PAGE_WORDS + V_SKEW
)  # a ring slot: a wave's chunk, its K pages then its V pages
# bf16 KV in SGLang's "vectorized_5d" layout (``c["kv5d"]``: --kv-cache-dtype bf16, --page-size 64,
# SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d): K [page][head][dim / 8][key][8], V [page][head][key / 8][dim][8], i.e.
# 16 B units of eight bf16: a key's 8 dims (K) or a dim's 8 keys (V), which are the WMMA operands' lane halves as they
# stand (no fp8 upcast, no transposed read). A wave's 32 keys of a chunk are half a page: per dim chunk 512 B of K
# (8 async copies), and 4 KB of V contiguous (8 copies).
PAGE5 = 64  # keys a page
PPC5 = CHUNK // PAGE5  # page ids a chunk: 8
IDS5 = (
    IDS_CHUNKS * PPC5
)  # page ids a task stages at once (the same chunks as the fp8 form)
KV5_HEAD_BYTES = PAGE5 * HEAD_DIM * 2  # a (page, head) of K or of V: 8 KB
KV5_PAGE_BYTES = LOCAL_KV_HEADS * KV5_HEAD_BYTES
KV5_K_WORDS = (
    KEYS_PER_WAVE * HEAD_DIM * 2 // 4
)  # a wave's K of a chunk in LDS: [dim chunk][key][16 B], 4 KB
SLOT5_WORDS = (
    2 * KV5_K_WORDS
)  # a ring slot: the wave's K, then its V ([key group][dim][16 B])
DMA5_PER_CHUNK = (
    2 * (KV5_K_WORDS * 4) // (WAVE * 16)
)  # async copies a wave's chunk: 8 K + 8 V
assert CHUNK % PAGE5 == 0 and KEYS_PER_WAVE * 2 == PAGE5 and IDS5 % THREADS == 0, (
    CHUNK,
    KEYS_PER_WAVE,
    IDS5,
)
TAU = 8.0  # a row's reference max moves only when a chunk's max exceeds it by this (log2 units): P <= 256
DIRECT_MAX = 64  # partitions a single-level merge job folds on one CTA (<= 16 direct, 17..64 grouped)
DIRECT_FOLD = 16  # direct merge ceiling (4 partitions a lane x 4 lanes)
BLK = (
    16 * HEAD_DIM + 32
)  # fp32 words a (request, head, partition, row tile) partial block: 4 x 16x16 O + 16 x (m, l)
BLK_ML = 16 * HEAD_DIM  # (m, l) pairs offset in a partial block
G_O = (
    GROUPS * 16 * 2
)  # grouped merge LDS: O offset past the 8 groups x 16 rows x (m, l)
G_PITCH = HEAD_DIM + 4  # grouped merge LDS: O row pitch (bank-conflict free)
REG_REGS_KV5 = (
    2  # VGPRs a wave holds for kv5d task-local page ids (64 chunks = 32,768 keys)
)
REG_CHUNKS_KV5 = REG_REGS_KV5 * WAVE
REG_CHUNKS_FP8 = WAVE  # fp8 task-local register page ids (32 chunks = 16,384 keys)


def fp8_words_to_bf16(words):
    """The fp8 E4M3 bytes of ``words`` (i32, little-endian byte order) as one bf16
    vector: ``v_cvt_f32_fp8`` a byte (exact), then bf16 (exact: three mantissa bits)."""
    vals = []
    for w in words:
        for b in range_constexpr(4):
            vals.append(
                fx.Float32(
                    llvm.call_intrinsic(
                        T.f32,
                        "llvm.amdgcn.cvt.f32.fp8",
                        [as_ir_value(fx.Int32(w)), as_ir_value(fx.Int32(b))],
                        [],
                        [],
                    )
                )
            )
    return fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16)


def tree_max(vals):
    """The maximum of ``vals`` as a balanced tree of ``fx.max`` (a plain helper: unrolled at build)."""
    lvl = list(vals)
    while len(lvl) > 1:
        lvl = [fx.max(lvl[2 * q], lvl[2 * q + 1]) for q in range(len(lvl) // 2)] + (lvl[-1:] if len(lvl) % 2 else [])
    return lvl[0]


def fp8_words_to_bf16_pk8(words):
    """``fp8_words_to_bf16`` through ``v_cvt_scale_pk8_bf16_fp8`` (gfx1250: eight E4M3 bytes of two words a
    conversion, scale 2^0, exact; the same bits as the byte-wise form)."""
    parts = []
    for i in range_constexpr(0, len(words), 2):
        src = fx.Vector.from_elements([fx.Int32(words[i]), fx.Int32(words[i + 1])], fx.Int32)
        parts.append(
            fx.Vector(
                llvm.call_intrinsic(
                    T.vec(8, T.bf16),
                    "llvm.amdgcn.cvt.scale.pk8.bf16.fp8",
                    [as_ir_value(src), as_ir_value(fx.Int32(127)), as_ir_value(fx.Int32(0))],
                    [],
                    [],
                )
            )
        )
    out = parts[0]
    for i in range_constexpr(1, len(parts)):
        out = out.shuffle(parts[i], list(range(8 * (i + 1))))
    return out


def lstamp(c, idx: int):
    """(trace builds) stamp ``idx``: the prologue's phases. With SGLANG_AMD_MONO_TRACE_WAITS=1 only once this thread's
    loads in flight landed (a wait the untraced build does not have); by default at issue (timing-neutral)."""
    if const_expr(c.get("trace_on", False)):
        if const_expr(TRACE_WAITS):
            rocdl.s_wait_loadcnt(0)
        stamp(c, idx)


@flyc.jit
def wvalue(c, point: int, val):
    """(trace builds) per-wave value ``val`` (an int64) of the ``WTRACE_BIDS`` CTAs at ``wstamp``'s slot of ``point``."""
    if const_expr(not c.get("trace_on", False) or not WTRACE_BIDS):
        return
    assert 0 <= point < WTRACE_POINTS
    layer = c.get("layer")
    if const_expr(layer is None):
        base = c["bid"] * W_TRACE_SLOTS
    else:
        base = (layer % W_TRACE_LAYERS) * (W_TRACE_BLOCKS * W_TRACE_SLOTS) + c["bid"] * W_TRACE_SLOTS
    bid = c["bid"]
    hit = bid == WTRACE_BIDS[0]
    for b in WTRACE_BIDS[1:]:
        hit = hit | (bid == b)
    if hit & (c["lane"] == 0):
        addr = c["trace"].value + fx.Int64((base + WTRACE0 + point * WAVES + c["wave"]) * 8)
        ptr = llvm.IntToPtrOp(mlir_ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr)).result
        llvm.StoreOp(as_ir_value(val), ptr, alignment=8)


def tree_sum(v, n):
    """The sum of an n-float vector (n a power of two) as a pairwise tree: halves added as vectors (packed adds)."""
    for i in range_constexpr(n.bit_length() - 2):
        h = n >> (i + 1)
        v = v.shuffle(v, list(range(h))) + v.shuffle(v, list(range(h, 2 * h)))
    return fx.Float32(v[0]) + fx.Float32(v[1])


def tr8_offset(lane):
    """The byte a lane addresses in a 16 x 16 fp8 tile (16 B a row) for
    ``ds_load_tr8_b64``: lane l then holds column l % 16 of rows 8 (l / 16) .. + 7."""
    row = (lane // 16) * 8 + lane % 4 + ((lane % 16) // 8) * 4
    col = (((lane % 16) // 4) % 2) * 8
    return row * 16 + col


def wmma_fp8(a, b, c):
    """gfx1250 ``v_wmma_f32_16x16x64_fp8_fp8``: a, b = 8 words (32 e4m3) a lane, laid out as ``wmma_bf16``'s
    operands (lane % 16 = M or N, the lane halves the two halves of K; the K a (lane half, byte) holds is the caller's
    label, the same in a and b), c = 8 fp32 a lane."""
    return fx.Vector(
        rocdl_raw.wmma_f32_16x16x64_fp8_fp8_(T.vec(8, T.f32), as_ir_value(a), as_ir_value(b), as_ir_value(c))
    )


def async_copy16_saddr(lds_addr, voff, sbase, th: int):
    """``global_load_async_to_lds_b128`` in the saddr form: 16 B a lane, LDS[``lds_addr``] <- memory[``sbase`` +
    zero-extended ``voff``] (``sbase`` a wave-uniform i64 the instruction reads from SGPRs, ``voff`` the lane's i32
    byte offset, ``th`` the cache policy: 0 or 1 = TH_LOAD_NT). The compiler does not count it (``wait_lds_dma``)."""
    assert th in (0, 1), th
    llvm.inline_asm(
        None,
        [as_ir_value(fx.Int32(lds_addr)), as_ir_value(fx.Int32(voff)), as_ir_value(fx.Int64(sbase))],
        "global_load_async_to_lds_b128 $0, $1, $2" + (" th:TH_LOAD_NT" if th else ""),
        "v,v,s",
        has_side_effects=True,
    )


def fp8_pack4_any(a, b, c, d):
    """Four f32 (already in range) -> one dword of four E4M3 bytes (RNE), a, b in the low half: ``fp8_pack4`` with
    the low conversion's other half poison (the high conversion writes it), so no zero half goes in first."""
    lo = rocdl_raw.cvt_pk_fp8_f32(T.i32, as_ir_value(a), as_ir_value(b), llvm.mlir_poison(T.i32), False)
    return fx.Int32(rocdl_raw.cvt_pk_fp8_f32(T.i32, as_ir_value(c), as_ir_value(d), lo, True))


def comb_floats(nt: int) -> int:
    """The key-split merge's LDS floats: every wave's state of ``nt`` tiles."""
    return WAVES * nt * 16 * COMB_ROW


def kattn_lds(nt: int, kv5d: bool = False, rd: int = 0, rg: int = 0, own_comb: bool = False):
    """K-attn's LDS as two aliasing views (a union of them, built by the launch): a
    task's Q tiles, then either each wave's K / V ring and page ids (the chunk loop)
    or the key splits' merge tree / grouped merge records (after it). ``kv5d``: the
    bf16 5D cache's ring slots and page ids. ``rd``: the ring's depth (0: ``RING_DEPTH``).
    ``own_comb`` (the attention's lv bit 28; not RG2): one view, the merge tree past the ring."""
    slot_words, n_ids = (SLOT5_WORDS, IDS5) if kv5d else (SLOT_WORDS, IDS)
    rd = rd or RING_DEPTH
    nq = 2 * nt if rg == 2 else nt  # the task's row tiles (RG2: both row groups'); the tree: the same floats

    @fx.struct
    class Loop:
        qs: fx.Array[
            fx.BFloat16, nq * 16 * Q_PITCH, 16
        ]  # the task's Q rows (its row tiles)
        ring: fx.Array[
            fx.Int32, WAVES * rd * slot_words, 16
        ]  # each wave's K / V chunks (DMA ring)
        ids: fx.Array[fx.Int32, n_ids, 16]  # the task's page ids, a block of chunks

    if rg == 2:

        @fx.struct
        class Loop:  # noqa: F811 (RG2: + a pair-sync word a wave)
            qs: fx.Array[fx.BFloat16, nq * 16 * Q_PITCH, 16]
            ring: fx.Array[fx.Int32, WAVES * rd * slot_words, 16]
            ids: fx.Array[fx.Int32, n_ids, 16]
            psync: fx.Array[fx.Int32, WAVES, 16]

    @fx.struct
    class Tree:
        qs: fx.Array[fx.BFloat16, nq * 16 * Q_PITCH, 16]
        comb: fx.Array[fx.Float32, comb_floats(nt), 16]

    if own_comb and rg != 2:  # (lv 1 << 28, CO) the merge tree past the ring and the page ids: one view, no alias

        @fx.struct
        class Own:
            qs: fx.Array[fx.BFloat16, nq * 16 * Q_PITCH, 16]
            ring: fx.Array[fx.Int32, WAVES * rd * slot_words, 16]
            ids: fx.Array[fx.Int32, n_ids, 16]
            comb: fx.Array[fx.Float32, comb_floats(nt), 16]

        return Own, Own
    return Loop, Tree


def lds_views(loop, tree):
    """``c`` entries of the two ``kattn_lds`` views (``.peek()`` of union members)."""
    out = {"qs": loop.qs.ptr, "ring": loop.ring.ptr, "ids": loop.ids.ptr, "comb": tree.comb.ptr}  # fmt: skip
    if hasattr(loop, "psync"):
        out["psync"] = loop.psync.ptr
    if hasattr(tree, "ring"):  # (kattn_lds(own_comb=True)) the merge tree aliases nothing
        out["comb_own"] = True
    return out


def sl_fits(S, QL, task_tiles) -> bool:
    """Whether a sliding layer's own build (``KAttnBuild.kind`` "sliding") is the sliding-only one (``run_kattn``'s
    SL): QL 8, at most 7 requests, one chunk a task within BLOCKS and every merge direct."""
    return (
        QL * GQA == 64
        and S // QL <= 7
        and (WINDOW + QL + CHUNK - 1) // CHUNK + 1 <= DIRECT_FOLD
        and (S // QL) * ((WINDOW + QL) // CHUNK + 2) * LOCAL_KV_HEADS * task_tiles <= BLOCKS
    )


# The step's attention plan: [layer kind: full, sliding][the partition in keys, then a request's partition count
# each], plain int32 words in the scratch's ``attn_plan`` region (``layout.ATTN_PLAN_WORDS``).
PLAN_WORDS = 1 + MAX_TOKENS


def plan_compute(lens, QL, window, part_in, task_tiles):
    """(the partition in keys, [request r's partitions]) of a layer with ``window`` (0: full) over requests of
    ``lens`` keys: ``run_kattn``'s planning (the general build's: the same operations on the same values)."""
    R = len(lens)
    spans = []
    for rr in range(R):
        hi = (lens[rr] + CHUNK - 1) // CHUNK
        first = fx.max(lens[rr] - QL - window + 1, fx.Int32(0))
        lo = (window > 0).select(first // CHUNK, fx.Int32(0))
        spans.append(hi - lo)
    max_span = spans[0]
    total_span = spans[0]
    for rr in range(1, R):
        max_span = fx.max(max_span, spans[rr])
        total_span = total_span + spans[rr]

    def tasks_of(pc_):
        n = fx.Int32(0)
        r_pc = _rcp(pc_) if ATTN_FDIV else None
        for rr in range(R):
            n = n + _fdiv(spans[rr] + pc_ - 1, pc_, r_pc)
        return n * (LOCAL_KV_HEADS * task_tiles)

    per_cta = (total_span * (LOCAL_KV_HEADS * task_tiles) + BLOCKS - 1) // BLOCKS
    floor_ = (max_span + DIRECT_MAX - 1) // DIRECT_MAX
    pc = fx.max(fx.max(per_cta, floor_), fx.Int32(1))
    for _ in range(3):
        pc = (tasks_of(pc) > BLOCKS).select(pc + 1, pc)
    part = (part_in > 0).select(part_in, pc * CHUNK)
    rcp_part = _rcp(part) if ATTN_FDIV else None
    return part, [
        _fdiv(spans[rr] * CHUNK + part - 1, part, rcp_part) for rr in range(R)
    ]


@flyc.jit
def run_attn_plan(S, QL, NT, a, plan):
    """The plan launch's body (one wave): both layer kinds' plans of the step into ``plan`` (the scratch's
    ``attn_plan`` region; device scope, plain words: the layers' launches follow this one)."""
    R = S // QL
    task_tiles = ((QL * GQA + 15) // 16) // NT
    lens = [
        fx.Int32(
            bo.buffer_load(
                rsrc(a["seq_lens"]),
                (a["lens64"] != 0).select(2 * rr, rr),
                vec_width=1,
                dtype=T.i32,
            )
        )
        + a["extra"]
        for rr in range(R)
    ]
    r_plan = rsrc(plan.value)
    words = []
    for kind in range_constexpr(2):
        part, nps = plan_compute(
            lens, QL, a["window"] if kind else fx.Int32(0), a["part_in"], task_tiles
        )
        words.append([part] + nps)
    if fx.thread_idx.x == 0:
        for kind in range_constexpr(2):
            for j in range_constexpr(R + 1):
                bo.buffer_store(
                    fx.Int32(words[kind][j]),
                    r_plan,
                    kind * PLAN_WORDS + j,
                    cache_modifier=CM_DEV,
                )


def pi_first_task(lens, QL, window, part, nps, task_tiles, ntt, job, fl_build):
    """(PI) The task ``job`` of a layer kind as the full-only (``fl_build``: ``part`` / ``nps`` the plan's) or the
    sliding-only build maps it (``run_kattn``'s job mapping and chunk range, the same operations on the same
    values): (request, head, first row tile, partition, its keys, first and last chunk + 1, whether it exists)."""
    R = len(lens)
    TT = task_tiles
    if fl_build:
        n_parts = nps
    else:  # (sliding-only: one chunk a task, a request's span in chunks; ``nps`` unused)
        n_parts = []
        for rr in range(R):
            first = fx.max(lens[rr] - QL - window + 1, fx.Int32(0))
            n_parts.append((lens[rr] + CHUNK - 1) // CHUNK - first // CHUNK)
    if fl_build:
        pads = [((n_parts[rr] + 7) // 8) * 8 for rr in range(R)]
        tot_pad = pads[0]
        for rr in range(1, R):
            tot_pad = tot_pad + pads[rr]
        use_pad = tot_pad * (LOCAL_KV_HEADS * TT) <= BLOCKS
        counts = [
            (use_pad & (n_parts[rr] > DIRECT_FOLD)).select(pads[rr], n_parts[rr]) * (LOCAL_KV_HEADS * TT)
            for rr in range(R)
        ]
    else:
        counts = [n_parts[rr] * (LOCAL_KV_HEADS * TT) for rr in range(R)]
    starts = [fx.Int32(0)]
    for rr in range(1, R):
        starts.append(starts[-1] + counts[rr - 1])
    total = starts[-1] + counts[-1]
    r = fx.Int32(0)
    for rr in range(1, R):
        r = (job >= starts[rr]).select(fx.Int32(rr), r)
    base = starts[0]
    for rr in range(1, R):
        base = (r == rr).select(starts[rr], base)
    np_r = n_parts[0]
    for rr in range(1, R):
        np_r = (r == rr).select(n_parts[rr], np_r)
    if fl_build:
        end = total
        for rr in range(R - 1):
            end = (r == rr).select(starts[rr + 1], end)
        np_r = (end - base) // (LOCAL_KV_HEADS * TT)
    local = job - base
    if ATTN_FDIV:
        tn = TT * np_r
        qj = _fdiv(local, tn)
        j = local - qj * tn
        h = qj % LOCAL_KV_HEADS
    else:
        j = local % (TT * np_r)
        h = (local // (TT * np_r)) % LOCAL_KV_HEADS
    full = (np_r // 8) * 8
    g, w = j // (8 * TT), j % (8 * TT)
    jt = j - TT * full
    tail = fx.max(np_r - full, fx.Int32(1))
    in_full = j < TT * full
    if ATTN_FDIV:
        qt = _fdiv(fx.max(jt, fx.Int32(0)), tail)
        p = in_full.select(g * 8 + w % 8, full + (jt - qt * tail))
        rt0 = in_full.select(w // 8, qt) * ntt
    else:
        p = in_full.select(g * 8 + w % 8, full + jt % tail)
        rt0 = in_full.select(w // 8, jt // tail) * ntt
    keys = lens[0]
    for rr in range(1, R):
        keys = (r == rr).select(lens[rr], keys)
    hi = (keys + CHUNK - 1) // CHUNK
    if fl_build:
        lo = fx.Int32(0)
        c_lo = fx.max(lo, lo + p * (part // CHUNK))
        c_hi = fx.min(hi, lo + (p + 1) * (part // CHUNK))
    else:
        lo = fx.max(keys - QL - window + 1, fx.Int32(0)) // CHUNK
        c_lo = fx.max(lo, lo + p)
        c_hi = fx.min(hi, lo + (p + 1))
    return r, h, rt0, p, keys, c_lo, c_hi, job < total


ROW_TILES_8 = (8 * GQA + 15) // 16  # (PI) a request's row tiles at QL 8


@flyc.jit
def run_attn_plan_pi(S, QL, NT, a, plan, pre):
    """(lv bit 29, PI) The plan launch with the step's staged prologue blocks (BLOCKS CTAs): both layer kinds'
    plans into ``plan`` as ``run_attn_plan`` (CTA 0), and every CTA's block of each kind into ``pre`` (the
    scratch's ``attn_pre``: kind 0 the full layers', kind 1 the sliding layers', BLOCKS x PRE_WORDS each): the
    first task (job = the CTA) of the served build of the kind (the full-only build on the plan's partition; the
    sliding-only build: one chunk a task) as ``run_kattn``'s PRE header (no tag) and its waves' page-id
    registers (full: ``use_reg``'s lane-per-chunk ids; sliding: the chunk's wave-uniform ids), from the kind's
    page table (``a["full_pt"]`` / ``a["swa_pt"]``). A pure function of the step's lengths and page tables: the
    same for every layer of a kind."""
    assert QL == 8 and NT == 2, (QL, NT)
    R = S // QL
    TT = ROW_TILES_8 // NT
    tid, bid = fx.thread_idx.x, fx.block_idx.x
    lane, wave = tid % WAVE, tid // WAVE
    lens = [
        fx.Int32(
            bo.buffer_load(
                rsrc(a["seq_lens"]),
                (a["lens64"] != 0).select(2 * rr, rr),
                vec_width=1,
                dtype=T.i32,
            )
        )
        + a["extra"]
        for rr in range(R)
    ]
    window, part_in = a["window"], a["part_in"]
    words = []
    for kind in range_constexpr(2):
        part, nps = plan_compute(lens, QL, window if kind else fx.Int32(0), part_in, TT)
        words.append([part] + nps)
    r_plan = rsrc(plan.value)
    if (bid == 0) & (tid == 0):
        for kind in range_constexpr(2):
            for j in range_constexpr(R + 1):
                bo.buffer_store(
                    fx.Int32(words[kind][j]),
                    r_plan,
                    kind * PLAN_WORDS + j,
                    cache_modifier=CM_DEV,
                )
    r_pre = rsrc(pre.value)
    # (a step too wide for the sliding-only build: its sliding layers take the general build, which no block
    # matches; kind 1 not written)
    for kind in range_constexpr(2 if sl_fits(S, QL, TT) else 1):
        sl = kind == 1
        win = window if sl else fx.Int32(0)
        r, h, rt0, p, keys, c_lo, c_hi, live = pi_first_task(
            lens, QL, win, words[kind][0], words[kind][1:], TT, NT, bid, not sl
        )
        pt = a["swa_pt"] if sl else a["full_pt"]
        stride = a["swa_stride"] if sl else a["full_stride"]
        r_pt = rsrc(pt, a["swa_bytes"] if sl else a["full_bytes"])
        oob = ((a["swa_bytes"] if sl else a["full_bytes"]) >> 2) + fx.Int32(1)
        if const_expr(sl):
            fl = live & (c_lo < c_hi)
            offs = [r * stride + c_lo * PPC + 2 * wave + kt for kt in range(KEY_TILES)]
        else:
            c_last = fx.max(c_hi - 1, c_lo)
            fl = live & (c_hi - c_lo <= REG_CHUNKS_FP8) & (c_lo < c_hi)
            cc_0 = fx.min(c_lo + lane, c_last)
            offs = [r * stride + cc_0 * PPC + 2 * wave + kt for kt in range(KEY_TILES)]
        ids = [
            fx.Int32(bo.buffer_load(r_pt, fl.select(offs[kt], oob), vec_width=1, dtype=T.i32))
            for kt in range(KEY_TILES)
        ]
        blk = (kind * BLOCKS + bid) * PRE_WORDS
        bo.buffer_store(
            fx.Vector.from_elements(ids, fx.Int32), r_pre, blk + (wave * WAVE + lane) * 2, cache_modifier=CM_DEV
        )
        if tid == 0:
            hdr = WAVES * WAVE * 2
            bo.buffer_store(
                fx.Vector.from_elements([fx.Int32(0), fx.Int32(r), fx.Int32(h), fx.Int32(rt0)], fx.Int32),
                r_pre,
                blk + hdr,
                cache_modifier=CM_DEV,
            )
            bo.buffer_store(
                fx.Vector.from_elements(
                    [fx.Int32(p), fx.Int32(c_lo), fx.Int32(c_hi), fl.select(fx.Int32(1), fx.Int32(0))], fx.Int32
                ),
                r_pre,
                blk + hdr + 4,
                cache_modifier=CM_DEV,
            )
            bo.buffer_store(
                fx.Vector.from_elements(
                    [keys, fx.Int32(fx.Int64(pt)), win * 4 + (1 if sl else 2), part_in], fx.Int32
                ),
                r_pre,
                blk + hdr + 8,
                cache_modifier=CM_DEV,
            )


@flyc.jit
def run_kattn(c, o_flag=None):
    """K-attn's work on this CTA for ``c["S"]`` rows, ``c["QL"]`` a request.
    ``o_flag`` (a mailbox region): each level-2 merge raises its (request, KV
    head, row tile)'s flag once its o rows are out (a launch that goes on to K2)."""
    S, QL = c["S"], c["QL"]
    tid, bid, lane, wave = c["tid"], c["bid"], c["lane"], c["wave"]
    put, poll = c["put"], c["poll"]
    part_w, pflag = c["part"], c["pflag"]
    a = c["args"]
    R = S // QL
    ROWS = QL * GQA  # rows a (request, KV head): 64 or 8
    ROW_TILES = (ROWS + 15) // 16  # 4 or 1
    NT = c["NT"]  # row tiles a task (the build's; 4 spills registers, 2 fits)
    # the chunk loop's variant bits (``KAttnBuild.lv``): 1 the fp8 upcast 8 bytes an instruction
    # (v_cvt_scale_pk8_bf16_fp8, same bits); 2 the softmax scale folded into the exponent's FMA (the row max on
    # the unscaled scores, scaled once: exp2(fma(s, c, -m)) instead of exp2(round(s c) - m))
    LV = c.get("LV", 0)
    # 1048576 (lv 1 << 20, S1; bitwise): the sliding-only build with ONE row tile a task (NT 1): twice the tasks of
    # NT 2 (4 heads x 4 row tiles x the span's chunks: 80 at a 2K window), each with half the rows' chunk math and
    # half the key-split tree's LDS records. Every row's keys, key splits, fold and merge are NT 2's (the same bits);
    # a task copies its chunk's K / V as at NT 2 (four tasks read a chunk, the extra reads from L2). Sliding-only
    # builds that fit (``sl_fits`` at 4 task tiles: SL, which reads no plan words, so plan_in builds too); not PI
    # (its plan launch stages NT 2's first tasks), RG2, the 5D cache
    if const_expr(
        bool(LV & (1 << 20)) and c.get("KIND", "") == "sliding" and c.get("RG", 0) != 2
        and not (c.get("plan_in", False) and bool(LV & (1 << 29))) and not c.get("kv5d", False)
        and sl_fits(S, QL, ROW_TILES)
    ):
        NT = 1
    up8 = fp8_words_to_bf16_pk8 if LV & 1 else fp8_words_to_bf16
    SFMA = bool(LV & 2)
    # 4: a lane's row sum of a chunk as a pairwise tree (packed adds) instead of the serial chain; 8: an edge
    # chunk's key tests against one per-lane bound a row tile (constant key offsets: no per-key index math)
    TSUM, KBOUND = bool(LV & 4), bool(LV & 8)
    # 16: the K / V copies key-major: a copy's 32 lanes take 8 keys x their head's 64 B (four 16 B dim chunks a key,
    # contiguous) instead of 16 keys x 32 B, into the same LDS places (per-lane LDS addresses): half the cache lines
    # a copy touches (NHD), a quarter (head-major: 512 B contiguous)
    KMAJ = bool(LV & 16)
    # 32: Q into LDS by an async copy issued ahead of the first K / V copies, waited by count (the plain load's
    # s_wait_loadcnt before its LDS store also waited for the K / V copies issued after it: ~2 us at entry)
    QDMA = bool(LV & 32) and not c.get("kv5d", False)
    # (B1 v1, LayerBuild.cut "mid") ``c["k1_wait"]``: this launch's K1 wrote q / k / v / g, and every CTA waits for its
    # k1_done flags inside the attention: a CTA's first task loads its page ids and issues its head chunk's K / V
    # copies (a chunk wholly before the step's new keys: no line this step's K1 writes) BEFORE the wait, then Q; a CTA
    # without a task waits after the task loop. The same copies into the same slots: bitwise
    K1W = c.get("k1_wait")
    assert K1W is None or (QDMA and not c.get("plan_in", False)), "k1_wait: Q by async copy, no plan launch"
    # (NEXTL QP bit 1) Q from the q head tasks' tagged pairs (``c["qp"]``) instead of q_out; the first task's wait is
    # its Q pairs + the k / v head and gate flags (``c["k1_done"]``, from LOCAL_Q_HEADS), one batch
    QP = bool(c.get("qp_on", False))
    assert not QP or K1W is not None, "NEXTL QP: an F-d consumer (k1_wait) only"
    # (NEXTL QP bit 8) ``c["k1_probe"](active)``: the 36 flags' first poll round (lane i: flag i where ``active``),
    # issued by the first task after its page ids and before its copies; ``K1W(words)`` checks it
    K1P = c.get("k1_probe")
    assert K1P is None or (K1W is not None and not QP), "k1_probe: an F-d consumer without QP bit 1"
    # (NEXTL KVP, QP bit 4) the step's new keys' K / V words from the k / v head tasks' tagged pairs (``c["kvp"]``,
    # layout.kvp_word): the first task's wait drops the k / v flags (gate flags only), every task's copies go out
    # before it, and the wave whose 32 keys hold a new key overwrites its LDS words once its copies landed
    KVP = bool(c.get("kvp_on", False))
    assert not KVP or QP, "NEXTL KVP: with QP bit 1"
    # 1024: K and V of a chunk copied apart: chunk cc + 2's K goes out as soon as chunk cc's K is read (before the
    # softmax), its V at the chunk's end; the waits take K and V apart (fp8, depth 2, not RG2): more copies in flight
    # while a wave computes
    KEARLY = (
        bool(LV & 1024) and KMAJ and not c.get("kv5d", False) and (c.get("RD", 0) or RING_DEPTH) == 2
        and c.get("RG", 0) != 2
    )
    # bits 17-19 (A/B): the fp8 KV copies' temporal hint (gfx12 CPol TH, 0: the default; 1 NT, 3 LU, 4 NT_RT, 5 RT_NT,
    # ...): a long full layer's KV sweep evicts the stages after it from L2 / the memory-side cache
    KV_TH = (LV >> 17) & 7
    # diagnostics only (wrong results; timing bounds): 64 no K / V copies (the math on stale LDS), 128 no math
    # (the K / V copies and their waits alone)
    D_NODMA, D_NOMATH = bool(LV & 64), bool(LV & 128)
    D_HALF = bool(LV & 256)  # (diagnostic) only the first row tiles' tasks copy K / V: the KV read once
    D_NOV = bool(LV & 512)  # (diagnostic) K copies only (no V): half the copies and bytes a wave
    # (diagnostics) 2048 no merge jobs; 4096 no key-split merge in LDS nor partial stores (the flags still go up);
    # 8192 no PV (no V reads, upcasts, PV WMMAs)
    D_NOMERGE, D_NOCOMB, D_NOPV = bool(LV & 2048), bool(LV & 4096), bool(LV & 8192)
    # 2147483648 (lv 1 << 31, PRIO; bitwise: the same instructions in the same order a wave): a task's 16 waves kept in
    # step through the chunk loop by their issue priority: s_setprio 3 over the first quarter of the task's chunks, then
    # 2, 1, 0 a quarter (a wave that gets ahead yields the SIMD to the ones behind it), 0 after the loop. Not RG2 /
    # sliding-only (their waves already meet a chunk)  [ATT2 1062bf0, ported to T2]
    PRIO = bool(LV & (1 << 31))
    # 4398046511104 (lv 1 << 42, TMX; bitwise): a lane's row max over its chunk scores as a balanced tree (depth 4)
    # instead of a chain (15 dependent maxima, 8 dependent v_maximum3 in the ISA): the dependency latency a wave
    # waits out when no other wave of its SIMD is ready (the loop's skew tail, waves in the same phase)
    # [ATT2 3bcdeaa + f056620, ported to T2]
    TMX = bool(LV & (1 << 42))
    # 274877906944 (lv 1 << 38, SAD; bitwise): a chunk's page id made wave-uniform (it is: one page a key tile) after
    # the register / LDS id select, so a K / V copy's page and head base is scalar math and its per-lane part a
    # loop-invariant 32-bit offset (the key-major fp8 copies)  [ATT2 76ff6fb, ported to T3]
    SAD = bool(LV & (1 << 38))
    # 16384 / 32768: a merge job takes half / a quarter of a row tile's rows (2x / 4x the merge jobs, each CTA
    # reading 1/2 / 1/4 of the partial bytes: a job's reads are bound by its CU's load rate). The attention-only
    # launch only: a merged launch's o flag stays one a row tile
    # (KAttnBuild.msplit drives a merged launch's split: K2 polls msplit o flags a row tile; the lv bits are the
    # attention-only launch's)
    MQ = max(4 if LV & 32768 else (2 if LV & 16384 else 1), c.get("MSPLIT", 1))
    assert MQ in (1, 2, 4) and (o_flag is None or MQ == c.get("MSPLIT", 1)), MQ
    RQ = 16 // MQ  # rows a merge job
    # (KAttnBuild.og_tag, a merged launch with OG_ONCE) the merge's og words also go out as tagged pairs into K2's
    # k2_og region (og dword i <-> pair i), and its o flag is a hint raised after them with no release: K2 waits
    # for the flags, then polls the pairs (the plain og stores stay for the readers after the launch)
    OGT = bool(c.get("OG_TAG", False)) and o_flag is not None and OG_ONCE
    # (KAttnBuild.orep, a merged launch) the o flag raised in OREP copies (lanes 0 .. OREP - 1 of wave 0), copy k
    # (S / QL) H ROW_TILES MQ flags after copy k - 1: K2's CTA b polls copy b % OREP
    OREP = c.get("OREP", 1) if o_flag is not None else 1
    assert OREP in (1, 2, 4, 8, 16, 32), OREP
    if const_expr(OGT):
        og_reg, put_words = c["og"], c["put_words"]
        if const_expr(K2_OGR > 1):
            # (K2_OGR) every og put goes into each of the nrep copies of ``k2_og`` (copy r at r OG_COPY_BYTES): one
            # buffer resource, the copy as the store's scalar offset (``Mailbox.put_words_rep``: no descriptor a copy)
            og_mb = put_words.__self__

            def put_words(a, i, words):
                og_mb.put_words_rep(a, i, words, K2_OGR, OG_COPY_BYTES)

    # the SLIDING-ONLY build (``c["KIND"] == "sliding"``, QL 8, at most 7 requests): the window is on, a
    # (request, head)'s span is <= 9 chunks, so a task is ONE chunk (part = 1 chunk: the step's span x
    # 4 tasks <= 256) and every merge is direct (<= 9 partitions): the full layers' paths (multi-chunk
    # ring, lazy rescale over chunks, unmasked chunks, grouped merges, window == 0) are compiled out.
    # The same values and the same order: bit-exact to the general build on a sliding layer.
    RG2 = c.get("RG", 0) == 2  # (the row-group build: below)
    NTT = 2 * NT if RG2 else NT  # row tiles a task
    TASK_TILES = ROW_TILES // NTT
    SL = c.get("KIND", "") == "sliding" and sl_fits(
        S, QL, TASK_TILES
    )  # (a step too wide for one chunk a task takes the general build: the same values)
    SL_KIND = (
        c.get("KIND", "") == "sliding"
        and (WINDOW + QL + CHUNK - 1) // CHUNK + 1 <= DIRECT_FOLD
    )
    # 65536: TAGGED PARTIALS (a sliding build: every merge direct, <= DIRECT_FOLD partitions whether the step or the
    # plan launch counts them; other builds ignore the bit): a task's partial words go out as (word, launch tag)
    # pairs, with no store wait, release and partition flag; the merge polls the partial records themselves (no
    # flag round trip). The partial region holds them at twice the float offsets (a sliding layer's few
    # partitions fit)
    TGP = bool(LV & 65536) and SL_KIND
    mb_tag = c["put"].__self__.tag if TGP else None  # (TGP) the launch's mailbox tag
    # the FULL-ONLY build (``c["KIND"] == "full"``): window == 0 (no window term, no first-chunk edge: a
    # full layer's first chunk is masked by nothing), the job mapping in whole groups of 8 partitions
    FL = c.get("KIND", "") == "full" and QL * GQA == 64
    # 2097152 (lv 1 << 21): FP8 QK^T AND PV (full layers; stock gqa_verify_splitkv_2kv(fp8=True)'s recipe): Q per row
    # (token x head) as e4m3 at amax / 448 and K's fp8 bytes as they are into v_wmma_f32_16x16x64_fp8_fp8 (one a
    # tile), the row's scale x softmax scale x log2 e one per-row multiplier c in the exponent's FMA; the exact running
    # max (the reference moves whenever a row's chunk max exceeds it) and P = exp2(s c + 8 - m) <= 2^8 as e4m3 into an
    # fp8 PV WMMA (a wave's 32 keys zero-padded to the instruction's 64); the row sums on the fp32 P; the 2^8 rides in
    # l and O and cancels in the merge. Not in sliding builds (sliding layers stay bf16) nor plan_in builds (the
    # loop's general build runs sliding layers too), the 5D cache, RG2; needs SFMA
    # lv 1 << 35 (not bitwise): full layers run F8's fp8 loop with Q as two E4M3 terms (Q = Q_hi + Q_lo, a Veltkamp
    # split once a task, no row scale; S = K Q_hi + K Q_lo in one accumulator) and a lazy rescale at TAU 4
    # (P = exp2(S c + 4 - m) <= 2^8 < 448). Sliding layers stay bf16.
    F8_QSPLIT = all(
        (bool(LV & (1 << 35)), SFMA, KMAJ, QDMA, KEARLY, FL, NT == 2, KEY_TILES == 2, c.get("k1_wait") is None)
    ) and not any((SL_KIND, bool(c.get("plan_in", False)), bool(c.get("kv5d", False)), RG2))
    F8 = (
        bool(LV & (1 << 21)) and SFMA and not SL_KIND and not c.get("plan_in", False) and not c.get("kv5d", False)
        and not RG2
    ) or F8_QSPLIT
    TAU_ = (4.0 if F8_QSPLIT else 0.0) if F8 else TAU  # (F8: the exact running max, P <= 2^8 < 448)
    # 4194304 (lv 1 << 22, PRE; a sizing diagnostic of the next attention's prologue prefetch): the prologue comes
    # staged. A CTA's first task writes its header (launch tag, request, head, first row tile, partition, first and
    # last chunk, register ids on) and its waves' page-id registers to the CTA's ``attn_pre`` block once its head
    # copies are out; at entry each CTA loads its block and, when it carries the previous launch's tag (the previous
    # layer of this step: the layer bench's layers share the lengths and the page table, so the block holds this
    # layer's values), issues Q and its first K / V chunks at once. The plan then runs as before; a task that matches
    # the block skips its Q and head copies and its page-id loads, and takes the staged ids. (The real form: K1
    # stages the block during its x wait.) General / full builds and the sliding-only build (SL: one chunk a task, its
    # waves' page ids wave-uniform; the same block), fp8 NHD, Q by async copy; not RG2, plan_in, the layer loop, nor
    # the copy diagnostics
    PRE = (
        bool(LV & (1 << 22)) and bool(LV & 32) and (c.get("KIND", "") != "sliding" or SL)
        and not c.get("kv5d", False)
        and c.get("RG", 0) != 2 and not c.get("plan_in", False) and not c.get("q_dev", False)
        and not (LV & (64 | 256 | 512))
    )
    # 8388608 (lv 1 << 23, with PRE): the staged copies go out at the matching task's page-id point instead of at
    # entry, after the plan and the block's header store (at entry, every later VMEM store or wait of the CTA, an
    # ``s_wait_xcnt`` at an if's end or a spill store included, waits behind the copies). Trace builds: stamp 21 the
    # first task's page-id point, 23 a CTA whose block matched, 24 a task that took it, 25 the plan done, 26 a task's
    # entry
    PRE_LATE = PRE and bool(LV & (1 << 23))
    PRE_HDR0 = WAVES * WAVE * 2  # (PRE) the header's first word in a block (after the page-id registers)
    assert PRE_HDR0 + 12 <= PRE_WORDS
    # 536870912 (lv 1 << 29, PI; stateless PRE): the staged block comes from this step's plan launch
    # (``run_attn_plan_pi``, ``PlanBuild.pre``), which writes one block a CTA a layer kind (the full-only and the
    # sliding-only build's mapping of job ``bid``: header and page-id registers) into ``attn_pre`` once a step:
    # no launch-to-launch state, no tag. At entry each CTA loads its kind's block and, when it matches this
    # launch (request length, page table, build kind, partition size), issues Q and the task's head K / V copies
    # at once; the task that matches it (and its chunk range) skips its Q and head copies and page-id loads.
    # plan_in builds, full-only (FL) and sliding-only (SL) only; Q by async copy, fp8 NHD; not RG2, the layer
    # loop, nor the copy diagnostics. Bitwise: the same copies into the same slots, the same ids
    PI = (
        bool(LV & (1 << 29)) and bool(LV & 32) and bool(c.get("plan_in", False)) and (SL or FL)
        and not c.get("kv5d", False) and not RG2 and not c.get("q_dev", False)
        and not (LV & (64 | 256 | 512))
    )
    PRE_IN = PRE or PI  # a staged block at entry (PRE: the previous launch's; PI: the plan launch's)
    # 1125899906842624 (lv 1 << 50, DM; bitwise: placement only): die-local attention. Under a constant role rotation
    # (SGLANG_AMD_MONO_MUSE_ROT "0".."7": role R runs on XCD (R - ROT) & 7, die = XCD >> 2; device.py, die.py) die d
    # runs the tasks of KV heads [d H / 2, (d + 1) H / 2) on its roles counted up (die.rank_up) and their merge jobs
    # on its roles counted down (die.rank_down), so a merge polls producers on its own die. A request's jobs are
    # head-major, so a die's jobs of request r are one contiguous half of r's. The task roles stay the low ones and
    # the merge roles the top n_l2 (the same sets when the counts are multiples of 8), every task and merge job the
    # same, so the same bits. Without a constant ROT the map is the same permutation (correct, not die-local). Not
    # PRE / PI (their staged block is job == bid's). Sliding builds only (SL_KIND): the full-only layer sits at 255
    # VGPRs and the map's values take it to 256 + 2 spills (node-a kc 21:2xZ)
    DM = bool(LV & (1 << 50)) and LOCAL_KV_HEADS % 2 == 0 and not PRE_IN and SL_KIND
    DM_ROT = int(D_ROT) if D_ROT in tuple("01234567") else 0
    # 1152921504606846976 (lv 1 << 60, AIPF; bitwise: an instruction prefetch only): on a sliding build the task's code
    # ahead (the chunk, the key-split records, the fold and the partial store: ~8 KB after the lengths' loads) goes into
    # the I$ by one guarded 8 KB window right after the lengths' loads issue, while the prologue waits ~2 us for its
    # lengths, page ids and Q. The task code is the same bytes at the same offsets with and without the layer's other
    # windows, yet its chunk step is 1.12-1.16 us with them vs 0.56-0.80 without [M node-a npes 1]: it starts cold.
    # Needs the build's MODE.SCALAR_PREFETCH_EN at entry (PFEN) and its guarded windows (IPF_GUARD)
    AIPF = bool(LV & (1 << 60)) and SL
    # 4611686018427387904 (lv 1 << 62, AIPFF; bitwise: an instruction prefetch only): AIPF's window on a full-only build
    # (FL): its task code from the lengths' loads to the partial store is ~18 KB (plan math, page ids, Q / KV issue, the
    # chunk ring loop, the fold), so 20 KB; wave 0 of every CTA (a full step's tasks fill nearly all of them). The full
    # prologue waits ~3.4 us for its data [M ATTNF] while the code starts cold, as the sliding task's did
    AIPFF = bool(LV & (1 << 62)) and FL
    # 8796093022208 (lv 1 << 43, PGC; the page ids past the request's last page): on a sliding build a task's page-id
    # index is clamped to the request's last page ((keys - 1) / 16), so the newest chunk's key tiles past the sequence end
    # copy the task's own last page, not page 0 of the table's zeros (8 tasks a layer x 7 pages x K and V on the same
    # 2 KB: a hot line set, the newest-chunk tasks +0.15 us late [M node-a npes 1]). Those keys are masked (P = 0 exactly);
    # the chain digest decides bitwise (a wave whose keys are all masked sums 0 x finite V either way)
    PGC = bool(LV & (1 << 43)) and SL
    # 1073741824 (lv 1 << 30, LA; bitwise): the key-split tree's lane-derived addresses (its stores, the fold's loads,
    # the partial stores) from an opaque copy of the lane taken after the chunk loop, so the compiler cannot hoist
    # them to the kernel entry (rows 272 B apart, key splits past the 16-bit DS offset: a register an address). In a
    # merged layer the hoisted addresses live across the chunk loop and spill. The same accesses, in the same order
    LA = bool(LV & (1 << 30))
    # 16777216 (lv 1 << 24, QH; a timing-only diagnostic of K1's heads moved into this prologue): a task builds its
    # Q rows from the previous launch's K1 partials (plain loads of the tagged pairs' value words: the launch boundary
    # orders them) with K1's head math (the parts summed in slot order, bf16, the per-head RMS norm, the query scale,
    # RoPE selected on windowed layers) straight into qs, instead of copying q. The loads go out before the head K / V
    # copies (a load issued after them waits behind them). build_layer's K1 then runs no head / gate tasks, so q, k,
    # v, g and the new keys' cache rows keep the previous replay's values: timing only, never served. Merged-layer
    # builds (``c["k1part"]``), Q by async copy, fp8 NHD; not RG2
    # 549755813888 (lv 1 << 39, HC; bitwise, R3 form H): the heads consumed where they are read. build_layer's K1
    # runs only its k / v head tasks (the new keys' cache rows); the attention builds its q rows as QH does, and
    # each merge job its rows' o_gate from the same partials (columns G_OFF .., the parts summed in slot order,
    # bf16: K1's gate task) into the CTA's Q rows in LDS before its partitions' wait. QH's conditions, og merges
    HC = bool(LV & (1 << 39)) and QDMA and c.get("k1part") is not None and not RG2 and not c.get("kv5d", False)
    QH = HC or (
        bool(LV & (1 << 24)) and QDMA and c.get("k1part") is not None and not RG2 and not c.get("kv5d", False)
    )
    # (HC splits, bitwise) 1099511627776 (lv 1 << 40, HG): only HC's merge part (o_gate rows from the K1 partials
    # into LDS before the partitions' wait; K1 keeps its heads, the attention copies q). 2199023255552 (lv 1 << 41,
    # GP): the merge's o_gate rows loaded from K1's g rows (device scope, as without) into LDS before the wait
    HG = HC or (bool(LV & (1 << 40)) and c.get("k1part") is not None)
    GP = bool(LV & (1 << 41)) and not HG
    GL = HG or GP  # the merges read their o_gate rows from LDS (qs)
    # (diagnostics, timing only: wrong results) the post-loop split. 67108864 (lv 1 << 26): no key-split fold (no
    # LDS records, barrier nor fold; a lane stores one sum of its wave's own loop results in place of its folded row,
    # the same partial stores). 134217728 (lv 1 << 27): no partial stores (the fold kept live by one LDS word a
    # thread; the release and the flags as before). Untagged partials only: a TGP build ignores bit 27 and 4096 (its
    # tagged partial words are the merge's sync: without them the merge polls to its deadline and the guard stops)
    D_NOCOMB = D_NOCOMB and not TGP
    D_NOFOLD = bool(LV & (1 << 26)) and not D_NOCOMB
    D_NOSTORE = bool(LV & (1 << 27)) and not D_NOCOMB and not TGP
    # 268435456 (lv 1 << 28, CO; bitwise): the key-split merge tree on LDS of its own (the build's
    # ``kattn_lds(own_comb=True)`` view; not RG2): a wave writes its (m, l, O) records as soon as its own chunk loop
    # is done, with no barrier first (they alias no ring slot another wave may still read); the one barrier after the
    # writes publishes them to the fold. The same records and fold order
    CO = bool(LV & (1 << 28)) and bool(c.get("comb_own", False)) and not RG2
    # the ROW-GROUP build (``KAttnBuild.rg`` 2; full-only, fp8 NHD / head-major): a task is every row tile of a
    # (request, head, partition), its waves two row groups (waves 0-7 tiles 0-1, waves 8-15 tiles 2-3) x 8 key splits
    # of 64 keys a chunk: wave (g, s) copies the 32 keys 64 s + 32 g of a chunk, and both waves of key split s take
    # both halves (a workgroup barrier a chunk hands them over). The KV is copied once a head (the two row-pair
    # tasks of the default build each copy it), the same values and the same order of every row's keys otherwise.
    if const_expr(RG2):
        assert FL and not c.get("kv5d", False) and ROW_TILES == 4 and NT == 2 and not c.get("plan_in", False), NT
    KS_N = WAVES // 2 if RG2 else WAVES  # key splits a task
    # 131072 (RG2): the chunk hand-over between the two waves of a key split (wave w and w ^ 8) by a pair barrier
    # in LDS (each wave's arrival word, the partner's polled) instead of the workgroup barrier: the pairs run apart
    PX = RG2 and bool(LV & 131072)
    PX_POLLS = 1 << 22  # (PX) the pair wait's poll bound (~0.1 s of s_sleep 1)
    if const_expr(PX):
        psync = c["psync"]
        if tid < WAVES:
            fx.ptr_store(fx.Int32(-1), psync + tid)
        lds_barrier()
    HALVES = 2 if RG2 else 1  # 32-key slices a wave a chunk
    l16 = lane % 16
    g2 = lane // 16  # the lane's half of the wave
    V8B = fx.Vector.make_type(8, fx.BFloat16)
    V2I = fx.Vector.make_type(2, fx.Int32)
    V4I = fx.Vector.make_type(4, fx.Int32)
    qs, ring, ids, comb = c["qs"], c["ring"], c["ids"], c["comb"]
    KV5 = c.get(
        "kv5d", False
    )  # bf16 KV, 64-key pages, the vectorized_5d layout (else fp8 NHD, 16-key pages)
    PPC_, IDS_, SLOT_ = (PPC5, IDS5, SLOT5_WORDS) if KV5 else (PPC, IDS, SLOT_WORDS)
    RING_WAIT_ = (0 if RING_WAIT == 0 else DMA5_PER_CHUNK) if KV5 else RING_WAIT
    if const_expr(D_NOV):
        RING_WAIT_ = RING_WAIT // 2
    # the ring's depth (``KAttnBuild.rd``; 0: RING_DEPTH): chunks a wave keeps in flight + 1 (fp8 NHD only)
    RD = c.get("RD", 0) or RING_DEPTH
    assert RD == RING_DEPTH or not KV5, RD
    wring = ring + wave * (RD * SLOT_)  # this wave's K / V ring
    table_stride, extra, window, part_in = (
        a["table_stride"],
        a["extra"],
        a["window"],
        a["part_in"],
    )
    lens64 = a["lens64"]
    # q from an earlier launch (K1 alone, or the previous merged launch's K1): plain loads, so each XCD's L2
    # serves the CTAs that share a (request, head)'s rows (every partition's task loads them: at a 32K full layer
    # 32 CTAs a 4 KB slice, ~8 us through device-scope loads); q from this launch (``q_dev``, the layer loop):
    # device scope
    Q_CM = CM_DEV if c.get("q_dev", False) else 0
    qk_scale = a["scale_bits"].bitcast(fx.Float32) * fx.Float32(LOG2E)
    KV_ROWS = c.get(
        "kv_rows", 0
    )  # a head-major full pool's rows (``kv_rows``), else NHD
    SWA_ROWS = c.get("swa_rows", 0)  # a head-major sliding (SWA) pool's rows, else NHD
    assert not (KV5 and (KV_ROWS or SWA_ROWS)), "the 5D cache has one layout"
    k_base, v_base = fx.Int64(a["k_cache"]), fx.Int64(a["v_cache"])
    r_pt = rsrc(a["page_table"], a["table_bytes"])
    oob_pt = (a["table_bytes"] >> 2) + fx.Int32(1)
    r_q = rsrc(a["q"])
    r_part = rsrc(part_w.value)

    def dma_fp8_h(h, slot, kt, pg, part=3):
        """Key tile ``kt`` of page ``pg`` (head ``h``) -> ring slot ``slot`` (``part``: 1 K, 2 V, 3 both)."""
        row0 = fx.Int64(pg) * (16 * LOCAL_KV_HEADS * HEAD_DIM)
        kstride = LOCAL_KV_HEADS * HEAD_DIM
        hoff = h * HEAD_DIM
        if const_expr(KV_ROWS > 0 and not SL):
            hm0 = (fx.Int64(h) * KV_ROWS + fx.Int64(pg) * 16) * HEAD_DIM
            if const_expr(FL):
                row0, kstride, hoff = hm0, HEAD_DIM, fx.Int32(0)
            else:
                hm = window == 0
                row0 = hm.select(hm0, row0)
                kstride = hm.select(fx.Int32(HEAD_DIM), fx.Int32(kstride))
                hoff = hm.select(fx.Int32(0), hoff)
        if const_expr(SWA_ROWS > 0 and not FL):
            hs0 = (fx.Int64(h) * SWA_ROWS + fx.Int64(pg) * 16) * HEAD_DIM
            if const_expr(SL):
                row0, kstride, hoff = hs0, HEAD_DIM, fx.Int32(0)
            else:
                hs = window > 0
                row0 = hs.select(hs0, row0)
                kstride = hs.select(fx.Int32(HEAD_DIM), fx.Int32(kstride))
                hoff = hs.select(fx.Int32(0), hoff)
        if const_expr(KMAJ and not D_NOV):
            k_l = fx.Int32(llvm.ptrtoint(T.i32, (slot + kt * PAGE_WORDS).llvm_ptr))
            v_l = fx.Int32(
                llvm.ptrtoint(T.i32, (slot + ((KEY_TILES + kt) * PAGE_WORDS + kt * V_SKEW)).llvm_ptr)
            )
            if const_expr(SAD):
                # (SAD) the page and head base wave-uniform (scalar), the lane's key / dim chunk offset apart: the
                # same byte addresses
                k_pg = k_base + row0 + fx.Int64(hoff)
                v_pg = v_base + row0 + fx.Int64(hoff)
            for j in range_constexpr(DMA_PER_PAGE):
                blk = j * WAVE + lane
                key_, dcq = blk // 4, blk % 4
                if const_expr(SAD):
                    # (the copy takes the scalar base + the 32-bit lane offset: global_load's saddr form)
                    loff = fx.Int32(key_ * kstride + dcq * 16)
                    lofs = (dcq * 16 + key_) * 16
                    if const_expr(part & 1):
                        async_copy16_saddr(k_l + lofs, loff, k_pg, KV_TH)
                    if const_expr(part & 2):
                        async_copy16_saddr(v_l + lofs, loff, v_pg, KV_TH)
                else:
                    voff = fx.Int64(fx.Int32(key_ * kstride + hoff + dcq * 16))
                    lofs = (dcq * 16 + key_) * 16  # the [dim chunk][key][16 B] place of (key, dim chunk)
                    if const_expr(part & 1):
                        async_copy16(k_base + row0 + voff, k_l + lofs, KV_TH)
                    if const_expr(part & 2):
                        async_copy16(v_base + row0 + voff, v_l + lofs, KV_TH)
            return
        assert part == 3, part
        for j in range_constexpr(DMA_PER_PAGE):
            blk = j * WAVE + lane
            voff = (blk % 16) * kstride + hoff + (blk // 16) * 16
            lds_dma_16(k_base + row0, slot + (kt * PAGE_WORDS + j * WAVE * 4), voff, KV_TH)
            if const_expr(not D_NOV):
                lds_dma_16(
                    v_base + row0,
                    slot + ((KEY_TILES + kt) * PAGE_WORDS + kt * V_SKEW + j * WAVE * 4),
                    voff,
                    KV_TH,
                )

    stamp(c, 0)
    pre_ok, pre_rgv, pr_r, pr_h, pr_rt0, pr_p = None, None, None, None, None, None
    if const_expr(PRE_IN):
        # (PRE) this CTA's staged block, first in the load queue (PI: its layer kind's, the plan launch's)
        r_pre = rsrc(c["pre"].value)
        pblk = bid * PRE_WORDS
        if const_expr(PI and SL):
            pblk = pblk + BLOCKS * PRE_WORDS
        if const_expr(PRE):
            mb_tag_pre = fx.Int32(c["put"].__self__.tag)
        pre_pv = fx.Vector(
            bo.buffer_load(r_pre, pblk + (wave * WAVE + lane) * 2, vec_width=2, dtype=T.i32)
        )
        pre_h0 = fx.Vector(bo.buffer_load(r_pre, pblk + PRE_HDR0, vec_width=4, dtype=T.i32))
        pre_h1 = fx.Vector(bo.buffer_load(r_pre, pblk + PRE_HDR0 + 4, vec_width=4, dtype=T.i32))
        pre_h2 = fx.Vector(bo.buffer_load(r_pre, pblk + PRE_HDR0 + 8, vec_width=4, dtype=T.i32))
        # what a block must match beyond the tag (the previous launch of this step): the task's request length and
        # the page table's low address word (every layer's pool takes the same page ids; not its K cache's address)
        pt_lo = fx.Int32(fx.Int64(a["page_table"]))
        # ... and the build: a block staged by a launch of another layer kind (window, the sliding-only or full-only
        # build) or another partition size maps its tasks to other chunks, so it never matches
        pre_kind = window * 4 + (1 if SL else 0) + (2 if FL else 0)

    # every request's keys (int32, or the low word of its int64), the step's rows
    # included, loaded once at entry: a task's chain starts at its Q and page ids
    lens = [
        fx.Int32(
            bo.buffer_load(
                rsrc(a["seq_lens"]),
                (lens64 != 0).select(2 * rr, rr),
                vec_width=1,
                dtype=T.i32,
            )
        )
        + extra
        for rr in range(R)
    ]
    if const_expr(AIPF):
        # (AIPF) the task's chunk / fold / store code, warm when the chunk starts: wave 0 of the CTAs that can hold a
        # task (the sliding build's at most (S / QL) H 4 x ((WINDOW + QL) / CHUNK + 2), the low roles; DM's too)
        if (fx.Int32(bid) < (S // QL) * LOCAL_KV_HEADS * 4 * ((WINDOW + QL) // CHUNK + 2)) & (wave == 0):
            csync.ipf_window(8)
    if const_expr(AIPFF):
        if wave == 0:  # (AIPFF) the full task's code, warm by the time its first chunk starts
            csync.ipf_window(20)

    if const_expr(PRE_IN):
        pr_tag, pr_r, pr_h, pr_rt0 = (uniform(fx.Int32(pre_h0[i])) for i in range(4))
        pr_p, pr_lo, pr_hi, pr_fl = (uniform(fx.Int32(pre_h1[i])) for i in range(4))
        pr_len, pr_pt, pr_kind, pr_part = (uniform(fx.Int32(pre_h2[i])) for i in range(4))
        pr_rlen = lens[0]
        for rr in range_constexpr(1, R):
            pr_rlen = (pr_r == rr).select(lens[rr], pr_rlen)
        if const_expr(PRE):
            pre_ok = (
                (pr_tag == mb_tag_pre - 1) & (pr_fl != 0) & (pr_r >= 0) & (pr_r < R) & (pr_len == pr_rlen)
                & (pr_pt == pt_lo) & (pr_kind == pre_kind) & (pr_part == part_in)
            )
        else:  # (PI: written this step, before any attention: no tag)
            pre_ok = (
                (pr_fl != 0) & (pr_r >= 0) & (pr_r < R) & (pr_len == pr_rlen) & (pr_pt == pt_lo)
                & (pr_kind == pre_kind) & (pr_part == part_in)
            )
        pre_rgv = [fx.Int32(pre_pv[0]), fx.Int32(pre_pv[1])]

        def pre_chunk(cc, sl, b_lo, part):
            for kt in range_constexpr(KEY_TILES):
                pg_r = read_lane_i32(pre_rgv[kt], fx.min(cc - b_lo, fx.Int32(WAVE - 1)))
                dma_fp8_h(pr_h, wring + sl * SLOT_, kt, pg_r, part)

        def pre_issue(cc, sl, b_lo):
            if const_expr(KEARLY):
                pre_chunk(cc, sl, b_lo, 1)
                pre_chunk(cc, sl, b_lo, 2)
            else:
                pre_chunk(cc, sl, b_lo, 3)

        if const_expr(c.get("trace_on", False)):
            if pre_ok:
                stamp(c, 23)

        def pre_issue_all():
            """(PRE) the staged task's Q and head K / V copies (Q first: the task's wait counts it first)."""
            pq_thr = tid % (NTT * 16 * HEAD_DIM // 8)
            pi_t = pq_thr // (16 * HEAD_DIM // 8)
            pq_row = (pq_thr % (16 * HEAD_DIM // 8)) // (HEAD_DIM // 8)
            pq_d0 = (pq_thr % (HEAD_DIM // 8)) * 8
            pq_r = fx.min((pr_rt0 + pi_t) * 16 + pq_row, ROWS - 1)
            if tid < NTT * 16 * HEAD_DIM // 8:
                pq_el = (pr_r * QL + pq_r // GQA) * Q_K + (pr_h * GQA + pq_r % GQA) * HEAD_DIM + pq_d0
                async_copy16(
                    fx.Int64(a["q"]) + fx.Int64(pq_el * 2),
                    fx.Int32(llvm.ptrtoint(T.i32, qs.llvm_ptr)) + ((pi_t * 16 + pq_row) * Q_PITCH + pq_d0) * 2,
                    Q_CM,
                )
            pb_last = fx.min(pr_lo + IDS_CHUNKS, pr_hi) - 1
            pre_issue(pr_lo, 0, pr_lo)
            if const_expr(RD == 2):
                if pr_lo < pb_last:
                    pre_issue(pr_lo + 1, 1, pr_lo)
            else:
                for k_ in range_constexpr(1, RD):
                    if pr_lo + k_ <= pb_last:
                        pre_issue(pr_lo + k_, k_, pr_lo)

        if const_expr(not PRE_LATE):
            if pre_ok:
                pre_issue_all()

    lstamp(c, 6)  # the request lengths landed

    def seq_len_of(r):
        """Request r's keys."""
        if const_expr(isinstance(r, int)):
            return lens[r]
        out = lens[0]
        for rr in range_constexpr(1, R):
            out = (r == rr).select(lens[rr], out)
        return out

    def chunk_range(keys, qpos_lo):
        """The chunks [lo, hi) of a request with ``keys`` keys a window from its
        first row's position leaves unmasked (every chunk of a full one)."""
        hi = (keys + CHUNK - 1) // CHUNK
        ctx = keys - QL
        first = fx.max(ctx + qpos_lo - window + 1, fx.Int32(0))
        lo = (
            first // CHUNK
            if SL
            else (
                fx.Int32(0) if FL else (window > 0).select(first // CHUNK, fx.Int32(0))
            )
        )
        return lo, hi

    # ``plan_in`` (a build flag): the partition and every request's partition count come from the scratch's
    # ``attn_plan`` words, computed once a step by the plan launch (``plan_compute``: the planning below, the
    # same in every layer of a kind): its divisions were most of the instructions ahead of the first KV copy
    PLAN = bool(c.get("plan_in", False)) and not SL
    if const_expr(PLAN):
        r_plan = rsrc(c["plan"].value)
        pk = (window > 0).select(
            fx.Int32(PLAN_WORDS), fx.Int32(0)
        )  # the layer kind's words
        # (plain loads: the plan launch is an earlier launch. Device-scope loads of these few words by every
        # thread of every CTA serialize on one line: ~1 ms at entry, measured at a 32K full layer)
        pv = [
            fx.Int32(bo.buffer_load(r_plan, pk + j, vec_width=1, dtype=T.i32))
            for j in range(R + 1)
        ]
        part = pv[0]
        nps = pv[1:]

        def n_parts_of(r):
            """Request r's partitions (the plan's)."""
            if const_expr(isinstance(r, int)):
                return nps[r]
            out = nps[0]
            for rr in range_constexpr(1, R):
                out = (r == rr).select(nps[rr], out)
            return out

    else:
        # the partitions: a request's keys from its first unmasked chunk (a sliding
        # window's start; 0 for a full layer), the longest such span over at most
        # MAX_PARTS of them
        def span_of(r):
            lo_r, hi_r = chunk_range(seq_len_of(r), 0)
            return hi_r - lo_r

        max_span = span_of(0)
        total_span = max_span
        for rr in range_constexpr(1, R):
            sp = span_of(rr)
            max_span = fx.max(max_span, sp)
            total_span = total_span + sp

        # the partition (chunks a task) from the step's total chunk work, so that the
        # step has one task a CTA whatever the request mix (a task costs several chunks'
        # time beside its chunks: its Q and page ids, the first chunk's exposed
        # latency, the key-split tree and the publish), the per-request rounding
        # checked so that no CTA gets a second task, and at least what keeps the
        # longest request within MAX_PARTS
        def tasks_of(pc_):
            n = fx.Int32(0)
            r_pc = _rcp(pc_) if ATTN_FDIV else None
            for rr in range_constexpr(R):
                lo_r, hi_r = chunk_range(seq_len_of(rr), 0)
                n = n + _fdiv((hi_r - lo_r) + pc_ - 1, pc_, r_pc)
            return n * (LOCAL_KV_HEADS * TASK_TILES)

        if const_expr(SL):
            # (sliding-only: one chunk a task: the step's span x LOCAL_KV_HEADS x TASK_TILES <= BLOCKS)
            part = CHUNK
            n_parts = max_span
        else:
            per_cta = (
                total_span * (LOCAL_KV_HEADS * TASK_TILES) + BLOCKS - 1
            ) // BLOCKS
            floor_ = (max_span + DIRECT_MAX - 1) // DIRECT_MAX
            pc = fx.max(fx.max(per_cta, floor_), fx.Int32(1))
            for _ in range_constexpr(3):
                pc = (tasks_of(pc) > BLOCKS).select(pc + 1, pc)
            part = (part_in > 0).select(part_in, pc * CHUNK)
            rcp_part = _rcp(part) if ATTN_FDIV else None
            n_parts = _fdiv(
                max_span * CHUNK + part - 1, part, rcp_part
            )  # partitions a (request, head) at most

        def n_parts_of(r):
            """Request r's partitions (its span's, the rest of the task slots idle)."""
            lo, hi = chunk_range(seq_len_of(r), 0)
            if const_expr(SL):
                return hi - lo
            return _fdiv((hi - lo) * CHUNK + part - 1, part, rcp_part)

    def pflag_at(r, h, rt, p):
        """Pair index of the flag of the task holding row tile ``rt`` of (request r,
        head h) over partition p: a task's own (its first tile's), not the
        partition's: the tasks of a partition's row tiles finish apart (a merge
        that took the first one's flag read the other tiles' rows of the last layer)."""
        return ((r * LOCAL_KV_HEADS + h) * ROW_TILES + (rt // NTT) * NTT) * MAX_PARTS + p

    def part_blk(r, h, p, rt):
        """Float index of (request r, head h, partition p, row tile rt)'s partial block:
        4 x [16 rows][16 dims] O chunks, then 16 x (m, l) pairs at BLK_ML."""
        return (((r * LOCAL_KV_HEADS + h) * DIRECT_MAX + p) * ROW_TILES + rt) * BLK

    def part_blk_t(r, h, p, rt):
        """(TGP) the float index of a tagged partial block (its words at twice it: DIRECT_MAX / 2 partitions a
        (request, head) fill the region)."""
        return (((r * LOCAL_KV_HEADS + h) * (DIRECT_MAX // 2) + p) * ROW_TILES + rt) * BLK

    part_floats = R * LOCAL_KV_HEADS * DIRECT_MAX * ROW_TILES * BLK

    def fold(m, l, ov, m2, l2, v2, ok):
        """(m, l, O) with a partial folded in (``ok``: it exists)."""
        mn = fx.max(m, m2)
        mg = (mn > fx.Float32(NO_MAX)).select(mn, fx.Float32(0.0))
        a1 = ok.select(hw_exp2(m - mg), fx.Float32(1.0))
        a2 = ok.select(hw_exp2(m2 - mg), fx.Float32(0.0))
        return ok.select(mn, m), l * a1 + l2 * a2, ov * a1 + v2 * a2

    # ============================================ attention tasks
    def load_ids(r, b_lo, c_last):
        """The page ids of the block of chunks from ``b_lo`` (clamped to ``c_last``),
        this thread's share."""
        out = []
        if const_expr(SL):
            # (sliding-only: the task's one chunk: its 16 page ids)
            return [
                fx.Int32(
                    bo.buffer_load(
                        r_pt,
                        r * table_stride + b_lo * PPC_ + tid % PPC_,
                        vec_width=1,
                        dtype=T.i32,
                    )
                )
            ]
        for i in range_constexpr(IDS_ // THREADS):
            idx = tid + THREADS * i
            cc_i = fx.min(b_lo + idx // PPC_, c_last)
            out.append(
                fx.Int32(
                    bo.buffer_load(
                        r_pt,
                        r * table_stride + cc_i * PPC_ + idx % PPC_,
                        vec_width=1,
                        dtype=T.i32,
                    )
                )
            )
        return out

    def store_ids(pgs):
        if const_expr(SL):
            if tid < PPC_:
                fx.ptr_store(pgs[0], ids + tid)
            return
        for i in range_constexpr(IDS_ // THREADS):
            fx.ptr_store(pgs[i], ids + (tid + THREADS * i))

    # Stream bf16 5D KV non-temporally (TH_LOAD_NT) at S >= 4 on general/full builds so large
    # KV sweeps (8-536 MB/layer) do not evict hot weights/scratch from L2/MALL, while keeping
    # small S < 4 KV caches L2/MALL-resident.
    KV5_CM = CM_NT if (not SL and S >= 4) else 0

    HALF_DMA5 = DMA5_PER_CHUNK // 2  # 8 async copies for K, 8 for V

    def issue_pg(pg, h, sl):
        """(KV5) The wave's half page (keys 32 (wave % 2) ..) of page ``pg``, head ``h`` -> ring slot ``sl``: K per
        dim chunk (512 B: the 32 keys' 16 B units), then V (the half's 4 key groups x 64 dims: 4 KB contiguous);
        DMA5_PER_CHUNK copies."""
        slot = wring + sl * SLOT_
        base = fx.Int64(uniform(pg)) * KV5_PAGE_BYTES + fx.Int64(
            fx.Int32(h) * KV5_HEAD_BYTES
        )
        half = wave % 2
        for dc in range_constexpr(HEAD_DIM // 8):
            lds_dma_16(
                k_base + base + fx.Int64((dc * PAGE5 + half * KEYS_PER_WAVE) * 16),
                slot + dc * (WAVE * 4),
                lane * 16,
                policy=KV5_CM,
            )
        for j in range_constexpr(KV5_K_WORDS * 4 // (WAVE * 16)):
            lds_dma_16(
                v_base
                + base
                + fx.Int64(half * (KV5_HEAD_BYTES // 2) + j * (WAVE * 16)),
                slot + (KV5_K_WORDS + j * (WAVE * 4)),
                lane * 16,
                policy=KV5_CM,
            )

    # (NEXTL QP bit 1) the first task's flags: the k / v head and gate tasks' (20), or (KVP) the gate tasks' (16)
    QP_F0 = HEAD_TASKS if KVP else LOCAL_Q_HEADS
    QP_NF = HEAD_TASKS + GATE_TASKS - QP_F0

    def qp_specs_of(r, h, rt0):
        """(NEXTL QP bit 1) this thread's Q pair specs for a task (r, h, rt0): 2 b128 specs of 2 pairs a slot (slot s:
        tile s // 128, row (s % 128) // 8, dims (s % 8) 8 .. + 7), on one uniform base (a per-lane base would make the
        buffer resource divergent: a waterfall loop). A thread past the slots (NTT 1: 128 slots) takes slot tid % ns
        too. Returns (specs, [qs offset a slot])."""
        ns = NTT * 16 * HEAD_DIM // 8
        per = max(1, ns // THREADS)
        assert ns % THREADS == 0 or THREADS % ns == 0, ns
        specs, slots = [], []
        for j_ in range_constexpr(per):
            s_ = (tid % ns) + j_ * THREADS
            it_s = s_ // (16 * HEAD_DIM // 8)
            row_s = (s_ % (16 * HEAD_DIM // 8)) // (HEAD_DIM // 8)
            d0_s = (s_ % (HEAD_DIM // 8)) * 8
            r_s = fx.min((rt0 + it_s) * 16 + row_s, ROWS - 1)
            el_s = (r * QL + r_s // GQA) * Q_K + (h * GQA + r_s % GQA) * HEAD_DIM + d0_s
            specs += [(c["qp"], el_s // 2, 2), (c["qp"], el_s // 2 + 2, 2)]
            slots.append((it_s * 16 + row_s) * Q_PITCH + d0_s)
        return specs, slots

    def attn_task(r, h, rt0, p, job, first=None):
        """Row tiles rt0 .. rt0 + NT of (request r, KV head h) over partition p: one
        K / V load and one V^T staging a chunk serve every tile of the task. ``first`` (k1_wait only): this is
        the CTA's first task (default ``job == bid``, the plain job loop's)."""
        if const_expr(PRE_IN):
            stamp(c, 26)  # (PRE trace builds) a task's entry
        keys = seq_len_of(r)
        ctx = keys - QL
        ks, rg = wave, 0  # this wave's key split, (RG2) its row group: row tiles rt0 + NT rg ..
        if const_expr(RG2):
            ks, rg = wave % KS_N, wave // KS_N
        dks = (2 * ks + rg) if RG2 else ks  # the 32-key slice of a chunk this wave copies
        lo, hi = chunk_range(keys, 0)
        c_lo = fx.max(lo, lo + p * (part // CHUNK))
        c_hi = fx.min(hi, lo + (p + 1) * (part // CHUNK))
        c_last = fx.max(c_hi - 1, c_lo)
        # Register page ids: task-local register ids (rgv: 64 chunks = 32k keys on kv5d,
        # 32 chunks on fp8; 1 VGPR on sliding), avoiding LDS ids staging and barriers.
        REG_CHUNKS = REG_CHUNKS_KV5 if KV5 else REG_CHUNKS_FP8
        REG_REGS = 1 if SL_KIND else REG_REGS_KV5
        if const_expr(SL or SL_KIND):
            use_reg = True
            stage_ids = False
        else:
            use_reg = c_hi - c_lo <= REG_CHUNKS
            stage_ids = ~use_reg
        pre_hit = None
        if const_expr(PRE_IN):
            # (PRE) the staged block is this task's: its Q and head copies are out, its page ids staged
            pre_hit = (
                pre_ok & (job == bid) & (r == pr_r) & (h == pr_h) & (rt0 == pr_rt0) & (p == pr_p) & use_reg
            )
            if const_expr(PI):  # (PI: and its chunks, the copies' source)
                pre_hit = pre_hit & (c_lo == pr_lo) & (c_hi == pr_hi)
            if const_expr(c.get("trace_on", False)):
                stamp(c, 21)
                if pre_hit:
                    stamp(c, 24)
        # Issue page-id loads (early_pg -> rgv) BEFORE Q so FIFO loadcnt lets chunk 0
        # fire without waiting behind Q or unused rgv[1] (sliding has <= 6 chunks).
        early_pg = None
        if const_expr(KV5 and not SL and EARLY != "0"):
            e_off = (c_lo < c_hi).select(
                r * table_stride + c_lo * PPC5 + ks // 2, oob_pt
            )
            early_pg = fx.Int32(bo.buffer_load(r_pt, e_off, vec_width=1, dtype=T.i32))
        if const_expr(SL):
            if const_expr(KV5):
                rgv = [
                    fx.Int32(
                        bo.buffer_load(
                            r_pt,
                            r * table_stride + c_lo * PPC5 + ks // 2,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                ]
            elif const_expr(PRE_IN):  # (PRE, SL) a task that took the block skips its page-id loads
                rgv = [
                    fx.Int32(
                        bo.buffer_load(
                            r_pt,
                            pre_hit.select(oob_pt, r * table_stride + c_lo * PPC + 2 * ks + kt),
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    for kt in range(KEY_TILES)
                ]
                rgv = [pre_hit.select(pre_rgv[kt], rgv[kt]) for kt in range(KEY_TILES)]
            else:
                pg_last = (keys - 1) // 16 if PGC else None  # (PGC) the request's last page
                rgv = [
                    fx.Int32(
                        bo.buffer_load(
                            r_pt,
                            (r * table_stride + fx.min(c_lo * PPC + 2 * ks + kt, pg_last))
                            if PGC
                            else r * table_stride + c_lo * PPC + 2 * ks + kt,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    for kt in range(KEY_TILES)
                ]
        elif const_expr(KV5):
            rgv = []
            min_reg = 1 if early_pg is not None else 0
            for k_ in range_constexpr(REG_REGS):
                cc_k = fx.min(c_lo + k_ * WAVE + lane, c_last)
                need_k = (
                    ((c_hi - c_lo) > min_reg)
                    if (SL_KIND and k_ == 0)
                    else (
                        (use_reg & ((c_hi - c_lo) > min_reg))
                        if k_ == 0
                        else (use_reg & ((c_hi - c_lo) > k_ * WAVE))
                    )
                )
                off_k = need_k.select(r * table_stride + cc_k * PPC5 + ks // 2, oob_pt)
                rgv.append(
                    fx.Int32(bo.buffer_load(r_pt, off_k, vec_width=1, dtype=T.i32))
                )
        else:
            cc_0 = fx.min(c_lo + lane, c_last)
            id_go = c_lo < c_hi if SL_KIND else use_reg
            if const_expr(PRE_IN):
                id_go = id_go & ~pre_hit
            rgv = [
                fx.Int32(
                    bo.buffer_load(
                        r_pt,
                        id_go.select(
                            r * table_stride + cc_0 * PPC + 2 * dks + kt, oob_pt
                        ),
                        vec_width=1,
                        dtype=T.i32,
                    )
                )
                for kt in range(KEY_TILES)
            ]
            if const_expr(PRE_IN):
                rgv = [pre_hit.select(pre_rgv[kt], rgv[kt]) for kt in range(KEY_TILES)]

        def pre_write(ids=True):
            # (PRE) the block for the next launch: this task's header and page-id registers (``ids``; a task that
            # took the block leaves its ids in place)
            if job == bid:
                if const_expr(ids):
                    bo.buffer_store(
                        fx.Vector.from_elements([rgv[0], rgv[1]], fx.Int32),
                        r_pre,
                        pblk + (wave * WAVE + lane) * 2,
                    )
                if tid == 0:
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            [mb_tag_pre, fx.Int32(r), fx.Int32(h), fx.Int32(rt0)], fx.Int32
                        ),
                        r_pre,
                        pblk + PRE_HDR0,
                    )
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            [
                                fx.Int32(p), fx.Int32(c_lo), fx.Int32(c_hi),
                                (use_reg & (c_lo < c_hi)).select(fx.Int32(1), fx.Int32(0)),
                            ],
                            fx.Int32,
                        ),
                        r_pre,
                        pblk + PRE_HDR0 + 4,
                    )
                    bo.buffer_store(
                        fx.Vector.from_elements([keys, pt_lo, pre_kind, part_in], fx.Int32),
                        r_pre,
                        pblk + PRE_HDR0 + 8,
                    )

        if const_expr(PRE_LATE):
            # (PRE_LATE) the block's task: the header, then its Q and head copies from the staged ids, at once (the
            # skipped loads' oob words are waited only where a later chunk takes them); another task: the block
            # once its ids are in, then its own copies as before
            if pre_hit:
                pre_write(False)
                pre_issue_all()
            else:
                pre_write()
        lstamp(c, 7)  # the task's page ids landed
        if const_expr(QP or K1P is not None):
            # (NEXTL QP bits 1 / 8) the wait's first poll round: after the page id loads (loadcnt completes in order,
            # so a round issued before them would hold their wait, and the copies, back by its own round trip) and
            # before this task's K / V copies (a CTA's poll queues behind its own earlier copies on gfx1250). The
            # flags only on the CTA's first task (the other lanes and tasks read past the buffer: no traffic)
            p_first = (job == bid) if first is None else first
            rocdl.sched_barrier(0)
            if const_expr(QP):
                qp_specs, qp_slots = qp_specs_of(r, h, rt0)
                qp_first = c["poll"].__self__.poll_issue_masked(qp_specs)
                qf_first = c["poll"].__self__.poll_issue_lane(
                    c["k1_done"], (QP_F0 + tid) * FLAG_STRIDE, (tid < QP_NF) & p_first
                )
                if const_expr(KVP):
                    # (KVP) lane l of a wave: new key ctx + l // 4 (QL of them), dims 16 (l % 4) .. + 15 of its K and
                    # its V (2 b128 specs of 2 pairs each), where that key is in this wave's 32 keys of the chunk
                    assert SL and not RG2 and not KV5 and not D_NOV and WAVE == 4 * QL, (SL, RG2, KV5, D_NOV, QL)
                    kv_t, kv_g = lane // 4, lane % 4
                    kv_key = ctx + kv_t
                    kv_k0 = c_lo * CHUNK + dks * KEYS_PER_WAVE
                    kv_in = (kv_key >= kv_k0) & (kv_key < kv_k0 + KEYS_PER_WAVE)
                    kv_w0 = kvp_word(h, 0, r * QL + kv_t, 16 * kv_g)
                    kv_w1 = kvp_word(h, 1, r * QL + kv_t, 16 * kv_g)
                    kvp_specs = [(c["kvp"], kv_w0, 2), (c["kvp"], kv_w0 + 2, 2), (c["kvp"], kv_w1, 2), (c["kvp"], kv_w1 + 2, 2)]
                    kvp_first = c["poll"].__self__.poll_issue_lanes(kvp_specs, kv_in)
            else:
                pf_first = K1P(p_first)
            rocdl.sched_barrier(0)
        q_thr = tid % (NTT * 16 * HEAD_DIM // 8)
        i_t = q_thr // (16 * HEAD_DIM // 8)
        q_row = (q_thr % (16 * HEAD_DIM // 8)) // (HEAD_DIM // 8)
        q_d0 = (q_thr % (HEAD_DIM // 8)) * 8
        q_r = fx.min((rt0 + i_t) * 16 + q_row, ROWS - 1)
        qv = None
        qh_raw = None
        if const_expr(QH):
            # (QH) this thread's row (16 lanes a row, 4 dims a lane: K1's head layout) and its 8 parts' value words,
            # with the row's position and RoPE pairs, before the head copies
            # NTT 2: 16 lanes a row, 4 dims a lane. NTT 1 (S1's sliding build: 16 rows, 512 threads): 32 lanes a
            # row, 2 dims a lane; a lane pair is one of K1's lanes (its 4 dims' square sum in K1's order after an
            # xor-1 exchange, the norm's butterfly at doubled offsets: the same bits), half the loads a thread
            QH_DPL = 4 if NTT == 2 else 2  # dims a lane
            QH_LPR = HEAD_DIM // QH_DPL  # lanes a row
            assert NTT in (1, 2) and NTT * 16 * QH_LPR == THREADS, (NTT, HEAD_DIM)
            qh_it, qh_row, qh_d0 = tid // (16 * QH_LPR), (tid // QH_LPR) % 16, (tid % QH_LPR) * QH_DPL
            qh_r = fx.min((rt0 + qh_it) * 16 + qh_row, ROWS - 1)
            qh_tk = r * QL + qh_r // GQA
            qh_col = (h * GQA + qh_r % GQA) * HEAD_DIM + qh_d0
            r_k1 = rsrc(c["k1part"].value)
            if const_expr(ATTN_QHV):
                # (QHV) pairs qh_col .. qh_col + QH_DPL - 1 of part kp: words 2 (base + j) as (value, tag), a b128 per
                # 2 pairs
                qh_raw = []
                for kp in range_constexpr(K1_PARTS):
                    qb = 2 * ((kp * MAX_TOKENS + qh_tk) * QKVG_ROWS + qh_col)
                    vals = []
                    for b4 in range_constexpr(QH_DPL // 2):
                        w0 = fx.Vector(bo.buffer_load(r_k1, qb + 4 * b4, vec_width=4, dtype=T.i32))
                        vals += [fx.Int32(w0[0]), fx.Int32(w0[2])]
                    qh_raw.append(vals)
            else:
                qh_raw = [
                    [
                        fx.Int32(
                            bo.buffer_load(
                                r_k1, 2 * ((kp * MAX_TOKENS + qh_tk) * QKVG_ROWS + qh_col + j), vec_width=1, dtype=T.i32
                            )
                        )
                        for j in range(QH_DPL)
                    ]
                    for kp in range(K1_PARTS)
                ]
            qh_pos = fx.Int32(bo.buffer_load(rsrc(c["positions"]), 2 * qh_tk, vec_width=1, dtype=T.i32))
            r_cs = rsrc(c["cos_sin"])
            if const_expr(QH_DPL == 4):
                qh_cs = fx.Vector(bo.buffer_load(r_cs, qh_pos * HEAD_DIM + qh_d0 // 2, vec_width=2, dtype=T.f32))
                qh_sn = fx.Vector(
                    bo.buffer_load(r_cs, qh_pos * HEAD_DIM + HEAD_DIM // 2 + qh_d0 // 2, vec_width=2, dtype=T.f32)
                )
                qh_cs, qh_sn = [qh_cs[0], qh_cs[1]], [qh_sn[0], qh_sn[1]]
            else:
                qh_cs = [fx.Float32(bo.buffer_load(r_cs, qh_pos * HEAD_DIM + qh_d0 // 2, vec_width=1, dtype=T.f32))]
                qh_sn = [
                    fx.Float32(
                        bo.buffer_load(r_cs, qh_pos * HEAD_DIM + HEAD_DIM // 2 + qh_d0 // 2, vec_width=1, dtype=T.f32)
                    )
                ]
        if const_expr(K1W is not None):
            k1_first = (job == bid) if first is None else first  # (B1 v1) this CTA's first task: the K1 wait inside it
            k1_old = (c_lo + 1) * CHUNK <= ctx  # its head chunk ends before the step's new keys
            if const_expr(FL):  # (NEXTL_FDF) a live task's RD head chunks, their page ids in registers
                k1_old = use_reg & (c_lo < c_hi) & (fx.min(c_lo + RD, c_hi) * CHUNK <= ctx)
        if const_expr(QDMA and not QH and QP):
            pass  # (NEXTL QP) every task's Q comes from the pairs, below (``qp_stage``)
        elif const_expr(QDMA and not QH):
            q_go = tid < NTT * 16 * HEAD_DIM // 8
            if const_expr(PRE_IN):
                q_go = q_go & ~pre_hit
            if const_expr(K1W is not None):
                q_go = q_go & ~k1_first  # (the first task's Q after the wait)
            if q_go:
                q_el = (r * QL + q_r // GQA) * Q_K + (h * GQA + q_r % GQA) * HEAD_DIM + q_d0
                async_copy16(
                    fx.Int64(a["q"]) + fx.Int64(q_el * 2),
                    fx.Int32(llvm.ptrtoint(T.i32, qs.llvm_ptr)) + ((i_t * 16 + q_row) * Q_PITCH + q_d0) * 2,
                    Q_CM,
                )
        else:
            qv = fx.Vector(
                bo.buffer_load(
                    r_q,
                    ((r * QL + q_r // GQA) * Q_K + (h * GQA + q_r % GQA) * HEAD_DIM + q_d0)
                    // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=Q_CM,
                )  # fmt: skip
            )

        # The chunk loop helpers (defined before Q staging so issue_head fires both
        # initial K/V chunks ahead of the Q -> LDS barrier!)
        assert KEY_TILES == 2 and V_STEPS == 1
        tr_w = (
            tr8_offset(lane) // 4
        )  # this lane's word in a V 16 x 16 tile (8 B aligned)

        def dma_fp8(slot, kt, pg, part=3):
            dma_fp8_h(h, slot, kt, pg, part)

        def get_pg5(cc, b_lo):
            if const_expr(SL):
                return uniform(rgv[0])
            if const_expr(SL_KIND):
                return read_lane_i32(rgv[0], (cc - b_lo) & (WAVE - 1))
            pg_out = fx.Int32(0)
            if use_reg:
                dc = cc - b_lo
                p0 = read_lane_i32(rgv[0], dc & (WAVE - 1))
                p1 = read_lane_i32(rgv[1], dc & (WAVE - 1))
                pg_out = (dc < WAVE).select(p0, p1)
            else:
                pg_out = fx.ptr_load(ids + ((cc - b_lo) * PPC5 + ks // 2))
            return pg_out

        def issue(cc, sl, b_lo, part=3):
            """Chunk cc's pages -> ring slot sl (``part``: 1 K, 2 V, 3 both; KEARLY: K, then V)."""
            if const_expr(KEARLY and part == 3):
                issue(cc, sl, b_lo, 1)
                issue(cc, sl, b_lo, 2)
                return
            if const_expr(D_NODMA):
                return
            if const_expr(D_HALF):
                if rt0 == 0:
                    for kt in range_constexpr(KEY_TILES):
                        pg_r = fx.Int32(0)
                        if use_reg:
                            pg_r = read_lane_i32(rgv[kt], fx.min(cc - b_lo, fx.Int32(WAVE - 1)))
                        else:
                            pg_r = fx.ptr_load(ids + ((cc - b_lo) * PPC + 2 * dks + kt))
                        if const_expr(SAD):
                            pg_r = uniform(fx.Int32(pg_r))
                        dma_fp8(wring + sl * SLOT_, kt, pg_r)
                return
            slot = wring + sl * SLOT_
            if const_expr(KV5):
                issue_pg(get_pg5(cc, b_lo), h, sl)
                return
            for kt in range_constexpr(KEY_TILES):
                pg_r = fx.Int32(0)
                if const_expr(SL):
                    pg_r = uniform(rgv[kt])
                elif const_expr(SL_KIND):
                    pg_r = read_lane_i32(rgv[kt], fx.min(cc - b_lo, fx.Int32(WAVE - 1)))
                elif use_reg:
                    pg_r = read_lane_i32(rgv[kt], fx.min(cc - b_lo, fx.Int32(WAVE - 1)))
                else:
                    pg_r = fx.ptr_load(ids + ((cc - b_lo) * PPC + 2 * dks + kt))
                if const_expr(SAD and not (SL or SL_KIND)):
                    pg_r = uniform(fx.Int32(pg_r))  # (SAD: one page a key tile, the same in every lane)
                dma_fp8(slot, kt, pg_r, part)

        def stage_block(b_lo):
            lds_barrier()
            store_ids(load_ids(r, b_lo, c_last))
            lds_barrier()

        def issue_head(b_lo, b_last):
            issue(b_lo, 0, b_lo)
            if const_expr(RG2):
                for k_ in range_constexpr(1, RD - 1):
                    if b_lo + k_ <= b_last:
                        issue(b_lo + k_, k_, b_lo)
            elif const_expr(not SL):
                if const_expr(RD == 2):
                    if b_lo < b_last:
                        issue(b_lo + 1, 1, b_lo)
                else:
                    for k_ in range_constexpr(1, RD):
                        if b_lo + k_ <= b_last:
                            issue(b_lo + k_, k_, b_lo)

        n_blk = 1 if SL else (c_hi - c_lo + IDS_CHUNKS - 1) // IDS_CHUNKS

        def qp_finish():
            """(NEXTL QP bit 1) the rest of the task's poll (re-polls only the stale specs), this thread's Q slots
            into ``qs``; on the CTA's first task the 20 flags (lane i: flag LOCAL_Q_HEADS + i); then a barrier and an
            acquire (the KV appends and g at device scope after the flags)."""
            got = c["poll"].__self__.poll_wait_masked(qp_specs, qp_first)
            # (a thread past the slots, at NTT 1: a duplicate of slot tid % ns, the same bytes to the same place)
            for j_ in range_constexpr(len(qp_slots)):
                fx.ptr_store(
                    fx.Vector.from_elements(got[2 * j_] + got[2 * j_ + 1], fx.Int32).bitcast(fx.BFloat16),
                    qs + qp_slots[j_],
                )
            if (tid < QP_NF) & k1_first:
                c["poll"].__self__.poll_wait_masked([(c["k1_done"], (QP_F0 + tid) * FLAG_STRIDE, 1)], qf_first)
            lds_barrier()
            acquire_loads()

        if const_expr(K1W is not None and QP):
            # (NEXTL QP) the first task: an old head chunk's copies, then Q pairs + the 20 flags in one wait, else the
            # head chunk's copies; a later task: its head chunk's copies, Q from the (current) pairs
            assert SL and not PRE_IN, "k1_wait: the sliding-only build"
            if const_expr(KVP):
                issue_head(c_lo, c_lo)  # (KVP) a new key's stale words are overwritten from the pairs (chunk loop)
                # (the wait's tag checks stay below the copies: in one block the scheduler hoisted them, and their
                # s_wait_loadcnt held the last copies back behind the Q pairs' round trip)
                rocdl.sched_barrier(0)
                qp_finish()
            else:
                if ~k1_first | k1_old:
                    issue_head(c_lo, c_lo)
                qp_finish()
                if k1_first & ~k1_old:
                    issue_head(c_lo, c_lo)
        elif const_expr(K1W is not None and FL):
            # (NEXTL_FDF) the first task: its old head chunks' copies, the K1 wait, Q, else the head chunks' copies after
            # it; any later task: Q (above), its head chunks' copies, as without the wait
            assert not (PRE_IN or KV5 or RG2) and K1P is None, "k1_wait: the fp8 full-only build"
            if k1_first & k1_old:
                issue_head(c_lo, fx.min(c_lo + IDS_CHUNKS, c_hi) - 1)
            if k1_first:
                K1W()
                if tid < NTT * 16 * HEAD_DIM // 8:
                    q_el1 = (r * QL + q_r // GQA) * Q_K + (h * GQA + q_r % GQA) * HEAD_DIM + q_d0
                    async_copy16(
                        fx.Int64(a["q"]) + fx.Int64(q_el1 * 2),
                        fx.Int32(llvm.ptrtoint(T.i32, qs.llvm_ptr)) + ((i_t * 16 + q_row) * Q_PITCH + q_d0) * 2,
                        Q_CM,
                    )
            if (n_blk > 0) & ~(k1_first & k1_old):
                if stage_ids:
                    stage_block(c_lo)
                issue_head(c_lo, fx.min(c_lo + IDS_CHUNKS, c_hi) - 1)
        elif const_expr(K1W is not None):
            # (B1 v1, SL) the first task: an old head chunk's copies, the K1 wait, Q, else the head chunk's copies;
            # any later task: Q (above), its head chunk's copies, as without the wait
            assert SL and not PRE_IN, "k1_wait: the sliding-only build"
            if ~k1_first | k1_old:
                issue_head(c_lo, c_lo)
            if k1_first:
                if const_expr(K1P is None):
                    K1W()
                else:
                    K1W(pf_first)  # (NEXTL QP bit 8) the round issued before the copies; re-polls only stale flags
                if tid < NTT * 16 * HEAD_DIM // 8:
                    q_el1 = (r * QL + q_r // GQA) * Q_K + (h * GQA + q_r % GQA) * HEAD_DIM + q_d0
                    async_copy16(
                        fx.Int64(a["q"]) + fx.Int64(q_el1 * 2),
                        fx.Int32(llvm.ptrtoint(T.i32, qs.llvm_ptr)) + ((i_t * 16 + q_row) * Q_PITCH + q_d0) * 2,
                        Q_CM,
                    )
                if ~k1_old:
                    issue_head(c_lo, c_lo)
        elif const_expr(SL):
            if const_expr(PRE_IN):
                if ~pre_hit:
                    issue_head(c_lo, c_lo)
            else:
                issue_head(c_lo, c_lo)
        else:
            if n_blk > 0:
                if const_expr(early_pg is not None):
                    issue_pg(uniform(early_pg), h, 0)
                    if const_expr(not SL_KIND):
                        if stage_ids:
                            stage_block(c_lo)
                    if c_lo < fx.min(c_lo + IDS_CHUNKS, c_hi) - 1:
                        issue(c_lo + 1, 1, c_lo)
                else:
                    if const_expr(not SL_KIND):
                        if stage_ids:
                            stage_block(c_lo)
                    if const_expr(PRE_IN):
                        if ~pre_hit:
                            issue_head(c_lo, fx.min(c_lo + IDS_CHUNKS, c_hi) - 1)
                    else:
                        issue_head(c_lo, fx.min(c_lo + IDS_CHUNKS, c_hi) - 1)
        if const_expr(PRE and not PRE_LATE):
            pre_write()

        if const_expr(QH):
            # (QH) K1's head math on this thread's 4 dims (``pre_attn.stage_head``'s order), into qs
            def qh_sum(jq):
                acc = qh_raw[0][jq].bitcast(fx.Float32)
                for kq in range_constexpr(1, K1_PARTS):
                    acc = acc + qh_raw[kq][jq].bitcast(fx.Float32)
                return bf16_round(acc)

            def qh_sumsq(xs):
                acc = fx.Float32(0.0)
                for x_ in xs:
                    acc = acc + x_ * x_
                return acc

            qh_e = [qh_sum(jq) for jq in range(QH_DPL)]
            if const_expr(QH_DPL == 4):
                qh_ss = butterfly(qh_sumsq(qh_e), (8, 4, 2, 1))
            else:
                # the pair's 4 dims in K1's lane order (the even lane's 2, then the odd lane's)
                qh_p = [xshfl(e_, 1) for e_ in qh_e]
                qh_odd = (tid % 2) == 1
                qh_4 = [
                    qh_odd.select(qh_p[0], qh_e[0]),
                    qh_odd.select(qh_p[1], qh_e[1]),
                    qh_odd.select(qh_e[0], qh_p[0]),
                    qh_odd.select(qh_e[1], qh_p[1]),
                ]
                qh_ss = butterfly(qh_sumsq(qh_4), (16, 8, 4, 2))
            qh_rstd = hw_rsq(qh_ss / float(HEAD_DIM) + RMS_EPS)
            qh_n = [bf16_round(bf16_round(qh_e[j] * qh_rstd) * QK_SCALE) for j in range(QH_DPL)]
            qh_rot = []
            for k_ in range_constexpr(QH_DPL // 2):
                ck, sk = bf16_round(qh_cs[k_]), bf16_round(qh_sn[k_])
                qh_rot += [
                    bf16_round(qh_n[2 * k_] * ck) - bf16_round(qh_n[2 * k_ + 1] * sk),
                    bf16_round(qh_n[2 * k_ + 1] * ck) + bf16_round(qh_n[2 * k_] * sk),
                ]
            qh_roped = window > 0
            qh_out = [qh_roped.select(bf16_round(qh_rot[j]), qh_n[j]) for j in range(QH_DPL)]
            fx.ptr_store(
                fx.Vector.from_elements(qh_out, fx.Float32).to(fx.BFloat16),
                qs + ((qh_it * 16 + qh_row) * Q_PITCH + qh_d0),
            )
        lstamp(c, 8)  # Q landed (the first chunks' copies issued)
        def q_wait_qdma():
                # the Q copy went out first: wait until at most the head's K / V copies are in flight
                n_head = RD - 1 if RG2 else RD
                n_iss = fx.Int32(1)
                if const_expr(not SL):
                    n_iss = (n_blk > 0).select(
                        fx.min(fx.min(c_lo + IDS_CHUNKS, c_hi) - c_lo, fx.Int32(n_head)), fx.Int32(0)
                    )
                wait_lds_dma(n_head * RING_WAIT_)
                for k_ in range_constexpr(n_head - 1, -1, -1):
                    if n_iss <= k_:
                        wait_lds_dma(k_ * RING_WAIT_)
        if const_expr(K1W is not None and QP):
            q_wait_qdma()  # (NEXTL QP) no Q copy in flight: Q is in LDS by ds stores (the barrier below)
        elif const_expr(K1W is not None):
            # (B1 v1) the first task with an old head chunk: Q went out last (wait for every copy); else as below
            if k1_first & k1_old:
                wait_lds_dma(0)
            else:
                q_wait_qdma()
        elif const_expr(QDMA):
            q_wait_qdma()
        elif tid < NTT * 16 * HEAD_DIM // 8:
            fx.ptr_store(
                qv.bitcast(fx.BFloat16), qs + ((i_t * 16 + q_row) * Q_PITCH + q_d0)
            )
        lds_barrier()

        # each tile's B operands of this lane: row l16, dims 32 step + 16 g2 .. + 15 (the
        # WMMA's K a lane holds is ours to label, the K operand below takes the same dims)
        def q_op(it, step):
            p0 = qs + ((it * 16 + l16) * Q_PITCH + 32 * step + 16 * g2)
            lo = fx.Vector(fx.ptr_load(p0, result_type=V8B))
            hi = fx.Vector(fx.ptr_load(p0 + 8, result_type=V8B))
            return lo.shuffle(hi, list(range(16)))

        qa = [[q_op(rg * NT + it if RG2 else it, step) for step in range(2)] for it in range(0 if F8_QSPLIT else NT)]
        qa8, c_row = [], []
        qhk, qlk = [], []
        if const_expr(F8_QSPLIT):
            # Q as two E4M3 terms, split once on the CTA: thread t takes row t / 16, dims 4 (t % 16) .. + 3, and writes
            # them in place in qs (row r: its 64 hi bytes at byte 2 r Q_PITCH, its 64 lo bytes after them)
            assert THREADS == NT * 16 * 16, (THREADS, NT)

            def k_op(asm_, *xs):
                return fx.Float32(
                    llvm.inline_asm(
                        T.f32, [as_ir_value(fx.Float32(x_)) for x_ in xs], asm_, "=v" + ",v" * len(xs),
                        has_side_effects=False,
                    )
                )

            def k_sat(x_):
                return fx.min(fx.max(x_, fx.Float32(-448.0)), fx.Float32(448.0))

            kq_r, kq_g = tid // 16, tid % 16
            kq_v = fx.Vector(fx.ptr_load(qs + (kq_r * Q_PITCH + 4 * kq_g), result_type=fx.Vector.make_type(4, fx.BFloat16)))
            kq_f = [fx.Float32(kq_v[e]) for e in range(4)]
            kq_c = [k_op("v_mul_f32 $0, 0x49800008, $1", kq_f[e]) for e in range(4)]
            kq_t = [k_op("v_sub_f32 $0, $1, $2", kq_c[e], kq_f[e]) for e in range(4)]
            kq_h = [k_op("v_sub_f32 $0, $1, $2", kq_c[e], kq_t[e]) for e in range(4)]
            kq_hw = fp8_pack4_any(*[k_sat(kq_h[e]) for e in range(4)])
            kq_lw = fp8_pack4_any(*[k_sat(kq_f[e] - kq_h[e]) for e in range(4)])
            # No barrier before the writes: row r's readers and writers are lanes 16 (r % 2) .. + 15 of one wave, whose
            # LDS operations run in order, and no other wave reads the bf16 rows when Q is split
            fx.ptr_store(fx.Int32(kq_hw), qs + (kq_r * Q_PITCH + 2 * kq_g))
            fx.ptr_store(fx.Int32(kq_lw), qs + (kq_r * Q_PITCH + 32 + 2 * kq_g))
            lds_barrier()

            def k8_q(it):
                """Tile ``it``'s (Q_hi, Q_lo) E4M3 operands from qs (row it 16 + l16, the K operand's dim order)."""
                kq_p = qs + ((it * 16 + l16) * Q_PITCH + 8 * g2)  # (bf16 elements: byte 16 g2 of the row)
                kq_w = [
                    fx.Vector(fx.ptr_load(kq_p + off_, result_type=V4I)) for off_ in (0, 16, 32, 48)
                ]  # hi dims 16 g2 .., hi dims 32 + 16 g2 .., lo dims 16 g2 .., lo dims 32 + 16 g2 ..
                return (
                    fx.Vector.from_elements([kq_w[0][e] for e in range(4)] + [kq_w[1][e] for e in range(4)], fx.Int32),
                    fx.Vector.from_elements([kq_w[2][e] for e in range(4)] + [kq_w[3][e] for e in range(4)], fx.Int32),
                )

            for it in range_constexpr(NT):
                kq_hl = k8_q(it)
                qhk.append(kq_hl[0])
                qlk.append(kq_hl[1])
                c_row.append(qk_scale)
        elif const_expr(F8):
            # (F8) row l16's Q as e4m3 at its amax / 448 (its 64 dims: this lane's 32 and lane l16 + 16 (1 - g2)'s),
            # one 8-word operand a tile in the K operand's dim order (16 g2 .., 32 + 16 g2 ..); c = the row's
            # amax / 448 x scale x log2 e
            for it in range_constexpr(NT):
                qf = [fx.Float32(qa[it][step][e]) for step in range(2) for e in range(16)]
                am = fmath.absf(qf[0])
                for e in range_constexpr(1, 32):
                    am = fx.max(am, fmath.absf(qf[e]))
                x_, y_ = permlane_swap(16, am.bitcast(fx.Int32), am.bitcast(fx.Int32))
                am = fx.max(x_.bitcast(fx.Float32), y_.bitcast(fx.Float32))
                qsc = fx.max(am, fx.Float32(1e-20)) / fx.Float32(448.0)
                qq = [qf[e] / qsc for e in range(32)]
                qa8.append(
                    fx.Vector.from_elements(
                        [fp8_pack4_any(*qq[4 * i : 4 * i + 4]) for i in range(8)], fx.Int32
                    )
                )
                c_row.append(qsc * qk_scale)
        r_lane = [(rt0 + (rg * NT + it if RG2 else it)) * 16 + l16 for it in range(NT)]
        qpos = [fx.min(fx.min(r_lane[it], ROWS - 1) // GQA, QL - 1) for it in range(NT)]
        # (a variant build, ``lv`` != 0: every row of a tile is a real row when ROWS is a multiple of 16, no liveness
        # test at all; the default keeps the tests: its ISA stays the baseline's)
        ALL_LIVE = ROWS % 16 == 0 and LV != 0
        row_live = [None if ALL_LIVE else (r_lane[it] < ROWS) for it in range(NT)]

        def live(it, *conds):
            """Row tile ``it``'s row liveness and ``conds``, folded left in that order (None: always); a cond
            given as a function is built at its turn (the default build's IR order: its ISA stays the baseline's)."""
            m_ = None if ALL_LIVE else row_live[it]
            for c_ in conds:
                c_ = c_() if isinstance(c_, types.FunctionType) else c_
                m_ = c_ if m_ is None else (m_ & c_)
            return m_

        def keep(it, x, *conds):
            """x where row tile ``it``'s row is live and ``conds`` hold, else the masked score."""
            m_ = live(it, *conds)
            return x if m_ is None else m_.select(x, fx.Float32(NEG))
        m_ref = [
            fx.Float32(NEG) for _ in range(NT)
        ]  # the row's reference max (its running max, lazily)
        l_lane = [
            fx.Float32(0.0) for _ in range(NT)
        ]  # this lane's keys' share of the row sum
        accs = [
            [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(4)] for _ in range(NT)
        ]

        def pair_max(v):
            """The max over the two lanes sharing a row (l16, l16 + 16)."""
            x, y = permlane_swap(16, v.bitcast(fx.Int32), v.bitcast(fx.Int32))
            return fx.max(x.bitcast(fx.Float32), y.bitcast(fx.Float32))

        def pair_sum(v):
            x, y = permlane_swap(16, v.bitcast(fx.Int32), v.bitcast(fx.Int32))
            return x.bitcast(fx.Float32) + y.bitcast(fx.Float32)

        NV = KEY_TILES * 8  # scores a lane a row tile: keys 8 g2 + e of each key tile

        def key_of(j):
            """Key offset in the wave's 32 of a lane's score j."""
            return (j // 8) * TILE + 8 * g2 + j % 8

        stamp(c, 3)
        # (trace builds) this wave's time in the chunk head's ring waits and in the tail's issues (100 MHz ticks)
        # (only the WTRACE_BIDS CTAs read the clock: a clock read costs tens of ns and the reads queue)
        WACC = bool(c.get("trace_on", False)) and bool(WTRACE_BIDS)
        wacc = fx.Int64(0)
        iacc = fx.Int64(0)
        w_hit = False
        if const_expr(WACC):
            w_hit = bid == WTRACE_BIDS[0]
            for b_ in WTRACE_BIDS[1:]:
                w_hit = w_hit | (bid == b_)
        t_l0 = clock() if WACC else fx.Int64(0)
        for b in range(0, n_blk):
            b_lo = c_lo + b * IDS_CHUNKS
            b_hi = b_lo + 1 if SL else fx.min(b_lo + IDS_CHUNKS, c_hi)
            b_last = b_hi - 1
            if const_expr(not SL and not SL_KIND):
                if b > 0:
                    stage_block(b_lo)
                    issue_head(b_lo, b_last)
            for cc in range(b_lo, b_hi):  # (sliding-only: one chunk, b_hi = b_lo + 1)
                sl = (cc - b_lo) % RD
                if const_expr(PRIO and not (RG2 or SL)):
                    pq_ = ((cc - c_lo) * 4) // fx.max(c_hi - c_lo, 1)  # (the task's quarter: wave-uniform)
                    if pq_ == 0:
                        rocdl.s_setprio(3)
                    if pq_ == 1:
                        rocdl.s_setprio(2)
                    if pq_ == 2:
                        rocdl.s_setprio(1)
                    if pq_ >= 3:
                        rocdl.s_setprio(0)
                if const_expr(not RG2):
                    # (ahead of the ring wait, as in the reference loop: its instruction order and ISA)
                    slot = wring + sl * SLOT_
                    key0 = cc * CHUNK + ks * KEYS_PER_WAVE
                t_w0 = fx.Int64(0)
                if const_expr(WACC):
                    if w_hit:
                        t_w0 = clock()
                # chunk cc's K landed (split K/V on KV5: V(cc) stays in flight during QK^T + softmax!)
                if const_expr(RG2):
                    # this wave's copies of chunk cc landed (at most RD - 2 later chunks in flight: the next one
                    # goes out below), then the barrier: every wave's did, and every wave is done with chunk cc - 1,
                    # whose slots take chunk cc + RD - 1
                    if const_expr(RD == 2):
                        wait_lds_dma(0)
                    else:
                        wait_lds_dma((RD - 2) * RING_WAIT_)
                        for k_ in range_constexpr(RD - 3, -1, -1):
                            if b_last - cc <= k_:
                                wait_lds_dma(k_ * RING_WAIT_)
                    if const_expr(PX):
                        # arrival (job, chunk) as one increasing word; the partner's at least as far
                        arr = job * 65536 + (cc - c_lo + 1)
                        rocdl.s_wait_dscnt(0)
                        if lane == 0:
                            fx.ptr_store(arr, psync + wave)
                        pv = fx.Int32(fx.ptr_load(psync + (wave ^ 8)))
                        # (bounded: an unguarded LDS wait must never spin a launch forever; past the bound the
                        # chunk runs on, its result wrong: the gates show it)
                        n_px = fx.Int32(0)
                        while (pv < arr) & (n_px < PX_POLLS):
                            rocdl.s_sleep(1)
                            pv = fx.Int32(fx.ptr_load(psync + (wave ^ 8)))
                            n_px = n_px + 1
                    else:
                        lds_barrier()
                    if cc + RD - 1 <= b_last:
                        issue(cc + RD - 1, (sl + RD - 1) % RD, b_lo)
                elif const_expr(SL):
                    wait_lds_dma(0)  # (the task's one chunk)
                    if const_expr(KVP):
                        # (KVP) this lane's new key's K / V words (16 B of each: the [dim chunk][key][16 B] place, as
                        # the copies land them) over the copies' (possibly stale) bytes; this wave reads them next
                        if kv_in:
                            kv_w = c["poll"].__self__.poll_wait_masked(kvp_specs, kvp_first)
                            kv_q = kv_key - kv_k0
                            kv_kt, kv_off = kv_q // 16, (kv_g * 16 + kv_q % 16) * 4
                            fx.ptr_store(
                                fx.Vector.from_elements(kv_w[0] + kv_w[1], fx.Int32),
                                slot + (kv_kt * PAGE_WORDS + kv_off),
                            )
                            fx.ptr_store(
                                fx.Vector.from_elements(kv_w[2] + kv_w[3], fx.Int32),
                                slot + ((KEY_TILES + kv_kt) * PAGE_WORDS + kv_kt * V_SKEW + kv_off),
                            )
                elif const_expr(KV5 and RING_WAIT != 0):
                    if cc < b_last:
                        wait_lds_dma(
                            3 * HALF_DMA5
                        )  # [V(cc), K(cc+1), V(cc+1)] stay in flight
                    else:
                        wait_lds_dma(HALF_DMA5)  # [V(cc)] stays in flight
                elif const_expr(KEARLY):
                    # K(cc) landed: V(cc), and K(cc + 1), V(cc + 1) when there, stay in flight
                    wait_lds_dma(3 * (RING_WAIT_ // 2))
                    if cc >= b_last:
                        wait_lds_dma(RING_WAIT_ // 2)
                elif const_expr(RD == 2):
                    if cc < b_last:
                        wait_lds_dma(RING_WAIT_)
                    else:
                        wait_lds_dma(0)
                else:
                    # chunks cc + 1 .. min(cc + RD - 1, b_last) may stay in flight (the waits only tighten)
                    wait_lds_dma((RD - 1) * RING_WAIT_)
                    for k_ in range_constexpr(RD - 2, -1, -1):
                        if b_last - cc <= k_:
                            wait_lds_dma(k_ * RING_WAIT_)
                if const_expr(WACC):
                    if w_hit:
                        wacc = wacc + (clock() - t_w0)
                for hf in range_constexpr(HALVES):
                    # (RG2: the chunk's slices 2 ks and 2 ks + 1, copied by row group 0 / 1's wave of key split ks)
                    if const_expr(RG2):
                        slot = ring + (hf * KS_N + ks) * (RD * SLOT_) + sl * SLOT_
                        key0 = cc * CHUNK + (2 * ks + hf) * KEYS_PER_WAVE
                    if const_expr(not D_NOMATH):  # (diagnostic: the DMA pipeline alone)
                        # the chunk's K operands (tile kt, step: key l16, dims 32 step + 16 g2 ..)
                        kb = []
                        for kt in range_constexpr(KEY_TILES):
                            for step in range_constexpr(2):
                                if const_expr(KV5):
                                    # key 16 kt + l16 of the wave's 32, dim chunks 4 step + 2 g2 and the next: 16 bf16
                                    dcb, key = 4 * step + 2 * g2, kt * TILE + l16
                                    w0 = fx.Vector(
                                        fx.ptr_load(
                                            slot + (dcb * KEYS_PER_WAVE + key) * 4,
                                            result_type=V4I,
                                        )
                                    )
                                    w1 = fx.Vector(
                                        fx.ptr_load(
                                            slot + ((dcb + 1) * KEYS_PER_WAVE + key) * 4,
                                            result_type=V4I,
                                        )
                                    )
                                    kb.append(
                                        w0.shuffle(w1, list(range(8))).bitcast(fx.BFloat16)
                                    )
                                else:
                                    widx = (
                                        slot
                                        + kt * PAGE_WORDS
                                        + ((2 * step + g2) * 256 + l16 * 16) // 4
                                    )
                                    w = fx.Vector(fx.ptr_load(widx, result_type=V4I))
                                    if const_expr(F8):
                                        kb.append([w[e] for e in range(4)])  # (F8: the fp8 bytes as they are)
                                    else:
                                        kb.append(up8([w[e] for e in range(4)]))
                        if const_expr(KEARLY):
                            rocdl.s_wait_dscnt(0)  # chunk cc's K read: its slot takes chunk cc + 2's K
                            if cc + 2 <= b_last:
                                issue(cc + 2, sl, b_lo, 1)
                        # ---- S^T: tile (it, kt): row l16, keys 8 g2 + e of key tile kt; scaled and masked
                        # a chunk that may hold masked keys: one holding a key past row 0's (ctx: the verify rows' keys
                        # ctx + 1 .. straddle two chunks when keys % CHUNK is 1 .. QL - 2, and a partition may hold
                        # both), or (a window) one holding a key before the last row's window start (rows' starts
                        # straddle likewise). Not the partition's last chunk alone: its chunks before it go unmasked
                        edge = (cc + 1) * CHUNK > ctx + 1
                        if const_expr(not FL):
                            edge = edge | ((window > 0) & (cc * CHUNK <= ctx + (QL - 1) - window))
                        sc = []  # [it][kt * 8 + e]
                        mx = []
                        kb8 = []
                        if const_expr(F8):
                            kb8 = [
                                fx.Vector.from_elements([fx.Int32(x_) for x_ in kb[kt * 2] + kb[kt * 2 + 1]], fx.Int32)
                                for kt in range(KEY_TILES)
                            ]
                        for it in range_constexpr(NT):
                            sts = []
                            for kt in range_constexpr(KEY_TILES):
                                st = fx.Vector.filled(8, 0.0, fx.Float32)
                                if const_expr(F8_QSPLIT):
                                    st = wmma_fp8(kb8[kt], qhk[it], st)  # K Q_hi, then K Q_lo
                                    st = wmma_fp8(kb8[kt], qlk[it], st)
                                elif const_expr(F8):
                                    st = wmma_fp8(kb8[kt], qa8[it], st)
                                else:
                                    for step in range_constexpr(2):
                                        st = wmma_bf16(kb[kt * 2 + step], qa[it][step], st)
                                sts.append(st)
                            if const_expr(SFMA):
                                raw = [fx.Float32(sts[j // 8][j % 8]) for j in range(NV)]  # unscaled
                            else:
                                raw = [fx.Float32(sts[j // 8][j % 8]) * qk_scale for j in range(NV)]
                            if const_expr(SL):
                                # (the one chunk is an edge chunk: masked; the window is on)
                                vals = [
                                    keep(
                                        it,
                                        raw[j],
                                        key0 + key_of(j) < ctx + qpos[it] + 1,
                                        lambda j=j: (ctx + qpos[it] - (key0 + key_of(j))) < window,
                                    )
                                    for j in range(NV)
                                ]
                            else:
                                vals = [keep(it, raw[j]) for j in range(NV)]
                                if edge:  # (wave-uniform: only a chunk that may hold masked keys tests them)
                                    if const_expr(KBOUND):
                                        # key0 + key_of(j) <= ctx + qpos  <=>  KJ(j) <= base (KJ: key_of less 8 g2),
                                        # and the window's ctx + qpos - key < window  <=>  base - window < KJ(j)
                                        base = ctx + qpos[it] - key0 - 8 * g2
                                        if const_expr(FL):
                                            vals = [
                                                keep(it, raw[j], base >= (j // 8) * TILE + j % 8)
                                                for j in range(NV)
                                            ]
                                        else:
                                            wb = (window == 0).select(fx.Int32(-(1 << 30)), base - window)
                                            vals = [
                                                keep(
                                                    it,
                                                    raw[j],
                                                    base >= (j // 8) * TILE + j % 8,
                                                    wb < (j // 8) * TILE + j % 8,
                                                )
                                                for j in range(NV)
                                            ]
                                    elif const_expr(FL):
                                        vals = [
                                            keep(it, raw[j], key0 + key_of(j) < ctx + qpos[it] + 1)
                                            for j in range(NV)
                                        ]
                                    else:
                                        vals = [
                                            keep(
                                                it,
                                                raw[j],
                                                key0 + key_of(j) < ctx + qpos[it] + 1,
                                                lambda j=j: (window == 0)
                                                | ((ctx + qpos[it] - (key0 + key_of(j))) < window),
                                            )
                                            for j in range(NV)
                                        ]
                            sc.append(vals)
                            if const_expr(TMX):
                                m8 = tree_max(vals)  # (TMX) max is exact and order-free: the chain's value
                            else:
                                m8 = vals[0]
                                for j in range_constexpr(1, NV):
                                    m8 = fx.max(m8, vals[j])
                            if const_expr(SFMA):
                                # the scaled row max (rounding is monotonic: max(s) c rounds to max(s c)); a row
                                # with every key masked keeps NEG
                                m_raw = pair_max(m8)
                                mx.append(
                                    (m_raw > fx.Float32(NO_MAX)).select(
                                        m_raw * (c_row[it] if F8 else qk_scale), fx.Float32(NEG)
                                    )
                                )
                            else:
                                mx.append(pair_max(m8))
                        # ---- the lazy rescale: when any row's chunk max exceeds its reference by TAU,
                        # every row takes its new max and its sum and O are rescaled (the step is
                        # wave-uniform: a branch, skipped in the common chunk that moves nothing)
                        if const_expr(SL):
                            # (the task's first and only chunk: the reference max is the chunk's when any row of
                            # the wave has a key (as the lazy step takes it then), and O / l are still zero)
                            need = mx[0] > m_ref[0] + TAU_
                            for it in range_constexpr(1, NT):
                                need = need | (mx[it] > m_ref[it] + TAU_)
                            move = ballot(need) != 0
                            for it in range_constexpr(NT):
                                m_ref[it] = move.select(fx.max(m_ref[it], mx[it]), m_ref[it])
                            move = False  # (no rescale: a static branch)
                        else:
                            need = mx[0] > m_ref[0] + TAU_
                            for it in range_constexpr(1, NT):
                                need = need | (mx[it] > m_ref[it] + TAU_)
                            move = ballot(need) != 0
                        if move:  # (else every alpha is 1: nothing to rescale)
                            for it in range_constexpr(NT):
                                m_new = fx.max(m_ref[it], mx[it])
                                m_g = (m_new > fx.Float32(NO_MAX)).select(
                                    m_new, fx.Float32(0.0)
                                )
                                alpha = hw_exp2(m_ref[it] - m_g)  # 0 from NEG (a first chunk)
                                l_lane[it] = l_lane[it] * alpha
                                m_ref[it] = m_new
                                # O rows 8 g2 + e take the alpha of row 8 g2 + e: from lane 8 g2 + e
                                a_rows = [
                                    fx.Int32(
                                        rocdl.ds_bpermute(
                                            T.i32, (8 * g2 + e) * 4, alpha.bitcast(fx.Int32)
                                        )
                                    ).bitcast(fx.Float32)
                                    for e in range(8)
                                ]
                                al = fx.Vector.from_elements(a_rows, fx.Float32)
                                accs[it] = [accs[it][dt] * al for dt in range(4)]
                        # ---- P = exp2(S - m) as the PV A operand (16 bf16 a lane), the lane's row sums
                        p_ops = []
                        for it in range_constexpr(NT):
                            m_g = (m_ref[it] > fx.Float32(NO_MAX)).select(
                                m_ref[it], fx.Float32(0.0)
                            )
                            if const_expr(F8):
                                b8 = fx.Float32(4.0 if F8_QSPLIT else 8.0) - m_g  # (P biased by 2^8, 2^4 with Q split: e4m3's normal range)
                                ps = [hw_exp2(fmath.fma(sc[it][j], c_row[it], b8)) for j in range(NV)]
                            elif const_expr(SFMA):
                                ps = [hw_exp2(fmath.fma(sc[it][j], qk_scale, -m_g)) for j in range(NV)]
                            else:
                                ps = [hw_exp2(sc[it][j] - m_g) for j in range(NV)]
                            if const_expr(TSUM):
                                pv_ = fx.Vector.from_elements(ps, fx.Float32)
                                acc_l = tree_sum(pv_, NV)
                            else:
                                acc_l = ps[0]
                                for j in range_constexpr(1, len(ps)):
                                    acc_l = acc_l + ps[j]
                            l_lane[it] = l_lane[it] + acc_l
                            if const_expr(not TSUM):
                                # (the vector after the row sum: the reference loop's IR order, so its ISA)
                                pv_ = fx.Vector.from_elements(ps, fx.Float32)
                            if const_expr(F8):
                                # (F8) P as e4m3, keys 8 g2 + e of tile 0 then tile 1, zero-padded to 64 keys
                                p_ops.append(
                                    fx.Vector.from_elements(
                                        [fp8_pack4_any(*ps[4 * i : 4 * i + 4]) for i in range(4)] + [fx.Int32(0)] * 4,
                                        fx.Int32,
                                    )
                                )
                            else:
                                p_ops.append(pv_.to(fx.BFloat16))
                        # ---- PV: V^T operands by transposed LDS reads (dim tile dt: lane (g2, l16) gets
                        # dim 16 dt + l16 at keys 8 g2 .. + 7 of page 0 then of page 1)
                        if const_expr(KV5 and not SL and RING_WAIT != 0):
                            if cc < b_last:
                                wait_lds_dma(2 * HALF_DMA5)  # [K(cc+1), V(cc+1)] stay in flight
                            else:
                                wait_lds_dma(0)  # V(cc) landed
                        if const_expr(KEARLY):
                            # V(cc) landed: K(cc + 1), V(cc + 1), K(cc + 2) stay in flight when there
                            wait_lds_dma(3 * (RING_WAIT_ // 2))
                            if cc + 2 > b_last:
                                wait_lds_dma(2 * (RING_WAIT_ // 2))
                            if cc + 1 > b_last:
                                wait_lds_dma(0)
                        b_v = []
                        for dt in range_constexpr(0 if D_NOPV else 4):
                            if const_expr(KV5):
                                # dim 16 dt + l16 at keys 8 g2 .. + 7 of key tile 0 (key group g2 of the wave's four), then of
                                # key tile 1 (group 2 + g2): two 16 B units, the PV operand as it stands
                                v0 = fx.Vector(
                                    fx.ptr_load(
                                        slot
                                        + (KV5_K_WORDS + (g2 * HEAD_DIM + 16 * dt + l16) * 4),
                                        result_type=V4I,
                                    )
                                )
                                v1 = fx.Vector(
                                    fx.ptr_load(
                                        slot
                                        + (
                                            KV5_K_WORDS
                                            + ((2 + g2) * HEAD_DIM + 16 * dt + l16) * 4
                                        ),
                                        result_type=V4I,
                                    )
                                )
                                b_v.append(v0.shuffle(v1, list(range(8))).bitcast(fx.BFloat16))
                            else:
                                words = []
                                for pgi in range_constexpr(KEY_TILES):
                                    vp = (
                                        slot
                                        + (
                                            (KEY_TILES + pgi) * PAGE_WORDS
                                            + pgi * V_SKEW
                                            + dt * 64
                                        )
                                        + tr_w
                                    )
                                    w = fx.Vector(
                                        rocdl_raw.ds_load_tr8_b64(T.vec(2, T.i32), vp.llvm_ptr)
                                    )
                                    words += [w[0], w[1]]
                                if const_expr(F8):
                                    b_v.append(
                                        fx.Vector.from_elements(
                                            [fx.Int32(x_) for x_ in words] + [fx.Int32(0)] * 4, fx.Int32
                                        )
                                    )
                                else:
                                    b_v.append(up8(words))
                        if const_expr(not D_NOPV):
                            wpv = wmma_fp8 if F8 else wmma_bf16
                            accs = [
                                [wpv(p_ops[it], b_v[dt], accs[it][dt]) for dt in range(4)]
                                for it in range(NT)
                            ]

                rocdl.s_wait_dscnt(0)  # every read of the slot is done
                t_i0 = fx.Int64(0)
                if const_expr(WACC):
                    if w_hit:
                        t_i0 = clock()
                if const_expr(not SL and not RG2):
                    if cc + RD <= b_last:
                        issue(cc + RD, sl, b_lo, 2 if KEARLY else 3)  # chunk cc + RD into this slot
                if const_expr(WACC):
                    if w_hit:
                        iacc = iacc + (clock() - t_i0)
                if cc == b_lo:
                    stamp(c, 4)  # the first chunk done
        stamp(c, 5)  # the chunk loop done
        if const_expr(PRIO and not (RG2 or SL)):
            rocdl.s_setprio(0)
        if const_expr(WACC):
            wvalue(c, 0, wacc)
            wvalue(c, 1, iacc)
            wvalue(c, 2, t_l0)
            wvalue(c, 3, clock())
        if const_expr(not CO):
            lds_barrier()  # every wave is done with the ring: the merge tree reuses the LDS
        stamp(c, 12)  # every wave's chunk loop done (CO: this wave's)

        # ---- the key splits merge in LDS in one round: every wave writes its
        # (m, l, O) rows (a (split, tile, row) record is COMB_ROW floats, O from
        # O_OFF); then each wave owns RPW of the task's rows, folds the splits
        # of them (a lane: one row, DPL dims) and publishes them with vector stores
        def comb_at(slot, it, row):
            return comb + ((slot * NTT + it) * 16 + row) * COMB_ROW

        if const_expr(LA):  # (lv 1 << 30) the tree's lane-derived addresses from here on, not hoisted
            lane_t = pin_add(lane, 0)
            l16_t, g2_t = lane_t % 16, lane_t // 16
        else:
            lane_t, l16_t, g2_t = lane, l16, g2
        if const_expr(not D_NOCOMB):  # (diagnostic 4096: skipped)
            if const_expr(not D_NOFOLD):
                for it in range_constexpr(NT):
                    l_row = pair_sum(l_lane[it])
                    if g2 == 0:
                        base = comb_at(ks, rg * NT + it if RG2 else it, l16_t)
                        fx.ptr_store(m_ref[it], base)
                        fx.ptr_store(l_row, base + 1)
                    for e in range_constexpr(8):
                        base = comb_at(ks, rg * NT + it if RG2 else it, 8 * g2_t + e)
                        for dt in range_constexpr(4):
                            fx.ptr_store(
                                fx.Float32(accs[it][dt][e]), base + (O_OFF + dt * 16 + l16_t)
                            )
                lds_barrier()
                stamp(c, 9)  # every wave's key-split records written (CO: the CTA's last wave's loop done)
            RPW = NTT * 16 // WAVES  # rows a wave
            assert RPW >= 1 and WAVE % RPW == 0, (NTT, WAVES)
            LPR = WAVE // RPW  # lanes a row
            DPL = HEAD_DIM // LPR  # dims a lane
            VD = fx.Vector.make_type(DPL, fx.Float32)
            trow = (
                wave if const_expr(RPW == 1) else (wave * RPW + lane_t // LPR)
            )  # the task row (0 .. NT 16)
            it_f = fx.Int32(0) if const_expr(NTT == 1) else (trow // 16)
            row_f = trow if const_expr(NTT == 1) else (trow % 16)
            dd = (lane_t % LPR) * DPL
            m_f = fx.Float32(NEG)
            l_f = fx.Float32(0.0)
            o_f = fx.Vector.filled(DPL, 0.0, fx.Float32)
            if const_expr(D_NOFOLD):  # (diagnostic 1 << 26: the wave's own loop results, kept live)
                nf_z = fx.Float32(0.0)
                for nf_it in range_constexpr(NT):
                    nf_z = nf_z + l_lane[nf_it] + m_ref[nf_it]
                    for nf_dt in range_constexpr(4):
                        for nf_e in range_constexpr(8):
                            nf_z = nf_z + fx.Float32(accs[nf_it][nf_dt][nf_e])
                m_f, l_f, o_f = nf_z, nf_z, fx.Vector.filled(DPL, 1.0, fx.Float32) * nf_z
            else:
                for src in range_constexpr(KS_N):
                    base = comb_at(src, it_f, row_f)
                    m2 = fx.ptr_load(base)
                    l2 = fx.ptr_load(base + 1)
                    v2 = fx.Vector(fx.ptr_load(base + (O_OFF + dd), result_type=VD))
                    mn = fx.max(m_f, m2)
                    mg = (mn > fx.Float32(NO_MAX)).select(mn, fx.Float32(0.0))
                    a1 = hw_exp2(m_f - mg)
                    a2 = hw_exp2(m2 - mg)
                    m_f, l_f, o_f = mn, l_f * a1 + l2 * a2, o_f * a1 + v2 * a2
            # ---- the task's partial rows: 4 x [16 rows][16 dims] O chunks + (m, l) at BLK_ML
            row = rt0 * 16 + trow
            if const_expr(D_NOSTORE):  # (diagnostic 1 << 27: the folded row kept live in LDS, no stores)
                ns_z = m_f + l_f
                for ns_q in range_constexpr(DPL):
                    ns_z = ns_z + fx.Float32(o_f[ns_q])
                fx.ptr_store(ns_z, comb + tid)
            elif const_expr(TGP):
                if row < ROWS:
                    blk_t = part_blk_t(r, h, p, rt0 + it_f)
                    if lane % LPR == 0:
                        bo.buffer_store(
                            fx.Vector.from_elements(
                                [m_f.bitcast(fx.Int32), mb_tag, l_f.bitcast(fx.Int32), mb_tag], fx.Int32
                            ),
                            r_part,
                            2 * (blk_t + BLK_ML + row_f * 2),
                            cache_modifier=CM_DEV,
                        )
                    of_t = blk_t + ((dd // 16) * 16 + row_f) * 16 + (dd % 16)
                    for q2 in range_constexpr(DPL // 2):
                        bo.buffer_store(
                            fx.Vector.from_elements(
                                [
                                    fx.Float32(o_f[2 * q2]).bitcast(fx.Int32),
                                    mb_tag,
                                    fx.Float32(o_f[2 * q2 + 1]).bitcast(fx.Int32),
                                    mb_tag,
                                ],
                                fx.Int32,
                            ),
                            r_part,
                            2 * (of_t + 2 * q2),
                            cache_modifier=CM_DEV,
                        )
            elif row < ROWS:
                blk = part_blk(r, h, p, rt0 + it_f)
                if lane % LPR == 0:
                    bo.buffer_store(
                        fx.Vector.from_elements([m_f, l_f], fx.Float32),
                        r_part,
                        blk + BLK_ML + row_f * 2,
                        cache_modifier=CM_DEV,
                    )
                if const_expr(DPL <= 4):
                    bo.buffer_store(
                        o_f,
                        r_part,
                        blk + ((dd // 16) * 16 + row_f) * 16 + (dd % 16),
                        cache_modifier=CM_DEV,
                    )
                else:  # (RG2: 8 dims a lane, two 16 B stores)
                    for q4 in range_constexpr(DPL // 4):
                        bo.buffer_store(
                            o_f.shuffle(o_f, list(range(4 * q4, 4 * q4 + 4))),
                            r_part,
                            blk + ((dd // 16) * 16 + row_f) * 16 + (dd % 16) + 4 * q4,
                            cache_modifier=CM_DEV,
                        )
        else:  # (keep the loop's results live: one LDS word a thread)
            z = l_lane[0] + m_ref[0]
            for it in range_constexpr(NT):
                for dt in range_constexpr(4):
                    for e in range_constexpr(8):
                        z = z + fx.Float32(accs[it][dt][e])
            fx.ptr_store(z, comb + tid)
        stamp(c, 14)  # the task's partial rows stored
        if const_expr(TGP):
            lds_barrier()  # (the tagged words need no wait, release or flag)
        else:
            release_stores()
            lds_barrier()
            stamp(c, 15)  # ... and released
            if tid == 0:
                put(pflag, pflag_at(r, h, rt0, p), fx.Int32(1))

    # the tasks, request-major over the requests' own partition counts (a short
    # request has few): job -> (request, head, tile pair, partition) through the
    # requests' cumulative task counts, so a CTA iterates real tasks only
    if const_expr(FL):
        pads = [((n_parts_of(rr) + 7) // 8) * 8 for rr in range(R)]
        tot_pad = pads[0]
        for rr in range_constexpr(1, R):
            tot_pad = tot_pad + pads[rr]
        use_pad = tot_pad * (LOCAL_KV_HEADS * TASK_TILES) <= BLOCKS
        counts = [
            (use_pad & (n_parts_of(rr) > DIRECT_FOLD)).select(pads[rr], n_parts_of(rr))
            * (LOCAL_KV_HEADS * TASK_TILES)
            for rr in range(R)
        ]
    else:
        counts = [n_parts_of(rr) * (LOCAL_KV_HEADS * TASK_TILES) for rr in range(R)]
    starts = [fx.Int32(0)]
    for rr in range_constexpr(1, R):
        starts.append(starts[-1] + counts[rr - 1])
    total = starts[-1] + counts[-1]
    if const_expr(PRE_IN):
        stamp(c, 25)  # (PRE trace builds) the plan done

    def run_job(job, first=None):
        r = fx.Int32(0)
        for rr in range_constexpr(1, R):
            r = (job >= starts[rr]).select(fx.Int32(rr), r)
        base = starts[0]
        for rr in range_constexpr(1, R):
            base = (r == rr).select(starts[rr], base)
        np_r = n_parts_of(r)
        if const_expr(FL):
            end = total
            for rr in range_constexpr(R - 1):
                end = (r == rr).select(starts[rr + 1], end)
            np_r = (end - base) // (
                LOCAL_KV_HEADS * TASK_TILES
            )  # (the mapping's, padded)
        local = job - base
        if const_expr(ATTN_FDIV):
            tn = TASK_TILES * np_r
            qj = _fdiv(local, tn)
            j = local - qj * tn
            h = qj % LOCAL_KV_HEADS
        else:
            j = local % (TASK_TILES * np_r)
            h = (local // (TASK_TILES * np_r)) % LOCAL_KV_HEADS
        full = (np_r // 8) * 8
        g, w = j // (8 * TASK_TILES), j % (8 * TASK_TILES)
        jt = j - TASK_TILES * full
        tail = fx.max(np_r - full, fx.Int32(1))
        in_full = j < TASK_TILES * full
        if const_expr(ATTN_FDIV):
            qt = _fdiv(
                fx.max(jt, fx.Int32(0)), tail
            )  # (jt < 0 on a full-group job: its values unused)
            p = in_full.select(g * 8 + w % 8, full + (jt - qt * tail))
            rt0 = in_full.select(w // 8, qt) * NTT
        else:
            p = in_full.select(g * 8 + w % 8, full + jt % tail)
            rt0 = in_full.select(w // 8, jt // tail) * NTT
        attn_task(r, h, rt0, p, job, first)

    if const_expr(DM):
        # (DM) this role's die and rank on it (counted up): die d's jobs of request r are r's jobs
        # starts[r] + d counts[r] / 2 .. + counts[r] / 2 - 1 (its heads' half), at die-local index starts[r] / 2 ..
        bid_i = fx.Int32(bid)
        dm_x = (bid_i - DM_ROT) & 7
        dm_d = dm_x >> 2
        dm_k = (bid_i >> 3) * 4 + (dm_x & 3)
        half = [s_ // 2 for s_ in starts]  # (every count is even: LOCAL_KV_HEADS even)
        for i_d in range(dm_k, total // 2, BLOCKS // 2):
            r_d = fx.Int32(0)
            for rr in range_constexpr(1, R):
                r_d = (i_d >= half[rr]).select(fx.Int32(rr), r_d)
            base_d, cnt_d = starts[0], counts[0]
            for rr in range_constexpr(1, R):
                base_d = (r_d == rr).select(starts[rr], base_d)
                cnt_d = (r_d == rr).select(counts[rr], cnt_d)
            # (k1_wait, NEXTL F-d: under DM a CTA's first task is its first die-local index, not job == bid)
            run_job(base_d + dm_d * (cnt_d // 2) + (i_d - base_d // 2), (i_d == dm_k) if K1W is not None else None)
    else:
        for job in range(bid, total, BLOCKS):
            run_job(job)
    if const_expr(K1W is not None):
        # (NEXTL QP bit 2) a CTA without a task needs the flags only before its K2 / K3 work: a lazy poll
        K1W_T = c.get("k1_wait_lazy") or K1W
        if const_expr(DM):
            if dm_k >= total // 2:  # (NEXTL F-d) a CTA without a task under DM's placement: the K1 wait here
                K1W_T()
        elif bid >= total:  # (B1 v1) a CTA without a task: the K1 wait here
            K1W_T()
    if const_expr((PRE and not PRE_LATE) or PI):
        wait_lds_dma(0)  # (PRE) a staged copy no task took is in before the merge reuses the LDS
    stamp(c, 1)  # the attention tasks done

    # ============================================ single-level merge jobs
    # Direct path: thread -> (row16 = wave, dch = lane // 4, pl = lane % 4),
    # all 64 dims of row16 live in 1 wave32 (preserves OG_ONCE in-wave RMSNorm)
    # and pl is a DPP quad (zero LDS, zero barriers).
    row16 = wave
    dch = lane // 4
    pl = lane % 4
    d0 = dch * 8
    d_q = dch // 2
    d_h = (dch % 2) * 8
    M_CTAS = BLOCKS
    mbid = M_CTAS - 1 - bid
    n_l2 = R * LOCAL_KV_HEADS * ROW_TILES * MQ
    if const_expr(ATTN_A5 and (SL or SL_KIND)):
        # (A5, needs L3) reverse the group (request, KV head) order within the merge-CTA set: a group's G = ROW_TILES
        # MQ merge jobs share one partition-0 producer XCD (the row-tile index is a multiple of 8 in producer order),
        # so moving group 0 (producer XCD 0) to the bottom of the countdown aligns each group's block with its
        # producer's die. The job index stays in [0, n_l2); only which CTA takes it changes (same fold, same digest).
        G = ROW_TILES * MQ
        NG = R * LOCAL_KV_HEADS
        in_set = mbid < n_l2
        bk = mbid // G
        mbid = in_set.select((NG - 1 - bk) * G + mbid % G, mbid)

    def load_rec(r_src, blk, row_c):
        """A partial block's (m, l) and this thread's 8 dims of O."""
        ml = fx.Vector(
            bo.buffer_load(
                r_src,
                blk + BLK_ML + row_c * 2,
                vec_width=2,
                dtype=T.f32,
                cache_modifier=CM_DEV,
            )
        )
        o_base = blk + (d_q * 16 + row_c) * 16 + d_h
        o0 = fx.Vector(
            bo.buffer_load(
                r_src, o_base, vec_width=4, dtype=T.f32, cache_modifier=CM_DEV
            )
        )
        o1 = fx.Vector(
            bo.buffer_load(
                r_src, o_base + 4, vec_width=4, dtype=T.f32, cache_modifier=CM_DEV
            )
        )
        return ml, o0, o1

    def fold_rec(m, l, o0, o1, rec, ok):
        ml, p0, p1 = rec
        m2, l2 = fx.Float32(ml[0]), fx.Float32(ml[1])
        mn = fx.max(m, m2)
        mg = (mn > fx.Float32(NO_MAX)).select(mn, fx.Float32(0.0))
        a1 = ok.select(hw_exp2(m - mg), fx.Float32(1.0))
        a2 = ok.select(hw_exp2(m2 - mg), fx.Float32(0.0))
        return ok.select(mn, m), l * a1 + l2 * a2, o0 * a1 + p0 * a2, o1 * a1 + p1 * a2

    def fold_all(srcs):
        m = fx.Float32(NEG)
        l = fx.Float32(0.0)
        o0 = fx.Vector.filled(4, 0.0, fx.Float32)
        o1 = fx.Vector.filled(4, 0.0, fx.Float32)
        for m2, l2, p0, p1 in srcs:
            mn = fx.max(m, m2)
            mg = (mn > fx.Float32(NO_MAX)).select(mn, fx.Float32(0.0))
            a1 = hw_exp2(m - mg)
            a2 = hw_exp2(m2 - mg)
            m, l, o0, o1 = mn, l * a1 + l2 * a2, o0 * a1 + p0 * a2, o1 * a1 + p1 * a2
        return m, l, o0, o1

    def quad_bcast(v, src):
        """Lane ``src`` of this lane's quad's value of f32 ``v`` (DPP quad_perm)."""
        x = v.bitcast(fx.Int32)
        return fx.Int32(update_dpp_i32(x, x, 0x55 * src, 0xF, 0xF, False)).bitcast(
            fx.Float32
        )

    def combine_lanes(m, l, o0, o1):
        """The four partition lanes of a quad fold in lane order via DPP (zero LDS/barriers)."""
        srcs = []
        for src in range_constexpr(MERGE_LANES):
            srcs.append(
                (
                    quad_bcast(m, src),
                    quad_bcast(l, src),
                    fx.Vector.from_elements(
                        [quad_bcast(fx.Float32(o0[j]), src) for j in range(4)],
                        fx.Float32,
                    ),
                    fx.Vector.from_elements(
                        [quad_bcast(fx.Float32(o1[j]), src) for j in range(4)],
                        fx.Float32,
                    ),
                )
            )
        return fold_all(srcs)

    def tagged_recs(r_src, blks, row_c):
        """(TGP) ``load_rec``'s records of tagged partial blocks ``blks`` [(float index, exists)], polled
        device-scope until every word of an existing one carries this launch's tag."""
        RW = 20  # words a record: (m, tag, l, tag), then 8 dims of O as (word, tag) pairs

        def load_all():
            words = []
            for blk_t, ok_ in blks:
                o_b = blk_t + (d_q * 16 + row_c) * 16 + d_h
                for off in (2 * (blk_t + BLK_ML + row_c * 2), 2 * o_b, 2 * o_b + 4, 2 * o_b + 8, 2 * o_b + 12):
                    w = fx.Vector(
                        bo.buffer_load(
                            r_src, ok_.select(off, fx.Int32(part_floats)), vec_width=4, dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    words += [fx.Int32(w[i]) for i in range(4)]
            rocdl.sched_barrier(0)  # (every record's loads issued together)
            return fx.Vector.from_elements(words, fx.Int32)

        def pending(v):
            bad = None
            for k in range_constexpr(len(blks)):
                bk = fx.Int32(v[RW * k + 1]) != mb_tag
                for i in range_constexpr(3, RW, 2):
                    bk = bk | (fx.Int32(v[RW * k + i]) != mb_tag)
                bk = blks[k][1] & bk
                bad = bk if bad is None else (bad | bk)
            return bad

        v = sync_spin(load_all, pending, gap=DEV_GAP if MGAP else 1)
        out = []
        for k in range_constexpr(len(blks)):
            f = [fx.Int32(v[RW * k + i]).bitcast(fx.Float32) for i in range(0, RW, 2)]
            out.append(
                (
                    fx.Vector.from_elements(f[0:2], fx.Float32),
                    fx.Vector.from_elements(f[2:6], fx.Float32),
                    fx.Vector.from_elements(f[6:10], fx.Float32),
                )
            )
        return out

    def merge_job(r, h, rt, mq_=0):
        """Single-level merge of all partitions (<= 64) of (request r, head h, row tile rt); MQ > 1: rows
        RQ mq_ .. RQ mq_ + RQ - 1 of the tile only."""
        if const_expr(D_NOMERGE):
            return
        np_r = n_parts_of(r)
        og = OG_ONCE and o_flag is not None
        assert og or not HC, "HC: the o_gate rows are built in the merge"
        if const_expr(GP and og):
            # (GP) the tile's o_gate rows from K1's g rows into qs, HG's layout: one word (2 dims) a thread
            gp_r16, gp_d = tid // (HEAD_DIM // 2), (tid % (HEAD_DIM // 2)) * 2
            gp_row = fx.min(rt * 16 + gp_r16, ROWS - 1)
            gp_at = (r * QL + gp_row // GQA) * Q_K + (h * GQA + gp_row % GQA) * HEAD_DIM + gp_d
            gp_w = fx.Int32(bo.buffer_load(rsrc(a["g"]), gp_at // 2, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV))
            lds_barrier()  # (a task's Q rows on this CTA read before)
            fx.ptr_store(fx.Vector.from_elements([gp_w], fx.Int32).bitcast(fx.BFloat16), qs + (gp_r16 * Q_PITCH + gp_d))
            lds_barrier()
        if const_expr(HG):
            # (HC) the tile's o_gate rows into qs (Q_PITCH rows, as the Q tiles): row tid / 32 (= the wave: the
            # direct path's row16 and the grouped path's frow), dims (tid % 32) * 2 .. + 1; a part's two (value,
            # tag) pairs as one b128 (plain loads: the launch boundary orders them), summed in slot order, bf16
            assert THREADS == 16 * (HEAD_DIM // 2) and WAVE == HEAD_DIM // 2, (THREADS, WAVE)
            hg_r16, hg_d = tid // (HEAD_DIM // 2), (tid % (HEAD_DIM // 2)) * 2
            hg_row = fx.min(rt * 16 + hg_r16, ROWS - 1)
            hg_tk = r * QL + hg_row // GQA
            hg_col = G_OFF + (h * GQA + hg_row % GQA) * HEAD_DIM + hg_d
            r_k1g = rsrc(c["k1part"].value)
            hg_w = [
                fx.Vector(
                    bo.buffer_load(
                        r_k1g, 2 * ((kp * MAX_TOKENS + hg_tk) * QKVG_ROWS + hg_col), vec_width=4, dtype=T.i32
                    )
                )
                for kp in range(K1_PARTS)
            ]
            hg_e = []
            for j_ in range_constexpr(2):
                hg_acc = fx.Int32(hg_w[0][2 * j_]).bitcast(fx.Float32)
                for kp in range_constexpr(1, K1_PARTS):
                    hg_acc = hg_acc + fx.Int32(hg_w[kp][2 * j_]).bitcast(fx.Float32)
                hg_e.append(bf16_round(hg_acc))
            lds_barrier()  # (a task's Q rows on this CTA read before)
            fx.ptr_store(
                fx.Vector.from_elements(hg_e, fx.Float32).to(fx.BFloat16), qs + (hg_r16 * Q_PITCH + hg_d)
            )
            lds_barrier()
        if const_expr(not TGP):
            poll_flags(c, [(pflag, pflag_at(r, h, rt, 0), np_r)])
        stamp(c, 16)  # the merge job's partitions flagged
        r_src = rsrc(part_w.value, part_floats * 4)
        row = fx.min(rt * 16 + row16, ROWS - 1)
        row_c = row - rt * 16

        def direct(n_k):
            # Wave-uniform guard (row16 == wave): skips idle waves 8..15 at QL == 1 (halves merge L2/SFU work).
            live_d = rt * 16 + row16 < ROWS
            if const_expr(MQ > 1):
                live_d = live_d & (row16 // RQ == mq_)
            if live_d:
                if const_expr(og):
                    # (the o_gate row's words; the og row's too)
                    g_at = (
                        (r * QL + row // GQA) * Q_K
                        + (h * GQA + row % GQA) * HEAD_DIM
                        + d0
                    )
                if const_expr(og and GL):
                    g_w = fx.Vector(fx.ptr_load(qs + (row16 * Q_PITCH + d0), result_type=V8B)).bitcast(fx.Int32)
                elif const_expr(og):
                    g_w = fx.Vector(
                        bo.buffer_load(
                            rsrc(a["g"]),
                            g_at // 2,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                m = fx.Float32(NEG)
                l = fx.Float32(0.0)
                o0 = fx.Vector.filled(4, 0.0, fx.Float32)
                o1 = fx.Vector.filled(4, 0.0, fx.Float32)
                ps = [k * MERGE_LANES + pl for k in range(n_k)]
                oks = [pk_ < np_r for pk_ in ps]
                if const_expr(TGP):
                    recs = tagged_recs(r_src, [(part_blk_t(r, h, pk_, rt), ok_) for pk_, ok_ in zip(ps, oks)], row_c)
                    stamp(c, 17)  # (trace builds) the direct merge's tagged records landed (wave 0's)
                else:
                    recs = [
                        load_rec(
                            r_src,
                            ok_.select(part_blk(r, h, pk_, rt), fx.Int32(part_floats)),
                            row_c,
                        )
                        for pk_, ok_ in zip(ps, oks)
                    ]
                for k in range_constexpr(n_k):
                    m, l, o0, o1 = fold_rec(m, l, o0, o1, recs[k], oks[k])
                m, l, o0, o1 = combine_lanes(m, l, o0, o1)
                stamp(c, 18)  # (trace builds) the direct merge's partitions folded (wave 0's)
                if const_expr(og):
                    g_inv = fx.Float32(1.0) / l
                    g_of = [bf16_round(fx.Float32(o0[j]) * g_inv) for j in range(4)] + [
                        bf16_round(fx.Float32(o1[j]) * g_inv) for j in range(4)
                    ]
                    s_lo = fx.Float32(0.0)
                    s_hi = fx.Float32(0.0)
                    for j in range_constexpr(4):
                        s_lo = s_lo + g_of[j] * g_of[j]
                        s_hi = s_hi + g_of[4 + j] * g_of[4 + j]
                    s_lo = butterfly(s_lo, (16, 8, 4))
                    s_hi = butterfly(s_hi, (16, 8, 4))
                    g_rstd = hw_rsq((s_lo + s_hi) / float(HEAD_DIM) + RMS_EPS)
                    g_in = [
                        bf2_f32(fx.Int32(g_w[q]))[e] for q in range(4) for e in range(2)
                    ]
                    g_vals = [
                        g_of[j]
                        * g_rstd
                        * (
                            fx.Float32(1.0)
                            / (fx.Float32(1.0) + hw_exp2(g_in[j] * fx.Float32(-LOG2E)))
                        )
                        for j in range(8)
                    ]
                    g_words = [
                        bf16_pair(g_vals[2 * q], g_vals[2 * q + 1]).bitcast(fx.Int32)
                        for q in range(4)
                    ]
                    if pl == 0:
                        bo.buffer_store(
                            fx.Vector.from_elements(g_words, fx.Int32),
                            rsrc(a["o"]),
                            g_at // 2,
                            cache_modifier=CM_DEV,
                        )
                        if const_expr(OGT):
                            # (16 B a store: two pairs each)
                            put_words(og_reg, g_at // 2, g_words[0:2])
                            put_words(og_reg, g_at // 2 + 2, g_words[2:4])
                else:
                    if pl == 0:
                        inv = fx.Float32(1.0) / l
                        t = r * QL + (rt * 16 + row16) // GQA
                        ov = fx.Vector.from_elements(
                            [fx.Float32(o0[j]) for j in range(4)]
                            + [fx.Float32(o1[j]) for j in range(4)],
                            fx.Float32,
                        )
                        bo.buffer_store(
                            (ov * inv).to(fx.BFloat16),
                            rsrc(a["o"]),
                            t * Q_K
                            + (h * GQA + (rt * 16 + row16) % GQA) * HEAD_DIM
                            + d0,
                            cache_modifier=CM_DEV,
                        )

        def grouped(n_rec):
            """Single-CTA grouped merge for 17..64 partitions on wave32: 2 wave32s per
            group (g = tid // 64, grow = (tid // 4) % 16, gq = tid % 4), group records
            meet in LDS ``comb``, then wave32 level-2 (frow = wave, fd = lane * 2)."""
            g = tid // 64
            grow = (tid // 4) % 16
            gq = tid % 4
            grow_c = fx.min(rt * 16 + grow, ROWS - 1) - rt * 16
            ppg = (np_r + GROUPS - 1) // GROUPS
            p_lo = g * ppg
            p_hi = fx.min(p_lo + ppg, np_r)
            recs, oks = [], []
            for i in range_constexpr(n_rec):
                pk = p_lo + i
                ok = pk < p_hi
                if const_expr(MQ > 1):
                    ok = ok & (grow // RQ == mq_)  # (another job's row: no load)
                blk = ok.select(part_blk(r, h, pk, rt), fx.Int32(part_floats))
                ml = fx.Vector(
                    bo.buffer_load(
                        r_src,
                        blk + BLK_ML + grow_c * 2,
                        vec_width=2,
                        dtype=T.f32,
                        cache_modifier=CM_DEV,
                    )
                )
                os_ = [
                    fx.Vector(
                        bo.buffer_load(
                            r_src,
                            blk + (q * 16 + grow_c) * 16 + gq * 4,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    for q in range(4)
                ]
                recs.append((ml, os_))
                oks.append(ok)
            states = []
            for s_ in range_constexpr(MERGE_LANES):
                m = fx.Float32(NEG)
                l = fx.Float32(0.0)
                ov = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
                for i in range_constexpr(s_, n_rec, MERGE_LANES):
                    ml, os_ = recs[i]
                    ok = oks[i]
                    m2, l2 = fx.Float32(ml[0]), fx.Float32(ml[1])
                    mn = fx.max(m, m2)
                    mg = (mn > fx.Float32(NO_MAX)).select(mn, fx.Float32(0.0))
                    a1 = ok.select(hw_exp2(m - mg), fx.Float32(1.0))
                    a2 = ok.select(hw_exp2(m2 - mg), fx.Float32(0.0))
                    m, l = ok.select(mn, m), l * a1 + l2 * a2
                    ov = [ov[q] * a1 + os_[q] * a2 for q in range(4)]
                states.append((m, l, ov))
            m = fx.Float32(NEG)
            l = fx.Float32(0.0)
            ov = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
            for m2, l2, pv in states:
                mn = fx.max(m, m2)
                mg = (mn > fx.Float32(NO_MAX)).select(mn, fx.Float32(0.0))
                a1 = hw_exp2(m - mg)
                a2 = hw_exp2(m2 - mg)
                m, l = mn, l * a1 + l2 * a2
                ov = [ov[q] * a1 + pv[q] * a2 for q in range(4)]
            if gq == 0:
                fx.ptr_store(m, comb + (g * 16 + grow) * 2)
                fx.ptr_store(l, comb + ((g * 16 + grow) * 2 + 1))
            for q in range_constexpr(4):
                fx.ptr_store(
                    ov[q], comb + (G_O + (g * 16 + grow) * G_PITCH + q * 16 + gq * 4)
                )
            frow = wave
            fd = lane * 2
            frow_c = fx.min(rt * 16 + frow, ROWS - 1)
            if const_expr(og):
                g_at2 = (
                    (r * QL + frow_c // GQA) * Q_K
                    + (h * GQA + frow_c % GQA) * HEAD_DIM
                    + fd
                )
            if const_expr(og and GL):
                g_w2 = fx.Int32(
                    fx.Vector(
                        fx.ptr_load(qs + (frow * Q_PITCH + fd), result_type=fx.Vector.make_type(2, fx.BFloat16))
                    ).bitcast(fx.Int32)[0]
                )
            elif const_expr(og):
                g_w2 = fx.Int32(
                    bo.buffer_load(
                        rsrc(a["g"]),
                        g_at2 // 2,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
            lds_barrier()
            V2F = fx.Vector.make_type(2, fx.Float32)
            gs = []
            for gg in range_constexpr(GROUPS):
                gs.append(
                    (
                        fx.ptr_load(comb + (gg * 16 + frow) * 2),
                        fx.ptr_load(comb + ((gg * 16 + frow) * 2 + 1)),
                        fx.Vector(
                            fx.ptr_load(
                                comb + (G_O + (gg * 16 + frow) * G_PITCH + fd),
                                result_type=V2F,
                            )
                        ),
                    )
                )

            def fold2(srcs):
                m = fx.Float32(NEG)
                l = fx.Float32(0.0)
                ov = fx.Vector.filled(2, 0.0, fx.Float32)
                for m2, l2, pv in srcs:
                    mn = fx.max(m, m2)
                    mg = (mn > fx.Float32(NO_MAX)).select(mn, fx.Float32(0.0))
                    a1 = hw_exp2(m - mg)
                    a2 = hw_exp2(m2 - mg)
                    m, l, ov = mn, l * a1 + l2 * a2, ov * a1 + pv * a2
                return m, l, ov

            lanes = [fold2([gs[s_], gs[s_ + MERGE_LANES]]) for s_ in range(MERGE_LANES)]
            m, l, ov = fold2(lanes)
            if const_expr(og):
                g_inv = fx.Float32(1.0) / l
                g_of0 = bf16_round(fx.Float32(ov[0]) * g_inv)
                g_of1 = bf16_round(fx.Float32(ov[1]) * g_inv)
                x2 = xshfl(g_of0, 1)
                x3 = xshfl(g_of1, 1)
                s4 = (
                    ((fx.Float32(0.0) + g_of0 * g_of0) + g_of1 * g_of1) + x2 * x2
                ) + x3 * x3
                s4_i = s4.bitcast(fx.Int32)
                s4_b = fx.Int32(
                    update_dpp_i32(s4_i, s4_i, 0xA0, 0xF, 0xF, False)
                ).bitcast(fx.Float32)
                s_tot = butterfly(s4_b, (16, 8, 4, 2))
                g_rstd = hw_rsq(s_tot / float(HEAD_DIM) + RMS_EPS)
                g_in0, g_in1 = bf2_f32(g_w2)
                v0 = (
                    g_of0
                    * g_rstd
                    * (
                        fx.Float32(1.0)
                        / (fx.Float32(1.0) + hw_exp2(g_in0 * fx.Float32(-LOG2E)))
                    )
                )
                v1 = (
                    g_of1
                    * g_rstd
                    * (
                        fx.Float32(1.0)
                        / (fx.Float32(1.0) + hw_exp2(g_in1 * fx.Float32(-LOG2E)))
                    )
                )
                live_g = rt * 16 + frow < ROWS
                if const_expr(MQ > 1):
                    live_g = live_g & (frow // RQ == mq_)
                if live_g:
                    w_og = bf16_pair(v0, v1).bitcast(fx.Int32)
                    bo.buffer_store(
                        w_og,
                        rsrc(a["o"]),
                        g_at2 // 2,
                        cache_modifier=CM_DEV,
                    )
                    if const_expr(OGT):
                        put_words(og_reg, g_at2 // 2, [w_og])
            else:
                live_f = rt * 16 + frow < ROWS
                if const_expr(MQ > 1):
                    live_f = live_f & (frow // RQ == mq_)
                if live_f:
                    inv = fx.Float32(1.0) / l
                    t = r * QL + (rt * 16 + frow) // GQA
                    bv = (ov * inv).to(fx.BFloat16)
                    o_at = t * Q_K + (h * GQA + (rt * 16 + frow) % GQA) * HEAD_DIM + fd
                    bo.buffer_store(bv, rsrc(a["o"]), o_at, cache_modifier=CM_DEV)
            if const_expr(o_flag is None):
                lds_barrier()

        if const_expr(SL or SL_KIND):
            if np_r <= 2 * MERGE_LANES:
                direct(2)
            else:
                direct(DIRECT_FOLD // MERGE_LANES)
        else:
            if np_r <= 2 * MERGE_LANES:
                direct(2)
            elif np_r <= DIRECT_FOLD:
                direct(DIRECT_FOLD // MERGE_LANES)
            elif np_r <= GROUPS * 4:
                grouped(4)
            else:
                grouped(8)
        if const_expr(o_flag is not None):
            # the (request, head, row tile[, row part]) o flag: o_flag pair ((r H + h) ROW_TILES + rt) MQ + mq_
            # (times FLAG_STRIDE); K2 polls (S / QL) H ROW_TILES MQ of them
            f_at = ((r * LOCAL_KV_HEADS + h) * ROW_TILES + rt) * FLAG_STRIDE
            if const_expr(MQ > 1):
                f_at = (((r * LOCAL_KV_HEADS + h) * ROW_TILES + rt) * MQ + mq_) * FLAG_STRIDE
            if const_expr(OGT):
                lds_barrier()  # (every wave's og pairs issued: the flag is a hint, no release)
            else:
                release_stores()
                lds_barrier()
            if const_expr(OREP == 1):
                if tid == 0:
                    put(o_flag, f_at, fx.Int32(1))
            elif tid < OREP:
                # (KAttnBuild.orep) the flag's OREP copies, copy k at k (S / QL) H ROW_TILES MQ flags on: K2's CTA b
                # polls copy b % OREP (many CTAs polling one line serialize on gfx1250)
                put(o_flag, f_at + tid * (n_l2 * FLAG_STRIDE), fx.Int32(1))

    def run_merge(j2):
        j1 = j2 if const_expr(MQ == 1) else j2 // MQ
        rt = j1 % ROW_TILES
        h = (j1 // ROW_TILES) % LOCAL_KV_HEADS
        r = j1 // (ROW_TILES * LOCAL_KV_HEADS)
        stamp(c, 20)  # a merge job starts
        if const_expr(MQ == 1):
            merge_job(r, h, rt)
        else:
            merge_job(r, h, rt, j2 % MQ)
        stamp(c, 19)  # ... and ends

    if const_expr(DM):
        # (DM) die d's merge jobs: request r's jobs of its heads' half, ((r H + d H / 2) ROW_TILES + rt) MQ + mq
        # (head-major, as the tasks), on its roles counted down from the launch's last (die.rank_down)
        DM_PER_R = (LOCAL_KV_HEADS // 2) * ROW_TILES * MQ
        dm_kd = ((BLOCKS - 1 - bid_i) >> 3) * 4 + (dm_x & 3)
        for m_d in range(dm_kd, n_l2 // 2, BLOCKS // 2):
            r_m = m_d // DM_PER_R
            run_merge((r_m * LOCAL_KV_HEADS + dm_d * (LOCAL_KV_HEADS // 2)) * (ROW_TILES * MQ) + (m_d - r_m * DM_PER_R))
    else:
        for j2 in range((mbid < 0).select(fx.Int32(n_l2), mbid), n_l2, M_CTAS):
            run_merge(j2)
    stamp(c, 2)  # the merge done (end)
