# SPDX-License-Identifier: Apache-2.0
"""K2 on gfx1250: one Muse Spark layer from the attention output to the experts'
input, for S = ``tokens`` rows; per token::

    o (bf16, the attention output), gate (K1's o_gate)
      -> per-head RMSNorm without weight (eps RMS_EPS) x sigmoid(gate), one bf16
         rounding (the fused norm-gate)
      -> o_proj GEMV (bf16 WMMA, fp32 accumulate, one rounding) -> the bf16
         partial rows pushed to every rank's ``attn`` region -> rank-ordered fp32
         sum, one rounding (the one-stage all-reduce's numerics)
      -> attention boundary (weightless post norm): nb = bf16(attn_out rstd) (eps
         POST_EPS); stream = alpha stream + beta nb in fp32, in place; x32 =
         stream rstd2 w_pre in fp32 (eps RMS_EPS), the router's input; x =
         bf16(x32), the FFN input
      -> router: the model's fp32 weight [HIDDEN][EXPERTS], read in place, times
         x32 in fp32 (each rank its own experts' logits over every K part, pushed
         to every rank), x ROUTER_MULT, sigmoid, + expert bias, top-8 in fp32's
         order (a tie to the lower expert), the picks' sigmoids / (sum +
         ROUTE_EPS) x ROUTE_SCALE -> ids (int32), scores (f32)
      -> pooler GEMV (bf16 WMMA, the K parts' fp32 partials summed, one rounding)
         -> pre-expert norm (eps RMS_EPS, weight) -> expert input (bf16 [S,
         MOE_HIDDEN]; with ``xq_pre`` also its MX FP8 blocks for K3)

The work is task lists over the BLOCKS CTAs (one a compute unit)::

    og      every CTA: every token's normed, gated o into LDS (the o GEMV's B rows)
    o       512 tasks (16 rows each), CTA b takes b, b + BLOCKS, ..: o_proj partial
            rows -> every rank's ``attn`` region
    a_part  a_parts(S) tasks a token on the last CTAs (from AP0): the all-reduce sum
            of the part's columns, x's inputs (``xbuf``: alpha stream in fp32,
            ``xbuf2``: the summed attention output in bf16) and the part's norm sums
            (``ss``, their flag); the stream's update after the CTA's pooler job
            (``resflag``)
    passes  the router jobs (this rank's experts, R32_Q a CTA) and the pooler (256
            row tiles) GEMVs, K split in P_PARTS eighths: CTA b works eighth b %
            P_PARTS; the eighth's BLOCKS / P_PARTS CTAs share its work (a router job
            on some, then a contiguous range of pooler tiles), the tiles in groups of
            G held in two register slots (a slot's next group issued right after
            its WMMAs) -> ``lgx`` [part][token][expert] on every rank, ``pool``
            [part][token][row]
    route   S tasks on CTAs ROUTE0 + t: top-8 -> ids / scores
    xn      S tasks on CTAs XN0 + t: the pre-expert norm -> expert input
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    WAVE_OFFSETS,
    ballot,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    fp8_words_to_bf16_pk8,
    fresh,
    hw_exp2,
    hw_rsq,
    permlane_swap,
    popcount,
    rsrc,
    uniform,
    uniform64,
    wmma_bf16,
    wmma_row_sum,
    xred,
    xshfl,
)
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from sgl_amd_mono.common.plan import (
    BLOCKS,
    PAIR_BYTES,
    THREADS,
    WAVES,
    cdiv,
    pair_layout,
)
from sgl_amd_mono.common.sync import preg, shift
from sgl_amd_mono.muse_spark.gfx1250.config import (
    FP8R,
    WIDTHS,
    LAYERS,
    LAYER_SLOTS,
    EXPERTS,
    HEAD_DIM,
    HIDDEN,
    LOCAL_EXPERTS,
    LOCAL_KV_HEADS,
    LOG2E,
    MAX_TOKENS,
    MOE_HIDDEN,
    POST_EPS,
    Q_K,
    RMS_EPS,
    ROUTE_EPS,
    ROUTE_SCALE,
    ROUTER_MULT,
    TOP_K,
    TP,
)
from sgl_amd_mono.muse_spark.gfx1250.die import cta_die, og_copy
from sgl_amd_mono.muse_spark.gfx1250.device import (
    ROT,
    ATTNX_OROT,
    OROT_T,
    ATTN_COLS,
    ATTNX_OSR,
    ATTN_CM,
    CRFIX_OGR,
    ATTN_SLOTS,
    FANOUT,
    FLAG_STRIDE,
    K2_OGR,
    K2_XND,
    XND_COPIES,
    OG_COPY_BYTES,
    OG_GAP,
    OG_HINT,
    OG_ONCE,
    PF_LINE,
    PUSH_SET,
    acquire_loads,
    async_copy4,
    async_copy16,
    iprefetch,
    l2_prefetch,
    l2_prefetch_gvs,
    lds_addr,
    lds_dma_16,
    lds_load16,
    peer_order,
    poll_flags,
    rank_base,
    release_stores,
    stamp,
    wait_lds_dma,
    wave_rank,
    wstamp,
)
from sgl_amd_mono.muse_spark.gfx1250.layout import (
    GQA,
    TRACE_LAYERS,
    TRACE_SLOTS,
    XINS_W,
    token_tiles,
)
from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import (
    POOL_PARTS,
    XQW,
    XSW,
    lds_barrier,
)
from sgl_amd_mono.muse_spark.gfx1250.stages.mxfp4 import fp8_word, mx8_scale

# ---------------------------------------------------------------- K2 geometry
ROWS = 16  # weight rows a WMMA tile: the WMMA's M
TILE = 16  # tokens a WMMA B operand holds: a token tile
K_STEP = 32  # the bf16 WMMA's K
ACC = 8  # fp32 accumulator values a lane
RED_FLOATS = WAVES * WAVE * ACC  # one row tile's accumulators of every wave
O_TASKS = HIDDEN // ROWS  # 512 o_proj row groups
O_PER_CTA = cdiv(O_TASKS, BLOCKS)  # o tasks a CTA (the last ones past O_TASKS: dead)
P_PARTS = POOL_PARTS  # the router / pooler K split (eighths)
K_PER_PART = HIDDEN // P_PARTS  # 1024
# An o task's K (Q_K) runs as O_KH ring tiles of K_PER_PART each (1 at TP8, 2 at TP4): wave w takes the 64-K slice
# w of every piece, its accumulators running on over the pieces.
O_KH = Q_K // K_PER_PART
O_K_PER_WAVE = K_PER_PART // WAVES  # the o GEMV's K of a piece over the waves
O_STEPS = O_K_PER_WAVE // K_STEP  # WMMA steps a wave a piece
OG_THREADS = Q_K // 4  # a token's og threads, 4 o elements each: 256 at TP8, 512 at TP4
P_STEPS = K_PER_PART // WAVES // K_STEP  # WMMA steps a wave a (row tile, token tile)
R_PARTS = P_PARTS
P_TILES = MOE_HIDDEN // ROWS  # 256 pooler row tiles a K part
NJ = BLOCKS // P_PARTS  # CTAs a K part
G = 2 * cdiv(EXPERTS // ROWS, NJ)  # row tiles a pass group
A_PARTS_MAX = 8  # CTAs a token's attention boundary at most
A_PAIRS_MAX = HIDDEN // (
    2 * THREADS
)  # 8: a thread's column pairs with the whole row on one CTA
A_TASKS_MAX = MAX_TOKENS  # boundary tasks at most
AP0 = BLOCKS - A_TASKS_MAX  # the boundary tasks' CTAs: the last A_TASKS_MAX
# Role split when all A_PARTS_MAX * s boundary tasks fit in the 8 spare CTAs (s == 1):
# 88 o_proj CTAs (0..87, 88 * 6 = 528 >= 512: still O_PER_CTA = 6, zero extra rounds)
# and 8 pure boundary CTAs (88..95) that skip o_proj completely, preload alpha/beta/res,
# and poll own_attn with zero remote stores in flight (preserving a_parts = 8 and bit-exactness).
A_SPLIT_CTAS = 8
# (the carve-out only where it costs the o tasks no round: 288 or 96 CUs, not 256)
A_SPLIT_OK = cdiv(O_TASKS, BLOCKS - A_SPLIT_CTAS) == O_PER_CTA


def a_split(s: int) -> bool:
    return A_SPLIT_OK and s * A_PARTS_MAX <= A_SPLIT_CTAS


def o_ctas(s: int) -> int:
    return BLOCKS - A_SPLIT_CTAS if a_split(s) else BLOCKS


def ap0(s: int) -> int:
    return BLOCKS - A_SPLIT_CTAS if a_split(s) else AP0


# SGLANG_AMD_MONO_RSAG=1: the attention all-reduce as a reduce-scatter + all-gather. An o task's partial rows go
# to the rank owning their columns (HIDDEN / npes a rank) only; the owner's boundary threads sum the ranks'
# partials (rank order, one bf16 rounding: the one-stage sums) and push the reduced columns to every rank's
# ``ared``; every other boundary thread polls those. A quarter of the one-stage push bytes, one hop more.
RSAG = os.environ.get("SGLANG_AMD_MONO_RSAG", "0")
assert RSAG in ("0", "1", "auto"), RSAG
# auto: from this width on. Off by default: a layer bench with uniform routing gains from 8 rows on, a served
# batch of 8 loses.
RSAG_MIN = 8


def rsag(tokens: int) -> bool:
    return RSAG == "1" or (RSAG == "auto" and tokens >= RSAG_MIN)


# SGLANG_AMD_MONO_MUSE_RELFIRST=1 (A/B probe, RSAG builds only; read at import, not in a key: a cache dir an arm):
# the owner's boundary threads store and release their x halves before they issue the all-gather pushes. Without it
# the release before the ss put (``block_sum4(rel=True)``: s_wait_storecnt 0) waits for those remote pushes' acks,
# a round trip, while the other parts only wait one way for them. Bitwise: the same stores, another issue order.
RELFIRST = os.environ.get("SGLANG_AMD_MONO_MUSE_RELFIRST", "0") == "1"


def relfirst(tokens: int, npes: int) -> bool:
    return RELFIRST and rsag(tokens) and npes > 1


# SGLANG_AMD_MONO_MUSE_O_SENT=1 (opt-in, default 0; read at import, not in a key: a cache dir an arm; with the fold
# only under FOLD_FRONT): the attention all-reduce's pushes as sentinel words (``Mailbox.put_sent_bf``: a bf16 pair a 4 B word, no tag
# word), half the bytes of every form: the one-stage push (``attn``, both layouts), RSAG's reduce-scatter half
# (``attn``) and its all-gather half (``ared``). The regions keep their offsets; ``sym_init`` arms them (SENT words).
# The boundary thread that reads a word re-arms it (``poll_sent_words``) before its release ahead of the ss put; a
# rank's next push to the word comes after its next attention, which waits (through the xn task, K3 and the x of
# the step) for that ss put, so a word is pushed again only after its re-arm. Bitwise: the same bf16 values.
O_SENT = os.environ.get("SGLANG_AMD_MONO_MUSE_O_SENT", "0") == "1"
# SGLANG_AMD_MONO_MUSE_ATTNX_OSR=1 (ATTNX; opt-in, default 0; read at import, in LayerBuild's key and the symbol as
# osr): the o all-reduce's one-stage push as sentinel words (``put_sent_bf``: a bf16 pair a 4 B word, no tag word; a
# payload word equal to SENT goes out as SENT_NAN, ``sync.sent_word``: a NaN pair stays a NaN pair), half the bytes
# of the tagged pairs, in two layer-parity copies of ``attn``: copy (layer & 1) at word offset (layer & 1) osr_words
# (the region's pair count: two copies of 4 B words fill its bytes). The boundary thread polls its words without
# re-arming them and re-arms them after its ss put (``stage_a_part``), so the re-arm is off the o -> x path; its
# stream update's release (``stage_a_part_res``, before the res flag) covers the re-arm stores. The next push to a
# word is layer + 2's, which every rank sends after its own layer + 1 attention, which waits (res flag -> K3 -> the
# next K1's x -> k1_done, or the launch boundary) for that release: a word is pushed again only after its re-arm.
# Consecutive launches use the other copy, also across a step (LAYERS is even: layer LAYERS - 1, then layer 0) and
# across a harness pass (a pass ends with a synchronize). Bitwise: the same bf16 values, summed in rank order.
OSR = ATTNX_OSR  # (device.ATTNX_OSR)
assert not (OSR and O_SENT), "ATTNX_OSR is its own sentinel form: not with O_SENT (tep8_word defaults O_SENT to 1)"
# SGLANG_AMD_MONO_MUSE_ATTNX_OROT (device.ATTNX_OROT; in LayerBuild's key): an 8-row merged launch's one-stage
# CTA-major o round as sentinel words (``put_sent_bf``: a bf16 pair a 4 B word, no tag word; SENT_NAN for a payload
# equal to SENT) in slot (step % 3, layer) of ``attn_rot_s`` ([source][o CTA][token < OROT_T][slot][16 columns], the
# ``attn`` CTA-major order at OROT_T tokens). The boundary polls its words without re-arming them (``orot_specs``).
# OROT 3: the same thread re-arms them at the end of its launch (``layer.orot_tail``), after its last release, so no
# release waits for those stores. A slot is then armed again by the launch that wrote it: a skipped layer or step
# leaves its slots armed. The slot's next writer is a launch two step bumps later at least (the next use of
# step % 3), on the far side of the step's end (a plain kernel after the launch's completion, then the next step's
# cross-rank rounds). OROT 1 / 2 (screen only): each merged launch re-arms its layer's slot of the next step
# (``layer.orot_rearm``). Bitwise: the same bf16 values, summed in rank order.
assert not (ATTNX_OROT and (OSR or O_SENT)), "ATTNX_OROT: its own sentinel form (not with OSR / O_SENT)"


assert LAYER_SLOTS & (LAYER_SLOTS - 1) == 0, LAYER_SLOTS


def orot_slot_words(npes: int) -> int:
    """(ATTNX_OROT) the words of one (step % 3, layer) slot of ``attn_rot_s``."""
    return npes * OROT_T * ATTN_COLS // 2


def orot_at(src, tok, col, oc=BLOCKS):
    """(ATTNX_OROT) the element (a word holds two) of (source ``src``, token ``tok``, column ``col``) in a slot:
    ``attn_at``'s CTA-major order with OROT_T tokens."""
    task = col // ROWS
    return ((src * BLOCKS + task % oc) * OROT_T + tok) * (O_PER_CTA * ROWS) + (task // oc) * ROWS + col % ROWS


def orot_slot(tag, layer, npes: int, nxt: int = 0):
    """(ATTNX_OROT) the word offset of slot ((step + nxt) % 3, layer); the step from the launch's mailbox tag
    (``device.step_tag``: step LAYER_SLOTS + layer + 1)."""
    lay = fx.Int32(layer)
    step = (fx.Int32(tag) - lay - 1) >> (LAYER_SLOTS.bit_length() - 1)  # (LAYER_SLOTS a power of 2)
    return (((step + nxt) % 3) * LAYERS + lay) * orot_slot_words(npes)


def orot_specs(reg, tag, layer, W: int, S: int, t, e0):
    """(ATTNX_OROT) the boundary thread's words in this launch's slot of ``reg`` (``attn_rot_s``) for token ``t``, its
    columns e0 + 2 PW q .. (``stage_a_part``'s e0): its poll specs [q][source], PW words each. ``stage_a_part`` polls
    them; OROT 3's ``layer.orot_tail`` re-arms the same specs."""
    PAIRS = A_PAIRS_MAX // a_parts(S)
    PW = 2 if PAIRS % 2 == 0 else 1
    OC = o_ctas(S)
    rbase = orot_slot(tag, layer, W)
    return [(reg, rbase + orot_at(src, t, e0 + 2 * PW * q, OC) // 2, PW) for q in range(PAIRS // PW) for src in range(W)]


def orot_tail_specs(reg, tag, layer, W: int, S: int, t, part, tid):
    """(ATTNX_OROT 3) ``orot_specs`` of boundary CTA (token ``t``, part ``part``)'s thread ``tid``: ``stage_a_part``'s
    e0 from the same expression."""
    A_PARTS = a_parts(S)
    NC = 2 * (A_PAIRS_MAX // A_PARTS)
    return orot_specs(reg, tag, layer, W, S, t, part * (HIDDEN // A_PARTS) + tid * NC)
# SGLANG_AMD_MONO_MUSE_O_SELF=1 (opt-in, default 0; read at import, not in a key: a cache dir an arm; the CTA-major
# one-stage form only): the o all-reduce's own-rank partial through this GPU's L2 instead of its own (uncached) peer
# buffer. An o CTA's wave group whose destination is its own rank stores the rows as tagged pairs to the
# device-scope ``k2_oself`` region (``attn_at``'s source-0 layout: [o CTA][token][task slot][16 columns]) and
# nothing to the peer buffer; the boundary issues that poll first, polls the other ranks' rows in ``attn``
# (sources rank + 1 .. in that order), waits on its own, and sums the four in rank order (``o_poll_self``).
# Bitwise: the same values, the same order. The region is rewritten each launch under the launch's tag; a word's
# next store comes after its reader's poll, as with ``attn``.
O_SELF = os.environ.get("SGLANG_AMD_MONO_MUSE_O_SELF", "0") == "1"
assert not O_SELF or (not O_SENT and ATTN_CM and not (FANOUT & {"split", "msk"})), "O_SELF: tagged CTA-major, no split / msk"
assert not (ATTNX_OROT and O_SELF), "ATTNX_OROT: not with O_SELF"
# SGLANG_AMD_MONO_MUSE_K2_MASKW=1 (opt-in, default 0; read at import, not in a key: a cache dir an arm; for K3's
# mask-first plan, KS2 S3): the route task (``stage_route``, a merged launch's) puts, first after its top-8, token
# t's picks among this rank's LOCAL_EXPERTS experts (local expert e = pick - ``local_start``) as two tagged pairs
# of ``k2_idx`` (``Mailbox.put_words``: [payload, launch tag], device scope): pair MASKW0 + 2 t bit e of local
# experts 0 .. 31, pair MASKW0 + 2 t + 1 bit e - 32 of 32 .. 63. Both every step for every token, 0 for no local
# pick. ``k2_idx`` then holds IDX_COPIES copies IDX_COPY_BYTES apart, one a base die (copy d polled by die d's
# readers): the picks, the scores and the mask words, each put to both copies by the same lane. Copy 0 keeps
# today's offsets (K3's readers unchanged). Default 0: the same layout and IR.
MASKW = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_MASKW", "0") == "1"
assert not MASKW or LOCAL_EXPERTS <= 64, LOCAL_EXPERTS
MASKW0 = 2 * MAX_TOKENS * TOP_K  # (MASKW) token 0's mask pairs, past the picks' and the scores'
IDX_PAIRS = MASKW0 + (2 * MAX_TOKENS if MASKW else 0)  # a ``k2_idx`` copy's tagged pairs
IDX_COPIES = 2 if MASKW else 1
IDX_COPY_BYTES = IDX_PAIRS * PAIR_BYTES


def idx_copy(c, d: int):
    """``k2_idx``'s copy ``d`` (MASKW: a copy a base die); copy 0 is ``c["idx"]`` itself."""
    return c["idx"] if d == 0 else shift(c["idx"], fx.Int64(d * IDX_COPY_BYTES))


# SGLANG_AMD_MONO_MUSE_K2_OGREG=1 (opt-in, default 0; read at import, not in a key: a cache dir an arm; fold builds
# only, with OG_ONCE; for B1w-p's resident bulk CTAs): the WMMA B operands of the o tasks and of the fold's GEMVs go
# straight into VGPRs, never through ``xs``. A lane loads its own fragments: token min(l % 16, S - 1), K kh K_PER_PART
# + wave O_K_PER_WAVE + s K_STEP + 16 (l / 16) .. + 16 of each (piece kh, step s), the 8 og dwords ``stage_o`` read
# from ``xs``, from the og tagged pairs (``k2_og``; without og_tag from ``o`` at device scope after the flags). The
# stream terms' s rows (Ps's B operands) a lane computes itself from the stream (same products, same bf16 rounding),
# and Ra's og words (thread tid's 4 k a token) come from the same pairs. The fold's ``xs`` leaves LDS (32 KB at S = 8,
# 64 KB at S = 16); the ring keeps the LDS form's tile count. Same words, same WMMAs, same sums: bitwise.
OGREG = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_OGREG", "0") == "1"
assert not OGREG or OG_ONCE, "OGREG: OG_ONCE builds"
assert not CRFIX_OGR or OG_ONCE, "CRFIX_OGR: OG_ONCE builds"
# SGLANG_AMD_MONO_MUSE_K2_REDW=1 (opt-in, default 0; read at import; B1w-p's reduction in a consumed W_o slot): the
# o tasks' and the fold tiles' reduction sets wave-major in ``red``, [wave][set][lane][ACC] (wave w's set j at
# (w RED_SETS + j) WAVE ACC floats), not [set][wave][lane][ACC]: each wave's accumulators in a place of its own, read
# back with ``wmma_row_sum``'s wave stride. A body whose waves put theirs in their own consumed ring slices sets
# ``c["red_wave"]`` (floats between the waves' places; default RED_SETS WAVE ACC) and points ``red`` at wave 0's.
# Same sums in the same order: bitwise. Fold builds only (``redw``): another build's code stays the tree's.
REDW = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_REDW", "0") == "1"


def redw(c) -> bool:
    """(REDW) whether this build's reduction sets are wave-major: fold builds only."""
    return REDW and bool(c.get("fold", False))


def red_wave(c):
    """(REDW) floats between two waves' reduction places."""
    return c.get("red_wave", RED_SETS * WAVE * ACC)
# SGLANG_AMD_MONO_MUSE_O_TILE=1 (opt-in, default 0; read at import, not in a key: a cache dir an arm; S3's first step,
# the merged form with every CTA an o CTA): the o GEMV re-tiled as (row block, wave head pair). CTA bid takes head
# pair w = bid % WAVES (today's wave w's K slices: q heads w and WAVES + w, both pieces, in today's order) of the
# O_PER_CTA * WAVES row tiles of block bid // WAVES, O_PER_CTA a wave, and puts each (task, token, row)'s fp32
# accumulator as a tagged pair to the device-scope ``k2_opart`` [task][token][row][w]. Then, as today, CTA bid's own
# o tasks (bid + BLOCKS k) sum their WAVES partials in w order from 0 (``wmma_row_sum``'s order), round once to bf16
# and push. Bitwise: each accumulator is today's wave-w WMMA chain (same operands, same order), summed in the same
# order. A CTA needs only its head pair's og columns (S3 then merges those from the attention partials itself).
O_TILE = os.environ.get("SGLANG_AMD_MONO_MUSE_O_TILE", "0") == "1"


def osr_words(npes: int) -> int:
    """(ATTNX_OSR) words a layer-parity copy of ``attn``: the region's pair count (``ffn.k3_sym_layout``)."""
    return npes * MAX_TOKENS * ATTN_COLS // 2


def osr_par(c):
    """(ATTNX_OSR) this layer's copy of ``attn``: its word offset."""
    assert c.get("layer") is not None, "ATTNX_OSR: the K2 context's layer"
    return (fx.Int32(c["layer"]) & 1) * osr_words(c["W"])


def o_put(c, region, e, vs):
    """The o all-reduce's push of elements e .. e + len(vs) (e even) to ``region``: tagged bf16 pairs, or with
    ``O_SENT`` sentinel words (word e / 2 ..), or with ``ATTNX_OSR`` sentinel words in this layer's copy."""
    if const_expr(OSR):
        par = osr_par(c)
        for k0 in range_constexpr(0, len(vs), 8):
            c["put_sent_bf"](region, par + ((e + k0) >> 1), vs[k0 : k0 + 8])
        return
    if const_expr(O_SENT):
        for k0 in range_constexpr(0, len(vs), 8):
            c["put_sent_bf"](region, (e + k0) >> 1, vs[k0 : k0 + 8])
    else:
        c["put_bf"](region, e, vs)


def o_poll(c, specs, batch):
    """The o all-reduce's poll of [(region, pair index, n pairs)]: the value words, n a spec (``Mailbox.poll``),
    or with ``O_SENT`` the sentinel words at the same indices, re-armed (``poll_sent_words``, ``batch`` specs a
    batch)."""
    if const_expr(OSR):
        # (ATTNX_OSR) this layer's copy, not re-armed here (``osr_rearm`` after the ss put)
        par = osr_par(c)
        sh = [(a_, par + i_, n_) for a_, i_, n_ in specs]
        out = []
        for b0 in range_constexpr(0, len(sh), batch):
            out += c["poll_sent_words"](sh[b0 : b0 + batch], rearm=False, limit=batch)
        return out
    if const_expr(not O_SENT):
        return c["poll"](specs, batch=batch)
    out = []
    for b0 in range_constexpr(0, len(specs), batch):
        out += c["poll_sent_words"](specs[b0 : b0 + batch], limit=batch)
    return out


def osr_rearm(c, specs):
    """(ATTNX_OSR) SENT back into the words ``o_poll`` read for ``specs`` (this layer's copy). Plain Python, outside
    the traced body (the mailbox's method)."""
    par = osr_par(c)
    c["mb"].rearm_sent_words([(a_, par + i_, n_) for a_, i_, n_ in specs])


def o_poll_self(c, t, e0, NQ, PW):
    """(O_SELF) ``stage_a_part``'s poll of token ``t``'s columns e0 + 2 PW q .. (q < NQ): the own rank's rows from
    ``k2_oself`` (its loads issued first, waited on last), the other ranks' from ``attn`` (sources rank + 1 .. in
    that order); returned as the one-region poll returns them, [q][source] in rank order."""
    S, W, rk = c["S"], c["W"], c["rank"]
    OC = o_ctas(S)
    srcs = [(rk + (1 + k)) & (W - 1) for k in range(W - 1)]
    sspecs = [(c["oself"], attn_at(0, t, e0 + 2 * PW * q, OC) // 2, PW) for q in range(NQ)]
    rspecs = [(c["own_attn"], attn_at(srcs[k], t, e0 + 2 * PW * q, OC) // 2, PW) for q in range(NQ) for k in range(W - 1)]  # fmt: skip
    first = c["mb_self"].poll_issue(sspecs)
    rws = c["poll"](rspecs, batch=min(16, max(8, NQ * (W - 1))))
    sws = c["mb_self"].poll_wait(sspecs, first)
    ws = []
    for q in range_constexpr(NQ):
        for src in range_constexpr(W):
            pick = sws[q]
            for k in range_constexpr(W - 1):
                hit = srcs[k] == src
                pick = [hit.select(rws[q * (W - 1) + k][e], pick[e]) for e in range(PW)]
            ws.append(pick)
    return ws


# With pshard the pooler's K-eighth partials stay on their rank (``pool``, device scope, fp32); each pred task sums
# its token's rows of this rank's slice over the eighths (part order, fp32) and pushes those fp32 sums to every
# rank's ``poolr``; the xn task reads the whole row from there and rounds it once, as the model does.
# the boundary CTAs' pred task before (1) or after (0) their stream update (K3 waits for the update's flags)
PRED_FIRST = os.environ.get("SGLANG_AMD_MONO_PRED_FIRST", "1") == "1"
XN0 = 0  # the xn tasks' CTAs (0 .. S)
# SGLANG_AMD_MONO_ROUTE_SPLIT (1 / 0; default auto: at <= ROUTE_SPLIT_MAX rows; the fp32 form): a route task's
# waves 0 .. R_PARTS poll a K part's partial logits each (4 pairs a lane a round trip) and hand them to wave 0
# through LDS (``rdump``, free once the router jobs are done). Wave 0 polling every part itself takes 32 loads a
# lane a round trip: the logits were seen that much later than they landed.
ROUTE_SPLIT = os.environ.get("SGLANG_AMD_MONO_ROUTE_SPLIT", "auto")
assert ROUTE_SPLIT in ("0", "1", "auto"), ROUTE_SPLIT
# auto: up to this width (with ffn.PLAN_OVL it gains at 2 and 4 rows served, nothing at 1 and loses at 8). The
# 32-spec poll takes a build to 256 VGPRs (no scratch at 8 rows; beside RSAG it spills).
ROUTE_SPLIT_MAX = 4


def route_split(tokens: int) -> bool:
    return ROUTE_SPLIT == "1" or (ROUTE_SPLIT == "auto" and tokens <= ROUTE_SPLIT_MAX)


# SGLANG_AMD_MONO_O_CHUNK: o tasks a reduction round at most (default 4; 6: a CTA's o tasks in one round, every
# tile's weights in before the first push)
O_CHUNK = int(os.environ.get("SGLANG_AMD_MONO_O_CHUNK", "4"))
RED_SETS = max(G, 4, O_CHUNK)  # LDS reduction row sets
# ``device.PUSH_SET`` ("o"): the o tasks' pushes go out from every wave of the CTA, a wave to one rank (its
# resource stays in SGPRs), 16 B a lane. A wave's remote stores leave one after the other, and its later
# loads wait behind them: the first form (a thread stores its pair to the 8 ranks in
# turn) queues 48 stores on each of two waves; this form queues 3 a wave. "pred": the same for the pooled slices.
PUSH_ALL = "o" in PUSH_SET


def bsplit(c) -> bool:
    """FANOUT "split" at this build: the one-stage o all-reduce from every wave (PUSH_ALL), a boundary of A_PARTS > 1
    parts on CTAs that also take o tasks (not ``a_split``), not the fold, and a thread's specs for two threads'
    columns one poll batch (<= 16). Then the o pushes leave from waves 0 .. WAVES / 2 and the boundary runs on the
    other half (``stage_a_part_split``)."""
    S, W = c["S"], c["W"]
    if "split" not in FANOUT or S == 1 or a_split(S) or rsag(S) or not PUSH_ALL or c.get("fold", False):
        return False
    pairs = A_PAIRS_MAX // a_parts(S)
    pw = 2 if pairs % 2 == 0 else 1
    return a_parts(S) > 1 and 2 * (pairs // pw) * W <= 16
# the weight ring: every GEMV tile is 16 rows x 1024 K (o_proj: Q_K; router / pooler: a K
# eighth); wave w streams its 64-K slice of the tile's rows (128 B a row) into its own LDS
# ring by async copies (eight lanes a row: contiguous reads), RING tiles ahead of its WMMAs
RING = int(
    os.environ.get("SGLANG_AMD_MONO_K2_RING", "4")
)  # a wave's tiles in LDS at once (6 fits up to 16 rows)
SLICE_BYTES = K_PER_PART // WAVES * 2  # a wave's bytes of a tile row
CHUNKS = SLICE_BYTES // 16
RTILE_BYTES = ROWS * SLICE_BYTES  # a wave's share of a tile
COPIES = RTILE_BYTES // (WAVE * 16)  # async copies a lane a tile
RING_FLOATS = WAVES * RING * RTILE_BYTES // 4
assert Q_K % K_PER_PART == 0 and CHUNKS == 8 and COPIES * WAVE * 16 == RTILE_BYTES
# W8A16 pooler ring: one byte a weight, so the same LDS ring holds twice the tiles (RING8) and a CTA's whole
# pooler job (8 tiles at TP 8) is in flight before the norm sums' wait.
SLICE8 = K_PER_PART // WAVES
CHUNKS8 = SLICE8 // 16
RTILE8 = ROWS * SLICE8
COPIES8 = RTILE8 // (WAVE * 16)
RING8 = RING * RTILE_BYTES // RTILE8
assert CHUNKS8 == 4 and COPIES8 * WAVE * 16 == RTILE8 and RING8 * RTILE8 == RING * RTILE_BYTES
# The K part CTAs of a row group run on one die (``fp8_part_j``), so the xn task on each die polls only its own
# die's partials and takes the other half from its token's xn copy on the other die (``K2_XND``).
FP8_DIE_ROWS = MOE_HIDDEN // 2  # pooled rows a die's K part CTAs produce


# The W8A16 pooler needs the per-die xn copy and a constant role rotation (``fp8_part_j``), at most 16 rows.
assert not FP8R or (K2_XND and ROT in tuple("01234567") and max(WIDTHS) <= 16), (
    "SGLANG_AMD_MONO_MUSE_FP8R: SGLANG_AMD_MONO_MUSE_K2_XND=1, a constant SGLANG_AMD_MONO_MUSE_ROT, widths up to 16"
)


def fp8_part_j(bid):
    """The (K part, row group) of role ``bid``: row groups 16 d .. 16 d + 15 have all their K parts on die d."""
    x = (bid - fx.Int32(int(ROT))) & 7
    k = (bid >> 3) * 4 + (x & 3)
    return k & (P_PARTS - 1), (x >> 2) * (NJ // 2) + (k >> 3)


# A CU's poll waits until the CU's earlier requests have issued, so a boundary CTA issues as little as possible
# before its norm sums' wait: no router prefetch, a packed router copy (``router_pk``), its pooler tiles at K2's
# entry (``bear_issue``) or prefetched by two other CTAs of its XCD (``bnd_pf8``). Only issue times change.

# x reaches the pooler CTAs as tagged pairs (``xta`` / ``xtv`` in ``k2_xbuf`` / ``k2_xbuf2``), so the boundary part
# needs no release before its norm sums' put and the pooler CTAs poll x before their norm sums' wait.


assert not O_TILE or (
    ATTN_CM and PUSH_ALL and O_TASKS == BLOCKS * O_PER_CTA and BLOCKS % WAVES == 0 and O_PER_CTA * O_KH <= RING
), "O_TILE: the CTA-major all-waves push, every CTA an o CTA, a wave's row tiles all in its ring"
# The router: no weight copies and the model's own numerics. It reads the model's fp32 weight ([HIDDEN][EXPERTS],
# a k row 1 KB) and x in fp32, and each rank computes only its own experts'
# logits (the rank's slice ``local_start`` .. + R32_LOCAL, 128 B of a k row), which it pushes to every rank's
# ``lgx`` [K part][token][expert]: an eighth of the multiply-adds a rank, the route task reads the eight owners'
# partials as it read the local ones. A K part's first R32_JOBS CTAs take R32_Q experts each (one 16 B load a k
# row); a thread holds its two k rows' weights in registers and multiplies them into every token's x32. x itself is
# made exactly as the model makes it (``stage_x32``: nb = bf16(v rstd), stream' = alpha st + beta nb, x32 = stream'
# rstd2 pre_w in fp32, one bf16 rounding for the pooler's operand) from the boundary's ``xbuf`` (alpha st, fp32)
# and ``xbuf2`` (v, bf16). With K2Build.rlocal, every rank computes every expert's partial logits (rlocal router
# CTAs a K part, the same sums in the same order) into its own ``k2_lgl``: the route waits on a device-scope hand-off
# instead of the cross-GPU one, for 4x the router's weight reads (8 MiB fp32 a rank).
R32_JOBS = 8  # router CTAs a K part
R32_Q = 4  # experts a router CTA
# SGLANG_AMD_MONO_ROUTER_PURE=1 (default): a K part's router CTAs are, where the step is narrow enough, CTAs with no
# xn / route / boundary task. A wave's later loads wait behind its remote stores, so a CTA that pushes its logits
# and then polls (the xn rows, the logits, the pred task's partials) polls late, which delays the experts' start.
ROUTER_PURE = os.environ.get("SGLANG_AMD_MONO_ROUTER_PURE", "1") == "1"


def router_js(tokens: int, rl: int = 0) -> list:
    """The indices j (CTA part + P_PARTS j) of a K part's router CTAs at ``tokens`` rows, job order: R32_JOBS, or
    ``rl`` (K2Build.rlocal) when every rank computes every expert's logits."""
    n = rl or R32_JOBS
    first = list(range(n))
    if not ROUTER_PURE or n == NJ:
        return first
    # preference: no task at all, then the xn / route CTAs (their polls wait for a cross-GPU hop anyway), last the
    # boundary CTAs (their pred task polls this GPU's partials right away)
    poll_js = {b // P_PARTS for b in range(XN0, XN0 + 2 * tokens)}
    bnd_js = {
        b // P_PARTS for b in range(ap0(tokens), ap0(tokens) + a_parts(tokens) * tokens)
    }
    order = sorted(
        range(NJ), key=lambda j: (2 if j in bnd_js else (1 if j in poll_js else 0), j)
    )
    return sorted(order[:n])


def router_slot(c, j):
    """CTA index ``j``'s router job (0 .. R32_JOBS - 1) at this build's rows, or -1 (traced)."""
    q = fx.Int32(-1)
    for idx, jj in enumerate(router_js(c["S"], c["rl"])):
        q = (j == jj).select(fx.Int32(idx), q)
    return q


R32_LOCAL = R32_JOBS * R32_Q  # experts a rank's slice
RD_TOK = 8  # tokens ``rdump`` holds at once (every thread's R32_Q sums a token)
XS_PITCH = (
    K_PER_PART // 2 + 4
)  # floats a token's staged x row (bf16 pairs) in ``xs``: a 16 B skew spreads the tokens' banks
# the og rows (the o GEMV's B rows, Q_K / 2 floats a token) start at ``xs`` too; past TP8 (Q_K > K_PER_PART) they
# run on into ``rdump`` (dead in the o stage), which that build's LDS keeps in the ``xs`` field (``k2_rdump``)
OG_SPILL = Q_K > K_PER_PART
OG_SKEW = 4  # (K2Build.og_skew) floats past Q_K / 2 a token's og row in ``xs``: a 16 B bank skew a token


def og_pitch(c) -> int:
    """Floats a token's og row in ``xs``: Q_K / 2 (every token's row on one bank), or skewed by ``OG_SKEW``."""
    return Q_K // 2 + (OG_SKEW if c["og_skew"] else 0)
assert (
    R32_JOBS <= NJ
    and EXPERTS % R32_LOCAL == 0
    and K_PER_PART == 2 * THREADS
    and R32_Q == 4
)
assert WAVE == 32 and BLOCKS % P_PARTS == 0 and NJ >= 1, (WAVE, BLOCKS)
assert (
    O_K_PER_WAVE % K_STEP == 0 and P_STEPS >= 1 and K_PER_PART % (WAVES * K_STEP) == 0
)
assert (
    EXPERTS == 8 * WAVE and TOP_K == 8
)  # a lane holds 8 routing keys; the picks on one wave
assert HIDDEN == 16 * THREADS and MOE_HIDDEN == 8 * THREADS and Q_K % (2 * THREADS) == 0
assert MAX_TOKENS % TILE == 0 and OG_THREADS <= THREADS and AP0 > 0


def route0(s: int) -> int:
    """The route tasks' first CTA (past the xn tasks, before the boundary CTAs)."""
    assert 2 * s <= ap0(s), f"K2 at {s} rows needs more than the {BLOCKS} resident CTAs"
    return XN0 + s


def xnd_span(s: int) -> int:
    """(K2_XND) the second xn copies' block span: the rows rounded up to whole XCD rounds (8 or 16)."""
    return 8 * cdiv(s, 8)


def xnd_base(s: int) -> int:
    """(K2_XND) the second xn copies' first block: past the route tasks, on an XCD-round boundary (16 at 8 rows)."""
    b = 8 * cdiv(route0(s) + s, 8)
    assert XN0 == 0 and b + xnd_span(s) <= ap0(s), (s, b)
    return b


def xnd_block(s: int, t: int) -> int:
    """(K2_XND) token t's second xn CTA: XCD (t + 4 + c) & 7 against the first copy's (t + c) & 7, so the two copies
    sit on the two dies whatever the launch's rotation c (plain dispatch)."""
    return xnd_base(s) + ((t + 4) % xnd_span(s))


def a_parts(s: int) -> int:
    """CTAs a token's attention boundary at width ``s``: the largest power of two
    (at most A_PARTS_MAX) whose tasks fit the A_TASKS_MAX boundary CTAs."""
    p = A_PARTS_MAX
    while p > 1 and p * s > A_TASKS_MAX:
        p //= 2
    assert p * s <= A_TASKS_MAX and A_PAIRS_MAX % p == 0, (s, p)
    return p


def pool_split(
    j: int, p_tiles: int = P_TILES, tokens: int = MAX_TOKENS, rl: int = 0, skip: frozenset = frozenset(),
    pf: bool = False, heavy: frozenset = frozenset(), hw: int = 0,
) -> tuple:
    """K part CTA j's (router jobs, first pooler tile, pooler tiles) of a pooler of
    ``p_tiles`` row tiles: a router job is worth about two row tiles (with ``rl``, one
    a slice), the pooler tiles spread so every CTA of the part works about as many row tiles.
    ``skip`` (K2Build.bfree: the boundary CTAs' j): no router job, no pooler tile. ``pf`` (K2Build.pfirst: the
    router job after the pooler groups): a router job counts as one 2-tile group whatever its slices, so the
    router CTAs take one group fewer and the pooler's longest job stays at the plain build's. ``heavy`` / ``hw``
    (K2_BLITE: the boundary CTAs' j): each of those j already carries ``hw`` row tiles' worth of load."""
    js = router_js(tokens, rl)
    assert not skip & set(js), (skip, js)
    assert not (skip and heavy), (skip, heavy)
    nr = [(1 if i in js else 0) for i in range(NJ)]
    hv = [(hw if i in heavy else 0) for i in range(NJ)]
    rw = 2 if (rl and pf) else (EXPERTS // (rl * R32_Q) if rl else 2)  # row tiles a router job is worth
    if not skip:
        total = p_tiles + sum(rw * nr[k] + hv[k] for k in range(NJ))
        cnt = [0] * NJ
        left = p_tiles
        for i in range(NJ):
            share = -(-(total - sum(rw * nr[k] + hv[k] + cnt[k] for k in range(i))) // (NJ - i))
            cnt[i] = max(0, min(left, share - rw * nr[i] - hv[i]))
            left -= cnt[i]
        cnt[NJ - 1] += left
    else:
        live = [i for i in range(NJ) if i not in skip]
        total = p_tiles + rw * sum(nr)
        cnt = [0] * NJ
        left = p_tiles
        for n, i in enumerate(live):
            share = -(-(total - sum(rw * nr[k] + cnt[k] for k in live[:n])) // (len(live) - n))
            cnt[i] = max(0, min(left, share - rw * nr[i]))
            left -= cnt[i]
        cnt[live[-1]] += left
    starts = [sum(cnt[:i]) for i in range(NJ)]
    return nr[j], starts[j], cnt[j]


def bnd_js(s: int) -> frozenset:
    """(K2Build.bfree) the K-part CTA indices j of the boundary CTAs at width ``s``: the same j in every part (the
    boundary's first CTA and its count multiples of P_PARTS)."""
    b0, nb = ap0(s), a_parts(s) * s
    assert b0 % P_PARTS == 0 and nb % P_PARTS == 0, (s, b0, nb)
    return frozenset(range(b0 // P_PARTS, (b0 + nb) // P_PARTS))


def pool_skip(c) -> frozenset:
    """The j without a router / pooler job: the boundary CTAs' with ``bfree``, else none."""
    return bnd_js(c["S"]) if c.get("bfree", False) else frozenset()


# SGLANG_AMD_MONO_MUSE_K2_BLITE (TP8X R1; default 0; read at import, not in a key: a cache dir an arm): in
# ``pool_split`` the boundary CTAs' j (``bnd_js``) carry this many row tiles' worth of extra load, so their pooler jobs
# shrink and the other CTAs' jobs grow. A boundary CTA polls the o exchange first and issues its pooler copies only
# after its part (poll first), so its whole job streams after the round, while the other CTAs' jobs stream during it
# (their ring tiles; with K2_PFT also their later tiles into GL2). The CTA that computes a row tile moves; each
# tile's sums and its ``pool`` words do not, so this is bitwise. Not with bfree (those j have no job) or the fold.
K2_BLITE = int(os.environ.get("SGLANG_AMD_MONO_MUSE_K2_BLITE", "0"))
assert 0 <= K2_BLITE <= 16, K2_BLITE
# SGLANG_AMD_MONO_MUSE_K2_PFT (TP8X R1; default 0; read at import): a CTA that is not a boundary CTA prefetches its
# pooler job's tiles past the ring (``pass_descs`` RING ..) into GL2 right before the norm sums' wait (after the
# ring's copies and the router weights' loads). That wait is a poll, and prefetches hold back a CU's later polls by
# about bytes / ~100 GB/s. These CTAs' wait spans the o exchange (>= 3.4 us at TEP8), so the tail streams under it,
# and after the wait the ring's refills read GL2. Only issue times move, so this is bitwise.
K2_PFT = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_PFT", "0") == "1"
# SGLANG_AMD_MONO_MUSE_SS1W (MONO-A M-dev D3; default 0; read at import, not in a key: a cache dir an arm): the
# boundary parts' sums of squares are polled by one wave a CTA, not by every thread: in ``stage_a_part_res`` (S >= 4)
# wave 0 polls the token's A_PARTS sums and puts rstd in ``misc`` (the S == 1 slot) for the CTA; in ``wait_x``
# (NP == 2 WAVE) each lane of wave 0 polls two (token, part)s. The same words, sums and order: bitwise. Today every
# thread of the 8 CTAs of a token polls the same 128 B line at device scope (64 x 16 waves on 8 lines).
SS1W = os.environ.get("SGLANG_AMD_MONO_MUSE_SS1W", "0") == "1"


def pool_heavy(c) -> tuple:
    """(K2_BLITE) ``pool_split``'s (heavy, hw): the boundary CTAs' j and K2_BLITE, or none."""
    if not K2_BLITE or c.get("bfree", False) or c.get("fold", False) or a_split(c["S"]):
        return frozenset(), 0
    return bnd_js(c["S"]), K2_BLITE


def k2_scratch_layout() -> dict:
    """K2's scratch regions, name -> (byte offset, bytes), sized for MAX_TOKENS: the
    boundary parts' norm sums (the flags of their x halves), the router parts'
    partial logits (fp32), the pooled rows (bf16 pairs), x as plain bf16 words in
    two halves (``k2_xbuf``, ``k2_xbuf2``, bytes given as pairs), the next K1's first
    half (deferred), the expert input's MX FP8 blocks (``k2_xinq``: K3's staged-column
    layout, XQW code words then XSW scale words a token), a flag a boundary part once
    its stream columns are out, and the merged launch's hand-off flags."""
    return pair_layout(
        [
            ("k2_og", MAX_TOKENS * Q_K // 2 * K2_OGR),  # (device.K2_OGR: nrep copies)
            ("k2_xflag", MAX_TOKENS),
            ("k2_ss", 4 * MAX_TOKENS * A_PARTS_MAX),
            (
                "k2_pool",
                P_PARTS * MAX_TOKENS * MOE_HIDDEN,
            ),  # fp32 partials, a value a pair
            ("k2_xbuf", MAX_TOKENS * HIDDEN * 4 // PAIR_BYTES),
            ("k2_xbuf2", MAX_TOKENS * HIDDEN * 2 // PAIR_BYTES),
            ("k2_c1", MAX_TOKENS * HIDDEN * 2 // PAIR_BYTES),
            ("k2_xinq", MAX_TOKENS * (XQW + XSW) * 4 // PAIR_BYTES * XND_COPIES),  # (K2_XND: a copy a die)
            ("k2_resflag", MAX_TOKENS * A_PARTS_MAX * FLAG_STRIDE),
            ("k2_rflag", MAX_TOKENS * FLAG_STRIDE),
            # the picks again, tagged, then the scores, tagged (K3's plan and fin tasks poll them)
            ("k2_idx", IDX_COPIES * IDX_PAIRS),  # (MASKW: the mask pairs, then a copy a die)
            ("k2_xinflag", MAX_TOKENS * FLAG_STRIDE * XND_COPIES),  # (K2_XND: a copy a die)
            ("k2_oflag", MAX_TOKENS * LOCAL_KV_HEADS * 4 * FLAG_STRIDE),
            ("k2_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS),
            # K2Build.rlocal: this rank's partial logits of every expert [part][token][expert], tagged
            ("k2_lgl", R_PARTS * MAX_TOKENS * EXPERTS),
        ]
        # (O_SELF) this rank's partial o rows, tagged bf16 pairs in ``attn_at``'s source-0 layout
        + ([("k2_oself", MAX_TOKENS * BLOCKS * O_PER_CTA * ROWS // 2)] if O_SELF else [])
        # (O_TILE) every (o task, token, row)'s WAVES head-pair partials, fp32 tagged, [task][token][row][w]
        + ([("k2_opart", O_TASKS * MAX_TOKENS * ROWS * WAVES)] if O_TILE else [])
        # (FOLD_FRONT) every (token, part)'s FS_W partial sums, tagged (the token's parts read them all), then a flag
        # a (token, part) once its expert-input columns are out (the token's part 0 reads them)
        + ([("k2_fss", FS_W * MAX_TOKENS * A_PARTS_MAX), ("k2_xcf", MAX_TOKENS * A_PARTS_MAX * FLAG_STRIDE)] if FOLD_FRONT else [])
        # (FP8R) each die's half of the pooled rows for the xn copies, bf16 pairs [token][die][FP8_DIE_ROWS / 2]
        + ([("k2_xch", MAX_TOKENS * MOE_HIDDEN // 2)] if FP8R else []),
        align=256,
    )


def sym_layout(npes: int) -> dict:
    """A rank's peer-symmetric buffer (one layout for the layer: K3's): K2 pushes
    ``attn``, K3 ``ffn`` and ``unp``. The guard's peer flags follow at
    ``sym_bytes(npes)``."""
    from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_sym_layout

    return k3_sym_layout(npes)


def sym_bytes(npes: int) -> int:
    """The guard flags' offset in the peer buffer (``ffn.k3_sym_flags``: the non-fold regions' end)."""
    from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import k3_sym_flags

    return k3_sym_flags(npes)


def sym_init(peer_bytes, npes: int) -> None:
    """A fresh (zeroed) peer buffer: its sentinel regions (``*_s``) armed (``sync.arm_sent_regions``)."""
    from sgl_amd_mono.common.sync import arm_sent_regions

    lay = sym_layout(npes)
    arm_sent_regions(peer_bytes, lay)
    if O_SENT or OSR:  # the o all-reduce's regions hold sentinel words (ATTNX_OSR: both copies of ``attn``)
        for r in ("attn", "ared"):
            off, nb = lay[r]
            peer_bytes[off : off + nb].fill_(0xFF)


def k2_xs_floats(tokens: int) -> int:
    """The ``xs`` LDS region: every token's og row (the o GEMV's B rows; ``OG_SPILL``: on into ``rdump``), then
    every token's x over the CTA's K eighth as bf16 pairs (``stage_x32``)."""
    return tokens * XS_PITCH


def k2_rdump_floats(tokens: int) -> int:
    """The ``rdump`` LDS region: every thread's R32_Q partial logits of up to RD_TOK tokens."""
    return min(tokens, RD_TOK) * THREADS * R32_Q


def k2_rdump(lds, tokens: int):
    """``rdump``'s LDS pointer in ``k2_lds(tokens)``'s view ``lds``."""
    if OG_SPILL:
        return lds.xs.ptr + k2_xs_floats(tokens)
    return lds.rdump.ptr


def attn_at(src, tok, col, oc=BLOCKS):
    """The dword (a value; a bf16 pair and its tag take two) of column ``col`` of (source rank ``src``, token
    ``tok``)'s partial o row in ``attn``: [source][token][column], or CTA-major (``device.ATTN_CM``:
    [source][o CTA][token][task slot][16 columns], o task k on CTA k % oc, slot k / oc)."""
    if not ATTN_CM:
        return (src * MAX_TOKENS + tok) * HIDDEN + col
    task = col // ROWS
    return (
        ((src * BLOCKS + task % oc) * MAX_TOKENS + tok) * (O_PER_CTA * ROWS)
        + (task // oc) * ROWS
        + col % ROWS
    )


def o_chunk(tokens: int) -> int:
    """o tasks a reduction round (their rows for every token fit ``misc``)."""
    return max(1, min(O_PER_CTA, RED_SETS, O_CHUNK, MAX_TOKENS // tokens))


def fold_xs_floats(tokens: int, lds_form: bool = False) -> int:
    """(K2Build.fold) the ``xs`` LDS region: every token's og row (skewed pitch), first the stream terms' s rows
    (OGREG: none, a placeholder; ``lds_form``: the LDS form's size regardless: a K2 launch of its own, which stages
    the og rows itself)."""
    if OGREG and not lds_form:
        return 4
    return (tokens * (Q_K // 2 + OG_SKEW) + 3) // 4 * 4


# (K2Build.fold) K2's LDS at most: the launch's other LDS symbols fit past it in the CU's 320 KB
FOLD_LDS_MAX = 312 * 1024


def fold_lds_fixed(tokens: int, lds_form: bool = False) -> int:
    """(K2Build.fold) LDS bytes past the ring: ``xs``, the reduction sets, ``misc``, ``sig``, ``aw`` (A_r's row)."""
    return 4 * (fold_xs_floats(tokens, lds_form) + RED_SETS * RED_FLOATS + ROWS * MAX_TOKENS + EXPERTS + Q_K)


def fold_ring(tokens: int) -> int:
    """(K2Build.fold) a wave's ring tiles: as many of the CTA's 2 + 2 O_PER_CTA + 2 tiles (Ps, the o tasks', Pa) as
    the fold's LDS holds (no router dump, no x rows), so Pa's tiles stream in during the og wait as well. (OGREG: the
    LDS form's count, so the copy schedule stays the LDS form's.)"""
    n = (FOLD_LDS_MAX - fold_lds_fixed(tokens, lds_form=True)) // (WAVES * RTILE_BYTES)
    return min(n, O_KH * (2 + O_PER_CTA))


def k2_lds_bytes(tokens: int, fold: bool = False, og_once: bool = True) -> int:
    if fold:
        return fold_lds_fixed(tokens, not og_once) + WAVES * fold_ring(tokens) * RTILE_BYTES
    return 4 * (
        k2_xs_floats(tokens)
        + RED_SETS * RED_FLOATS
        + ROWS * MAX_TOKENS
        + EXPERTS
        + RING_FLOATS
        + k2_rdump_floats(tokens)
    )


def k2_lds(tokens: int, fold: bool = False, og_once: bool = True):
    """K2's LDS for a step of ``tokens`` rows: the o GEMV's B rows, the reduction
    row sets, a task's output rows for every token / the tokens' scalars, a token's
    sigmoids (``fold``: the fold's layout, ``fold_ring``'s ring; ``og_once`` off: a K2 launch that stages the og
    rows itself, OGREG's placeholder ``xs`` not taken)."""
    if fold:
        assert fold_ring(tokens) >= RING, tokens

        @fx.struct
        class LdsFold:
            xs: fx.Array[fx.Float32, fold_xs_floats(tokens, not og_once), 16]
            red: fx.Array[fx.Float32, RED_SETS * RED_FLOATS, 16]
            misc: fx.Array[fx.Float32, ROWS * MAX_TOKENS, 16]
            sig: fx.Array[fx.Float32, EXPERTS, 16]
            aw: fx.Array[fx.Float32, Q_K, 16]
            ring: fx.Array[fx.Float32, WAVES * fold_ring(tokens) * RTILE_BYTES // 4, 16]

        return LdsFold

    if OG_SPILL:
        # the og rows run on past ``xs`` into ``rdump``: one field holds both (``k2_rdump``: where ``rdump``
        # starts), so every og row address stays inside its field
        assert tokens * (Q_K // 2 + OG_SKEW) <= k2_xs_floats(tokens) + k2_rdump_floats(tokens), tokens
        assert k2_xs_floats(tokens) % 4 == 0

        @fx.struct
        class LdsSpill:
            xs: fx.Array[fx.Float32, k2_xs_floats(tokens) + k2_rdump_floats(tokens), 16]
            red: fx.Array[fx.Float32, RED_SETS * RED_FLOATS, 16]
            misc: fx.Array[fx.Float32, ROWS * MAX_TOKENS, 16]
            sig: fx.Array[fx.Float32, EXPERTS, 16]
            ring: fx.Array[fx.Float32, RING_FLOATS, 16]

        return LdsSpill

    @fx.struct
    class Lds:
        xs: fx.Array[fx.Float32, k2_xs_floats(tokens), 16]
        red: fx.Array[fx.Float32, RED_SETS * RED_FLOATS, 16]
        misc: fx.Array[fx.Float32, ROWS * MAX_TOKENS, 16]
        sig: fx.Array[fx.Float32, EXPERTS, 16]
        ring: fx.Array[fx.Float32, RING_FLOATS, 16]
        rdump: fx.Array[fx.Float32, k2_rdump_floats(tokens), 16]

    return Lds


# ---------------------------------------------------------------- device helpers
def sigmoid(z):
    """Triton's ``tl.sigmoid``: 1 / (1 + exp2(-z log2(e)))."""
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))


def _cs(x, y):
    """A compare-exchange, descending."""
    return fx.max(x, y), fx.min(x, y)


def _sort8_bitonic(v):
    """A bitonic list of 8 keys sorted descending (three compare-exchange levels)."""
    v = list(v)
    for st in (4, 2, 1):
        for i in range(8):
            if i & st == 0:
                v[i], v[i + st] = _cs(v[i], v[i + st])
    return v


def _sort4(k):
    a, b = _cs(k[0], k[1])
    c, d = _cs(k[2], k[3])
    a, c = _cs(a, c)
    b, d = _cs(b, d)
    b, c = _cs(b, c)
    return [a, b, c, d]


def top8_sorted(keys):
    """The wave's 8 largest of its 8 keys a lane (distinct), descending, on every
    lane: each lane sorts its 8 (two sorted 4s, a bitonic merge), then five butterfly
    steps (xor 1 .. 16) each keep the top 8 of its list and its partner's (a bitonic
    merge of two descending lists: the same set on both lanes)."""
    assert len(keys) == 8 and TOP_K == 8
    lo4, hi4 = _sort4(keys[:4]), _sort4(keys[4:])
    top = _sort8_bitonic(lo4 + hi4[::-1])
    for off in (1, 2, 4, 8, 16):
        if off >= 16:
            pairs = [
                permlane_swap(off, v, v) for v in top
            ]  # (the lower lane's, the upper lane's)
            lo, hi = [p[0] for p in pairs], [p[1] for p in pairs]
        else:
            lo, hi = top, [_xshfl_rt(v, off) for v in top]
        top = _sort8_bitonic([fx.max(lo[i], hi[7 - i]) for i in range(8)])
    return top


# SGLANG_AMD_MONO_TOP8X (default 1; 0: ``top8_sorted``): the picks by ``top8_extract`` (about half the
# instructions, on the one wave the routing waits for; the same keys in the same order).
TOP8X = os.environ.get("SGLANG_AMD_MONO_TOP8X", "1") == "1"
# SGLANG_AMD_MONO_MUSE_K2_RT (opt-in bits, default 0 = today's IR; read at import, not in a key: a cache dir an arm): the
# route task's critical path, bitwise (same keys, same picks, same order). Bit 1: the route wave prefetches RT_IPF_KB
# of code into the I$ before its logits poll (only the S route CTAs run this code, so it is cold on their CUs; the
# common path also jumps over route_tie_ids). Bit 2: the wave max / shuffles of the top 8 take xor 4 / 8 as one DPP16
# row_xmask move (every lane valid) instead of two row shifts. Bit 4: each pick lane's id by a 3-level select tree.
K2_RT = int(os.environ.get("SGLANG_AMD_MONO_MUSE_K2_RT", "0"))
assert 0 <= K2_RT < 8, K2_RT
RT_IPF_KB = 12  # the route math, the tie path and the scores / flag tail (~1.1 K instructions at TP 8, ~7 KB)


_RT_DPP = {1: 0xB1, 2: 0x4E, 4: 0x164, 8: 0x168}  # quad_perm [1,0,3,2] / [2,3,0,1], row_xmask 4 / 8: lane l ^ off


def _xshfl_rt(v, off):
    """``xshfl`` with (K2_RT bit 2) xor 1 / 2 / 4 / 8 as one DPP16 move, every row and bank enabled and bound_ctrl set
    (each lane reads a lane of its own row, so no lane is out of bounds and the values are xshfl's): the DPP combine
    can then fold the move into its consumer (a v_max_i32_dpp), with no copy of the old operand."""
    if not (K2_RT & 2) or off not in _RT_DPP:
        return xshfl(v, off)
    is_f = isinstance(v, fx.Float32)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    y = fx.Int32(update_dpp_i32(x, x, _RT_DPP[off], 0xF, 0xF, True))
    return y.bitcast(fx.Float32) if is_f else y


def _wave_max_rt(v):
    """``butterfly(v, WAVE_OFFSETS, fx.max)`` with ``_xshfl_rt``'s shuffles (an integer max: any order, same value)."""
    for off in WAVE_OFFSETS:
        v = xred(v, off, fx.max) if off >= 16 else fx.max(v, _xshfl_rt(v, off))
    return v


def top8_extract(keys):
    """``top8_sorted``'s result by eight extractions: each lane sorts its 8 keys, then eight times the wave's
    largest head (a butterfly max: the same value on every lane) is taken and the lane that held it moves its
    list up (the keys are distinct, so one lane does). After p extractions a lane's first 8 - p keys are all
    that can still be picked."""
    assert len(keys) == 8 and TOP_K == 8
    lo4, hi4 = _sort4(keys[:4]), _sort4(keys[4:])
    s = _sort8_bitonic(lo4 + hi4[::-1])
    top = []
    for p in range(8):
        m = _wave_max_rt(s[0]) if K2_RT & 2 else butterfly(s[0], WAVE_OFFSETS, fx.max)
        top.append(m)
        hit = s[0] == m
        s = [hit.select(s[i + 1], s[i]) for i in range(7 - p)]
    return top


def route_top8(keys):
    return top8_extract(keys) if TOP8X else top8_sorted(keys)


def route_bits(v):
    """Score ``v`` as a signed-orderable i32 (every bit of the fp32)."""
    b = v.bitcast(fx.Int32)
    return (b < 0).select(b ^ fx.Int32(0x7FFFFFFF), b)


def route_key(bits, e):
    """``route_bits`` with the low 8 bits replaced by 255 - expert ``e``: a pick is one integer max over
    distinct keys. The keys order the scores' top 24 bits only; ``stage_route`` settles the 8th place's
    tie group on the low 8 (``route_tie_ids``)."""
    return (bits & fx.Int32(-256)) | (255 - e)


def route_tie_ids(top, keys, bits, e0):
    """The exact picks when experts past the 8th share the 8th key's top 24 score bits (the tie group: keys
    lo .. lo + 255, lo = top[7] with its low 8 bits cleared). The picks above the group stand; the group's
    places go to its members with the largest low 8 score bits (equal scores: the lower expert), found by
    a second pass of the sorting network over the group alone. Returns the 8 expert ids, in place order."""
    lo = top[7] & fx.Int32(-256)
    above = fx.Int32(0)  # picks above the tie group (the same on every lane)
    for p in range_constexpr(TOP_K):
        above = above + (top[p] >= lo + 256).select(fx.Int32(1), fx.Int32(0))
    sub = [
        ((keys[h] >= lo) & (keys[h] < lo + 256)).select(
            ((bits[h] & 255) << 8) | (255 - (e0 + h)), fx.Int32(-1)
        )
        for h in range(8)
    ]
    st = top8_sorted(sub)
    ids = []
    for p in range_constexpr(TOP_K):
        i = 255 - (top[p] & 255)
        for q in range_constexpr(p + 1):
            i = (above == p - q).select(
                255 - (st[q] & 255), i
            )  # place p is the group's q-th
        ids.append(i)
    return ids


@flyc.jit
def block_sum(c, v, slot):
    """The CTA's sum of ``v`` over its threads, in wave order; ``slot`` picks the
    WAVES words of ``red``."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    ws = butterfly(v, WAVE_OFFSETS)
    if lane == 0:
        fx.ptr_store(ws, red + (slot * WAVES + wave))
    lds_barrier()
    tot = fx.ptr_load(red + slot * WAVES)
    for w in range_constexpr(1, WAVES):
        tot = tot + fx.ptr_load(red + (slot * WAVES + w))
    return tot


@flyc.jit
def block_sum4(c, v0, v1, v2, v3, rel: bool = False):
    """Four CTA sums at once (one barrier): each wave's four sums to ``red`` slots 0
    .. 3, every thread adds the waves in wave order. With ``rel=True``, also issues
    ``release_stores()`` before the barrier so callers publishing after the sum need no
    second barrier."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    ws = [butterfly(v, WAVE_OFFSETS) for v in (v0, v1, v2, v3)]
    if lane == 0:
        for k in range_constexpr(4):
            fx.ptr_store(ws[k], red + (k * WAVES + wave))
    if const_expr(rel):
        release_stores()
    lds_barrier()
    outs = []
    for k in range_constexpr(4):
        tot = fx.ptr_load(red + k * WAVES)
        for w in range_constexpr(1, WAVES):
            tot = tot + fx.ptr_load(red + (k * WAVES + w))
        outs.append(tot)
    return outs


def ld_bf(ptr, e, n, cm=0):
    """``n`` (2, 4, 8 or 16) bf16 at element ``e`` (even) of a bf16 buffer, as
    f32; at most 4 dwords a load."""
    out = []
    for e0 in range(0, n, 8):
        m = min(8, n - e0)
        w = bo.buffer_load(
            rsrc(ptr), (e + e0) // 2, vec_width=m // 2, dtype=T.i32, cache_modifier=cm
        )
        if m == 2:
            lo, hi = bf2_f32(fx.Int32(w))
            out += [lo, hi]
        else:
            v = fx.Vector(w).bitcast(fx.BFloat16).to(fx.Float32)
            out += [fx.Float32(v[j]) for j in range(m)]
    return out


def ld_f32(ptr, e, n, cm=0, rs=None):
    """``n`` (2, 4, 8 or 16) f32 at element ``e`` of an f32 buffer; at most 4 a load. ``rs``: the buffer's
    resource, if not the unbounded one of ``ptr``."""
    out = []
    for e0 in range(0, n, 4):
        m = min(4, n - e0)
        v = fx.Vector(
            bo.buffer_load(
                rsrc(ptr) if rs is None else rs, e + e0, vec_width=m, dtype=T.f32, cache_modifier=cm
            )
        )
        out += [fx.Float32(v[j]) for j in range(m)]
    return out


def st_f32(ptr, e, vals, cm=0):
    """``vals`` (2, 4, 8 or 16 f32) at element ``e`` of an f32 buffer; at most 4 a store."""
    for e0 in range(0, len(vals), 4):
        bo.buffer_store(fx.Vector.from_elements(vals[e0 : e0 + 4], fx.Float32), rsrc(ptr), e + e0, cache_modifier=cm)  # fmt: skip


def st_bf(ptr, e, vals, cm=0):
    """``vals`` (4 or 8 f32) as bf16 at element ``e`` of a bf16 buffer."""
    for e0 in range(0, len(vals), 4):
        bo.buffer_store(
            fx.Vector.from_elements(vals[e0 : e0 + 4], fx.Float32).to(fx.BFloat16),
            rsrc(ptr),
            e + e0,
            cache_modifier=cm,
        )


def st_words(ptr, d, words, cm=0):
    """``words`` (1 .. 8 i32) at dword ``d`` of a buffer; at most 4 a store."""
    for d0 in range(0, len(words), 4):
        chunk = words[d0 : d0 + 4]
        if len(chunk) == 1:
            bo.buffer_store(chunk[0], rsrc(ptr), d + d0, cache_modifier=cm)
        else:
            bo.buffer_store(fx.Vector.from_elements(chunk, fx.Int32), rsrc(ptr), d + d0, cache_modifier=cm)  # fmt: skip


def _cat2(a, b):
    return fx.Vector(a).shuffle(fx.Vector(b), list(range(2 * len(fx.Vector(a)))))


def w_step(r_w, row, k_row, k, cm=CM_NT):
    """The 16 bf16 at row ``row``, k .. k + 16 of a row-major [.., k_row] bf16 weight:
    a WMMA operand's lane half (8 dwords, two 16 B loads)."""
    at = (row * k_row + k) // 2
    return _cat2(
        bo.buffer_load(r_w, at, vec_width=4, dtype=T.i32, cache_modifier=cm),
        bo.buffer_load(r_w, at + 4, vec_width=4, dtype=T.i32, cache_modifier=cm),
    )


# ---------------------------------------------------------------- og rows and o tasks
def ring_slot(c, it):
    """This wave's ring slot of tile ``it`` (LDS byte address)."""
    rn = c.get("ring_n", RING)  # (K2Build.fold: ``fold_ring``)
    return lds_addr(c["ring"]) + c["wave"] * (rn * RTILE_BYTES) + (it % rn) * RTILE_BYTES


def ring_copy(c, it, desc, sl=None):
    """Tile ``it`` = ``desc`` (its row 0's address at the K range's start, row pitch in
    bytes) into this wave's ring slot: lane l copies 16 B chunk l % 8 of row 4 i + l / 8
    of the wave's slice, stored at chunk (l % 8) ^ (row % 8) (``ring_frag`` reads a
    chunk's 16 rows from distinct banks). ``sl``: the K slice to copy if not the wave's own (O_TILE)."""
    lane, wave = c["lane"], c["wave"]
    if sl is not None:
        wave = sl
    addr0, pitch = desc
    slot = ring_slot(c, it)
    ch = lane % CHUNKS
    for i in range(COPIES):
        r = i * (WAVE // CHUNKS) + lane // CHUNKS
        g = fx.Int64(addr0) + fx.Int64(r * pitch + wave * SLICE_BYTES + ch * 16)
        async_copy16(g, slot + r * SLICE_BYTES + ((ch ^ (r % 8)) * 16), CM_NT)


def ring_frag(c, it, s):
    """Step ``s`` of tile ``it``'s WMMA A operand from the ring: row l % 16, K 32 s + 16 h
    .. + 16 of the wave's slice (lane half h): the K labelling of the B operands."""
    lane = c["lane"]
    m, h = lane % 16, lane // 16
    slot = ring_slot(c, it)
    c0 = 4 * s + 2 * h
    a = lds_load16(slot + m * SLICE_BYTES + ((c0 ^ (m % 8)) * 16))
    b = lds_load16(slot + m * SLICE_BYTES + (((c0 + 1) ^ (m % 8)) * 16))
    return _cat2(a, b)


def ring_start(c, descs):
    """The first RING tiles' copies (issued ahead of whatever the CTA waits on next)."""
    for it in range(min(c.get("ring_n", RING), len(descs))):
        ring_copy(c, it, descs[it])
    rocdl.sched_barrier(0)


def ring_acc(c, descs, it, xbs, acc_in=None, issued=None, refill=True):
    """Tile ``it``'s accumulators, a token tile each (``xbs[t][s]``: the B operands; ``acc_in``: the
    accumulators to run on, an o task's earlier K pieces): wait for its copies, the WMMAs from the ring,
    then the slot's next tile's copies. ``issued``: the tiles issued by now if not the ring's usual count;
    ``refill`` off: no next copy (the caller issues the ring's later tiles itself)."""
    n, rn = len(descs), c.get("ring_n", RING)
    if issued is None:
        issued = min(n, rn + it)
    wait_lds_dma((issued - it - 1) * COPIES)
    steps = len(xbs[0])
    frags = [ring_frag(c, it, s).bitcast(fx.BFloat16) for s in range(steps)]
    accs = []
    for t in range(len(xbs)):
        acc = fx.Vector.filled(ACC, 0.0, fx.Float32) if acc_in is None else acc_in[t]
        for s in range(steps):
            acc = wmma_bf16(frags[s], fx.Vector(xbs[t][s]).bitcast(fx.BFloat16), acc)
        accs.append(acc)
    if refill and it + rn < n:
        rocdl.s_wait_dscnt(0)  # this tile's reads are done before the slot's next copy
        ring_copy(c, it + rn, descs[it + rn])
    return accs


def fp8_tid(c):
    """(FP8R) The thread index through an opaque move, so LLVM does not hoist this index math to the kernel
    entry and keep it live across the attention (it spilled)."""
    return fresh(c["tid"])


def ring_slot8(c, it):
    """(FP8R) This wave's ring slot of FP8 tile ``it``: the wave's bf16 ring bytes in RING8 slots of RTILE8."""
    return lds_addr(c["ring"]) + c["wave"] * (RING * RTILE_BYTES) + (it % RING8) * RTILE8


def ring_copy8(c, it, desc):
    """(FP8R) FP8 tile ``it`` (``desc``: address and wave-block bytes) into this wave's ring slot, 512 contiguous bytes
    an instruction; chunks are XOR-swizzled by row so ``ring_frag8``'s 16 rows hit distinct banks."""
    lane, wave = c["lane"], c["wave"]
    addr0, wblk = desc
    slot = ring_slot8(c, it)
    ch = lane % CHUNKS8
    for i in range(COPIES8):
        r = i * (WAVE // CHUNKS8) + lane // CHUNKS8
        g = fx.Int64(addr0) + fx.Int64(wave * wblk + r * SLICE8 + ch * 16)
        async_copy16(g, slot + r * SLICE8 + ((ch ^ ((r // 4) % 4)) * 16), CM_NT)


def ring_frag8(c, it, s):
    """(FP8R) Step ``s`` of tile ``it``'s WMMA A operand (``ring_frag``'s layout), codes decoded to bf16 exactly."""
    lane = c["lane"]
    m, h = lane % 16, lane // 16
    v = fx.Vector(lds_load16(ring_slot8(c, it) + m * SLICE8 + (((2 * s + h) ^ ((m // 4) % 4)) * 16)))
    return fp8_words_to_bf16_pk8([v[j] for j in range(4)])


def ring_start8(c, descs):
    """(FP8R) The first RING8 FP8 tiles' copies."""
    for it in range(min(RING8, len(descs))):
        ring_copy8(c, it, descs[it])
    rocdl.sched_barrier(0)


def ring_acc8(c, descs, it, xbs):
    """(FP8R) ``ring_acc`` on the FP8 ring: the same bf16 WMMAs and K order; the row scale is applied later, to the
    K parts' fp32 sum (``stage_xn``)."""
    n = len(descs)
    issued = min(n, RING8 + it)
    wait_lds_dma((issued - it - 1) * COPIES8)
    steps = len(xbs[0])
    frags = [ring_frag8(c, it, s) for s in range(steps)]
    accs = []
    for t in range(len(xbs)):
        acc = fx.Vector.filled(ACC, 0.0, fx.Float32)
        for s in range(steps):
            acc = wmma_bf16(frags[s], fx.Vector(xbs[t][s]).bitcast(fx.BFloat16), acc)
        accs.append(acc)
    if it + RING8 < n:
        rocdl.s_wait_dscnt(0)  # this tile's reads are done before the slot's next copy
        ring_copy8(c, it + RING8, descs[it + RING8])
    return accs


# A boundary CTA issues its 8 pooler tiles at K2's entry (``bear_issue``), so they land during its og wait: tiles
# 4 .. 7 into the second half of its ring (its o tasks use the first), tiles 0 .. 3 into ``rdump``.
def bear_piece(c, k, i):
    """LDS address of piece ``i`` (8 rows) of this wave's early tile ``k`` < 4 in ``rdump`` (``pass8_fused``'s layout)."""
    return lds_addr(c["rdump"]) + ((2 * k + i) * (THREADS * R32_Q) + c["wave"] * (WAVE * R32_Q)) * 4


def bnd_cta(c, yes=True):
    """(traced) Whether this CTA has a boundary task (``yes``), or has none."""
    S, bid = c["S"], c["bid"]
    b0, b1 = ap0(S), ap0(S) + a_parts(S) * S
    return (bid >= b0) & (bid < b1) if yes else (bid < b0) | (bid >= b1)


@flyc.jit
def bear_issue(c):
    """Copy a boundary CTA's 8 pooler tiles now: tiles 0 .. 3 into ``bear_piece`` slots, 4 .. 7 into its ring."""
    lane, wave = c["lane"], c["wave"]
    if bnd_cta(c):
        _, descs = pass_descs(c)
        ch = lane % CHUNKS8
        for it in range_constexpr(RING8):
            addr0, wblk = descs[it]
            for i in range_constexpr(COPIES8):
                r = i * (WAVE // CHUNKS8) + lane // CHUNKS8
                g = fx.Int64(addr0) + fx.Int64(wave * wblk + r * SLICE8 + ch * 16)
                sw = (ch ^ ((r // 4) % 4)) * 16
                if const_expr(it < RING8 // 2):
                    async_copy16(g, bear_piece(c, it, i) + (r % 8) * SLICE8 + sw, CM_NT)
                else:
                    async_copy16(g, ring_slot8(c, it) + r * SLICE8 + sw, CM_NT)
        rocdl.sched_barrier(0)


def ring_acc8_b(c, descs, it, xbs, bnd):
    """``ring_acc8`` for one token tile, reading tiles 0 .. 3 from ``bear_piece`` slots where ``bnd`` is set."""
    lane = c["lane"]
    m, h = lane % 16, lane // 16
    issued = min(len(descs), RING8 + it)
    wait_lds_dma((issued - it - 1) * COPIES8)
    steps = len(xbs[0])
    frags = []
    for s_ in range(steps):
        off = ((2 * s_ + h) ^ ((m // 4) % 4)) * 16
        a = ring_slot8(c, it) + m * SLICE8 + off
        if it < RING8 // 2:
            a = bnd.select(bear_piece(c, it, m // 8) + (m % 8) * SLICE8 + off, a)
        v = fx.Vector(lds_load16(a))
        frags.append(fp8_words_to_bf16_pk8([v[j] for j in range(4)]))
    acc = fx.Vector.filled(ACC, 0.0, fx.Float32)
    for s_ in range(steps):
        acc = wmma_bf16(frags[s_], fx.Vector(xbs[0][s_]).bitcast(fx.BFloat16), acc)
    return [acc]


# (the CTA-major ``attn`` region: the all-waves tagged push; o task k is on CTA k % BLOCKS, slot k / BLOCKS)
assert not ATTN_CM or (
    PUSH_ALL and RSAG == "0" and ATTN_SLOTS == O_PER_CTA and ROWS == 16
)


def o_descs(c):
    """This CTA's o tasks (bid + oc * k; past the last: the last task's rows, computed,
    not published) as ring tiles, O_KH a task (its K pieces, in order)."""
    w_o = c["args"]["w_o"]
    oc = o_ctas(c["S"])
    tasks = [c["bid"] + oc * k for k in range(O_PER_CTA)]
    descs = [
        (w_o + fx.Int64(fx.min(tk, O_TASKS - 1) * (ROWS * Q_K * 2) + kh * K_PER_PART * 2), Q_K * 2)
        for tk in tasks
        for kh in range(O_KH)
    ]
    return tasks, descs


# SGLANG_AMD_MONO_K2_OGJ (K2Build.og_tag, the ``xs`` path; default 0): the og pairs' join, bits: 1 no hint flags
# first (the pairs polled from the start, exact by the tag: ``device.OG_HINT`` 0's path, its barrier after the polls
# included); 2 the pairs' first round with plain loads (no device-scope serialization of the o CTAs' reads of the
# same lines; the stale pairs re-polled at device scope); 4 (with 1) that first round issued before the ring's first
# copies (``stage_o_all``: a CTA's loads return behind its own earlier copies). Not the fold forms' (OGREG's
# fragments, FOLD_PSE's per-CTA hint / plain): their own joins, OGJ inert there. Read at import and not in a build
# key: an A/B takes a cache directory an arm. (JOIN B1 8b85d42, ported onto T4max b9600ba: r16o)
OGJ = int(os.environ.get("SGLANG_AMD_MONO_K2_OGJ", "0"))
assert not (CRFIX_OGR and OGJ & 4), "CRFIX_OGR: not with OGJ 4 (its first round goes into the xs path)"
assert OGJ in range(8) and (not OGJ & 4 or OGJ & 1), OGJ


def og_base(c):
    """This block's copy of ``k2_og``: its XCD group's (``device.K2_OGR``, ``die.og_copy``), else the one."""
    if K2_OGR > 1:
        return shift(c["og"], fx.Int64(og_copy(K2_OGR)) * OG_COPY_BYTES)
    return c["og"]


def og_specs(c):
    """(K2Build.og_tag) this thread's og pair specs (``k2_og``: og dword d's pair at pair d; 16 B a lane a token,
    WPT waves a token, TPC tokens a round) and each spec pair's ``xs`` word offset."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    WPT = Q_K * 2 // (WAVE * 16)
    TPC = WAVES // WPT
    og = og_base(c)
    specs, dsts = [], []
    for i in range_constexpr(cdiv(S, TPC)):
        tok = fx.min(TPC * i + wave // WPT, S - 1)
        d = tok * (Q_K // 2) + ((wave % WPT) * WAVE + lane) * 4
        specs += [(og, d, 2), (og, d + 2, 2)]
        dsts.append(tok * og_pitch(c) + ((wave % WPT) * WAVE + lane) * 4)
    return specs, dsts


def og_issue(c, specs):
    """(OGJ 2 / 4) the og pairs' first round, issued now (plain loads with OGJ 2), at the og poll's gap."""
    return c["poll_og_issue"](specs, plain=bool(OGJ & 2), limit=len(specs))


def _poll_og_sent(c, specs):
    """(ATTNX_OGS) the og sentinel words of ``specs`` once none is SENT (device scope every round, ``device.OG_GAP``,
    no re-arm: the region has 256 readers a word). Plain Python, outside the traced body."""
    return c["put"].__self__.poll_sent_words(specs, rearm=False, gap=OG_GAP, limit=len(specs))


@flyc.jit
def stage_og_rows(c, o_flag=None, QL=8, hint=None, plain=False, og_first=None, ogr=False):
    """Every token's normed gated o into LDS, computed here from o and the gate (16
    heads of 64: per-head RMSNorm without weight x sigmoid(gate), one bf16 rounding;
    thread tid holds head (tid % 256) / 16, dims 4 (tid % 16) .. of token 2 round +
    tid / 256): the o tasks' B rows. ``o_flag`` (a merged launch): the requests' (KV
    head, row tile) flags first, then device-scope loads. ``hint`` (og_tag, a CTA-uniform Int32; None: always):
    whether this CTA waits for the hint flags before its tagged pairs (FOLD_PSE_NOHINT: not the stream-term CTAs,
    whose late polls of the few flag lines serialize behind each other: fxr5tr 5.6 us p50 vs 0.5 for the pairs).
    ``plain`` (FOLD_PSE_PLAIN, with ``hint``): the hint 0 CTAs take their first round of the pairs from a cache,
    re-polling only the stale pairs at device scope (``poll_masked`` first_cm). ``og_first`` (OGJ 4): the og pairs'
    first round, issued already. Returns None, or (OGREG, a fold build) the o tasks' B operands (``og_frags``), with
    nothing in ``xs``."""
    S, tid, xs = c["S"], c["tid"], c["xs"]
    a = c["args"]
    # (OGREG: the og rows of a merged launch, or K2Build.og_in; a K2 launch of its own stages them in ``xs``)
    ogreg = (
        ((OGREG and c["fold"]) or (ogr and not c["fold"] and c["og_tag"]))
        and OG_ONCE
        and (o_flag is not None or c.get("og_in", False))
    )  # (ogr: device.CRFIX_OGR, ``stage_o_all``'s call only)
    if const_expr(OG_ONCE and (o_flag is not None or c.get("og_in", False))):
        # the attention's merge wrote the og rows where o goes (``attention.merge_l2``): a token's row is Q_K
        # bf16 (2 KB at TP8, 4 KB at TP4), WPT waves' lanes of 16 B; WAVES / WPT tokens a copy. (K2Build.og_in, a
        # K2 launch on its own: o holds the og rows already, no flags)
        lane, wave = c["lane"], c["wave"]
        WPT = Q_K * 2 // (WAVE * 16)
        TPC = WAVES // WPT
        RT = (QL * GQA + 15) // 16
        # (OGJ: the ``xs`` path without FOLD_PSE's per-CTA hint only)
        ogj = OGJ if const_expr(c["og_tag"] and not ogreg and hint is None) else 0
        hint_on = OG_HINT and not ogj & 1
        ogs = c.get("ogs")  # (ATTNX_OGS) the rte attention's og words in a sentinel region: no hint flags
        # (ATTNX_OGS) the og_tag paths: the xs staging, or (CRFIX_OGR) each lane's fragments straight into VGPRs
        assert ogs is None or (c["og_tag"] and not c["fold"] and hint is None and not ogj), "ATTNX_OGS: the og_tag paths"
        if const_expr(o_flag is not None and (hint_on or not c["og_tag"]) and ogs is None):
            # (with og_tag the flags are a hint only: ``device.OG_HINT`` 0 skips them)
            if const_expr(hint is None or not c["og_tag"]):
                poll_flags(c, [(o_flag, 0, (S // QL) * LOCAL_KV_HEADS * RT * c["msplit"], FLAG_STRIDE)])
            else:
                if hint != 0:
                    poll_flags(c, [(o_flag, 0, (S // QL) * LOCAL_KV_HEADS * RT * c["msplit"], FLAG_STRIDE)])
            stamp(c, 40)  # (trace) the og hint flags seen
        if const_expr(ogreg and c["og_tag"] and ogs is not None):
            # (CRFIX_OGR with ATTNX_OGS) each lane polls its own fragments' og words in this layer's parity of the
            # sentinel region (two 16 B a fragment, device scope every round, no re-arm), the same 8 dwords in the same
            # order as og_frag_specs' pairs; no ``xs``, so no barrier
            got = _poll_og_sent(c, og_frag_specs_s(c, ogs))
            stamp(c, 41)  # (trace) the og words read (thread 0's)
            return og_frags(c, [w for g in got for w in g])
        if const_expr(ogreg and c["og_tag"]):
            # (OGREG) each lane polls its own fragments' pairs; no ``xs``, so no barrier
            specs = og_frag_specs(c)
            poll_r = c.get("poll_og", c["poll_masked"])  # (device.OG_GAP)

            def take_r(first_cm):
                got = poll_r(specs, limit=len(specs), first_cm=first_cm)
                stamp(c, 41)  # (trace) the og pairs read (thread 0's)
                return [w for g in got for w in g]

            if const_expr(plain and hint is not None):
                flat = [fx.Int32(0) for _ in range(2 * len(specs))]
                if hint != 0:
                    flat = take_r(None)
                else:
                    flat = take_r(0)
            else:
                flat = take_r(None)
            return og_frags(c, flat)
        if const_expr(ogreg):
            # (OGREG, no og_tag) the fragments from ``o`` at device scope, as the copies below read it
            return og_frags_ld(c)
        if const_expr(c["og_tag"] and ogs is not None):
            # (ATTNX_OGS) the og words from this layer's parity of the sentinel region (the rte joiners' plain bf16x2
            # words, never SENT), the same 16 B a lane a token as og_specs' pairs: half the polled bytes, device scope
            # every round, no re-arm here (many readers a word: the K1 of layer + 2 re-arms this parity, layout.ATTNX_OGS)
            specs_o, dsts = og_specs(c)
            specs = [(ogs[0], ogs[1] + d, 4) for _, d, _ in specs_o[0::2]]
            got = _poll_og_sent(c, specs)
            stamp(c, 41)  # (trace) the og words read (thread 0's)
            lds_barrier()  # (no hint wait: this CTA's earlier stage is off ``xs`` from here)
            for i in range_constexpr(len(dsts)):
                fx.ptr_store(fx.Vector.from_elements([w.bitcast(fx.Float32) for w in got[i]], fx.Float32), xs + dsts[i])  # fmt: skip
            lds_barrier()
            return
        if const_expr(c["og_tag"]):
            # (K2Build.og_tag) the flags were a hint (no release before them): the og words from the merge's
            # tagged pairs (``k2_og``: og dword d's pair at pair d), the same 16 B a lane a token as the copies
            # below, re-polling only the pairs still stale, into ``xs`` where the copies would land
            specs, dsts = og_specs(c)
            poll = c.get("poll_og", c["poll_masked"])  # (device.OG_GAP)

            def take(first_cm):
                if const_expr(ogj & 6):
                    # (OGJ 2 / 4) the first round split from its wait: plain loads (2), issued before the ring (4)
                    first = og_first if const_expr(og_first is not None) else og_issue(c, specs)
                    got = c["poll_og_wait"](specs, first, limit=len(specs))
                else:
                    got = poll(specs, limit=len(specs), first_cm=first_cm)
                stamp(c, 41)  # (trace) the og pairs read (thread 0's)
                if const_expr(o_flag is not None and (not hint_on or hint is not None)):
                    # the hint wait's barrier also kept this CTA's earlier stage off ``xs``: one here, after the polls
                    lds_barrier()
                for i in range_constexpr(len(dsts)):
                    words = got[2 * i] + got[2 * i + 1]
                    fx.ptr_store(fx.Vector.from_elements([w.bitcast(fx.Float32) for w in words], fx.Float32), xs + dsts[i])  # fmt: skip

            if const_expr(plain and hint is not None):
                if hint != 0:
                    take(None)
                else:
                    take(0)
            else:
                take(None)
            lds_barrier()
            return
        for i in range_constexpr(cdiv(S, TPC)):
            tok = fx.min(TPC * i + wave // WPT, S - 1)
            lds_dma_16(a["o"] + fx.Int64(tok * (Q_K * 2)), xs + (tok * og_pitch(c) + (wave % WPT) * (WAVE * 4)), ((wave % WPT) * WAVE + lane) * 16, CM_DEV)  # fmt: skip
        wait_lds_dma(0)
        lds_barrier()
        return
    TPR = THREADS // OG_THREADS  # tokens a round: 2
    e = ((tid % OG_THREADS) // 16) * HEAD_DIM + (tid % 16) * 4
    rounds = list(range(0, S, TPR))
    ts = [fx.min(t0 + tid // OG_THREADS, S - 1) for t0 in rounds]
    sg = [[sigmoid(g) for g in ld_bf(a["g"], t * Q_K + e, 4, CM_DEV)] for t in ts]
    o_cm = 0  # o from memory the host wrote: the default cache policy
    if const_expr(o_flag is not None):
        o_cm = CM_DEV  # the attention's device-scope stores, earlier in this launch
        RT = (QL * GQA + 15) // 16  # the attention's row tiles a (request, KV head)
        poll_flags(c, [(o_flag, 0, (S // QL) * LOCAL_KV_HEADS * RT * c["msplit"], FLAG_STRIDE)])
        acquire_loads()
    ovs = [ld_bf(a["o"], t * Q_K + e, 4, o_cm) for t in ts]
    for i in range_constexpr(len(rounds)):
        t, ov = ts[i], ovs[i]
        ss = fx.Float32(0.0)
        for j in range_constexpr(4):
            ss = ss + ov[j] * ov[j]
        ss = butterfly(ss, (8, 4, 2, 1))
        rstd = hw_rsq(ss / float(HEAD_DIM) + RMS_EPS)
        vals = [ov[j] * rstd * sg[i][j] for j in range(4)]
        if rounds[i] + tid // OG_THREADS < S:
            fx.ptr_store(bf16_pair(vals[0], vals[1]), xs + (t * og_pitch(c) + e // 2))
            fx.ptr_store(
                bf16_pair(vals[2], vals[3]), xs + (t * og_pitch(c) + e // 2 + 1)
            )
    gpu.barrier()


@flyc.jit
def o_push_all(c, j0, n):
    """The round's reduced o rows (``misc``: tasks j0 .. j0 + n of this CTA) to every rank's ``attn`` region from
    every wave: threads TPD p .. TPD (p + 1) store to rank p (itself too), store k of the round holding rows
    4 (k % 4) .. + 4 of (task k / (4 S), token (k / 4) % S) as two tagged pairs (16 B)."""
    S, misc = c["S"], c["misc"]
    peer_bases, my_rank, sy_attn = c["bases"], c["rank"], c["sy_attn"]
    QT = ROWS // 4  # 16 B stores a (task, token)
    V4 = fx.Vector.make_type(4, fx.Float32)
    split = bsplit(c)  # (FANOUT "split") waves 0 .. WAVES / 2 push, the boundary's waves none
    dest, td, TPD = wave_rank(c, len(peer_bases), WAVES // 2 if split else WAVES)
    pusher = c["tid"] < THREADS // 2 if split else None
    region = preg(rank_base(peer_bases, dest), sy_attn, "attn")
    n_quads = n * S * QT
    if const_expr(c.get("orot", False)):
        # (ATTNX_OROT) the same stores' rows as sentinel words (8 B a lane) into this layer's slot of the
        # destination's ``attn_rot_s``, CTA-major at OROT_T tokens
        assert ATTN_CM and S == OROT_T and not split, "ATTNX_OROT: 8-row CTA-major one-stage pushes"
        bid = c["bid"]
        rreg = preg(rank_base(peer_bases, dest), c["sy_rot"], "attn_rot_s")
        sbase = orot_slot(c["mb"].tag, c["layer"], len(peer_bases))
        for qq in range_constexpr(cdiv(n_quads, TPD)):
            k = td + qq * TPD
            tok = k // (n * QT)
            jj = (k // QT) % n
            r4 = (k % QT) * 4
            if k < n_quads:
                vv = fx.ptr_load(misc + ((jj * S + tok) * ROWS + r4), result_type=V4)
                e_r = ((my_rank * BLOCKS + bid) * OROT_T + tok) * (O_PER_CTA * ROWS) + (j0 + jj) * ROWS + r4
                c["put_sent_bf"](rreg, sbase + (e_r >> 1), [fx.Float32(vv[e]) for e in range(4)])
        return
    if const_expr(ATTN_CM):
        # CTA-major: store k of the round is (token k / (4 n), slot j0 + (k / 4) % n, rows 4 (k % 4) ..): a wave's
        # 32 lanes are 512 B of the CTA's tokens' blocks in memory order (a round's slots of a token are whole
        # 128 B units). A dead slot's rows are stored too: they complete its unit, and nothing reads them.
        bid = c["bid"]
        for qq in range_constexpr(cdiv(n_quads, TPD)):
            k = td + qq * TPD
            tok = k // (n * QT)
            jj = (k // QT) % n
            r4 = (k % QT) * 4
            live = k < n_quads
            if const_expr(split):
                live = live & pusher
            if const_expr(O_SELF and len(peer_bases) > 1):
                # (O_SELF) the own rank's rows to ``k2_oself`` (device scope), the others' to their peer buffers
                if live:
                    vv = fx.ptr_load(misc + ((jj * S + tok) * ROWS + r4), result_type=V4)
                    e_cta = (bid * MAX_TOKENS + tok) * (O_PER_CTA * ROWS) + (j0 + jj) * ROWS + r4
                    vals = [fx.Float32(vv[e]) for e in range(4)]
                    if dest == my_rank:
                        c["put_bf"](c["oself"], e_cta, vals)
                    if dest != my_rank:
                        o_put(c, region, my_rank * (BLOCKS * MAX_TOKENS * O_PER_CTA * ROWS) + e_cta, vals)
            else:
                if live:
                    vv = fx.ptr_load(misc + ((jj * S + tok) * ROWS + r4), result_type=V4)
                    o_put(
                        c,
                        region,
                        ((my_rank * BLOCKS + bid) * MAX_TOKENS + tok) * (O_PER_CTA * ROWS)
                        + (j0 + jj) * ROWS
                        + r4,
                        [fx.Float32(vv[e]) for e in range(4)],
                    )
        return
    for qq in range_constexpr(cdiv(n_quads, TPD)):
        k = td + qq * TPD
        jj = k // (S * QT)
        tok = (k // QT) % S
        r4 = (k % QT) * 4
        otask = c["bid"] + o_ctas(S) * (j0 + jj)
        live = (k < n_quads) & (otask < O_TASKS)
        if const_expr(split):
            live = live & pusher
        if live:
            vv = fx.ptr_load(misc + ((jj * S + tok) * ROWS + r4), result_type=V4)
            o_put(
                c,
                region,
                (my_rank * MAX_TOKENS + tok) * HIDDEN + otask * ROWS + r4,
                [fx.Float32(vv[e]) for e in range(4)],
            )


@flyc.jit
def o_push_first(c, tasks, j0, n):
    """The first push form (``PUSH_ALL`` off, and the reduce-scatter half): pair i of a task (token i / 8, rows
    2 (i % 8), + 1) from thread i, stored to the ranks in turn (itself too)."""
    S, tid, misc = c["S"], c["tid"], c["misc"]
    bases, rank, sy_attn = c["bases"], c["rank"], c["sy_attn"]
    n_pairs = (ROWS // 2) * S
    for j in range_constexpr(n):
        task = tasks[j0 + j]
        for q in range_constexpr(-(-n_pairs // THREADS)):
            i = tid + q * THREADS
            if (i < n_pairs) & (task < O_TASKS):
                tk = i // (ROWS // 2)
                rr = (i % (ROWS // 2)) * 2
                v0 = fx.ptr_load(misc + ((j * S + tk) * ROWS + rr))
                v1 = fx.ptr_load(misc + ((j * S + tk) * ROWS + rr + 1))
                if const_expr(rsag(S) and len(bases) > 1):
                    # to the rank owning these columns only (the reduce-scatter half)
                    own_p = (task * ROWS) // (HIDDEN // len(bases))
                    b = bases[0]
                    for p in range_constexpr(1, len(bases)):
                        b = (own_p == p).select(bases[p], b)
                    o_put(c, preg(b, sy_attn, "attn"), (rank * MAX_TOKENS + tk) * HIDDEN + task * ROWS + rr, [v0, v1])  # fmt: skip
                else:
                    for p in range_constexpr(len(bases)):
                        o_put(c, preg(bases[p], sy_attn, "attn"), (rank * MAX_TOKENS + tk) * HIDDEN + task * ROWS + rr, [v0, v1])  # fmt: skip


@flyc.jit
def stage_o(c, tasks, descs, j0, n, rnd=9, it0=0, xbs=None):
    """o tasks ``tasks[j0 .. j0 + n]`` (ring tiles ``descs`` from ``it0``, started): rows 16 task ..
    of o_proj for every token tile (B from the og rows in LDS, or ``xbs``: OGREG's from VGPRs), the waves'
    accumulators summed in wave order, one bf16 rounding, the partial rows pushed to
    every rank's ``attn`` region (a task past the last: nothing)."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    xs, red, misc, put_bf = c["xs"], c["red"], c["misc"], c["put_bf"]
    bases, rank, sy_attn = c["bases"], c["rank"], c["sy_attn"]
    l16, h = lane % 16, lane // 16
    V4F = fx.Vector.make_type(4, fx.Float32)
    tiles = token_tiles(S)

    def x_at(t, kh, s):
        tok = fx.min(t * TILE + l16, S - 1)
        k = kh * K_PER_PART + wave * O_K_PER_WAVE + s * K_STEP + 16 * h
        at = xs + (tok * og_pitch(c) + k // 2)
        return _cat2(
            fx.ptr_load(at, result_type=V4F), fx.ptr_load(at + 4, result_type=V4F)
        ).bitcast(fx.Int32)

    if const_expr(xbs is None):
        xbs = [
            [[x_at(t, kh, s) for s in range(O_STEPS)] for t in range(tiles)]
            for kh in range(O_KH)
        ]
    accs = []
    for j in range_constexpr(n):
        acc = None
        for kh in range_constexpr(O_KH):
            acc = ring_acc(c, descs, it0 + (j0 + j) * O_KH + kh, xbs[kh], acc)
        accs.append(acc)
    if const_expr(rnd < 2):
        stamp(
            c, 24 + 4 * rnd
        )  # round rnd: the tiles' WMMAs issued (their weights landed in the ring)
        wstamp(c, 2 * rnd)  # ... on every wave
    for t in range_constexpr(tiles):
        for j in range_constexpr(n):
            if const_expr(redw(c)):
                fx.ptr_store(accs[j][t], red + (j * (WAVE * ACC) + wave * red_wave(c) + lane * ACC))
            else:
                fx.ptr_store(
                    accs[j][t], red + (j * RED_FLOATS + (wave * WAVE + lane) * ACC)
                )
        lds_barrier()
        nt = min(TILE, S - t * TILE)
        if const_expr(nt >= 2):
            # Parallelize wave reduction across (j, tk, r) when nt * ROWS >= WAVE so every wave
            # stays uniform on a single tile j_ (4x more active threads at S=4/8, 4x smaller code).
            n_out = n * nt * ROWS
            for q in range_constexpr(cdiv(n_out, THREADS)):
                idx = tid + q * THREADS
                if idx < n_out:
                    j_ = idx // (nt * ROWS)
                    rem = idx % (nt * ROWS)
                    tk_l = rem // ROWS
                    r = rem % ROWS
                    if const_expr(redw(c)):
                        rs_ = wmma_row_sum(red + j_ * (WAVE * ACC), r, tk_l, stride=red_wave(c))
                    else:
                        rs_ = wmma_row_sum(red + j_ * RED_FLOATS, r, tk_l)
                    fx.ptr_store(
                        bf16_round(rs_),
                        misc + ((j_ * S + t * TILE + tk_l) * ROWS + r),
                    )
        else:
            if tid < ROWS * TILE:
                r = tid % ROWS
                tk = t * TILE + tid // ROWS
                if tk < S:
                    for j in range_constexpr(n):
                        if const_expr(redw(c)):
                            rs1 = wmma_row_sum(red + j * (WAVE * ACC), r, tid // ROWS, stride=red_wave(c))
                        else:
                            rs1 = wmma_row_sum(red + j * RED_FLOATS, r, tid // ROWS)
                        fx.ptr_store(
                            bf16_round(rs1),
                            misc + ((j * S + tk) * ROWS + r),
                        )
        lds_barrier()
    if const_expr(rnd < 2):
        stamp(
            c, 25 + 4 * rnd
        )  # round rnd: the rows reduced over the waves (in ``misc``)
    if const_expr(PUSH_ALL and not (rsag(S) and len(bases) > 1)):
        o_push_all(c, j0, n)
    else:
        o_push_first(c, tasks, j0, n)
    if const_expr(rnd < 2):
        stamp(c, 26 + 4 * rnd)  # round rnd: the pushes issued
        wstamp(c, 2 * rnd + 1)  # ... on every wave
    lds_barrier()  # ``misc`` is reused by the CTA's next tasks


@flyc.jit
def stage_o_all(c, o_flag=None, QL=8):
    """This CTA's o tasks (bid + BLOCKS k): the ring's first tiles copied first, the og
    rows staged meanwhile, then the tasks in rounds of ``o_chunk``."""
    S = c["S"]
    tasks, descs = o_descs(c)
    if const_expr(OGJ & 4 and OG_ONCE and o_flag is not None and c["og_tag"] and not (OGREG and c["fold"])):
        # (OGJ 4) the og pairs' first round ahead of the ring's copies
        og_first = og_issue(c, og_specs(c)[0])
        ring_start(c, descs)
        stage_og_rows(c, o_flag, QL, None, False, og_first)
    elif const_expr(CRFIX_OGR and not c["fold"] and c["og_tag"] and OG_ONCE and o_flag is not None):
        # (device.CRFIX_OGR) the o tasks' B operands from the og pairs straight into VGPRs, nothing in ``xs``
        ring_start(c, descs)
        xbs = stage_og_rows(c, o_flag, QL, ogr=True)
    else:
        ring_start(c, descs)
        stage_og_rows(c, o_flag, QL)
    stamp(c, 1)  # the og rows staged (the attention's o of every head arrived)
    ch = o_chunk(S)
    for k0 in range_constexpr(0, O_PER_CTA, ch):
        if const_expr(CRFIX_OGR and not c["fold"] and c["og_tag"] and OG_ONCE and o_flag is not None):
            stage_o(c, tasks, descs, k0, min(ch, O_PER_CTA - k0), k0 // ch, xbs=xbs)
        else:
            stage_o(c, tasks, descs, k0, min(ch, O_PER_CTA - k0), k0 // ch)
        if const_expr(k0 // ch < 2):
            stamp(c, 16 + k0 // ch)  # o round k0 / ch done


@flyc.jit
def stage_og_merge(c, w, QL=8):
    """(K2Build.part_k2) Head pair ``w``'s og rows into ``xs`` (q heads w and WAVES + w: the dims the tile's K slices
    read), merged here from the attention's tagged partials (``attention.merge_rows``: the merge job's direct path, the
    same folds in the same order, one bf16 rounding a value): a wave a (q head, token) row, WAVES rows a round."""
    S, lane, wave, xs = c["S"], c["lane"], c["wave"], c["xs"]
    from sgl_amd_mono.muse_spark.gfx1250.stages.attention import DIRECT_FOLD, MERGE_LANES, merge_rows, sl_nparts  # (PART_K2 only)

    nps = sl_nparts(c)
    dch, pl = lane // 4, lane % 4
    for i in range_constexpr(cdiv(2 * S, WAVES)):
        u = wave + WAVES * i  # (q head w + WAVES (u / S), token u % S)
        if u < 2 * S:
            tok = u % S
            r = tok // QL
            np_r = nps[0]
            for rr in range_constexpr(1, len(nps)):
                np_r = (r == rr).select(nps[rr], np_r)
            h = w // GQA + (u // S) * (WAVES // GQA)  # the KV head
            row = (tok % QL) * GQA + w % GQA
            dst = tok * og_pitch(c) + ((h * GQA + w % GQA) * HEAD_DIM + dch * 8) // 2

            def one(n_k):
                g_vals, _ = merge_rows(c, r, h, row // 16, row % 16, dch, pl, np_r, n_k)
                if pl == 0:
                    words = [bf16_pair(g_vals[2 * q], g_vals[2 * q + 1]) for q in range(4)]
                    fx.ptr_store(fx.Vector.from_elements(words, fx.Float32), xs + dst)

            # (the merge job's choice: its records a lane)
            if np_r <= 2 * MERGE_LANES:
                one(2)
            else:
                one(DIRECT_FOLD // MERGE_LANES)
    lds_barrier()


@flyc.jit
def stage_o_tile(c, o_flag=None, QL=8):
    """(O_TILE) The o GEMV as (row block, head pair) tiles, then this CTA's own o tasks from their WAVES head-pair
    partials (``k2_opart``): summed in w order, one bf16 rounding, pushed as ``stage_o`` pushes."""
    S, tid, lane, wave, bid = c["S"], c["tid"], c["lane"], c["wave"], c["bid"]
    xs, misc, opart = c["xs"], c["misc"], c["opart"]
    w_o = c["args"]["w_o"]
    l16, h = lane % 16, lane // 16
    V4F = fx.Vector.make_type(4, fx.Float32)
    tiles = token_tiles(S)
    w = uniform(bid % WAVES)  # the head pair (today's wave w's K slices)
    rt0 = (bid // WAVES) * (WAVES * O_PER_CTA) + wave * O_PER_CTA  # this wave's first row tile (o task)
    # the wave's O_PER_CTA row tiles x O_KH pieces, every copy issued before the og wait (O_PER_CTA O_KH <= RING)
    descs = [
        (w_o + fx.Int64((rt0 + i) * (ROWS * Q_K * 2) + kh * K_PER_PART * 2), Q_K * 2)
        for i in range(O_PER_CTA)
        for kh in range(O_KH)
    ]
    for it in range_constexpr(len(descs)):
        ring_copy(c, it, descs[it], sl=w)
    rocdl.sched_barrier(0)
    if const_expr(c["part_k2"]):
        stage_og_merge(c, w, QL)
    else:
        stage_og_rows(c, o_flag, QL)
    stamp(c, 1)  # the og rows staged

    def x_at(t, kh, s):
        tok = fx.min(t * TILE + l16, S - 1)
        k = kh * K_PER_PART + w * O_K_PER_WAVE + s * K_STEP + 16 * h
        at = xs + (tok * og_pitch(c) + k // 2)
        return _cat2(fx.ptr_load(at, result_type=V4F), fx.ptr_load(at + 4, result_type=V4F)).bitcast(fx.Int32)

    xbs = [[[x_at(t, kh, s) for s in range(O_STEPS)] for t in range(tiles)] for kh in range(O_KH)]
    for i in range_constexpr(O_PER_CTA):
        acc = None
        for kh in range_constexpr(O_KH):
            acc = ring_acc(c, descs, i * O_KH + kh, xbs[kh], acc, issued=len(descs), refill=False)
        # lane l: rows 8 (l / 16) .. + 8 of token 16 t + l % 16
        for t in range_constexpr(tiles):
            tok = t * TILE + l16
            if tok < S:
                for q in range_constexpr(ACC):
                    row = 8 * h + q
                    c["put"](opart, (((rt0 + i) * MAX_TOKENS + tok) * ROWS + row) * WAVES + w, fx.Float32(acc[t][q]))
    stamp(c, 25)  # the head-pair partials out
    # this CTA's own o tasks (bid + BLOCKS k), in today's rounds
    ch = o_chunk(S)
    for k0 in range_constexpr(0, O_PER_CTA, ch):
        n = min(ch, O_PER_CTA - k0)
        n_out = n * S * ROWS
        for p in range_constexpr(cdiv(n_out, THREADS)):
            idx = tid + p * THREADS
            if idx < n_out:
                j = idx // (S * ROWS)
                tk = (idx // ROWS) % S
                r = idx % ROWS
                task = bid + BLOCKS * (k0 + j)
                base = ((task * MAX_TOKENS + tk) * ROWS + r) * WAVES
                ws = c["mb_otile"].poll([(opart, base + 2 * q, 2) for q in range(WAVES // 2)], batch=WAVES // 2)
                tot = fx.Float32(0.0)
                for ww in range_constexpr(WAVES):
                    tot = tot + ws[ww // 2][ww % 2].bitcast(fx.Float32)
                fx.ptr_store(bf16_round(tot), misc + ((j * S + tk) * ROWS + r))
        lds_barrier()
        if const_expr(k0 // ch < 2):
            stamp(c, 16 + k0 // ch)  # o round k0 / ch summed
        o_push_all(c, k0, n)
        if const_expr(k0 // ch < 2):
            stamp(c, 26 + 4 * (k0 // ch))  # round k0 / ch: the pushes issued
        lds_barrier()  # ``misc`` is reused by the next round


# ---------------------------------------------------------------- boundary tasks
@flyc.jit
def stage_a_part(c, t, part):
    """Part ``part`` of token ``t``'s attention boundary (columns HIDDEN / A_PARTS
    part .., 2 PAIRS a thread): the ranks' partial o rows summed in rank order, one
    bf16 rounding; then the pooler / router operands x = rstd2 (b1 + rstd b2) as its
    two halves b1 = bf16(pre_w alpha st), b2 = bf16(pre_w beta v) (plain bf16 words)
    and the part's four norm sums (``ss``, after the halves: the consumers' flag).
    The stream's update is ``stage_a_part_res``, after the CTA's pooler job."""
    S, tid, W = c["S"], c["tid"], c["W"]
    put, poll = c["put"], c["poll"]
    own, ss_mb, xbuf, xbuf2 = c["own_attn"], c["ss"], c["xbuf"], c["xbuf2"]
    a = c["args"]
    A_PARTS = a_parts(S)
    PAIRS = A_PAIRS_MAX // A_PARTS
    NC = 2 * PAIRS  # columns a thread
    e0 = part * (HIDDEN // A_PARTS) + tid * NC
    al = ld_f32(a["alpha"], e0, NC)
    be = ld_f32(a["beta"], e0, NC)
    st = ld_f32(a["res"], t * HIDDEN + e0, NC, CM_DEV)
    pb = t * (HIDDEN // 2) + e0 // 2
    PW = 2 if PAIRS % 2 == 0 else 1  # pairs a spec
    # (RSAG) this thread's columns lie in one rank's block (whole waves do): that rank's threads reduce the
    # ranks' partials, every other thread polls the reduced columns that rank pushed (W copies of one spec,
    # so both kinds poll the same number of words)
    mine = (e0 // (HIDDEN // W)) == c["rank"]
    # (ATTNX_OSR) the one-stage CTA-major form only (its specs are re-armed after the ss put)
    assert not OSR or (ATTN_CM and not O_SELF and not (rsag(S) and W > 1) and not RELFIRST), "ATTNX_OSR: one-stage CTA-major o"
    assert not c.get("orot", False) or (ATTN_CM and not (rsag(S) and W > 1) and not RELFIRST and S == OROT_T), (
        "ATTNX_OROT: 8-row one-stage CTA-major o")
    iprefetch()  # (SGLANG_AMD_MONO_MUSE_IPF) the boundary's code after the wait
    if const_expr(rsag(S) and W > 1):
        src_reg = preg(mine.select(own.value, c["own_ared"].value), 0, "attn")
        ws = o_poll(
            c,
            [(src_reg, mine.select(src * (MAX_TOKENS * HIDDEN // 2) + pb + PW * q, pb + PW * q), PW) for q in range(PAIRS // PW) for src in range(W)],
            max(8, (PAIRS // PW) * W),
        )  # fmt: skip
    elif const_expr(O_SELF and W > 1):
        ws = o_poll_self(c, t, e0, PAIRS // PW, PW)
    else:
        if const_expr(c.get("orot", False)):
            # (ATTNX_OROT) this layer's slot of ``attn_rot_s``: the same columns' words, no re-arm here (OROT 3: this
            # thread's ``layer.orot_tail`` at the launch's end; 1 / 2: ``layer.orot_rearm`` a step ahead)
            specs = orot_specs(c["own_rot"], c["mb"].tag, c["layer"], W, S, t, e0)
        elif const_expr(ATTN_CM):
            OC = o_ctas(S)
            specs = [
                (own, attn_at(src, t, e0 + 2 * PW * q, OC) // 2, PW)
                for q in range(PAIRS // PW)
                for src in range(W)
            ]
        else:
            specs = [
                (own, src * (MAX_TOKENS * HIDDEN // 2) + pb + PW * q, PW)
                for q in range(PAIRS // PW)
                for src in range(W)
            ]
        if const_expr(c.get("orot", False)):
            ws = []
            bo_ = min(16, max(8, (PAIRS // PW) * W))
            for b0 in range_constexpr(0, len(specs), bo_):
                ws += c["poll_sent_words"](specs[b0 : b0 + bo_], rearm=False, limit=bo_)
        elif const_expr("msk" in FANOUT and not O_SENT and not OSR and len(specs) <= 16):
            ws = c["poll_masked"](specs, limit=len(specs))  # (FANOUT "msk") re-polls only the late words
        else:
            ws = o_poll(c, specs, min(16, max(8, (PAIRS // PW) * W)))
    stamp(c, 8)  # every rank's partial o rows arrived (thread 0's columns)
    v = []
    for j in range_constexpr(PAIRS):
        acc0, acc1 = bf2_f32(ws[(j // PW) * W][j % PW])
        f0, f1 = acc0, acc1
        for src in range_constexpr(1, W):
            lo, hi = bf2_f32(ws[(j // PW) * W + src][j % PW])
            acc0 = acc0 + lo
            acc1 = acc1 + hi
        if const_expr(rsag(S) and W > 1):
            # the owner's sum, or the owner's already rounded value (bf16_round leaves it as is)
            acc0 = mine.select(acc0, f0)
            acc1 = mine.select(acc1, f1)
        v += [bf16_round(acc0), bf16_round(acc1)]
    rf = relfirst(S, W)
    if const_expr(rsag(S) and W > 1 and not rf):
        if mine:
            for p in range_constexpr(W):
                o_put(c, c["peer_ared"][p], t * HIDDEN + e0, v)  # the all-gather half
    # ``stage_x32``'s inputs: alpha st in fp32, and v as it is (bf16)
    if const_expr(c["fp8_pool"]):
        # (FP8R) as tagged pairs: this thread's column pair e0 / 2, no release needed before the sums' put
        assert NC == 2 and not rf and not (rsag(S) and W > 1), (NC, rf)
        cpi = t * (HIDDEN // 2) + e0 // 2
        c["put_words"](c["xta"], cpi * 2, [(al[0] * st[0]).bitcast(fx.Int32), (al[1] * st[1]).bitcast(fx.Int32)])
        c["put_words"](c["xtv"], cpi, [bf16_pair(v[0], v[1]).bitcast(fx.Int32)])
    else:
        st_f32(xbuf, t * HIDDEN + e0, [al[k] * st[k] for k in range(NC)], CM_DEV)
        st_words(xbuf2, (t * HIDDEN + e0) // 2, [bf16_pair(v[2 * k], v[2 * k + 1]).bitcast(fx.Int32) for k in range(PAIRS)], CM_DEV)  # fmt: skip
    if const_expr(rf):
        # (RELFIRST) the x halves out and released first: the all-gather pushes below then never sit in front of
        # the ss put's release (the peers poll the tagged ``ared`` words: no ordering of their own)
        release_stores()
        if mine:
            for p in range_constexpr(W):
                o_put(c, c["peer_ared"][p], t * HIDDEN + e0, v)  # the all-gather half
    ssp, A_, B_, C_ = fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0)
    for k in range_constexpr(NC):
        ssp = ssp + v[k] * v[k]
        A_ = A_ + (al[k] * st[k]) * (al[k] * st[k])
        B_ = B_ + al[k] * be[k] * st[k] * v[k]
        C_ = C_ + (be[k] * v[k]) * (be[k] * v[k])
    ssp, A_, B_, C_ = block_sum4(c, ssp, A_, B_, C_, rel=not rf and not c["fp8_pool"])
    if tid < 4:
        put(ss_mb, (t * A_PARTS_MAX + part) * 4 + tid, (tid == 0).select(ssp, (tid == 1).select(A_, (tid == 2).select(B_, C_))))  # fmt: skip
    if const_expr(OSR):
        # (ATTNX_OSR) this thread's words of this layer's copy back to SENT, after the ss put: the stream update's
        # release (``stage_a_part_res``, before the res flag) covers them, ahead of layer + 2's pushes
        osr_rearm(c, specs)
    return v


@flyc.jit
def stage_a_part_split(c, t, part):
    """``stage_a_part`` (one-stage form) on waves WAVES / 2 .. (FANOUT "split", ``bsplit``): with H = THREADS / 2,
    thread H + i does the columns of threads i and H + i: one poll of both threads' specs, their sums and x halves,
    and the four norm sums from both threads' wave sums, stored to the waves' ``red`` slots and added in wave order
    (the additions ``block_sum4`` makes). Waves 0 .. WAVES / 2 pushed this CTA's o rows (``o_push_all``): they poll,
    store and release nothing here. Returns both threads' v (thread i's, then H + i's; zeros on the first half)."""
    S, tid, W = c["S"], c["tid"], c["W"]
    assert not OSR, "ATTNX_OSR: not with FANOUT split (stage_a_part_split)"
    assert not c.get("orot", False), "ATTNX_OROT: not with FANOUT split (stage_a_part_split)"
    lane, wave, red, put = c["lane"], c["wave"], c["red"], c["put"]
    own, ss_mb, xbuf, xbuf2 = c["own_attn"], c["ss"], c["xbuf"], c["xbuf2"]
    a = c["args"]
    A_PARTS = a_parts(S)
    PAIRS = A_PAIRS_MAX // A_PARTS
    NC = 2 * PAIRS  # columns a thread
    PW = 2 if PAIRS % 2 == 0 else 1  # pairs a spec
    H, HW = THREADS // 2, WAVES // 2
    OC = o_ctas(S)
    iprefetch()  # (SGLANG_AMD_MONO_MUSE_IPF) the boundary's code after the wait
    v = [fx.Float32(0.0) for _ in range(2 * NC)]
    if tid >= H:
        e0s = [part * (HIDDEN // A_PARTS) + (tid - H + h * H) * NC for h in range(2)]
        # both halves' operands before the poll (as ``stage_a_part`` loads its own): off the o arrival -> x path
        als = [ld_f32(a["alpha"], e0s[h], NC) for h in range(2)]
        bes = [ld_f32(a["beta"], e0s[h], NC) for h in range(2)]
        sts = [ld_f32(a["res"], t * HIDDEN + e0s[h], NC, CM_DEV) for h in range(2)]
        if const_expr(ATTN_CM):
            specs = [(own, attn_at(src, t, e0s[h] + 2 * PW * q, OC) // 2, PW) for h in range(2) for q in range(PAIRS // PW) for src in range(W)]  # fmt: skip
        else:
            specs = [(own, src * (MAX_TOKENS * HIDDEN // 2) + (t * HIDDEN + e0s[h]) // 2 + PW * q, PW) for h in range(2) for q in range(PAIRS // PW) for src in range(W)]  # fmt: skip
        if const_expr("msk" in FANOUT and not O_SENT):
            ws = c["poll_masked"](specs, limit=len(specs))
        else:
            ws = o_poll(c, specs, len(specs))
        NS = (PAIRS // PW) * W  # specs a thread's columns
        vh = []
        for h in range_constexpr(2):
            e0, al, be, st = e0s[h], als[h], bes[h], sts[h]
            vk = []
            for j in range_constexpr(PAIRS):
                acc0, acc1 = bf2_f32(ws[h * NS + (j // PW) * W][j % PW])
                for src in range_constexpr(1, W):
                    lo, hi = bf2_f32(ws[h * NS + (j // PW) * W + src][j % PW])
                    acc0 = acc0 + lo
                    acc1 = acc1 + hi
                vk += [bf16_round(acc0), bf16_round(acc1)]
            st_f32(xbuf, t * HIDDEN + e0, [al[k] * st[k] for k in range(NC)], CM_DEV)
            st_words(xbuf2, (t * HIDDEN + e0) // 2, [bf16_pair(vk[2 * k], vk[2 * k + 1]).bitcast(fx.Int32) for k in range(PAIRS)], CM_DEV)  # fmt: skip
            ssp, A_, B_, C_ = fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0)
            for k in range_constexpr(NC):
                ssp = ssp + vk[k] * vk[k]
                A_ = A_ + (al[k] * st[k]) * (al[k] * st[k])
                B_ = B_ + al[k] * be[k] * st[k] * vk[k]
                C_ = C_ + (be[k] * vk[k]) * (be[k] * vk[k])
            ws4 = [butterfly(x, WAVE_OFFSETS) for x in (ssp, A_, B_, C_)]
            if lane == 0:
                for q in range_constexpr(4):
                    fx.ptr_store(ws4[q], red + (q * WAVES + wave - HW + h * HW))
            vh += vk
        v = vh
        release_stores()
    lds_barrier()
    stamp(c, 8)  # every rank's partial o rows arrived (the boundary's waves)
    outs = []
    for q in range_constexpr(4):
        tot = fx.ptr_load(red + q * WAVES)
        for w in range_constexpr(1, WAVES):
            tot = tot + fx.ptr_load(red + (q * WAVES + w))
        outs.append(tot)
    if (tid >= H) & (tid < H + 4):
        k4 = tid - H
        put(ss_mb, (t * A_PARTS_MAX + part) * 4 + k4, (k4 == 0).select(outs[0], (k4 == 1).select(outs[1], (k4 == 2).select(outs[2], outs[3]))))  # fmt: skip
    return v


@flyc.jit
def stage_a_part_res(c, t, part, v):
    """The rest of boundary part ``part`` of token ``t``, after the CTA's pooler job:
    ``v`` (this part's all-reduced o columns, kept from ``stage_a_part``: the peers'
    pushes are not read again, so a rank already in its next step may overwrite them), the
    parts' sums of squares (``ss``), the post norm without weight, the stream updated
    in place (fp32), the next K1's first half (deferred K1), the (token, part) flag
    (``resflag``)."""
    S, tid, W = c["S"], c["tid"], c["W"]
    put, poll = c["put"], c["poll"]
    own, ss_mb, resflag = c["own_attn"], c["ss"], c["resflag"]
    a = c["args"]
    A_PARTS = a_parts(S)
    PAIRS = A_PAIRS_MAX // A_PARTS
    NC = 2 * PAIRS
    e0 = part * (HIDDEN // A_PARTS) + tid * NC
    al = ld_f32(a["alpha"], e0, NC)
    be = ld_f32(a["beta"], e0, NC)
    st = ld_f32(a["res"], t * HIDDEN + e0, NC, CM_DEV)
    if const_expr(c["defer_k1"]):
        npw1 = ld_bf(a["npw"], e0, NC)
        al2 = ld_f32(a["alpha2"], e0, NC)
    if const_expr(S == 1):
        # ``wait_x`` already polled ``ss_mb`` and stored this token's exact ``rstd`` into LDS ``misc``.
        # Gated to S == 1 so S >= 4 keeps ``misc`` dead across ``stage_passes``/``stage_pred``.
        rstd = fx.ptr_load(c["misc"] + (SCAL0 + 2 * t))
        if const_expr(A_PARTS > 1):
            stamp(c, 9)  # the parts' norm sums arrived
    elif const_expr(A_PARTS > 1 and SS1W):
        # (SS1W) wave 0 polls the parts' sums and puts this token's rstd in ``misc`` (the S == 1 slot: wait_x, where
        # it runs on this CTA, stores the same bits there); the other waves read it after the barrier
        if tid < WAVE:
            got = poll(
                [(ss_mb, (t * A_PARTS_MAX + q) * 4, 2) for q in range(A_PARTS)],
                batch=A_PARTS,
            )
            tot = fx.Float32(0.0)
            for q in range_constexpr(A_PARTS):
                tot = tot + got[q][0].bitcast(fx.Float32)
            if tid == 0:
                fx.ptr_store(hw_rsq(tot / float(HIDDEN) + POST_EPS), c["misc"] + (SCAL0 + 2 * t))
        lds_barrier()
        stamp(c, 9)  # the parts' norm sums arrived
        rstd = fx.ptr_load(c["misc"] + (SCAL0 + 2 * t))
    elif const_expr(A_PARTS > 1):
        got = poll(
            [(ss_mb, (t * A_PARTS_MAX + q) * 4, 2) for q in range(A_PARTS)],
            batch=A_PARTS,
        )
        stamp(c, 9)  # the parts' norm sums arrived
        tot = fx.Float32(0.0)
        for q in range_constexpr(A_PARTS):
            tot = tot + got[q][0].bitcast(fx.Float32)
        rstd = hw_rsq(tot / float(HIDDEN) + POST_EPS)
    else:
        tot = fx.Float32(0.0)
        for k in range_constexpr(NC):
            tot = tot + v[k] * v[k]
        tot = block_sum(c, tot, 0)
        rstd = hw_rsq(tot / float(HIDDEN) + POST_EPS)
    n = [bf16_round(v[k] * rstd) for k in range(NC)]
    new = [al[k] * st[k] + be[k] * n[k] for k in range(NC)]
    st_f32(a["res"], t * HIDDEN + e0, new, CM_DEV)
    if const_expr(c["defer_k1"]):
        c1w = [bf16_pair(npw1[2 * k] * al2[2 * k] * new[2 * k], npw1[2 * k + 1] * al2[2 * k + 1] * new[2 * k + 1]).bitcast(fx.Int32) for k in range(PAIRS)]  # fmt: skip
        st_words(c["c1"], (t * HIDDEN + e0) // 2, c1w, CM_DEV)
    release_stores()
    lds_barrier()
    if tid == 0:
        put(
            resflag, (t * A_PARTS + part) * FLAG_STRIDE, fx.Int32(1)
        )  # the stream's part (and c1) is out


@flyc.jit
def stage_a_part_res_split(c, t, part, v):
    """``stage_a_part_res`` on waves WAVES / 2 .. (FANOUT "split"): thread H + i updates the columns of threads i and
    H + i from ``v`` (``stage_a_part_split``'s); the parts' norm sums polled by those waves only (no remote store of
    theirs in flight), the (token, part) flag from thread H after their release."""
    S, tid = c["S"], c["tid"]
    put, poll = c["put"], c["poll"]
    ss_mb, resflag = c["ss"], c["resflag"]
    a = c["args"]
    A_PARTS = a_parts(S)
    PAIRS = A_PAIRS_MAX // A_PARTS
    NC = 2 * PAIRS
    H = THREADS // 2
    if tid >= H:
        # both halves' operands before the ss poll (as ``stage_a_part_res``): off the ss arrival -> res / c1 path
        e0s = [part * (HIDDEN // A_PARTS) + (tid - H + h * H) * NC for h in range(2)]
        als = [ld_f32(a["alpha"], e0s[h], NC) for h in range(2)]
        bes = [ld_f32(a["beta"], e0s[h], NC) for h in range(2)]
        sts = [ld_f32(a["res"], t * HIDDEN + e0s[h], NC, CM_DEV) for h in range(2)]
        if const_expr(c["defer_k1"]):
            npws = [ld_bf(a["npw"], e0s[h], NC) for h in range(2)]
            al2s = [ld_f32(a["alpha2"], e0s[h], NC) for h in range(2)]
        got = poll(
            [(ss_mb, (t * A_PARTS_MAX + q) * 4, 2) for q in range(A_PARTS)],
            batch=A_PARTS,
        )
        tot = fx.Float32(0.0)
        for q in range_constexpr(A_PARTS):
            tot = tot + got[q][0].bitcast(fx.Float32)
        rstd = hw_rsq(tot / float(HIDDEN) + POST_EPS)
        for h in range_constexpr(2):
            e0, al, be, st = e0s[h], als[h], bes[h], sts[h]
            n = [bf16_round(v[h * NC + k] * rstd) for k in range(NC)]
            new = [al[k] * st[k] + be[k] * n[k] for k in range(NC)]
            st_f32(a["res"], t * HIDDEN + e0, new, CM_DEV)
            if const_expr(c["defer_k1"]):
                npw1, al2 = npws[h], al2s[h]
                c1w = [bf16_pair(npw1[2 * k] * al2[2 * k] * new[2 * k], npw1[2 * k + 1] * al2[2 * k + 1] * new[2 * k + 1]).bitcast(fx.Int32) for k in range(PAIRS)]  # fmt: skip
                st_words(c["c1"], (t * HIDDEN + e0) // 2, c1w, CM_DEV)
        release_stores()
    lds_barrier()
    stamp(c, 9)  # the parts' norm sums arrived
    if tid == H:
        put(resflag, (t * A_PARTS + part) * FLAG_STRIDE, fx.Int32(1))  # the stream's part (and c1) is out


# ---------------------------------------------------------------- router and pooler GEMVs
SCAL0 = 0  # misc floats: a token's (rstd, rstd2) at 2 t
SUMS0 = 2 * MAX_TOKENS  # then the (token, part) norm sums, 4 each


@flyc.jit
def wait_x(c):
    """Every (token, part)'s four norm sums (stored after its x halves: their flag;
    one round, two words a thread), then each token's rstd (the post norm) and rstd2
    (the pre-FFN norm) into LDS (``misc``) for ``stage_x32``. When ``NP <= WAVE``
    (all S <= 8), wave 0 polls all 4 words per (token, part) and computes (rstd, rstd2)
    in exact part order with a single ``lds_barrier()``."""
    S, tid, ss_mb, misc, poll = c["S"], c["tid"], c["ss"], c["misc"], c["poll"]
    A_PARTS = a_parts(S)
    NP = S * A_PARTS
    iprefetch()  # (SGLANG_AMD_MONO_MUSE_IPF) the passes' code after the wait
    assert 2 * NP <= THREADS and SUMS0 + 4 * NP <= ROWS * MAX_TOKENS
    if const_expr(NP <= WAVE):
        if tid < NP:
            b_idx = ((tid // A_PARTS) * A_PARTS_MAX + tid % A_PARTS) * 4
            got = poll([(ss_mb, b_idx, 2), (ss_mb, b_idx + 2, 2)], batch=2)
            fx.ptr_store(got[0][0].bitcast(fx.Float32), misc + (SUMS0 + 4 * tid))
            fx.ptr_store(got[0][1].bitcast(fx.Float32), misc + (SUMS0 + 4 * tid + 1))
            fx.ptr_store(got[1][0].bitcast(fx.Float32), misc + (SUMS0 + 4 * tid + 2))
            fx.ptr_store(got[1][1].bitcast(fx.Float32), misc + (SUMS0 + 4 * tid + 3))
        rocdl.s_wait_dscnt(0)  # wave-0 LDS writes visible to wave 0 (no CTA barrier)
        if tid < S:
            tot, At, Bt, Ct = (
                fx.Float32(0.0),
                fx.Float32(0.0),
                fx.Float32(0.0),
                fx.Float32(0.0),
            )
            for q in range_constexpr(A_PARTS):
                b = misc + (SUMS0 + (tid * A_PARTS + q) * 4)
                tot = tot + fx.ptr_load(b)
                At = At + fx.ptr_load(b + 1)
                Bt = Bt + fx.ptr_load(b + 2)
                Ct = Ct + fx.ptr_load(b + 3)
            rstd = hw_rsq(tot / float(HIDDEN) + POST_EPS)
            tot2 = At + fx.Float32(2.0) * rstd * Bt + rstd * rstd * Ct
            fx.ptr_store(rstd, misc + (SCAL0 + 2 * tid))
            fx.ptr_store(
                hw_rsq(tot2 / float(HIDDEN) + RMS_EPS), misc + (SCAL0 + 2 * tid + 1)
            )
        lds_barrier()
        acquire_loads()
        return
    if const_expr(SS1W and NP == 2 * WAVE):
        # (SS1W) wave 0 alone: lane l polls (token, part)s l and l + WAVE, both halves (the same words and slots)
        if tid < WAVE:
            specs = []
            for h in range_constexpr(2):
                b_idx = (((tid + h * WAVE) // A_PARTS) * A_PARTS_MAX + (tid + h * WAVE) % A_PARTS) * 4
                specs += [(ss_mb, b_idx, 2), (ss_mb, b_idx + 2, 2)]
            got = poll(specs, batch=4)
            for h in range_constexpr(2):
                b = misc + (SUMS0 + 4 * (tid + h * WAVE))
                fx.ptr_store(got[2 * h][0].bitcast(fx.Float32), b)
                fx.ptr_store(got[2 * h][1].bitcast(fx.Float32), b + 1)
                fx.ptr_store(got[2 * h + 1][0].bitcast(fx.Float32), b + 2)
                fx.ptr_store(got[2 * h + 1][1].bitcast(fx.Float32), b + 3)
    else:
        if tid < 2 * NP:
            tq = tid // 2
            got = poll([(ss_mb, ((tq // A_PARTS) * A_PARTS_MAX + tq % A_PARTS) * 4 + 2 * (tid % 2), 2)])  # fmt: skip
            fx.ptr_store(got[0][0].bitcast(fx.Float32), misc + (SUMS0 + 2 * tid))
            fx.ptr_store(got[0][1].bitcast(fx.Float32), misc + (SUMS0 + 2 * tid + 1))
    lds_barrier()
    acquire_loads()
    if tid < S:
        tot, At, Bt, Ct = (
            fx.Float32(0.0),
            fx.Float32(0.0),
            fx.Float32(0.0),
            fx.Float32(0.0),
        )
        for q in range_constexpr(A_PARTS):
            b = misc + (SUMS0 + (tid * A_PARTS + q) * 4)
            tot = tot + fx.ptr_load(b)
            At = At + fx.ptr_load(b + 1)
            Bt = Bt + fx.ptr_load(b + 2)
            Ct = Ct + fx.ptr_load(b + 3)
        rstd = hw_rsq(tot / float(HIDDEN) + POST_EPS)
        tot2 = At + fx.Float32(2.0) * rstd * Bt + rstd * rstd * Ct
        fx.ptr_store(rstd, misc + (SCAL0 + 2 * tid))
        fx.ptr_store(
            hw_rsq(tot2 / float(HIDDEN) + RMS_EPS), misc + (SCAL0 + 2 * tid + 1)
        )
    lds_barrier()


def pool_tiles(c) -> int:
    """The pooler row tiles this rank works: all, or (``pshard``) its row slice's."""
    return P_TILES // c["W"] if c["pshard"] else P_TILES


def pool_max(c) -> int:
    """The most pooler tiles a CTA's job holds (``pool_split``), rounded to groups of G."""
    hv = pool_heavy(c)
    n = max(pool_split(j, pool_tiles(c), c["S"], c["rl"], pool_skip(c), c["pfirst"], *hv)[2] for j in range(NJ))
    return cdiv(n, G) * G


def pool_job(c):
    """This CTA's (K part, its index j among the part's CTAs, first pooler tile, pooler
    tiles) as traced values (``pool_split`` per j)."""
    bid = c["bid"]
    if const_expr(c["fp8_pool"]):
        part, j = fp8_part_j(bid)
        # (every j the same 8 tiles from 8 j: die d's row groups are rows 2048 d ..)
        assert all(pool_split(jj, pool_tiles(c), c["S"], c["rl"], pool_skip(c), c["pfirst"], *pool_heavy(c))[1:]
                   == (RING8 * jj, RING8) for jj in range(NJ)), "FP8R: 8 tiles a K part CTA"  # fmt: skip
        assert NJ * RING8 * ROWS == MOE_HIDDEN and NJ // 2 * RING8 * ROWS == FP8_DIE_ROWS
        return part, j, j * RING8, fx.Int32(RING8)
    part = bid % P_PARTS
    j = bid // P_PARTS
    p0, cnt = fx.Int32(0), fx.Int32(0)
    hv = pool_heavy(c)
    for jj in range(NJ):
        _, s0, n0 = pool_split(jj, pool_tiles(c), c["S"], c["rl"], pool_skip(c), c["pfirst"], *hv)
        p0 = (j == jj).select(fx.Int32(s0), p0)
        cnt = (j == jj).select(fx.Int32(n0), cnt)
    return part, j, p0, cnt


def pass_descs(c):
    """This CTA's pooler job as ring tiles: its pooler tiles p0 .. p0 + cnt in groups of G (a
    tile past the job or the table: clamped, computed, not published)."""
    a = c["args"]
    part, j, p0, cnt = pool_job(c)
    descs = []
    n = pool_tiles(c)
    if const_expr(c["fp8_pool"]):
        # (FP8R) the packed copy's (row tile, K slice) blocks (``fp8_quant.pack_fp8_pool_gfx1250``), RTILE8 bytes a wave
        for i in range(pool_max(c)):
            tile = fx.min(p0 + i, n - 1)
            descs.append((a["w_pool"] + fx.Int64(tile * (ROWS * HIDDEN) + part * (WAVES * RTILE8)), RTILE8))
        return (part, j, p0, cnt), descs
    k0 = part * (K_PER_PART * 2)
    for i in range(pool_max(c)):
        tile = fx.min(p0 + i, n - 1)
        descs.append(
            (a["w_pool"] + fx.Int64(tile * (ROWS * HIDDEN * 2) + k0), HIDDEN * 2)
        )
    return (part, j, p0, cnt), descs


@flyc.jit
def stage_group(c, job, accs, g, ng=G, set0=0):
    """One pooler group of ``ng`` row tiles' accumulators (``accs[k][t]``, k the tile, t the token
    tile) summed over the waves through ``red`` (a set a tile, from set ``set0``) and published: the K eighth's
    partial rows in fp32 to ``pool`` [part][token][row] (the model rounds the pooled row once,
    after the whole K sum: ``stage_pred`` / ``stage_xn``)."""
    S, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    pool = c["pool"]
    part, j, p0, cnt = job
    fr = c["fp8_pool"]  # (fp8_pool: the index math from an opaque tid, ``fp8_tid``)
    if const_expr(fr):
        tid = fp8_tid(c)
    for ps in range_constexpr(token_tiles(S)):
        t0 = ps * TILE
        nt = min(TILE, S - t0)
        for k in range_constexpr(ng):
            fx.ptr_store(
                accs[k][ps], red + ((set0 + k) * RED_FLOATS + ((tid if fr else (wave * WAVE + lane)) * ACC))
            )
        lds_barrier()
        # thread (tile k, token tk, row pair rp)
        for rnd in range_constexpr(cdiv(ng * TILE * (ROWS // 2), THREADS)):
            i = tid + rnd * THREADS
            k = i // (TILE * (ROWS // 2))
            tk = (i // (ROWS // 2)) % TILE
            rp = (i % (ROWS // 2)) * 2
            gi = g * ng + k
            if (k < ng) & (tk < nt) & (gi < cnt):
                rb = red + (set0 + k) * RED_FLOATS
                prow = (p0 + gi) * ROWS + rp
                vals = [wmma_row_sum(rb, rp, tk), wmma_row_sum(rb, rp + 1, tk)]
                c["put_words"](pool, (part * MAX_TOKENS + t0 + tk) * MOE_HIDDEN + prow, [vals[0].bitcast(fx.Int32), vals[1].bitcast(fx.Int32)])  # fmt: skip
        lds_barrier()  # ``red`` is reused by the next round


def local_start(c):
    """The rank's first expert: the launch's ``local_start`` argument (the model's), else rank EXPERTS / npes (a
    K2 launch on its own)."""
    ls = c["args"].get("local_start")
    return fx.Int32(c["rank"]) * (EXPERTS // c["W"]) if ls is None else ls


def router_w(c, job, vr=0):
    """The fp32 router's weights this thread holds for its CTA's router job: its two k rows (the part's k ``tid``
    and ``tid`` + THREADS) x the CTA's R32_Q experts (the rank's slice ``local_start`` + R32_LOCAL vr .., CTA j's
    quad): two 16 B loads of the model's own [HIDDEN][EXPERTS] fp32 router, and the quad's first expert. A CTA
    past the part's router jobs loads the last job's (unused)."""
    a, tid = c["args"], c["tid"]
    part, j, _, _ = job
    e0 = router_e0(c, j, vr)
    k0 = part * K_PER_PART + tid
    rs = None
    if const_expr(c["rskip"]):
        # K2Build.rskip: a CTA without a router job reads an empty buffer (its loads return 0, no memory traffic)
        live = router_slot(c, j) >= 0
        rs = rsrc(a["w_router"], live.select(fx.Int64(HIDDEN * EXPERTS * 4), fx.Int64(0)))
    if const_expr(c["fp8_pool"]):
        # (FP8R) the packed router copy (``router_pk``)
        return (
            ld_f32(a["w_router"], router_pk(part, tid, e0), R32_Q, rs=rs),
            ld_f32(a["w_router"], router_pk(part, tid + THREADS, e0), R32_Q, rs=rs),
            e0,
        )
    return (
        ld_f32(a["w_router"], k0 * EXPERTS + e0, R32_Q, rs=rs),
        ld_f32(a["w_router"], (k0 + THREADS) * EXPERTS + e0, R32_Q, rs=rs),
        e0,
    )


def router_pk(part, kk, e0):
    """(FP8R) Float index of (K part ``part``, k ``kk``, experts ``e0`` .. + R32_Q) in the packed router copy
    (``fp8_quant.pack_router_gfx1250``): a wave's 32 k rows are 512 contiguous bytes. The same fp32 values."""
    return ((part * (EXPERTS // R32_Q) + (e0 >> 2)) * K_PER_PART + kk) * R32_Q


def router_slices(c) -> int:
    """Router jobs a router CTA runs: the rank's slices of R32_LOCAL experts (1 at TP8, 2 at TP4); with ``rl``
    (K2Build.rlocal), every expert in slices of ``rl`` R32_Q."""
    if c["rl"]:
        return EXPERTS // (c["rl"] * R32_Q)
    return EXPERTS // (c["W"] * R32_LOCAL)


def router_e0(c, j, vr):
    """The first expert of CTA index ``j``'s router job ``vr`` (traced): the rank's slice ``local_start`` +
    R32_LOCAL vr .., or with ``rl`` every expert's slice rl R32_Q vr ..; the CTA's quad in it."""
    if const_expr(c["rl"]):
        return fx.Int32(c["rl"] * R32_Q * vr) + R32_Q * fx.max(router_slot(c, j), fx.Int32(0))
    return local_start(c) + R32_LOCAL * vr + R32_Q * fx.max(router_slot(c, j), fx.Int32(0))


def router_ws(c, job):
    """``router_w`` of every slice of the CTA's router jobs, issued together: a later slice's loads issued after
    the first job's logit pushes waited behind those remote stores (a router CTA took 8 us vs 2 at TP4)."""
    return [router_w(c, job, vr) for vr in range(router_slices(c))]


def router_prefetch(c, job):
    """The lines ``router_w`` reads, into GL2 ahead of the norm sums' wait (no counter moves)."""
    a, tid = c["args"], c["tid"]
    part, j, _, _ = job
    for vr in range(router_slices(c)):
        e0 = router_e0(c, j, vr)
        if const_expr(c["fp8_pool"]):
            for kk in (tid, tid + THREADS):
                l2_prefetch(fx.Int64(a["w_router"]) + fx.Int64(router_pk(part, kk, e0) * 4))  # (the packed copy)
        else:
            k0 = part * K_PER_PART + tid
            for kk in (k0, k0 + THREADS):
                l2_prefetch(fx.Int64(a["w_router"]) + fx.Int64((kk * EXPERTS + e0) * 4))


def xtag_poll(c, part):
    """(FP8R) ``stage_x32``'s operands, polled before the norm sums' wait: beta / pre_w and the tokens' tagged x
    words. Returns (be, pw, s1, vv) as ``stage_x32`` loads them."""
    S, a = c["S"], c["args"]
    tid = fp8_tid(c)
    QK = K_PER_PART // 4
    TPR = THREADS // QK
    k4 = tid % QK
    k = part * K_PER_PART + 4 * k4
    be = ld_f32(a["beta"], k, 4)
    pw = ld_bf(a["pre_w"], k, 4)
    ts = [fx.min(tid // QK + TPR * r, S - 1) for r in range(cdiv(S, TPR))]
    cp0 = k // 2
    specs = []
    for t in ts:
        cpi = t * (HIDDEN // 2) + cp0
        specs += [(c["xta"], cpi * 2, 2), (c["xta"], (cpi + 1) * 2, 2), (c["xtv"], cpi, 2)]
    got = c["poll"](specs, batch=6)
    s1, vv = [], []
    for r in range(len(ts)):
        g0, g1, gv = got[3 * r], got[3 * r + 1], got[3 * r + 2]
        s1.append([g0[0].bitcast(fx.Float32), g0[1].bitcast(fx.Float32), g1[0].bitcast(fx.Float32), g1[1].bitcast(fx.Float32)])  # fmt: skip
        lo0, hi0 = bf2_f32(fx.Int32(gv[0]))
        lo1, hi1 = bf2_f32(fx.Int32(gv[1]))
        vv.append([lo0, hi0, lo1, hi1])
    return be, pw, s1, vv


@flyc.jit
def stage_x32(c, part):
    """Every token's x over K eighth ``part`` into LDS, made as the model makes it: nb = bf16(v rstd), stream' =
    alpha st + beta nb, x32 = stream' rstd2 pre_w in fp32, from the boundary's ``xbuf`` (alpha st, fp32) and
    ``xbuf2`` (v, bf16) and the token's scalars (``wait_x``). ``red`` [token][k] takes x32 (the router's operand),
    ``xs`` [token][k / 2] its bf16 pairs (the pooler's B rows, one rounding; a token's row XS_PITCH floats). A
    thread takes four k of a token a round."""
    S, tid, xs, red, misc = c["S"], c["tid"], c["xs"], c["red"], c["misc"]
    a = c["args"]
    QK = K_PER_PART // 4  # four-k units a token
    TPR = THREADS // QK  # tokens a round
    assert THREADS % QK == 0 and S * K_PER_PART <= RED_SETS * RED_FLOATS, S
    k4 = tid % QK
    k = part * K_PER_PART + 4 * k4
    rounds = cdiv(S, TPR)
    ts = [fx.min(tid // QK + TPR * r, S - 1) for r in range(rounds)]
    if const_expr(c["fp8_pool"]):
        be, pw, s1, vv = c["xt_pre"]  # (FP8R) polled before the norm sums' wait (``xtag_poll``)
    else:
        be = ld_f32(a["beta"], k, 4)
        pw = ld_bf(a["pre_w"], k, 4)
        s1 = [ld_f32(c["xbuf"], t * HIDDEN + k, 4, CM_DEV) for t in ts]
        vv = [ld_bf(c["xbuf2"], t * HIDDEN + k, 4, CM_DEV) for t in ts]
    for r in range_constexpr(rounds):
        t = ts[r]
        rstd = fx.ptr_load(misc + (SCAL0 + 2 * t))
        rstd2 = fx.ptr_load(misc + (SCAL0 + 2 * t + 1))
        x32 = [
            ((s1[r][q] + be[q] * bf16_round(vv[r][q] * rstd)) * rstd2) * pw[q]
            for q in range(4)
        ]
        if tid // QK + TPR * r < S:
            fx.ptr_store(
                fx.Vector.from_elements(x32, fx.Float32),
                red + (t * K_PER_PART + 4 * k4),
            )
            fx.ptr_store(
                fx.Vector.from_elements(
                    [bf16_pair(x32[0], x32[1]), bf16_pair(x32[2], x32[3])], fx.Float32
                ),
                xs + (t * XS_PITCH + 2 * k4),
            )
    lds_barrier()


def x_ops32(c, part, t0):
    """Token tile t0 .. t0 + 16's x over the CTA's K eighth, this wave's steps, as the WMMA's B operands from
    ``stage_x32``'s bf16 rows in ``xs`` (lane l16's token, clamped; lane half h holds K 16 h ..)."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    tl = fx.min(t0 + lane % 16, S - 1)
    base = lds_addr(c["xs"]) + tl * (XS_PITCH * 4)
    out = []
    for kc in range_constexpr(P_STEPS):
        at = base + ((wave * P_STEPS + kc) * K_STEP + 16 * (lane // 16)) * 2
        out.append(_cat2(lds_load16(at), lds_load16(at + 16)))
    return out


@flyc.jit
def stage_router_sh(c, job, w):
    """This CTA's router job (``w`` = ``router_w``): R32_Q experts of the rank's slice over the part's K for
    every token. A thread's two k rows as fp32 multiply-adds against x32 (``red``), its R32_Q sums a token to
    ``rdump``; wave i then sums token i's THREADS partials (thread order, then the lanes by butterflies: one
    order whatever the rank), and the sums go to every rank's ``lgx`` [part][token][expert] as tagged pairs, a
    wave to one rank (``wave_rank``)."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    if const_expr(c["fp8_pool"]):
        tid = fp8_tid(c)
        lane = tid % WAVE
    red, rdump, sig = c["red"], c["rdump"], c["sig"]
    part = job[0]
    w0, w1, e0 = w
    V4 = fx.Vector.make_type(4, fx.Float32)
    assert S * R32_Q <= EXPERTS and 2 * S <= THREADS // (1 if c["rl"] else c["W"]), S
    for b0 in range_constexpr(0, S, RD_TOK):
        nb = min(RD_TOK, S - b0)
        for i in range_constexpr(nb):
            x0 = fx.ptr_load(red + ((b0 + i) * K_PER_PART + tid))
            x1 = fx.ptr_load(red + ((b0 + i) * K_PER_PART + tid + THREADS))
            fx.ptr_store(
                fx.Vector.from_elements(
                    [w0[q] * x0 + w1[q] * x1 for q in range(R32_Q)], fx.Float32
                ),
                rdump + (i * THREADS + tid) * R32_Q,
            )
        lds_barrier()
        if wave < nb:
            sums = [fx.Float32(0.0) for _ in range(R32_Q)]
            for m in range_constexpr(WAVES):
                pv = fx.Vector(
                    fx.ptr_load(
                        rdump + (wave * THREADS + lane + WAVE * m) * R32_Q,
                        result_type=V4,
                    )
                )
                sums = [sums[q] + fx.Float32(pv[q]) for q in range(R32_Q)]
            tots = [butterfly(sv, WAVE_OFFSETS) for sv in sums]
            if lane == 0:
                fx.ptr_store(
                    fx.Vector.from_elements(tots, fx.Float32), sig + (b0 + wave) * R32_Q
                )
        lds_barrier()
    if const_expr(c["rl"]):
        # every expert's logits on this rank: this GPU's ``lgl`` only (device scope)
        if tid < 2 * S:
            tok, pr = tid // 2, tid % 2
            v0 = fx.ptr_load(sig + (tok * R32_Q + 2 * pr))
            v1 = fx.ptr_load(sig + (tok * R32_Q + 2 * pr + 1))
            c["put_words"](c["lgl"], (part * MAX_TOKENS + tok) * EXPERTS + e0 + 2 * pr, [v0.bitcast(fx.Int32), v1.bitcast(fx.Int32)])  # fmt: skip
    else:
        dest, td, _ = wave_rank(c, c["W"])
        if td < 2 * S:
            tok, pr = td // 2, td % 2
            v0 = fx.ptr_load(sig + (tok * R32_Q + 2 * pr))
            v1 = fx.ptr_load(sig + (tok * R32_Q + 2 * pr + 1))
            region = preg(rank_base(c["bases"], dest), c["sy"]["lgx"][0], "lgx")
            c["put_words"](region, (part * MAX_TOKENS + tok) * EXPERTS + e0 + 2 * pr, [v0.bitcast(fx.Int32), v1.bitcast(fx.Int32)])  # fmt: skip


@flyc.jit
def stage_router8(c, job, ws):
    """(FP8R) All of ``router_jobs``' slices in one LDS round, with ``stage_router_sh``'s summation order for each."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    tid = fp8_tid(c)
    lane = tid % WAVE
    red, rdump, sig, ring = c["red"], c["rdump"], c["sig"], c["ring"]
    part = job[0]
    nv = len(ws)
    U = nv * S
    UF = THREADS * R32_Q  # floats a unit
    nr = k2_rdump_floats(S) // UF  # units in ``rdump``
    assert c["rl"] and U <= nr + WAVES * RING * RTILE_BYTES // 4 // UF and U * R32_Q <= EXPERTS, (U, nr)

    def unit_ptr(u):
        return rdump + u * UF if u < nr else ring + (u - nr) * UF

    xs = [(fx.ptr_load(red + (i * K_PER_PART + tid)), fx.ptr_load(red + (i * K_PER_PART + tid + THREADS))) for i in range(S)]
    for v in range_constexpr(nv):
        w0, w1, _ = ws[v]
        for i in range_constexpr(S):
            x0, x1 = xs[i]
            fx.ptr_store(fx.Vector.from_elements([w0[q] * x0 + w1[q] * x1 for q in range(R32_Q)], fx.Float32),
                         unit_ptr(v * S + i) + tid * R32_Q)  # fmt: skip
    lds_barrier()
    for r in range_constexpr(cdiv(U, WAVES)):
        u = wave + r * WAVES
        if u < U:
            base = (u < nr).select(lds_addr(rdump) + u * (UF * 4), lds_addr(ring) + (u - nr) * (UF * 4))
            sums = [fx.Float32(0.0) for _ in range(R32_Q)]
            for m in range_constexpr(WAVES):
                pv = lds_load16(base + (lane + WAVE * m) * (R32_Q * 4))
                sums = [sums[q] + fx.Int32(pv[q]).bitcast(fx.Float32) for q in range(R32_Q)]
            tots = [butterfly(sv, WAVE_OFFSETS) for sv in sums]
            if lane == 0:
                fx.ptr_store(fx.Vector.from_elements(tots, fx.Float32), sig + u * R32_Q)
    lds_barrier()
    # every slice's logits: thread (slice, token, pair)
    if tid < 2 * U:
        v, rem = tid // (2 * S), tid % (2 * S)
        tok, pr = rem // 2, rem % 2
        u = v * S + tok
        e0 = ws[0][2]
        for vv in range_constexpr(1, nv):
            e0 = (v == vv).select(ws[vv][2], e0)
        v0 = fx.ptr_load(sig + (u * R32_Q + 2 * pr))
        v1 = fx.ptr_load(sig + (u * R32_Q + 2 * pr + 1))
        c["put_words"](c["lgl"], (part * MAX_TOKENS + tok) * EXPERTS + e0 + 2 * pr, [v0.bitcast(fx.Int32), v1.bitcast(fx.Int32)])  # fmt: skip


@flyc.jit
def router_jobs(c, job, ws):
    """The CTA's router job for the rank's slice (and, on a group of fewer ranks, for the slices the absent ranks
    would own: one job a slice; ``ws`` = ``router_ws``, every slice's weights in flight)."""
    for vr in range_constexpr(router_slices(c)):
        stage_router_sh(c, job, ws[vr])


def _pool_fast2(c) -> bool:
    """True when pshard pooler has at most 4 tiles/CTA (W == 8 -> 2 tiles on router CTAs,
    4 on non-router CTAs), so we split into groups of 2 and skip tiles 2..3 on router CTAs."""
    return c["pshard"] and pool_max(c) == 4 and RING >= 4


@flyc.jit
def stage_passes(c, first):
    """This CTA's router / pooler job (``first`` = ``passes_first``: its ring tiles, the first ones' copies in
    flight): x into LDS (``stage_x32``), the CTA's router job (the router CTAs of a K part: ``router_js``),
    then the pooler groups, G ring tiles a group (or 2-tile groups skipping dummy tiles when ``_pool_fast2``).
    With ``pfirst`` (K2Build.pfirst) the pooler groups come first: they reduce through ``red``'s sets from 2 on,
    past x32's (the router's operand, sets 0 and 1), and the router job runs after them."""
    S = c["S"]
    job, descs = first[0], first[1]
    part, cnt = job[0], job[3]
    pf = c["pfirst"]
    stage_x32(c, part)
    stamp(c, 24)  # x staged into LDS
    if const_expr(c["fp8_pool"]):
        # (FP8R) the pooler tiles first, then the router job
        xbs = [x_ops32(c, part, ps * TILE) for ps in range(token_tiles(S))]
        if const_expr(fused8(c)):
            pass8_fused(c, job, descs, xbs, first[2])  # (every CTA a router CTA: rl 32)
        else:
            pool_pass8(c, job, descs, xbs)
            if router_slot(c, job[1]) >= 0:
                stage_router8(c, job, first[2])
        stamp(c, 10)  # the router job done (thread 0's wave)
        stamp(c, 11)  # ... its logits pushed
        return
    if const_expr(not pf):
        if router_slot(c, job[1]) >= 0:
            router_jobs(c, job, first[2])
        stamp(c, 10)  # the router job done (thread 0's wave)
        stamp(c, 11)  # ... its logits pushed
    xbs = [x_ops32(c, part, ps * TILE) for ps in range(token_tiles(S))]
    assert not pf or (S * K_PER_PART <= 2 * RED_FLOATS and 2 + max(G, 2) <= RED_SETS), S
    s0 = 2 if pf else 0  # (pfirst: the groups reduce past x32's sets)
    if const_expr(_pool_fast2(c)):
        steps = len(xbs[0])

        def _tile_wmma(it):
            frags = [ring_frag(c, it, s).bitcast(fx.BFloat16) for s in range(steps)]
            accs = []
            for t in range_constexpr(len(xbs)):
                acc = fx.Vector.filled(ACC, 0.0, fx.Float32)
                for s in range_constexpr(steps):
                    acc = wmma_bf16(
                        frags[s], fx.Vector(xbs[t][s]).bitcast(fx.BFloat16), acc
                    )
                accs.append(acc)
            return accs

        # Group 0 (tiles 0..1): all CTAs; router CTAs issued 2 tiles, non-router CTAs issued 4.
        if cnt > 2:
            wait_lds_dma(3 * COPIES)
        else:
            wait_lds_dma(COPIES)
        acc0 = _tile_wmma(0)
        if cnt > 2:
            wait_lds_dma(2 * COPIES)
        else:
            wait_lds_dma(0)
        acc1 = _tile_wmma(1)
        stamp(c, 12)  # pooler group 0's WMMAs done
        stage_group(c, job, [acc0, acc1], 0, ng=2, set0=s0)
        stamp(c, 13)  # ... reduced and published
        # Group 1 (tiles 2..3): ONLY non-router CTAs (router CTAs skip 2 dummy HBM tiles + WMMAs!)
        if cnt > 2:
            wait_lds_dma(COPIES)
            acc2 = _tile_wmma(2)
            wait_lds_dma(0)
            acc3 = _tile_wmma(3)
            stamp(c, 14)  # pooler group 1's WMMAs done
            stage_group(c, job, [acc2, acc3], 1, ng=2, set0=s0)
            stamp(c, 15)  # ... reduced and published
        if const_expr(pf):
            if router_slot(c, job[1]) >= 0:
                router_jobs(c, job, first[2])
            stamp(c, 10)  # the router job done (thread 0's wave)
            stamp(c, 11)  # ... its logits pushed
        return
    for g in range_constexpr(len(descs) // G):
        accs = [ring_acc(c, descs, g * G + k, xbs) for k in range(G)]
        if const_expr(g < 2):
            stamp(c, 12 + 2 * g)  # pooler group g's WMMAs done (thread 0's wave)
        stage_group(c, job, accs, g, set0=s0)
        if const_expr(g < 2):
            stamp(c, 13 + 2 * g)  # ... reduced and published
    if const_expr(pf):
        if router_slot(c, job[1]) >= 0:
            router_jobs(c, job, first[2])
        stamp(c, 10)  # the router job done (thread 0's wave)
        stamp(c, 11)  # ... its logits pushed


@flyc.jit
def pass8_fused(c, job, descs, xbs, ws):
    """(FP8R, 8 rows) ``pool_pass8`` and ``stage_router8`` in one LDS round: two barriers instead of four, with the
    same sums. Each wave writes only its own region, after its own reads of it."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    ring, pool, put_words, red, rdump, sig = c["ring"], c["pool"], c["put_words"], c["red"], c["rdump"], c["sig"]
    part, j, p0, cnt = job
    UF = THREADS * R32_Q  # floats a unit
    nv = len(ws)
    wpitch = RING * RTILE_BYTES // 4  # floats a wave's ring region
    half = wpitch // 2
    CL = 2 * S  # a tile's real lanes (lane % 16 < S)
    assert S == 8 and TILE == 16 and len(descs) == RING8 and len(xbs) == 1 and nv == 2 and c["rl"], (S, nv)
    assert k2_rdump_floats(S) == S * UF and RING8 * CL * ACC <= half and S * WAVE * R32_Q <= half, (half,)
    bnd = bnd_cta(c)
    accs = [ring_acc8_b(c, descs, it, xbs, bnd)[0] for it in range(RING8)]  # (a boundary CTA's tiles 0 .. 3: rdump)
    stamp(c, 12)  # the pooler's WMMAs done (thread 0's wave)
    tid = fp8_tid(c)
    xs = [(fx.ptr_load(red + (i * K_PER_PART + tid)), fx.ptr_load(red + (i * K_PER_PART + tid + THREADS))) for i in range(S)]
    rocdl.s_wait_dscnt(0)  # this wave's reads of its ring are done before its region takes sums and units
    for v in range_constexpr(nv):
        w0, w1, _ = ws[v]
        for i in range_constexpr(S):
            x0, x1 = xs[i]
            pv = fx.Vector.from_elements([w0[q] * x0 + w1[q] * x1 for q in range(R32_Q)], fx.Float32)
            if const_expr(v == 0):
                fx.ptr_store(pv, rdump + (i * UF + tid * R32_Q))
            else:
                fx.ptr_store(pv, ring + (wave * wpitch + half + (i * WAVE + lane) * R32_Q))
    cl = (lane // 16) * S + lane % 16
    if lane % 16 < S:
        for k in range_constexpr(RING8):
            fx.ptr_store(accs[k], ring + (wave * wpitch + (k * CL + cl) * ACC))
    lds_barrier()
    # the publish: item (tile k, token tk, row pair rp), each row summed in wave order from 0
    n_items = RING8 * S * (ROWS // 2)
    V2F = fx.Vector.make_type(2, fx.Float32)
    for rnd in range_constexpr(cdiv(n_items, THREADS)):
        i = tid + rnd * THREADS
        k = i // (S * (ROWS // 2))
        tk = (i // (ROWS // 2)) % S
        rp = (i % (ROWS // 2)) * 2
        if i < n_items:
            off = (k * CL + (rp // 8) * S + tk) * ACC + rp % 8
            t0, t1 = fx.Float32(0.0), fx.Float32(0.0)
            for w in range_constexpr(WAVES):
                pv = fx.Vector(fx.ptr_load(ring + (w * wpitch + off), result_type=V2F))
                t0 = t0 + fx.Float32(pv[0])
                t1 = t1 + fx.Float32(pv[1])
            put_words(pool, (part * MAX_TOKENS + tk) * MOE_HIDDEN + (p0 + k) * ROWS + rp, [t0.bitcast(fx.Int32), t1.bitcast(fx.Int32)])  # fmt: skip
    stamp(c, 13)  # ... the publish issued (thread 0)
    # the units' sums: wave u sums unit u = (slice u / S, token u % S)
    u = wave
    sums = [fx.Float32(0.0) for _ in range(R32_Q)]
    for m in range_constexpr(WAVES):
        a0 = (u < S).select(lds_addr(rdump) + (u * UF + (lane + WAVE * m) * R32_Q) * 4,
                            lds_addr(ring) + (m * wpitch + half + ((u - S) * WAVE + lane) * R32_Q) * 4)  # fmt: skip
        pv = lds_load16(a0)
        sums = [sums[q] + fx.Int32(pv[q]).bitcast(fx.Float32) for q in range(R32_Q)]
    tots = [butterfly(sv, WAVE_OFFSETS) for sv in sums]
    if lane == 0:
        fx.ptr_store(fx.Vector.from_elements(tots, fx.Float32), sig + u * R32_Q)
    lds_barrier()
    U = nv * S
    if tid < 2 * U:
        v, rem = tid // (2 * S), tid % (2 * S)
        tok, pr = rem // 2, rem % 2
        uu = v * S + tok
        e0 = (v == 1).select(ws[1][2], ws[0][2])
        v0 = fx.ptr_load(sig + (uu * R32_Q + 2 * pr))
        v1 = fx.ptr_load(sig + (uu * R32_Q + 2 * pr + 1))
        put_words(c["lgl"], (part * MAX_TOKENS + tok) * EXPERTS + e0 + 2 * pr, [v0.bitcast(fx.Int32), v1.bitcast(fx.Int32)])  # fmt: skip


def fused8(c) -> bool:
    """(FP8R) The fused publish + router round (``pass8_fused``) at this build: 8 rows, every expert's logits."""
    return bool(c["fp8_pool"] and c["S"] == 8 and TILE == 16 and router_slices(c) == 2)


@flyc.jit
def pool_pass8(c, job, descs, xbs):
    """(FP8R) The CTA's 8 pooler tiles: the WMMAs, the accumulators through the consumed ring slots, and the K
    part's partial rows summed in wave order (``stage_group``'s order) and published to ``pool``."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    ring, pool, put_words = c["ring"], c["pool"], c["put_words"]
    part, j, p0, cnt = job
    assert len(descs) == RING8 and len(xbs) == 1, (len(descs), len(xbs))
    accs = [ring_acc8(c, descs, it, xbs)[0] for it in range(RING8)]
    stamp(c, 12)  # the pooler's WMMAs done (thread 0's wave)
    rocdl.s_wait_dscnt(0)  # this wave's reads of its ring are done before its slots take the sums
    wpitch = RING * RTILE_BYTES // 4  # floats between two waves' ring regions
    for k in range_constexpr(RING8):
        fx.ptr_store(accs[k], ring + (wave * wpitch + k * (RTILE8 // 4) + lane * ACC))
    lds_barrier()
    tid = fp8_tid(c)  # (the opaque thread index: ``fp8_tid``)
    n_items = RING8 * S * (ROWS // 2)
    for rnd in range_constexpr(cdiv(n_items, THREADS)):
        i = tid + rnd * THREADS
        k = i // (S * (ROWS // 2))
        tk = (i // (ROWS // 2)) % S
        rp = (i % (ROWS // 2)) * 2
        if i < n_items:
            rb = ring + k * (RTILE8 // 4)
            vals = [wmma_row_sum(rb, rp, tk, stride=wpitch), wmma_row_sum(rb, rp + 1, tk, stride=wpitch)]
            put_words(pool, (part * MAX_TOKENS + tk) * MOE_HIDDEN + (p0 + k) * ROWS + rp, [vals[0].bitcast(fx.Int32), vals[1].bitcast(fx.Int32)])  # fmt: skip
    lds_barrier()  # (the ring is reused: the next layer's stages)
    stamp(c, 13)  # ... reduced and published


@flyc.jit
def _ring_start_fast2(c, descs, cnt):
    ring_copy(c, 0, descs[0])
    ring_copy(c, 1, descs[1])
    if cnt > 2:
        ring_copy(c, 2, descs[2])
        ring_copy(c, 3, descs[3])
    rocdl.sched_barrier(0)


@flyc.jit
def bnd_pf8(c):
    """(FP8R) Prefetch half of a boundary CTA's 8 pooler tiles into GL2 from a non-boundary CTA of the same XCD."""
    S, bid, tid = c["S"], c["bid"], c["tid"]
    AP, NB = ap0(S), a_parts(S) * S
    NQ, NM = NB // 8, AP // 8
    LPT = WAVES * RTILE8 // PF_LINE  # lines a (tile, K part) block
    assert AP % 8 == 0 and NB % 8 == 0 and 2 * NQ <= NM and 4 * LPT == THREADS, (AP, NB, LPT)
    mr = (bid >> 3) - (NM - 2 * NQ)
    bb = AP + 8 * (mr >> 1) + (bid & 7)
    part, j = fp8_part_j(bb)
    tile = j * RING8 + 4 * (mr & 1) + tid // LPT
    if (bid < AP) & (mr >= 0):
        l2_prefetch(fx.Int64(c["args"]["w_pool"]) + fx.Int64(tile * (ROWS * HIDDEN) + part * (WAVES * RTILE8) + (tid % LPT) * PF_LINE))  # fmt: skip


@flyc.jit
def ring_start8_if(c, descs, live):
    """``ring_start8`` where the traced ``live`` is set."""
    if live:
        ring_start8(c, descs)


def passes_first(c):
    """The router / pooler job's ring tiles, the first RING copies issued now; the router job's weight lines
    prefetched (and, after the norm sums' wait, loaded: ``router_w`` in ``run_k2``)."""
    job, descs = pass_descs(c)
    if const_expr(c["fp8_pool"]):
        # (FP8R) the replicated pooler: the whole job's tiles into the ring now
        assert not (c["pshard"] or c["fold"] or K2_PFT), "fp8_pool: the replicated pooler, no fold, no K2_PFT"
        if const_expr(fused8(c) and c.get("k2_part", "all") == "all"):
            ring_start8_if(c, descs, bnd_cta(c, False))  # (a boundary CTA's went out at K2's entry: ``bear_issue``)
        else:
            ring_start8(c, descs)
    elif const_expr(_pool_fast2(c)):
        _ring_start_fast2(c, descs, job[3])
    else:
        ring_start(c, descs)
    if const_expr(not (c["fp8_pool"] and c["rw_early"])):
        router_prefetch(c, job)  # (FP8R with rw_early: the register loads follow right away)
    if const_expr(c["fp8_pool"] and not (fused8(c) and c.get("k2_part", "all") == "all")):
        bnd_pf8(c)  # (with ``bear_issue`` the boundary's copies go out long before these would)
    return job, descs


# ---------------------------------------------------------------- the pooler / router fold (K2Build.fold, TP4 / TP8)
# alpha, beta and pre_w are per-channel weights and rstd (the post norm) / rstd2 (the pre-FFN norm) per-token
# scalars, so the pooler and router GEMVs fold into the o GEMV's all-reduce (tp4mono/kwork/fold64.py):
#
#     pooled = rstd2 (Ps + rstd Pa),  Pa = sum_r C_r og_r,  C_r = W_pool diag(pre_w beta) W_o,r   (bf16 [MOE_HIDDEN, Q_K])
#     logits = rstd2 (Rs + rstd Ra),  Ra = sum_r A_r og_r,  A_r = W_r^T diag(pre_w beta) W_o,r    (fp32 [EXPERTS, Q_K])
#     Ps = sum_r W_pool[:, K_r] bf16(s[K_r]),  Rs = sum_r W_r[K_r]^T s[K_r],  s = pre_w alpha st (the stream, fp32)
#
# C_r / A_r are composed once at load in float64 and rounded once (``fold_weights``; with W_r's K slice transposed,
# fp32, for Rs); W_pool is read in place. Each CTA b pushes, as fp32 sentinel words to every rank: before the og rows
# (the stream is known at the layer's start) Ps of pooler row tile b and Rs of expert b (``k2s_s``); after its o
# tasks Pa of row tile b and Ra of expert b (``k2p_s``). Every rank sums the four ranks' partials in rank order (fp32);
# the xn / route task of token t forms the pooled row / logits from them and the token's rstd / rstd2 (the
# boundary's norm sums, as ``wait_x``): no router / pooler passes, no pooled / logits hop. Numerics: the pooled row
# and logits change on purpose (closer to float64 than the unfolded chain on real layers: fold64.py), rounded once
# where the model rounds them.
FOLD_W = MOE_HIDDEN + EXPERTS  # words a (source, token) of a fold region: the pooled rows, then the logits
FOLD_C_BYTES = MOE_HIDDEN * Q_K * 2  # fold_w: C_r (bf16 [MOE_HIDDEN][Q_K]), then
FOLD_A_BYTES = EXPERTS * Q_K * 4  # A_r (fp32 [EXPERTS][Q_K]), then W_r[K_r]^T (fp32 [EXPERTS][Q_K])
FOLD_BYTES = FOLD_C_BYTES + 2 * FOLD_A_BYTES  # a layer's fold weights a rank
FOLD_MAX = 16  # rows a fold build at most
# k of the rank's K slice a thread in the fold's VALU work (the s rows, Rs / Ra and A_r's row): 4 at TP4, 2 at TP8
FOLD_KPT = Q_K // THREADS  # (a fold build needs 2 or 4: ``fold_ok``)


def _fold_s_word(c, s_t, t):
    """Token ``t``'s s values of this thread's FOLD_KPT k (``s_t``), one bf16 rounding a pair, into ``xs`` (the og
    rows' layout, ``og_pitch`` floats a token)."""
    xs, tid = c["xs"], c["tid"]
    if FOLD_KPT == 4:
        fx.ptr_store(fx.Vector.from_elements([bf16_pair(s_t[0], s_t[1]), bf16_pair(s_t[2], s_t[3])], fx.Float32), xs + (t * og_pitch(c) + 2 * tid))  # fmt: skip
    else:
        fx.ptr_store(bf16_pair(s_t[0], s_t[1]), xs + (t * og_pitch(c) + tid))


def _fold_aw_copy(c):
    """A_r's row bid (Ra's weights, this thread's FOLD_KPT fp32) into ``aw`` by async copies (the thread reads back
    only what it copied)."""
    a, tid = c["args"], c["tid"]
    if FOLD_KPT == 4:
        async_copy16(fx.Int64(a["fold_w"]) + fx.Int64(FOLD_C_BYTES + (c["bid"] * Q_K + 4 * tid) * 4), lds_addr(c["aw"]) + 16 * tid)  # fmt: skip
    else:
        g = fx.Int64(a["fold_w"]) + fx.Int64(FOLD_C_BYTES + (c["bid"] * Q_K + FOLD_KPT * tid) * 4)
        for q in range(FOLD_KPT):
            async_copy4(g + fx.Int64(4 * q), lds_addr(c["aw"]) + (4 * FOLD_KPT * tid + 4 * q))


def _fold_aw_read(c):
    """``_fold_aw_copy``'s FOLD_KPT fp32 of this thread from ``aw``."""
    aw = fx.Vector(fx.ptr_load(c["aw"] + FOLD_KPT * c["tid"], result_type=fx.Vector.make_type(FOLD_KPT, fx.Float32)))
    return [fx.Float32(aw[q]) for q in range(FOLD_KPT)]


def _fold_og_xs(c, t):
    """Token ``t``'s og values of this thread's FOLD_KPT k as fp32, from the og rows in ``xs``."""
    xs, tid = c["xs"], c["tid"]
    if FOLD_KPT == 4:
        w = fx.Vector(fx.ptr_load(xs + (t * og_pitch(c) + 2 * tid), result_type=fx.Vector.make_type(2, fx.Float32)))
        lo0, hi0 = bf2_f32(fx.Float32(w[0]).bitcast(fx.Int32))
        lo1, hi1 = bf2_f32(fx.Float32(w[1]).bitcast(fx.Int32))
        return [lo0, hi0, lo1, hi1]
    w = fx.ptr_load(xs + (t * og_pitch(c) + tid))
    lo0, hi0 = bf2_f32(fx.Float32(w).bitcast(fx.Int32))
    return [lo0, hi0]


def _fold_dot(w, r):
    """sum_q w[q] r[q] over the thread's FOLD_KPT k, left to right."""
    p = w[0] * r[0]
    for q in range(1, len(w)):
        p = p + w[q] * r[q]
    return p


# SGLANG_AMD_MONO_MUSE_FOLD_PSE=1 (A/B probe, fold builds only; read at import, not in a key: a cache dir an arm): the
# stream terms (Ps of pooler row tiles, Rs of experts) on the CTAs PSE0 .. PSE0 + BLOCKS / 2 - 1 only, two a CTA
# (CTA b: tiles / experts 2 (b - PSE0), + 1), which a sliding layer's attention leaves idle (an 8-row sliding layer's
# attention runs on CTAs 0 .. 39 and 224 .. 255: s14 trace), so they are out before the og rows land; the other CTAs
# start their ring on the o tasks' tiles. Same values to the same words as the plain
# fold (same sums, same order): bitwise to it.
FOLD_PSE = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_PSE", "0") == "1"
# SGLANG_AMD_MONO_MUSE_FOLD_PSE0 / _ATT_LO / _ATT_HI (A/B probe, read at import): the first stream-term CTA and the
# attention CTA ranges (0 .. ATT_LO - 1, ATT_HI ..), for an attention that runs on more CTAs (edges' S1: 80
# partition CTAs -> PSE0 96, ATT_LO 80). The stream-term CTAs stay out of both attention ranges (asserted below).
PSE0 = int(os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_PSE0", str(BLOCKS // 4)))
# SGLANG_AMD_MONO_MUSE_FOLD_EARLY=1 (with FOLD_PSE): the stream-term CTAs issue their o tasks' ring tiles at entry with
# Ps's (Ps's in slots O_KH O_PER_CTA .., the o tiles' in 0 ..), not after Ps's pushes, so no copy burst lands in
# attention's merge window. SGLANG_AMD_MONO_MUSE_FOLD_OGF=1: the CTAs that run attention (an 8-row sliding layer's: 0 ..
# ATT_LO - 1 and ATT_HI ..) stage the og rows before they issue their ring (the og loads would queue behind 192 KB of
# copies). Both bitwise to the plain fold. A/B probes, read at import.
# SGLANG_AMD_MONO_MUSE_FOLD_EARLY=2: all O_KH O_PER_CTA o tiles at entry (slots 0 ..), Ps's two row tiles one after
# the other in the O_KH slots left, then Pa's tiles into those (``stage_fold_head``): every copy of a stream-term CTA
# is out before its og rows land, so its og loads queue behind none (fxrtr: their og staged 15.4 us p50 vs 11-13).
FOLD_EARLY_MODE = int(os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_EARLY", "0"))
assert FOLD_EARLY_MODE in (0, 1, 2), FOLD_EARLY_MODE
FOLD_EARLY = FOLD_EARLY_MODE > 0
FOLD_OGF = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_OGF", "0") == "1"
ATT_LO = int(os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_ATT_LO", "40"))
ATT_HI = int(os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_ATT_HI", "224"))
# SGLANG_AMD_MONO_MUSE_FOLD_BFIRST=1 (A/B probe): the boundary CTAs run their boundary part (the o all-reduce's sums
# and the norm sums every consumer waits on) before their og terms (Pa / Ra), not after. Bitwise to the plain fold.
FOLD_BFIRST = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_BFIRST", "0") == "1"
# SGLANG_AMD_MONO_MUSE_FOLD_PALATE=1 (A/B probe, with FOLD_PSE; replaces FOLD_OGF): every CTA issues its o tiles first
# (at entry, or with Ps's under FOLD_EARLY), stages the og rows, and only then A_r's row (``aw``) and Pa's ring tiles,
# which the o tasks do not need: no CTA's og loads queue behind Pa's copies (fxr4tr: the stream-term CTAs' og staged
# 6-8 us after their Ps, the attention CTAs' 2.3 us late). Bitwise to the plain fold (copy order only).
FOLD_PALATE = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_PALATE", "0") == "1"
# SGLANG_AMD_MONO_MUSE_FOLD_PSE_NOHINT=1 (A/B probe, with FOLD_PALATE): the stream-term CTAs poll the og tagged pairs
# without the hint flags first (``stage_og_rows`` hint): they reach the og wait ~1 us after the flags rose, all at once,
# and their flag polls serialized on the few flag lines (fxr5tr: flags seen 16.0 p50 vs wait start 10.4; pairs +0.5).
# The pairs carry the tag, so the words are the same: bitwise.
FOLD_PSE_NOHINT = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_PSE_NOHINT", "0") == "1"
assert not FOLD_PSE_NOHINT or FOLD_PALATE, "FOLD_PSE_NOHINT: FOLD_PALATE builds"
# SGLANG_AMD_MONO_MUSE_FOLD_PSE_PLAIN=1 (A/B probe, with FOLD_PSE_NOHINT): the stream-term CTAs take their first round
# of the og pairs from a cache (plain loads), re-polling only the stale pairs at device scope. fxr7tr: without the
# hint their pairs took 5.4 us p50 (15.8 vs 10.4), 128 CTAs reading the same 64 KB at device scope at once (all
# misses to the memory side, the same lines); the other CTAs, polling as the pairs land, 0.9. A pair holds its value
# and the tag in one store, once a tag: a current tag is the current value from any cache. Bitwise.
FOLD_PSE_PLAIN = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_PSE_PLAIN", "0") == "1"
assert not FOLD_PSE_PLAIN or FOLD_PSE_NOHINT, "FOLD_PSE_PLAIN: FOLD_PSE_NOHINT builds"
assert not FOLD_PALATE or (FOLD_PSE and not FOLD_OGF), "FOLD_PALATE: FOLD_PSE builds, not with FOLD_OGF"
# SGLANG_AMD_MONO_MUSE_FOLD_FRONT=1 (VXK2 V2F, fold builds; read at import, so an arm a cache directory): the MoE front
# runs on the boundary CTAs themselves, no xn / route task CTAs and no ``ss`` hand-off. Boundary CTA FRONT0 + t + S q
# is part q of token t (with S = 8 a token's A_PARTS parts share one XCD: their hand-off stays on it). A part sums its
# 1024 o columns (``stage_a_part``'s sums and norm sums), and its 512 pooled columns' Ps / Pa (the ranks' fold partials
# in rank order, threads FRONT_T0 WAVE ..: 4 columns a thread), then puts FS_W sums (sum v^2, A, B, C of the post /
# pre-FFN norms; sum Ps^2, sum Ps Pa, sum Pa^2 of the pre-expert norm) tagged in ``fss``. Every part reads its token's
# parts' sums (part order) -> rstd, rstd2 and rstd3 = rsqrt(rstd2^2 (PP + 2 rstd PQ + rstd^2 QQ) / MOE_HIDDEN + eps):
# the pre-expert norm of the unrounded pooled row (declared: the model squares bf16(pooled)), then its columns of the
# expert input (bf16 row + MX FP8 blocks) and a flag ``xcf``; part 0 routes (wave 0, ``stage_route``) and raises the
# token's xin flag once its parts' flags are up. One in-GPU hand-off (fss) between the o exchange and K3, not three.
FOLD_FRONT = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_FRONT", "0") == "1"
# the first front CTA (-1: ap0(S), or 0 with FOLD_PSE: the stream-term CTAs PSE0 .. are the latest o producers, and
# S1's sliding attention leaves no 64 CTAs idle besides them)
FRONT0 = int(os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_FRONT0", "-1"))
FS_W = 8  # words a (token, part) of ``fss`` (7 used)
# SGLANG_AMD_MONO_MUSE_FOLD_PSDEFER=1 (VXK2, with FOLD_PSE; read at import): the stream-term CTAs compute Ps / Rs at
# entry as before but push them only after their o tasks (``fold_ps_push``), so none of their remote stores is in flight
# while they wait for the og rows and load the o tasks' operands (fxr9tr: their og wait started 11.3, 4.6 us after the
# Ps pushes; a remote store's ack ~4.2 us). The consumers read Ps with Pa, which lands after the o tasks anyway. Same
# words to the same addresses: bitwise to the plain fold.
FOLD_PSDEFER = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_PSDEFER", "0") == "1"
assert not FOLD_PSDEFER or FOLD_PSE, "FOLD_PSDEFER: FOLD_PSE builds"
# SGLANG_AMD_MONO_MUSE_FOLD_PA2=1 (VXK2, with FOLD_PSE + FOLD_PALATE + FOLD_FRONT; read at import): the og terms only on
# the stream-term CTAs, two each (Pa of pooler row tiles 2 (bid - PSE0), + 1 and Ra of the same experts, as their Ps /
# Rs): the CTAs that run attention carry their o tasks alone (fxr4tr: their o done +2.3 us behind Pa's 64 KB + aw).
# Tile j0's ring pieces go out with the o tiles before the og wait (the CTAs are idle then), j0 + 1's into the o
# tiles' slots after the o tasks; A_r's rows straight to registers (no ``aw``). Same sums, same words: bitwise.
FOLD_PA2 = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_PA2", "0") == "1"
assert not FOLD_PA2 or (FOLD_PSE and FOLD_PALATE and FOLD_FRONT), "FOLD_PA2: FOLD_PSE + FOLD_PALATE + FOLD_FRONT builds"
# SGLANG_AMD_MONO_MUSE_FOLD_CR_EARLY=1 (VXK2 H1Q, with FOLD_PALATE; read at import, not in a key: a cache dir an arm):
# Pa's ring tiles (C_r's rows) and A_r's row go out at the fold's head with the o tasks' tiles (W_o), before the og
# wait, instead of after the og rows: their 64 KB a CTA (16 MB a rank) streams during the og wait, not across the o
# push and H1's flight. The og wait keeps FOLD_PALATE's form (NOHINT / PLAIN). Copy order only: bitwise to FOLD_PALATE.
FOLD_CR_EARLY = os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_CR_EARLY", "0") == "1"
assert not FOLD_CR_EARLY or (FOLD_PALATE and not FOLD_PA2), "FOLD_CR_EARLY: FOLD_PALATE builds, not with FOLD_PA2"
FRONT_T0 = 4  # the pooled-column threads' first wave (wave 0 routes on part 0)
FSC0 = 2 * MAX_TOKENS + FS_W * A_PARTS_MAX  # ``misc`` floats: the token's (rstd, rstd2, rstd3) on a front CTA


def front0(S: int) -> int:
    """(FOLD_FRONT) the first front CTA at ``S`` rows."""
    return FRONT0 if FRONT0 >= 0 else (0 if FOLD_PSE else ap0(S))


# SGLANG_AMD_MONO_MUSE_FOLD_FRONT_DIES (VXK2 RW-K2 R2, FOLD_FRONT builds; read at import, so an arm a cache directory):
# 2 (default): the front's (token t, part q) on block FRONT0 + t + S q (a token's parts on one XCD, the tokens over
# both dies). 1: on die 0 only, by JOIN's die map (``die.die_pos``, yyq/join-drm e36b93d; the plain dispatch): die-0
# rank k = 4 g' + x (x its die-0 XCD, g its aligned 8-block group, g' = g with the stream-term CTAs' groups skipped
# under FOLD_PSE) is token 4 (g' // A_PARTS) + x, part g' % A_PARTS (``front_of``). A token's parts share one die-0
# XCD (h5 stays on it), and no front part is a stream-term CTA. A width whose front does not fit die 0's free groups
# keeps the 2 map (``front_single``). Same values to the same words: bitwise to 2. Under a constant role rotation
# (MUSE_ROT "0".."7") the map is the role's (``front_die_pos``); the host-written rotation ("w") is refused.
FRONT_DIES = int(os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD_FRONT_DIES", "2"))
assert FRONT_DIES in (1, 2), FRONT_DIES
assert FRONT_DIES == 2 or os.environ.get("SGLANG_AMD_MONO_MUSE_ROT", "") != "w", (
    "FOLD_FRONT_DIES 1: the die map needs the role rotation r at build (MUSE_ROT 'w' writes it at run time)"
)


def front_die_pos(bid):
    """(FRONT_DIES 1) (die, die rank ``die.rank_up``) of the CTA of role ``bid``. Roles by block id (no rotation,
    or the standalone K2): the plain dispatch's, from HW_ID2 (``die.die_pos``). Under the constant rotation r
    (``device.role_enter``: role R = (b + c + r) & (BLOCKS - 1)) role R runs on XCD (R - r) & 7 whatever c is, so
    die and rank are the role's with c = -r: no hardware read."""
    from sgl_amd_mono.muse_spark.gfx1250 import die as D
    from sgl_amd_mono.muse_spark.gfx1250.device import _ROLE, ROT

    if not _ROLE:
        return D.die_pos()
    assert ROT in tuple("01234567"), ROT
    return D.die_of(bid, -int(ROT)), D.rank_up(bid, -int(ROT))


def front_groups() -> tuple:
    """(FRONT_DIES 1) the aligned 8-block groups [g0, g1) the front skips: the stream-term CTAs' (FOLD_PSE)."""
    if not FOLD_PSE:
        return 0, 0
    assert PSE0 % 8 == 0 and BLOCKS % 8 == 0, PSE0
    return PSE0 // 8, (PSE0 + BLOCKS // 2) // 8


def front_single(S: int) -> bool:
    """(FOLD_FRONT) whether the front at ``S`` rows runs on die 0 only (FRONT_DIES 1 and it fits)."""
    g0, g1 = front_groups()
    return FOLD_FRONT and FRONT_DIES == 1 and a_parts(S) * cdiv(S, 4) <= BLOCKS // 8 - (g1 - g0)


def front_of(d, k, S: int):
    """(FRONT_DIES 1) the block of die ``d``, die rank ``k`` (``die.rank_up``): (a front CTA, token, part). Python ints
    (the unit test) or FlyDSL Int32 values alike."""
    g0, g1 = front_groups()
    A = a_parts(S)
    assert A & (A - 1) == 0, A
    g, x = k >> 2, k & 3
    past = g >= g1
    gp = (g - (g1 - g0) if past else g) if isinstance(past, bool) else past.select(g - (g1 - g0), g)
    t = (gp >> (A.bit_length() - 1)) * 4 + x
    return (d == 0) & ((g < g0) | past) & (t < S), t, gp & (A - 1)


def fold_early_n(c) -> int:
    """(FOLD_EARLY) the o tiles a stream-term CTA issues with Ps's: as many as the ring holds beside Ps's 2 O_KH
    (mode 2: all of them, beside one Ps row tile's O_KH)."""
    if FOLD_EARLY_MODE == 2:
        assert c["ring_n"] >= O_KH * O_PER_CTA + O_KH, c["ring_n"]
        return O_KH * O_PER_CTA
    return max(0, min(O_KH * O_PER_CTA, c["ring_n"] - 2 * O_KH))
assert not FOLD_PSE or (2 * (BLOCKS // 2) == MOE_HIDDEN // ROWS == EXPERTS and ATT_LO <= PSE0 and PSE0 + BLOCKS // 2 <= ATT_HI <= BLOCKS)


def fold_ok(tokens: int, npes: int) -> bool:
    """Whether a K2Build.fold build exists at ``tokens`` rows on an ``npes``-way group: TP4 or TP8 on the whole TP
    group (the stream terms are K-sliced over every rank), 2 .. FOLD_MAX rows (no boundary-only CTAs), a pooler row
    tile, an expert and a thread's FOLD_KPT k of the rank's K slice a CTA."""
    return (
        TP in (4, 8)
        and npes == TP
        and 2 <= tokens <= FOLD_MAX
        and not a_split(tokens)
        and BLOCKS == MOE_HIDDEN // ROWS == EXPERTS
        and Q_K * npes == HIDDEN
        and FOLD_KPT in (2, 4)
        and Q_K == FOLD_KPT * THREADS
    )


def fold_weights(w_o, w_pool, w_router, pre_w, beta, rank: int, npes: int):
    """Host, once a layer at load: rank ``rank``'s fold weights (FOLD_BYTES, uint8 on ``w_o``'s device): C_r =
    W_pool diag(pre_w beta) W_o,r and A_r = W_r^T diag(pre_w beta) W_o,r from the model's own tensors in float64,
    rounded once (C to bf16, A to fp32), then W_r's rows K_r transposed (exact). ``w_o`` bf16 [HIDDEN, Q_K] (the rank's
    shard), ``w_pool`` bf16 [MOE_HIDDEN, HIDDEN], ``w_router`` fp32 [HIDDEN, EXPERTS], ``pre_w`` / ``beta`` [HIDDEN]."""
    import torch

    d = torch.float64
    assert tuple(w_o.shape) == (HIDDEN, Q_K) and tuple(w_pool.shape) == (MOE_HIDDEN, HIDDEN), (w_o.shape, w_pool.shape)
    assert tuple(w_router.shape) == (HIDDEN, EXPERTS) and Q_K * npes == HIDDEN and 0 <= rank < npes, w_router.shape
    out = torch.empty(FOLD_BYTES, dtype=torch.uint8, device=w_o.device)
    w = (pre_w.to(d) * beta.to(d))[:, None] * w_o.to(d)  # diag(pre_w beta) W_o,r: exact products
    out[:FOLD_C_BYTES].view(torch.bfloat16).view(MOE_HIDDEN, Q_K).copy_(w_pool.to(d) @ w)
    fold_router_part(out, w, w_router, rank)
    return out


def fold_router_part(out, w, w_router, rank: int) -> None:
    """Host: the router's part of a layer's fold weights ``out`` (A_r, then W_r's rows K_r transposed), in place.
    ``w`` = diag(pre_w beta) W_o,r in float64 ([HIDDEN, Q_K]), ``w_router`` fp32 [HIDDEN, EXPERTS]."""
    import torch

    a = out[FOLD_C_BYTES:].view(torch.float32).view(2, EXPERTS, Q_K)
    a[0].copy_(w_router.to(torch.float64).T @ w)
    a[1].copy_(w_router[rank * Q_K : (rank + 1) * Q_K].T)


class FoldRouterSync:
    """Host: keeps the fold's router part in step with the live router. SGLang's expert placement renumbers a layer's
    router columns and expert bias in place (``expert_placement._renumber_router``: ``router.copy_(router[:, perm])``
    on ``moe.router.weight``), and the fold's A_r / W_r[K_r]^T are copies composed at load: without this they route
    in the old numbering after a placement event. The bias is read in place by the kernels and needs nothing.
    ``track(i, router_param, ...)`` once a layer at load with the module's own Parameter (``moe.router.weight``,
    fp32 [HIDDEN, EXPERTS]: ``torch.mm(x, weight)``; its version counter moves with every in-place write, a ``.data``
    view's does not). The object itself (``__call__(moe, src)`` = ``on_placement``) is the callback registered on
    SGLang's post-placement hook (``expert_placement.register_post_placement``: called after each re-placed layer's
    ``_renumber_router``, on every rank with the same swaps, outside any graph); ``refreshes`` names the load-time
    copy it keeps current for SGLang's stale-copy guard. It recomposes the layers whose router changed, in place (same
    addresses: captured graphs stay valid), at zero per-step cost. ``sync()`` is the same check for tests.
    Each recompose is checked against a fresh compose from the live router (bitwise) and against the part it
    replaced (changed), one log line a layer (``checks``: (layer, changed, fresh-equal)); the served gate reads them."""

    def __init__(self, rank: int, log: bool = True):
        self.rank = rank
        self.log = log
        self.layers = {}  # i -> [router Parameter, out, w_o, pre_w, beta, version]
        self.checks = []  # (layer, changed, fresh-equal) a recompose

    def track(self, i: int, router_param, out, w_o, pre_w, beta) -> None:
        self.layers[i] = [router_param, out, w_o, pre_w, beta, router_param._version]

    refreshes = ("muse_fold",)  # (SGLang's stale-copy guard: the copy this callback refreshes)

    def on_placement(self, *_args, **_kw) -> list:
        return self.sync()

    __call__ = on_placement

    def sync(self) -> list:
        import torch

        done = []
        for i, e in self.layers.items():
            p, out, w_o, pre_w, beta, ver = e
            if p._version == ver:
                continue
            d = torch.float64
            w = (pre_w.to(d) * beta.to(d))[:, None] * w_o.to(d)
            old = out[FOLD_C_BYTES:].clone()
            fold_router_part(out, w, p.detach(), self.rank)
            fresh = torch.empty_like(out)
            fold_router_part(fresh, w, p.detach(), self.rank)
            chk = (i, not torch.equal(old, out[FOLD_C_BYTES:]), torch.equal(fresh[FOLD_C_BYTES:], out[FOLD_C_BYTES:]))
            self.checks.append(chk)
            if self.log:
                print(f"[muse fold] rank {self.rank} layer {i}: router part recomposed after placement "
                      f"(changed {chk[1]}, fresh-equal {chk[2]})", flush=True)  # fmt: skip
            e[5] = p._version
            done.append(i)
        return done


def fold_ix(c, src, t, w):
    """The word of (source rank ``src``, token ``t``, word ``w``) in this layer's parity copy of a fold region."""
    return (((c["layer"] & 1) * c["W"] + src) * MAX_TOKENS + t) * FOLD_W + w


def fold_xbs(c):
    """The B operands of a GEMV over the rank's K (Q_K) from the rows in ``xs`` (the og rows' layout: a token's row
    ``og_pitch`` floats of bf16 pairs): [piece][token tile][step], as ``stage_o`` reads them."""
    S, lane, wave, xs = c["S"], c["lane"], c["wave"], c["xs"]
    l16, h = lane % 16, lane // 16
    V4F = fx.Vector.make_type(4, fx.Float32)

    def x_at(t, kh, s):
        tok = fx.min(t * TILE + l16, S - 1)
        k = kh * K_PER_PART + wave * O_K_PER_WAVE + s * K_STEP + 16 * h
        at = xs + (tok * og_pitch(c) + k // 2)
        return _cat2(fx.ptr_load(at, result_type=V4F), fx.ptr_load(at + 4, result_type=V4F)).bitcast(fx.Int32)

    return [[[x_at(t, kh, s) for s in range(O_STEPS)] for t in range(token_tiles(S))] for kh in range(O_KH)]


def frag_k(c, kh: int, s: int):
    """(OGREG) the first of the 16 K a lane's B fragment (piece ``kh``, step ``s``) holds: ``fold_xbs``'s k."""
    return kh * K_PER_PART + c["wave"] * O_K_PER_WAVE + s * K_STEP + 16 * (c["lane"] // 16)


def frag_tok(c, t: int):
    """(OGREG) the token a lane's B fragment of token tile ``t`` holds (past the last: the last, as ``fold_xbs``)."""
    return fx.min(t * TILE + c["lane"] % 16, c["S"] - 1)


def og_frag_specs(c):
    """(OGREG) this lane's og tagged-pair specs [token tile][piece][step], four a fragment (two pairs, 16 B, a spec)
    in its dword order: the 8 og dwords ``fold_xbs`` reads from ``xs`` (og dword d is pair d of ``k2_og``)."""
    specs = []
    og = og_base(c)  # (device.K2_OGR)
    for t in range(token_tiles(c["S"])):
        for kh in range(O_KH):
            for s in range(O_STEPS):
                d = frag_tok(c, t) * (Q_K // 2) + frag_k(c, kh, s) // 2
                specs += [(og, d + 2 * q, 2) for q in range(4)]
    return specs


def og_frag_specs_s(c, ogs):
    """(OGREG with ATTNX_OGS) ``og_frag_specs``' fragments in the og sentinel region ``ogs`` = (region, this layer's
    parity base): og dword d is word d there, so a fragment's 8 dwords are two 4-word specs, in the same order."""
    reg, base = ogs
    specs = []
    for t in range(token_tiles(c["S"])):
        for kh in range(O_KH):
            for s in range(O_STEPS):
                d = frag_tok(c, t) * (Q_K // 2) + frag_k(c, kh, s) // 2
                specs += [(reg, base + d + 4 * q, 4) for q in range(2)]
    return specs


def og_frags(c, words):
    """(OGREG) ``fold_xbs``'s [piece][token tile][step] B operands from the words of ``og_frag_specs`` (8 a
    fragment, in that order)."""

    def at(t, kh, s):
        i = ((t * O_KH + kh) * O_STEPS + s) * 8
        return fx.Vector.from_elements(words[i : i + 8], fx.Int32)

    return [[[at(t, kh, s) for s in range(O_STEPS)] for t in range(token_tiles(c["S"]))] for kh in range(O_KH)]


def og_frags_ld(c):
    """(OGREG, no og_tag) ``og_frags`` from ``o`` (the merge's og rows, Q_K bf16 a token) at device scope, as
    ``stage_og_rows``' copies read it: two 16 B loads a fragment."""
    o = c["args"]["o"]
    words = []
    for t in range(token_tiles(c["S"])):
        for kh in range(O_KH):
            for s in range(O_STEPS):
                d = frag_tok(c, t) * (Q_K // 2) + frag_k(c, kh, s) // 2
                for q in range(2):
                    v = fx.Vector(bo.buffer_load(rsrc(o), d + 4 * q, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV))
                    words += [fx.Int32(v[j]) for j in range(4)]
    return og_frags(c, words)


def row_bcast(x, n: int):
    """Lane ``n``'s i32 ``x`` of the lane's 16-lane row (DPP row_share, GFX10+)."""
    return fx.Int32(update_dpp_i32(x, x, 0x150 + n, 0xF, 0xF, False))


def s_frag_loads(c):
    """(OGREG) the loads of ``s_frags``: [token tile][piece][step] (alpha, pre_w, st), issued where the LDS form
    issues the stream's loads (ahead of the ring's copies, which later loads queue behind). A fragment's 16 k are
    the same in the lane's 16-lane row: lane l16 loads alpha k + l16 and pre_w's bf16 pair k + 2 (l16 % 8), which
    ``s_frags`` broadcasts across the row; st (its own token) whole."""
    a = c["args"]
    l16 = c["lane"] % 16
    out = []
    for t in range(token_tiles(c["S"])):
        tok = frag_tok(c, t)
        for kh in range(O_KH):
            for s in range(O_STEPS):
                k = c["rank"] * Q_K + frag_k(c, kh, s)
                al = fx.Float32(bo.buffer_load(rsrc(a["alpha"]), k + l16, vec_width=1, dtype=T.f32)).bitcast(fx.Int32)  # fmt: skip
                pw = fx.Int32(bo.buffer_load(rsrc(a["pre_w"]), k // 2 + l16 % 8, vec_width=1, dtype=T.i32))
                out.append((al, pw, ld_f32(a["res"], tok * HIDDEN + k, 16, c["res_cm"])))
    return out


def s_frags(c, loads):
    """(OGREG) the stream terms' B operands (``fold_xbs`` of the s rows ``stage_fold_pre`` puts in ``xs``) from
    ``s_frag_loads``: each lane its own 16 k of each fragment, s = (alpha st) pre_w in fp32 and one bf16 rounding a
    pair, as there (alpha and pre_w moved bit for bit from the row's lanes)."""

    def at(t, kh, s):
        al, pw, st = loads[(t * O_KH + kh) * O_STEPS + s]
        pws = [f for j in range(8) for f in bf2_f32(row_bcast(pw, j))]
        ss = [(row_bcast(al, q).bitcast(fx.Float32) * st[q]) * pws[q] for q in range(16)]
        return fx.Vector.from_elements([bf16_pair(ss[2 * j], ss[2 * j + 1]).bitcast(fx.Int32) for j in range(8)], fx.Int32)  # fmt: skip

    return [[[at(t, kh, s) for s in range(O_STEPS)] for t in range(token_tiles(c["S"]))] for kh in range(O_KH)]


def ra_ogs(c):
    """(OGREG) Ra's og values: thread tid's FOLD_KPT k (FOLD_KPT tid ..) of every token as fp32, as ``stage_fold_og``
    reads them from ``xs``: from the og pairs (each current by now, this CTA's lanes polled them all: the first round
    from a cache), or without og_tag from ``o`` at device scope. (FOLD_KPT 2: the thread's one og word; a tagged
    pair spec is two words, so a lane pair polls the same two, read only)"""
    S, tid = c["S"], c["tid"]
    if FOLD_KPT == 2:
        if const_expr(c["og_tag"]):
            specs = [(c["og"], t * (Q_K // 2) + 2 * (tid // 2), 2) for t in range(S)]
            ws = c.get("poll_og", c["poll_masked"])(specs, limit=len(specs), first_cm=0)
            ws = [((tid % 2) == 0).select(ws[t][0], ws[t][1]) for t in range(S)]
        else:
            ws = [fx.Int32(bo.buffer_load(rsrc(c["args"]["o"]), t * (Q_K // 2) + tid, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV)) for t in range(S)]  # fmt: skip
        return [list(bf2_f32(ws[t])) for t in range(S)]
    if const_expr(c["og_tag"]):
        og = og_base(c)  # (device.K2_OGR)
        specs = [(og, t * (Q_K // 2) + 2 * tid, 2) for t in range(S)]
        ws = c.get("poll_og", c["poll_masked"])(specs, limit=len(specs), first_cm=0)
    else:
        ws = []
        for t in range(S):
            v = fx.Vector(bo.buffer_load(rsrc(c["args"]["o"]), t * (Q_K // 2) + 2 * tid, vec_width=2, dtype=T.i32, cache_modifier=CM_DEV))  # fmt: skip
            ws.append([fx.Int32(v[0]), fx.Int32(v[1])])
    ogs = []
    for t in range(S):
        lo0, hi0 = bf2_f32(ws[t][0])
        lo1, hi1 = bf2_f32(ws[t][1])
        ogs.append([lo0, hi0, lo1, hi1])
    return ogs


@flyc.jit
def fold_tile(c, descs, it0, xbs, region, st0=0, issued=None, refill=True, tile=None, hold=False):
    """A fold GEMV row tile (ring tiles ``descs[it0 .. it0 + O_KH]``, B ``xbs``): the waves' accumulators summed in
    wave order (``wmma_row_sum``), unrounded, into ``misc`` [token][16 rows], then pushed to every rank's fold
    region ``region`` (byte offset in the peer buffer) at words 16 bid .. of (this rank, token): a wave to one rank,
    four words (16 B) a store. ``st0``: (trace) stamps st0 (the WMMAs done) and st0 + 1 (the sums in ``misc``).
    ``issued`` / ``refill``: ``ring_acc``'s. ``tile``: the row tile pushed if not ``bid`` (FOLD_PSE). ``hold``
    (FOLD_PSDEFER): the thread's push words returned, not pushed (``fold_push_held`` pushes them later)."""
    S, tid, lane, wave, red, misc = c["S"], c["tid"], c["lane"], c["wave"], c["red"], c["misc"]
    acc = None
    for kh in range_constexpr(O_KH):
        acc = ring_acc(c, descs, it0 + kh, xbs[kh], acc, issued=issued, refill=refill)
    if const_expr(st0):
        stamp(c, st0)
    for t in range_constexpr(token_tiles(S)):
        if const_expr(redw(c)):
            fx.ptr_store(acc[t], red + (wave * red_wave(c) + lane * ACC))
        else:
            fx.ptr_store(acc[t], red + ((wave * WAVE + lane) * ACC))
        lds_barrier()
        nt = min(TILE, S - t * TILE)
        if tid < nt * ROWS:
            if const_expr(redw(c)):
                fx.ptr_store(wmma_row_sum(red, tid % ROWS, tid // ROWS, stride=red_wave(c)), misc + ((t * TILE + tid // ROWS) * ROWS + tid % ROWS))  # fmt: skip
            else:
                fx.ptr_store(wmma_row_sum(red, tid % ROWS, tid // ROWS), misc + ((t * TILE + tid // ROWS) * ROWS + tid % ROWS))  # fmt: skip
        lds_barrier()
    if const_expr(st0):
        stamp(c, st0 + 1)
    dest, td, TPD = wave_rank(c, c["W"])
    V4 = fx.Vector.make_type(4, fx.Float32)
    QT = ROWS // 4
    if const_expr(hold):
        held = []
        for qq in range_constexpr(cdiv(S * QT, TPD)):
            k = fx.min(td + qq * TPD, fx.Int32(S * QT - 1))
            vv = fx.ptr_load(misc + ((k // QT) * ROWS + (k % QT) * 4), result_type=V4)
            held += [fx.Float32(vv[e]) for e in range(4)]
        lds_barrier()  # ``misc`` / ``red`` / ``xs`` are reused next
        return held
    reg = preg(rank_base(c["bases"], dest), region, "fold")
    for qq in range_constexpr(cdiv(S * QT, TPD)):
        k = td + qq * TPD
        if k < S * QT:
            vv = fx.ptr_load(misc + ((k // QT) * ROWS + (k % QT) * 4), result_type=V4)
            c["mb"].put_sent_words(reg, fold_ix(c, c["rank"], k // QT, (c["bid"] if tile is None else tile) * ROWS + (k % QT) * 4), [fx.Float32(vv[e]) for e in range(4)])  # fmt: skip
    lds_barrier()  # ``misc`` / ``red`` / ``xs`` are reused next


@flyc.jit
def fold_push_held(c, held, region, tile):
    """(FOLD_PSDEFER) ``fold_tile``'s pushes of row tile ``tile`` from the words ``fold_tile(hold=True)`` returned."""
    S = c["S"]
    QT = ROWS // 4
    dest, td, TPD = wave_rank(c, c["W"])
    reg = preg(rank_base(c["bases"], dest), region, "fold")
    for qq in range_constexpr(cdiv(S * QT, TPD)):
        k = td + qq * TPD
        if k < S * QT:
            c["mb"].put_sent_words(reg, fold_ix(c, c["rank"], k // QT, tile * ROWS + (k % QT) * 4), held[4 * qq : 4 * qq + 4])  # fmt: skip


@flyc.jit
def fold_vec(c, w4, rows, region, push=True):
    """A fold VALU dot (fp32): the thread's FOLD_KPT weights ``w4`` times its FOLD_KPT k of every token's row
    (``rows[t]``: FOLD_KPT fp32 values), the CTA's sum a token (each wave's by butterflies, then the waves in wave
    order through ``red``): lane t's of token min(t, S - 1), pushed (``fold_vec_push``) to every rank's fold region
    ``region`` at word MOE_HIDDEN + bid (expert bid). ``push`` off: returned, for the caller's later
    ``fold_vec_push``."""
    S, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    ps = []
    for t in range_constexpr(S):
        r = rows[t]
        ps.append(_fold_dot(w4, r))
    ws = [butterfly(p, WAVE_OFFSETS) for p in ps]
    if lane == 0:
        for t in range_constexpr(S):
            fx.ptr_store(ws[t], red + (t * WAVES + wave))
    lds_barrier()
    tt = fx.min(lane, S - 1)
    tot = fx.ptr_load(red + tt * WAVES)
    for w in range_constexpr(1, WAVES):
        tot = tot + fx.ptr_load(red + (tt * WAVES + w))
    lds_barrier()  # ``red`` is reused next
    if const_expr(push):
        fold_vec_push(c, tot, region)
    return tot


@flyc.jit
def fold_vec_push(c, tot, region, e=None):
    """``fold_vec``'s push: wave p < W to rank p, lane t < S token t's sum (one store a wave, the waves at once)."""
    S, lane = c["S"], c["lane"]
    assert S <= WAVE and c["W"] <= WAVES, (S, c["W"])
    dest = uniform(c["tid"] // WAVE)
    if (dest < c["W"]) & (lane < S):
        reg = preg(rank_base(c["bases"], dest), region, "fold")
        c["mb"].put_sent_words(reg, fold_ix(c, c["rank"], lane, MOE_HIDDEN + (c["bid"] if e is None else e)), [tot])


def ps_descs(c, j):
    """Ps's ring tiles of pooler row tile ``j``: W_pool's rows 16 j .. (in place), columns K_r, O_KH pieces."""
    a = c["args"]
    return [(a["w_pool"] + fx.Int64(j * (ROWS * HIDDEN * 2) + c["rank"] * (Q_K * 2) + kh * K_PER_PART * 2), HIDDEN * 2) for kh in range(O_KH)]  # fmt: skip


def fold_descs(c):
    """The fold row tiles' ring tiles, O_KH pieces of the rank's K each: Ps's (W_pool's rows 16 bid .., in place,
    columns K_r), then Pa's (C_r's rows 16 bid ..)."""
    a, bid = c["args"], c["bid"]
    ps = ps_descs(c, bid)
    pa = [(a["fold_w"] + fx.Int64(bid * (ROWS * Q_K * 2) + kh * K_PER_PART * 2), Q_K * 2) for kh in range(O_KH)]
    return ps, pa


@flyc.jit
def stage_fold_pre(c, descs):
    """The stream terms of this rank's K slice, before the og rows: s = pre_w alpha st (fp32) for every token, its
    one bf16 rounding into ``xs`` (the og rows' layout: Ps's B rows), Rs of expert bid (s . W_r[K_r]^T row bid,
    ``fold_vec``) and Ps of pooler row tile bid (``fold_tile`` on ring tiles 0 .. O_KH) to every rank's ``k2s_s``;
    then A_r's row bid (Ra's weights) into ``aw`` and the ring's later tiles. Only Ps's tiles are in flight until
    the pushes are out: a store (a load) waits for the CTA's earlier copies to go out first (``s_wait_xcnt`` at
    the branch's end), at a CU's HBM share."""
    S, tid, xs = c["S"], c["tid"], c["xs"]
    a = c["args"]
    wr = ld_f32(a["fold_w"] + fx.Int64(FOLD_C_BYTES + FOLD_A_BYTES), c["bid"] * Q_K + FOLD_KPT * tid, FOLD_KPT)
    k = c["rank"] * Q_K + FOLD_KPT * tid
    al = ld_f32(a["alpha"], k, FOLD_KPT)
    pw = ld_bf(a["pre_w"], k, FOLD_KPT)
    sts = [ld_f32(a["res"], t * HIDDEN + k, FOLD_KPT, c["res_cm"]) for t in range(S)]
    sfl = s_frag_loads(c) if const_expr(OGREG) else None  # (OGREG: Ps's B operands' loads, before the copies)
    for it in range_constexpr(O_KH):  # Ps's tiles, behind the stream's loads
        ring_copy(c, it, descs[it])
    rocdl.sched_barrier(0)
    ss = [[(al[q] * sts[t][q]) * pw[q] for q in range(FOLD_KPT)] for t in range(S)]
    if const_expr(not OGREG):
        for t in range_constexpr(S):
            _fold_s_word(c, ss[t], t)
    region = c["sy"]["k2s_s"][0]
    rs = fold_vec(c, wr, ss, region, push=False)  # (its barrier: the s rows are in ``xs``)
    stamp(c, 4)  # (fold) Rs summed
    fold_tile(c, descs, 0, s_frags(c, sfl) if const_expr(OGREG) else fold_xbs(c), region, 26, issued=O_KH, refill=False)  # (stamps 26, 27)  # fmt: skip
    fold_vec_push(c, rs, region)
    stamp(c, 5)  # (fold) the stream terms pushed
    _fold_aw_copy(c)
    for it in range_constexpr(O_KH, min(len(descs), c["ring_n"] + O_KH)):
        ring_copy(c, it, descs[it])
    rocdl.sched_barrier(0)


@flyc.jit
def stage_fold_ps2(c, odescs=None, hold=False):
    """(FOLD_PSE, CTAs PSE0 .. PSE0 + BLOCKS / 2 - 1) ``stage_fold_pre``'s stream terms for pooler row tiles / experts j0 = 2 (bid - PSE0)
    and j0 + 1: the s rows into ``xs``, Rs of both experts, Ps of both tiles (all four ring tiles issued at once and
    consumed: no copy in flight at the pushes), then the pushes to every rank's ``k2s_s``. ``odescs`` (FOLD_EARLY): the
    o tasks' ring tiles (the first NO of them) are issued right after Ps's, Ps's in ring slots NO .. NO + 4. ``hold``
    (FOLD_PSDEFER): nothing pushed; returns the thread's push words (both tiles', then Rs of both experts) for
    ``fold_ps_push`` after the o tasks."""
    S, tid, xs = c["S"], c["tid"], c["xs"]
    a = c["args"]
    j0 = 2 * (c["bid"] - PSE0)
    descs = ps_descs(c, j0) + ps_descs(c, j0 + 1)
    NP = len(descs)
    NO = fold_early_n(c) if odescs is not None else 0
    seq = odescs is not None and FOLD_EARLY_MODE == 2  # Ps's row tiles one after the other in slots NO ..
    assert c["ring_n"] >= (O_KH if seq else NP) + NO, c["ring_n"]
    wr0 = ld_f32(a["fold_w"] + fx.Int64(FOLD_C_BYTES + FOLD_A_BYTES), j0 * Q_K + FOLD_KPT * tid, FOLD_KPT)
    wr1 = ld_f32(a["fold_w"] + fx.Int64(FOLD_C_BYTES + FOLD_A_BYTES), (j0 + 1) * Q_K + FOLD_KPT * tid, FOLD_KPT)
    k = c["rank"] * Q_K + FOLD_KPT * tid
    al = ld_f32(a["alpha"], k, FOLD_KPT)
    pw = ld_bf(a["pre_w"], k, FOLD_KPT)
    sts = [ld_f32(a["res"], t * HIDDEN + k, FOLD_KPT, c["res_cm"]) for t in range(S)]
    sfl = s_frag_loads(c) if const_expr(OGREG) else None  # (OGREG: Ps's B operands' loads, before the copies)
    if const_expr(seq):
        for it in range_constexpr(NO):  # (FOLD_EARLY 2) every o tile first, slots 0 .. NO - 1
            ring_copy(c, it, odescs[it])
        for it in range_constexpr(O_KH):  # then row tile j0's, slots NO ..
            ring_copy(c, NO + it, descs[it])
    else:
        for it in range_constexpr(NP):  # both tiles' copies, behind the stream's loads (slots NO ..)
            ring_copy(c, NO + it, descs[it])
        for it in range_constexpr(NO):  # (FOLD_EARLY) the o tasks' first tiles, slots 0 .. NO - 1
            ring_copy(c, it, odescs[it])
    rocdl.sched_barrier(0)
    ss = [[(al[q] * sts[t][q]) * pw[q] for q in range(FOLD_KPT)] for t in range(S)]
    if const_expr(not OGREG):
        for t in range_constexpr(S):
            _fold_s_word(c, ss[t], t)
    region = c["sy"]["k2s_s"][0]
    rs0 = fold_vec(c, wr0, ss, region, push=False)  # (its barrier: the s rows are in ``xs``)
    rs1 = fold_vec(c, wr1, ss, region, push=False)
    stamp(c, 4)  # (fold) Rs summed
    xbs = s_frags(c, sfl) if const_expr(OGREG) else fold_xbs(c)
    # (ring index NO + k: slot NO + k; the copies issued after Ps tile k: NP - 1 - k Ps's, then NO o tiles)
    pd = [None] * (NO + NP)
    if const_expr(seq):
        # (copies complete in issue order: tile j0's pieces are the last O_KH issued, then j1's once j0's are read;
        # fold_tile's closing barrier waits for the slots' LDS reads before they are overwritten)
        h0 = fold_tile(c, pd, NO, xbs, region, 26, issued=NO + O_KH, refill=False, tile=j0, hold=hold)  # (stamps 26, 27)
        for it in range_constexpr(O_KH):
            ring_copy(c, NO + it, descs[O_KH + it])
        rocdl.sched_barrier(0)
        h1 = fold_tile(c, pd, NO, xbs, region, 0, issued=NO + O_KH, refill=False, tile=j0 + 1, hold=hold)
    else:
        h0 = fold_tile(c, pd, NO, xbs, region, 26, issued=2 * NO + NP, refill=False, tile=j0, hold=hold)  # (stamps 26, 27)
        h1 = fold_tile(c, pd, NO + O_KH, xbs, region, 0, issued=2 * NO + NP, refill=False, tile=j0 + 1, hold=hold)
    if const_expr(hold):
        stamp(c, 5)  # (fold) the stream terms done (held)
        return h0 + h1 + [rs0, rs1]
    fold_vec_push(c, rs0, region, e=j0)
    fold_vec_push(c, rs1, region, e=j0 + 1)
    stamp(c, 5)  # (fold) the stream terms pushed


@flyc.jit
def fold_ps_push(c, held):
    """(FOLD_PSDEFER, the stream-term CTAs) ``stage_fold_ps2``'s held stream terms pushed, after the CTA's o tasks:
    no remote store of the CTA is in flight while it waits for the og rows. Same words to the same addresses."""
    region = c["sy"]["k2s_s"][0]
    j0 = 2 * (c["bid"] - PSE0)
    nh = len(held) - 2
    fold_push_held(c, held[: nh // 2], region, j0)
    fold_push_held(c, held[nh // 2 : nh], region, j0 + 1)
    fold_vec_push(c, held[nh], region, e=j0)
    fold_vec_push(c, held[nh + 1], region, e=j0 + 1)
    stamp(c, 5)  # (fold) the stream terms pushed


@flyc.jit
def stage_fold_head(c, descs, skip_o=None, pa=True):
    """(FOLD_PSE) every CTA's ``stage_fold_pre`` without the stream terms: A_r's row bid (Ra's weights) into ``aw``,
    then the ring's first tiles (the o tasks', then Pa's). ``skip_o`` (traced, FOLD_EARLY): the o tasks' tiles went
    out already (``stage_fold_ps2``). ``pa`` off (FOLD_PALATE): the o tasks' tiles only (``stage_fold_pa`` later)."""
    a, tid = c["args"], c["tid"]
    if const_expr(pa):
        _fold_aw_copy(c)
    NO = fold_early_n(c) if const_expr(skip_o is not None) else 0
    if const_expr(skip_o is not None):
        if skip_o == 0:
            for it in range_constexpr(NO):
                ring_copy(c, it, descs[it])
    for it in range_constexpr(NO, min(len(descs), c["ring_n"]) if pa else O_KH * O_PER_CTA):
        ring_copy(c, it, descs[it])
    rocdl.sched_barrier(0)


@flyc.jit
def stage_fold_pa(c, descs):
    """(FOLD_PALATE) after the og rows: A_r's row bid into ``aw``, then Pa's ring tiles (O_KH O_PER_CTA ..). The o
    tasks' waits (``ring_acc``'s default counts) then also cover ``aw``, issued ahead of Pa's tiles."""
    a, tid = c["args"], c["tid"]
    _fold_aw_copy(c)
    for it in range_constexpr(O_KH * O_PER_CTA, min(len(descs), c["ring_n"])):
        ring_copy(c, it, descs[it])
    rocdl.sched_barrier(0)


@flyc.jit
def stage_fold_og(c, descs, it0, ogb=None):
    """The og terms, after the CTA's o tasks (the og rows in ``xs``; ``ogb``: OGREG's B operands, Ra's og words
    from the pairs): Pa of row tile bid (C_r's ring tiles ``it0`` ..) and Ra of expert bid (A_r row bid . og, fp32)
    to every rank's ``k2p_s``."""
    tid, xs = c["tid"], c["xs"]
    region = c["sy"]["k2p_s"][0]
    if const_expr(ogb is not None):
        ogs = ra_ogs(c)
    else:
        ogs = []
        for t in range_constexpr(c["S"]):
            ogs.append(_fold_og_xs(c, t))
    fold_tile(c, descs, it0, fold_xbs(c) if const_expr(ogb is None) else ogb, region, 28)  # (stamps 28, 29: Pa's WMMAs, its sums)  # fmt: skip
    stamp(c, 30)  # (fold) Pa pushed
    # A_r's row from ``aw`` (its copy went out before the ring's later tiles: Pa's last wait covered it)
    fold_vec(c, _fold_aw_read(c), ogs, region)


@flyc.jit
def stage_fold_og2(c, d8, ogb=None):
    """(FOLD_PA2, a stream-term CTA, after its o tasks) the og terms of pooler row tiles / experts j0 = 2 (bid -
    PSE0) and j0 + 1: Pa of both tiles (ring pieces O_KH O_PER_CTA ..: j0's issued before the og wait, j0 + 1's now,
    into the o tiles' slots) and Ra of both experts (A_r's rows from registers), to every rank's ``k2p_s``.
    ``ogb``: OGREG's B operands (Ra's og words from the pairs)."""
    tid, xs, a = c["tid"], c["xs"], c["args"]
    region = c["sy"]["k2p_s"][0]
    j0 = 2 * (c["bid"] - PSE0)
    NO = O_KH * O_PER_CTA
    assert len(d8) == NO + 2 * O_KH and c["ring_n"] >= NO + O_KH, (len(d8), c["ring_n"])
    wa = [ld_f32(a["fold_w"] + fx.Int64(FOLD_C_BYTES), (j0 + e) * Q_K + FOLD_KPT * tid, FOLD_KPT) for e in range(2)]
    for it in range_constexpr(O_KH):  # tile j0 + 1's pieces (slots of the o tiles: the o tasks are done)
        ring_copy(c, NO + O_KH + it, d8[NO + O_KH + it])
    rocdl.sched_barrier(0)
    if const_expr(ogb is not None):
        ogs = ra_ogs(c)
    else:
        ogs = []
        for t in range_constexpr(c["S"]):
            ogs.append(_fold_og_xs(c, t))
    xbs = fold_xbs(c) if const_expr(ogb is None) else ogb
    fold_tile(c, d8, NO, xbs, region, 28, issued=NO + 2 * O_KH, refill=False, tile=j0)  # (stamps 28, 29)
    fold_tile(c, d8, NO + O_KH, xbs, region, 0, issued=NO + 2 * O_KH, refill=False, tile=j0 + 1)
    stamp(c, 30)  # (fold) Pa pushed
    for e in range_constexpr(2):
        ra = fold_vec(c, wa[e], ogs, region, push=False)
        fold_vec_push(c, ra, region, e=j0 + e)


@flyc.jit
def fold_scalars(c, t, cta=True):
    """Token ``t``'s rstd (the post norm) and rstd2 (the pre-FFN norm) from its boundary parts' norm sums (``ss``),
    as ``wait_x`` makes them: lanes q < A_PARTS of wave 0 poll part q's four sums into ``misc``, lane 0 adds the
    parts in order. ``cta``: every thread gets them (a CTA barrier); else wave 0 only (the caller is wave 0)."""
    tid, ss_mb, misc, poll = c["tid"], c["ss"], c["misc"], c["poll"]
    A_PARTS = a_parts(c["S"])
    if tid < A_PARTS:
        b_idx = (t * A_PARTS_MAX + tid) * 4
        got = poll([(ss_mb, b_idx, 2), (ss_mb, b_idx + 2, 2)], batch=2)
        for q in range_constexpr(4):
            fx.ptr_store(got[q // 2][q % 2].bitcast(fx.Float32), misc + (SUMS0 + 4 * tid + q))
    rocdl.s_wait_dscnt(0)
    if tid == 0:
        tot, At, Bt, Ct = fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0)
        for q in range_constexpr(A_PARTS):
            b = misc + (SUMS0 + q * 4)
            tot = tot + fx.ptr_load(b)
            At = At + fx.ptr_load(b + 1)
            Bt = Bt + fx.ptr_load(b + 2)
            Ct = Ct + fx.ptr_load(b + 3)
        rstd = hw_rsq(tot / float(HIDDEN) + POST_EPS)
        tot2 = At + fx.Float32(2.0) * rstd * Bt + rstd * rstd * Ct
        fx.ptr_store(rstd, misc + SCAL0)
        fx.ptr_store(hw_rsq(tot2 / float(HIDDEN) + RMS_EPS), misc + (SCAL0 + 1))
    if const_expr(cta):
        lds_barrier()
    else:
        rocdl.s_wait_dscnt(0)
    return fx.ptr_load(misc + SCAL0), fx.ptr_load(misc + (SCAL0 + 1))


def fold_sum(c, region, t, w0, n):
    """Words w0 .. w0 + n (n = 8: two 16 B specs a source) of token ``t`` in this rank's fold region ``region``, the
    ranks' fp32 partials summed in rank order (re-armed as read)."""
    W = c["W"]
    own = preg(c["sym"], region, "fold")
    got = c["mb"].poll_sent_words([(own, fold_ix(c, src, t, w0 + 4 * j), 4) for src in range(W) for j in range(n // 4)], limit=W * n // 4)  # fmt: skip
    out = []
    for i in range(n):
        v = got[i // 4][i % 4].bitcast(fx.Float32)
        for src in range(1, W):
            v = v + got[src * (n // 4) + i // 4][i % 4].bitcast(fx.Float32)
        out.append(v)
    return out


# ---------------------------------------------------------------- route and xn tasks
@flyc.jit
def stage_route(c, t, route_flag=None):
    """route task: token ``t``'s top-8 on wave 0 (lane l holds experts 8 l .. 8 l +
    8): the parts' partial logits summed in part order, sigmoid(logit x
    ROUTER_MULT), + bias, a pick an integer max over ``route_key`` (a tie to the
    lower expert), the picks' sigmoids / (sum + ROUTE_EPS) x ROUTE_SCALE."""
    tid, lane, wave, sig = c["tid"], c["lane"], c["wave"], c["sig"]
    put, poll = c["put"], c["poll"]
    put_words = c["put_words"]  # (MASKW; bound here, not looked up inside the dynamic ``if``s below)
    assert not (MASKW and route_flag is not None) or "local_start" in c["args"], "MASKW: the launch's local_start"
    # every rank's own experts' partial logits, pushed here; with ``rl``, this rank's of every expert
    logits = c["lgl"] if c["rl"] else c["own_lgx"]
    a = c["args"]
    fold = c["fold"]
    # (FOLD_FRONT) the stream / og logit terms part 0's wave 0 polled before the parts' sums (``stage_front``); bound
    # here: a ``c.<method>`` call inside the dynamic ``if`` below would make FlyDSL carry ``c`` as branch state
    front_rr = c.get("front_rr", None)
    split = route_split(c["S"]) and not fold
    V4 = fx.Vector.make_type(4, fx.Float32)
    if const_expr(split):
        rd = c["rdump"]
        assert R_PARTS <= WAVES and R_PARTS * WAVE * 8 <= k2_rdump_floats(c["S"]), (
            R_PARTS,
            c["S"],
        )
        bias_all = ld_f32(
            a["bias"], 8 * lane, 8
        )  # (every wave issues it, ahead of the polls; wave 0 uses it)
        if wave < R_PARTS:
            if const_expr(c["fp8_pool"]):
                # (FP8R) each thread polls two adjacent experts' logits, so a wave reads 512 contiguous bytes a request
                gw = poll([(logits, (wave * MAX_TOKENS + t) * EXPERTS + 64 * q + 2 * lane, 2) for q in range(4)], batch=4)
                for q in range_constexpr(4):
                    fx.ptr_store(fx.Vector.from_elements([gw[q][0].bitcast(fx.Float32), gw[q][1].bitcast(fx.Float32)], fx.Float32),
                                 rd + (wave * EXPERTS + 64 * q + 2 * lane))  # fmt: skip
            else:
                gw = poll(
                    [
                        (logits, (wave * MAX_TOKENS + t) * EXPERTS + 8 * lane + 2 * q, 2)
                        for q in range(4)
                    ],
                    batch=4,
                )
                for q in range_constexpr(2):
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [
                                gw[2 * q + e // 2][e % 2].bitcast(fx.Float32)
                                for e in range(4)
                            ],
                            fx.Float32,
                        ),
                        rd + ((wave * WAVE + lane) * 8 + 4 * q),
                    )
        lds_barrier()
    if wave == 0:
        e0 = 8 * lane
        if const_expr(fold):
            # (K2Build.fold) experts e0 .. of the ranks' stream terms and og terms, then the token's scalars (wave 0):
            # logits = rstd2 (Rs + rstd Ra)
            bias = ld_f32(a["bias"], e0, 8)
            if const_expr(front_rr is not None):
                # (FOLD_FRONT, part 0 of the token) Rs / Ra polled already, the scalars ``stage_front`` left in ``misc``
                rs, ra = front_rr
                rstd0, rstd2 = fx.ptr_load(c["misc"] + FSC0), fx.ptr_load(c["misc"] + (FSC0 + 1))
            else:
                rs = fold_sum(c, c["sy"]["k2s_s"][0], t, MOE_HIDDEN + e0, 8)
                ra = fold_sum(c, c["sy"]["k2p_s"][0], t, MOE_HIDDEN + e0, 8)
                rstd0, rstd2 = fold_scalars(c, t, cta=False)
            lgf = [rstd2 * (rs[h] + rstd0 * ra[h]) for h in range(8)]
        elif const_expr(split):
            bias = bias_all
            lg = []  # [part][expert of the lane]
            for p in range_constexpr(R_PARTS):
                for q in range_constexpr(2):
                    pv = fx.Vector(
                        fx.ptr_load(
                            rd + ((p * WAVE + lane) * 8 + 4 * q), result_type=V4
                        )
                    )
                    lg += [fx.Float32(pv[e]) for e in range(4)]
        else:
            bias = ld_f32(a["bias"], e0, 8)
            if const_expr(K2_RT & 1):
                iprefetch(RT_IPF_KB)  # (K2_RT bit 1) the route code after the wait, warm when the logits land
            got = poll(
                [(logits, (p * MAX_TOKENS + t) * EXPERTS + e0 + 2 * q, 2) for p in range(R_PARTS) for q in range(4)],
                batch=4 * R_PARTS,  # one round trip for the parts' logits
            )  # fmt: skip
            lg = [
                got[p * 4 + h // 2][h % 2].bitcast(fx.Float32)
                for p in range(R_PARTS)
                for h in range(8)
            ]
        stamp(c, 22)  # the parts' partial logits of the token arrived (route CTAs)
        keys, bits = [], []
        for h in range_constexpr(8):
            if const_expr(fold):
                logit = lgf[h]
            else:
                logit = lg[h]
                for p in range_constexpr(1, R_PARTS):
                    logit = logit + lg[p * 8 + h]
            sc = sigmoid(logit * fx.Float32(ROUTER_MULT))
            fx.ptr_store(sc, sig + (e0 + h))
            bits.append(route_bits(sc + bias[h]))
            keys.append(route_key(bits[h], e0 + h))
        top = route_top8(keys)
        if const_expr(K2_RT & 4):
            # (K2_RT bit 4) lane p < TOP_K takes pick p by its lane bits (lanes past TOP_K store nothing)
            ids8 = [255 - (top[p] & 255) for p in range(TOP_K)]
            b0, b1, b2 = (lane & 1) != 0, (lane & 2) != 0, (lane & 4) != 0
            q = [b0.select(ids8[2 * j + 1], ids8[2 * j]) for j in range(4)]
            pid = b2.select(b1.select(q[3], q[2]), b1.select(q[1], q[0]))
        else:
            pid = fx.Int32(0)
            for p in range_constexpr(TOP_K):
                pid = (lane == p).select(255 - (top[p] & 255), pid)
        # the picks through LDS (``misc``, free on a route CTA by now): an expert past the 8th whose key is in the
        # 8th's tie group (the same top 24 score bits) may beat a pick of that group on the low 8 bits. Then, and
        # only then, the group's places are taken again on every bit (``route_tie_ids``): fp32's own order.
        lo7 = top[7] & fx.Int32(-256)
        tied = (keys[0] >= lo7) & (keys[0] < top[7])
        for h in range_constexpr(1, 8):
            tied = tied | ((keys[h] >= lo7) & (keys[h] < top[7]))
        if lane < TOP_K:
            fx.ptr_store(pid.bitcast(fx.Float32), c["misc"] + lane)
        if uniform(popcount(ballot(tied))) != 0:
            ids = route_tie_ids(top, keys, bits, e0)
            pid2 = fx.Int32(0)
            for p in range_constexpr(TOP_K):
                pid2 = (lane == p).select(ids[p], pid2)
            if lane < TOP_K:
                fx.ptr_store(pid2.bitcast(fx.Float32), c["misc"] + lane)
        if lane < TOP_K:
            pid = fx.ptr_load(c["misc"] + lane).bitcast(fx.Int32)
            if const_expr(route_flag is not None and MASKW):
                # (MASKW) the token's local picks as two mask words, first (K3's mask-first plan polls them): lane p's
                # pick as a bit, OR-ed over the 8 lanes; lane d puts copy d
                le = pid - a["local_start"]
                lo = ((le >= 0) & (le < 32)).select(fx.Int32(1) << (le & 31), fx.Int32(0))
                hi = ((le >= 32) & (le < 64)).select(fx.Int32(1) << (le & 31), fx.Int32(0))
                lo = butterfly(lo, (1, 2, 4), _bor)
                hi = butterfly(hi, (1, 2, 4), _bor)
                if lane < IDX_COPIES:
                    put_words(shift(c["idx"], fx.Int64(lane) * IDX_COPY_BYTES), MASKW0 + 2 * t, [lo, hi])
            if const_expr(route_flag is not None):
                for d in range_constexpr(IDX_COPIES):
                    put(
                        idx_copy(c, d), t * TOP_K + lane, pid
                    )  # first: the experts' plan waits on it
                stamp(c, 31)  # the token's tagged picks stored (route CTAs)
            w = fx.ptr_load(sig + pid)
            tot = butterfly(w, (1, 2, 4))
            score = (
                w / (tot + fx.Float32(ROUTE_EPS)) * fx.Float32(ROUTE_SCALE)
            ).bitcast(fx.Int32)
            if const_expr(route_flag is not None):
                for d in range_constexpr(IDX_COPIES):
                    put(idx_copy(c, d), MAX_TOKENS * TOP_K + t * TOP_K + lane, score)
            bo.buffer_store(
                pid, rsrc(a["ids"]), t * TOP_K + lane, cache_modifier=CM_DEV
            )
            bo.buffer_store(
                score, rsrc(a["scores"]), t * TOP_K + lane, cache_modifier=CM_DEV
            )
    if const_expr(route_flag is not None):
        release_stores()
        lds_barrier()
        if tid == 0:
            put(route_flag, t * FLAG_STRIDE, fx.Int32(1))
    stamp(c, 23)  # the token's routing flag raised (route CTAs)


def _xn_pool(c, pool, t, e0):
    """The P_PARTS K-eighths' pooled rows e0 .. e0 + 8 of token ``t`` (fp32 partials, a value a pair), summed in
    part order (four rows a round of the eight parts)."""
    v = []
    for h in range(2):
        got = c["poll"](
            [(pool, (p * MAX_TOKENS + t) * MOE_HIDDEN + e0 + 4 * h + 2 * j, 2) for p in range(P_PARTS) for j in range(2)],
            batch=2 * P_PARTS,
        )  # fmt: skip
        for j in range(2):
            for q in range(2):
                sm = got[j][q].bitcast(fx.Float32)
                for p in range(1, P_PARTS):
                    sm = sm + got[p * 2 + j][q].bitcast(fx.Float32)
                v.append(sm)
    return v


@flyc.jit
def _xn_pool8(c, t, tid):
    """(FP8R) Token ``t``'s pooled rows tid 8 .. tid 8 + 7: the K parts' fp32 sums times the row scales, rounded
    to bf16. This die's half is polled locally and sent to the other die's copy (``k2_xch``); the other half comes
    from there, so one hand-off crosses dies."""
    a = c["args"]
    bid, poll, rd, put_words, xch = c["bid"], c["poll"], c["rdump"], c["put_words"], c["xch"]
    dd = ((bid - fx.Int32(int(ROT))) & 7) >> 2  # this copy's die (the role's: ``fp8_part_j``)
    HH = FP8_DIE_ROWS // 2
    bq = [dd * FP8_DIE_ROWS + q * HH + tid * 2 for q in range(2)]  # the thread's two row pairs
    scr = a["w_pool"] + fx.Int64(MOE_HIDDEN * HIDDEN)
    sc = [ld_f32(scr, bq[q], 2) for q in range(2)]  # (before the poll)
    got = poll([(c["pool"], (p * MAX_TOKENS + t) * MOE_HIDDEN + bq[q], 2) for p in range(P_PARTS) for q in range(2)], batch=2 * P_PARTS)  # fmt: skip
    words = []
    for q in range_constexpr(2):
        v = []
        for r in range_constexpr(2):
            sm = got[q][r].bitcast(fx.Float32)
            for p in range_constexpr(1, P_PARTS):
                sm = sm + got[p * 2 + q][r].bitcast(fx.Float32)
            v.append(sm * sc[q][r])
        words.append(bf16_pair(v[0], v[1]))  # (the pooled rows' one rounding)
    xb = (t * 2 + dd) * HH
    for q in range_constexpr(2):
        fx.ptr_store(words[q], rd + bq[q] // 2)
        put_words(xch, xb + q * (HH // 2) + tid, [words[q].bitcast(fx.Int32)])
    ob = (t * 2 + 1 - dd) * HH
    g2 = poll([(xch, ob + q * (HH // 2) + tid, 1) for q in range(2)], batch=2)
    for q in range_constexpr(2):
        fx.ptr_store(g2[q][0].bitcast(fx.Float32), rd + ((1 - dd) * FP8_DIE_ROWS + q * HH + tid * 2) // 2)
    lds_barrier()
    w4 = fx.Vector(fx.ptr_load(rd + tid * 4, result_type=fx.Vector.make_type(4, fx.Float32)))
    out = []
    for q in range_constexpr(4):
        lo, hi = bf2_f32(fx.Float32(w4[q]).bitcast(fx.Int32))
        out += [lo, hi]
    return out


def _bor(x, y):
    return x | y


def pool_pair(c, t, prow):
    """Rows ``prow``, + 1 of token ``t``'s pooled slice on this rank: the K eighths' fp32 partials (``pool``, a
    value a pair) summed in part order."""
    got = c.get("poll_few", c["poll"])([(c["pool"], (pp * MAX_TOKENS + t) * MOE_HIDDEN + prow, 2) for pp in range(P_PARTS)], batch=P_PARTS)  # fmt: skip
    lo, hi = got[0][0].bitcast(fx.Float32), got[0][1].bitcast(fx.Float32)
    for pp in range(1, P_PARTS):
        lo = lo + got[pp][0].bitcast(fx.Float32)
        hi = hi + got[pp][1].bitcast(fx.Float32)
    return lo, hi


@flyc.jit
def pred_push_all(c, t, sp, RP):
    """``stage_pred`` from every wave: threads TPD p .. TPD (p + 1) store to rank p, the k-th of them rows
    sp RP + 2 k, + 1 of this rank's slice. When ``P_PARTS * (RP // 2 // WAVE) <= WAVES`` (all W == 8 widths),
    each wave polls one K-eighth once (8x fewer device-scope L2 polls) into LDS ``red``, then every
    destination-rank wave group sums the 8 parts in exact part order from LDS and pushes."""
    W = c["W"]
    SL = MOE_HIDDEN // W
    split = bsplit(c)  # (FANOUT "split") the pushes from waves 0 .. WAVES / 2: the boundary's waves poll ss next
    dest, td, TPD = wave_rank(c, W, WAVES // 2 if split else WAVES)
    pusher = c["tid"] < THREADS // 2 if split else None
    region = preg(rank_base([r.value for r in c["peer_poolr"]], dest), 0, "poolr")
    n_items = RP // 2
    if const_expr(n_items % WAVE == 0 and P_PARTS * (n_items // WAVE) <= WAVES):
        lane, wave, red = c["lane"], c["wave"], c["red"]
        # (bound before the dynamic ``if``: a ``c.<method>`` call inside it makes FlyDSL carry ``c`` as branch state)
        poll = c.get("poll_few", c["poll"])
        WP = n_items // WAVE
        if wave < P_PARTS * WP:
            pp = wave // WP
            item = (wave % WP) * WAVE + lane
            prow = sp * RP + 2 * item
            got = poll([(c["pool"], (pp * MAX_TOKENS + t) * MOE_HIDDEN + prow, 2)], batch=1)
            fx.ptr_store(
                fx.Vector.from_elements(
                    [got[0][0].bitcast(fx.Float32), got[0][1].bitcast(fx.Float32)],
                    fx.Float32,
                ),
                red + ((pp * n_items + item) * 2),
            )
        lds_barrier()
        V2F = fx.Vector.make_type(2, fx.Float32)
        for qq in range_constexpr(cdiv(n_items, TPD)):
            kk = td + qq * TPD
            live = kk < n_items
            if const_expr(split):
                live = live & pusher
            if live:
                p0 = fx.Vector(fx.ptr_load(red + kk * 2, result_type=V2F))
                lo, hi = fx.Float32(p0[0]), fx.Float32(p0[1])
                for pp in range_constexpr(1, P_PARTS):
                    pv = fx.Vector(
                        fx.ptr_load(red + ((pp * n_items + kk) * 2), result_type=V2F)
                    )
                    lo = lo + fx.Float32(pv[0])
                    hi = hi + fx.Float32(pv[1])
                prow = sp * RP + 2 * kk
                c["put_words"](
                    region,
                    t * MOE_HIDDEN + c["rank"] * SL + prow,
                    [lo.bitcast(fx.Int32), hi.bitcast(fx.Int32)],
                )
        lds_barrier()
        return
    for qq in range_constexpr(cdiv(n_items, TPD)):
        kk = td + qq * TPD
        live = kk < n_items
        if const_expr(split):
            live = live & pusher
        if live:
            prow = sp * RP + 2 * kk
            lo, hi = pool_pair(c, t, prow)
            c["put_words"](
                region,
                t * MOE_HIDDEN + c["rank"] * SL + prow,
                [lo.bitcast(fx.Int32), hi.bitcast(fx.Int32)],
            )


@flyc.jit
def stage_pred(c, t, sp, n_sp):
    """pred task (with pshard): part ``sp`` of ``n_sp`` of token ``t``'s rows of this rank's pooled slice, the K
    eighths' partials summed in part order (fp32), pushed to every rank's ``poolr`` (two rows a thread, 16 B a
    push). On the boundary CTAs right after their passes: many CTAs push a little each (a single CTA's remote
    stores would stream too slowly)."""
    tid, W = c["tid"], c["W"]
    SL = MOE_HIDDEN // W  # this rank's pooled rows
    RP = SL // n_sp  # rows a task
    if const_expr("pred" in PUSH_SET and W > 1):
        pred_push_all(c, t, sp, RP)
        return
    assert not bsplit(c) or RP // 2 <= THREADS // 2, RP  # (FANOUT "split") the pushes stay off the boundary's waves
    if tid < RP // 2:
        prow = sp * RP + 2 * tid
        lo, hi = pool_pair(c, t, prow)
        grow = c["rank"] * SL + prow
        for pe in range_constexpr(W):
            if const_expr("rot" in FANOUT and W > 1):
                # (FANOUT "rot") the j-th push to rank (rank + 1 + j) % W: every rank starts at its next peer
                dst = preg(rank_base([r.value for r in c["peer_poolr"]], peer_order(c, W, pe)), 0, "poolr")
            else:
                dst = c["peer_poolr"][pe]
            c["put_words"](
                dst,
                t * MOE_HIDDEN + grow,
                [lo.bitcast(fx.Int32), hi.bitcast(fx.Int32)],
            )


@flyc.jit
def stage_xn(c, t, xin_flag=None):
    """xn task: token ``t``'s pre-expert norm of its pooled row (8 elements a
    thread, the K parts' partial rows summed), weight ``xn_w``, one bf16 rounding
    -> the expert input; with ``xq_pre`` also its MX FP8 blocks (``k2_xinq``, the
    blocks K3 would quantize from the bf16 row: ``ffn.stage_xq_cols``)."""
    tid, put = c["tid"], c["put"]
    if const_expr(c["fp8_pool"]):
        tid = fp8_tid(c)
    a = c["args"]
    assert not (K2_XND and c["fold"]), "K2_XND: the unfolded xn (the bf16-expert layers: the flag copies only)"
    e0 = tid * 8
    xw = ld_bf(a["xn_w"], e0, 8)  # before the poll: after it, a dependent round trip
    if const_expr(c["fold"]):
        # (K2Build.fold) rows e0 .. of the ranks' stream terms (out since the layer's start), their og terms, then
        # the token's scalars: pooled = rstd2 (Ps + rstd Pa)
        ps = fold_sum(c, c["sy"]["k2s_s"][0], t, e0, 8)
        pa = fold_sum(c, c["sy"]["k2p_s"][0], t, e0, 8)
        stamp(c, 18)  # (fold) every rank's partials of the token arrived (thread 0's words)
        rstd0, rstd2 = fold_scalars(c, t)
        v = [rstd2 * (ps[j] + rstd0 * pa[j]) for j in range(8)]
    elif const_expr(c["pshard"]):
        # every rank's slice of token t, summed over the eighths on its rank (``stage_pred``)
        iprefetch()  # (SGLANG_AMD_MONO_MUSE_IPF) the norm's and K3's code after the wait
        got = c["poll"](
            [(c["own_poolr"], t * MOE_HIDDEN + e0 + 2 * j, 2) for j in range(4)],
            batch=4,
        )
        v = [got[j // 2][j % 2].bitcast(fx.Float32) for j in range(8)]
    elif const_expr(c["fp8_pool"]):
        v = _xn_pool8(c, t, tid)
    else:
        v = _xn_pool(c, c["pool"], t, e0)
    stamp(
        c, 18
    )  # every rank's pooled slice of the token arrived (xn CTAs, thread 0's columns)
    v = [
        bf16_round(x) for x in v
    ]  # the pooled row's one rounding, before its norm (as the model's)
    ss = fx.Float32(0.0)
    for j in range_constexpr(8):
        ss = ss + v[j] * v[j]
    rstd = hw_rsq(block_sum(c, ss, 0) / float(MOE_HIDDEN) + RMS_EPS)
    stamp(c, 19)  # the pre-expert norm's sum
    out = [v[j] * rstd * xw[j] for j in range(8)]
    pwords = [bf16_pair(out[2 * j], out[2 * j + 1]).bitcast(fx.Int32) for j in range(4)]
    st_words(a["xin"], (t * MOE_HIDDEN + e0) // 2, pwords, CM_DEV)
    if const_expr(c["xq_pre"]):
        vals = [x for w in pwords for x in bf2_f32(w)]
        amax = abs(vals[0])
        for k in range_constexpr(1, 8):
            amax = fx.max(amax, abs(vals[k]))
        amax = butterfly(amax, (1, 2), fx.max)
        e8, inv = mx8_scale(amax)
        q = [x * inv for x in vals]
        w0 = fp8_word(q[0], q[1], q[2], q[3])
        w1 = fp8_word(q[4], q[5], q[6], q[7])
        sw = butterfly(e8 << (8 * ((tid // 4) % 4)), (4, 8), _bor)
        if const_expr(K2_XND):
            base = (cta_die() * MAX_TOKENS + t) * (XQW + XSW)  # this die's copy
        else:
            base = t * (XQW + XSW)
        bo.buffer_store(fx.Vector.from_elements([w0, w1], fx.Int32), rsrc(c["xinq"]), base + 2 * tid, cache_modifier=CM_DEV)  # fmt: skip
        if tid % 16 == 0:
            bo.buffer_store(
                sw, rsrc(c["xinq"]), base + XQW + tid // 16, cache_modifier=CM_DEV
            )
        if const_expr(c.get("xins") is not None):
            # (K2_XINS) the same words into this die's rows of this layer's parity of the sentinel region (K3 polls
            # them); a finite input never makes a SENT word (four NaN codes / a NaN scale)
            # (no Python object bound to a local before the traced if: the scf.if rewriter would carry it as state)
            xw0 = c["xins"][1] + (cta_die() * MAX_TOKENS + t) * XINS_W
            c["put"].__self__.put_sent_words(c["xins"][0], xw0 + 2 * tid, [w0, w1])
            if tid % 16 == 0:
                c["put"].__self__.put_sent_words(c["xins"][0], xw0 + XQW + tid // 16, [sw])
    stamp(c, 20)  # the expert input stored (bf16 row, MX FP8 blocks)
    if const_expr(xin_flag is not None):
        release_stores()
        lds_barrier()
        if tid == 0:
            if const_expr(K2_XND):
                put(xin_flag, (cta_die() * MAX_TOKENS + t) * FLAG_STRIDE, fx.Int32(1))  # this die's copy
            else:
                put(xin_flag, t * FLAG_STRIDE, fx.Int32(1))
    stamp(c, 21)  # the token's expert-input flag raised


# ---------------------------------------------------------------- the CTAs' roles
@flyc.jit
def pool_tail_pf(c, job, descs):
    """(K2_PFT) A CTA that is not a boundary CTA prefetches its pooler tiles RING .. cnt - 1 into GL2, two tiles an
    instruction: the CTA's first half of threads tile i, the second half tile i + 1; thread t of a half the PF_LINE
    of row t % 16 in the tile's 128 B slice t / 16 (a tile: 16 rows of WAVES slices). A half's tile address is
    wave-uniform, so these are the served SGPR-base prefetches (``l2_prefetch_gvs``: the lane offset computed once,
    no per-lane 64-bit address). A half past the job prefetches nothing."""
    S, bid, tid = c["S"], c["bid"], c["tid"]
    AP, NB = ap0(S), a_parts(S) * S
    cnt = job[3]
    rn = c.get("ring_n", RING)
    H = THREADS // 2
    assert SLICE_BYTES == PF_LINE and H == 16 * WAVES, (SLICE_BYTES, PF_LINE, H)
    lo = (bid < AP) | (bid >= AP + NB)
    hh = uniform(tid // H)  # this wave's half: 0 or 1 (wave-uniform)
    t = tid % H
    loff = (t % 16) * (HIDDEN * 2) + (t // 16) * SLICE_BYTES
    for i in range_constexpr(rn, len(descs), 2):
        d1 = descs[min(i + 1, len(descs) - 1)][0]
        if lo & (hh + i < cnt):
            l2_prefetch_gvs(uniform64((hh == 0).select(fx.Int64(descs[i][0]), fx.Int64(d1))), loff)


def run_passes(c):
    """The CTA's router / pooler job (``run_k2``): its weights issued before the norm sums' wait, which streams
    them, the wait, then the passes."""
    first = passes_first(c)
    if const_expr(c["rw_early"]):
        # K2Build.rw_early: the router weights' register loads stream during the wait; the x stage's loads,
        # which return in order behind them, no longer queue behind them
        ws_early = router_ws(c, first[0])
    if const_expr(K2_PFT and not c.get("fold", False) and not _pool_fast2(c)):
        pool_tail_pf(c, first[0], first[1])
    if const_expr(c["fp8_pool"]):
        c["xt_pre"] = xtag_poll(c, first[0][0])  # (FP8R) x and beta / pre_w before the sums' wait
    wait_x(c)
    stamp(c, 4)  # every token's x arrived
    if const_expr(c["rw_early"]):
        first = (*first, ws_early)
    else:
        first = (
            *first,
            router_ws(c, first[0]),
        )  # (issued with the x stage's loads: one round trip)
    stage_passes(c, first)
    stamp(c, 5)  # the router / pooler passes done


@flyc.jit
def block_sum8(c, vs):
    """Eight CTA sums at once (one barrier; ``red`` slots 0 .. 7): each wave's sums by butterflies, then the waves in
    wave order (``block_sum4``'s order)."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    assert len(vs) == 8
    ws = [butterfly(v, WAVE_OFFSETS) for v in vs]
    if lane == 0:
        for k in range_constexpr(8):
            fx.ptr_store(ws[k], red + (k * WAVES + wave))
    lds_barrier()
    outs = []
    for k in range_constexpr(8):
        tot = fx.ptr_load(red + k * WAVES)
        for w in range_constexpr(1, WAVES):
            tot = tot + fx.ptr_load(red + (k * WAVES + w))
        outs.append(tot)
    lds_barrier()  # (``red`` is reused next)
    return outs


@flyc.jit
def stage_front(c, t, part, xf, route_flag):
    """(FOLD_FRONT) part ``part`` of token ``t``'s MoE front on a boundary CTA (see FOLD_FRONT): the o all-reduce's
    sums of its columns, its pooled columns' fold partials, the parts' sums through ``fss``, the scalars, its expert-input
    columns (``xcf`` flag), and on part 0 the routing and the token's xin flag. Returns ``v`` (the part's all-reduced o
    columns) and rstd for ``stage_front_res``."""
    S, tid, W, lane, wave = c["S"], c["tid"], c["W"], c["lane"], c["wave"]
    put, poll, misc = c["put"], c["poll"], c["misc"]
    own, fss, xcf = c["own_attn"], c["fss"], c["xcf"]
    a = c["args"]
    A_PARTS = a_parts(S)
    PAIRS = A_PAIRS_MAX // A_PARTS
    NC = 2 * PAIRS
    PCOL = MOE_HIDDEN // A_PARTS  # pooled columns a part
    NPT = PCOL // 4  # pooled-column threads, 4 columns each
    T0 = FRONT_T0 * WAVE
    assert not rsag(S) and not O_SELF and ATTN_CM, "FOLD_FRONT: the one-stage CTA-major o (tagged, or O_SENT)"
    assert NPT % WAVE == 0 and T0 + NPT <= THREADS and A_PARTS * FS_W <= 64 and A_PARTS <= WAVE, (NPT, T0, A_PARTS)
    e0 = part * (HIDDEN // A_PARTS) + tid * NC
    tl = fx.min(fx.max(tid - T0, fx.Int32(0)), fx.Int32(NPT - 1))
    pt = (tid >= T0) & (tid < T0 + NPT)
    q0 = part * PCOL + 4 * tl
    al = ld_f32(a["alpha"], e0, NC)
    be = ld_f32(a["beta"], e0, NC)
    st = ld_f32(a["res"], t * HIDDEN + e0, NC, CM_DEV)
    xw = ld_bf(a["xn_w"], q0, 4)
    PW = 2 if PAIRS % 2 == 0 else 1
    OC = o_ctas(S)
    specs = [(own, attn_at(src, t, e0 + 2 * PW * q, OC) // 2, PW) for q in range(PAIRS // PW) for src in range(W)]
    ws = o_poll(c, specs, min(16, max(8, (PAIRS // PW) * W)))
    stamp(c, 8)  # every rank's partial o rows arrived (thread 0's columns)
    v = []
    for j in range_constexpr(PAIRS):
        acc0, acc1 = bf2_f32(ws[(j // PW) * W][j % PW])
        for src in range_constexpr(1, W):
            lo, hi = bf2_f32(ws[(j // PW) * W + src][j % PW])
            acc0 = acc0 + lo
            acc1 = acc1 + hi
        v += [bf16_round(acc0), bf16_round(acc1)]
    # the pooled columns' partials: Ps (out since the layer's start), then Pa (pushed after the producers' o rows);
    # on part 0, wave 0 polls the logits' Rs / Ra meanwhile (``stage_route`` takes them: off the route's path)
    ps = [fx.Float32(0.0) for _ in range(4)]
    pa = [fx.Float32(0.0) for _ in range(4)]
    rs = [fx.Float32(0.0) for _ in range(8)]
    ra = [fx.Float32(0.0) for _ in range(8)]
    if pt:
        ps = fold_sum(c, c["sy"]["k2s_s"][0], t, q0, 4)
        pa = fold_sum(c, c["sy"]["k2p_s"][0], t, q0, 4)
    if (part == 0) & (wave == 0):
        rs = fold_sum(c, c["sy"]["k2s_s"][0], t, MOE_HIDDEN + 8 * lane, 8)
        ra = fold_sum(c, c["sy"]["k2p_s"][0], t, MOE_HIDDEN + 8 * lane, 8)
    c["front_rr"] = (rs, ra)
    stamp(c, 18)  # (front) the part's pooled partials arrived (thread 0: none of its own; the barrier below)
    ssp, A_, B_, C_ = fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0)
    for k in range_constexpr(NC):
        ssp = ssp + v[k] * v[k]
        A_ = A_ + (al[k] * st[k]) * (al[k] * st[k])
        B_ = B_ + al[k] * be[k] * st[k] * v[k]
        C_ = C_ + (be[k] * v[k]) * (be[k] * v[k])
    PP, PQ, QQ = fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0)
    for k in range_constexpr(4):
        PP = PP + ps[k] * ps[k]
        PQ = PQ + ps[k] * pa[k]
        QQ = QQ + pa[k] * pa[k]
    sums = block_sum8(c, [ssp, A_, B_, C_, PP, PQ, QQ, fx.Float32(0.0)])
    stamp(c, 3)  # (front) the part's sums
    if tid < 7:
        val = sums[6]
        for k in range_constexpr(5, -1, -1):
            val = (tid == k).select(sums[k], val)
        put(fss, (t * A_PARTS_MAX + part) * FS_W + tid, val)
    # the token's parts' sums (lane q of wave 0: part q's), added in part order by thread 0
    if tid < A_PARTS:
        b_idx = (t * A_PARTS_MAX + tid) * FS_W
        got = poll([(fss, b_idx, 2), (fss, b_idx + 2, 2), (fss, b_idx + 4, 2), (fss, b_idx + 6, 1)], batch=4)
        for k in range_constexpr(7):
            fx.ptr_store(got[k // 2][k % 2].bitcast(fx.Float32), misc + (SUMS0 + FS_W * tid + k))
    rocdl.s_wait_dscnt(0)
    if tid == 0:
        tt = []
        for k in range_constexpr(7):
            acc = fx.ptr_load(misc + (SUMS0 + k))
            for q in range_constexpr(1, A_PARTS):
                acc = acc + fx.ptr_load(misc + (SUMS0 + FS_W * q + k))
            tt.append(acc)
        r0 = hw_rsq(tt[0] / float(HIDDEN) + POST_EPS)
        s2 = tt[1] + fx.Float32(2.0) * r0 * tt[2] + r0 * r0 * tt[3]
        r2 = hw_rsq(s2 / float(HIDDEN) + RMS_EPS)
        s3 = r2 * r2 * (tt[4] + fx.Float32(2.0) * r0 * tt[5] + r0 * r0 * tt[6])
        fx.ptr_store(r0, misc + FSC0)
        fx.ptr_store(r2, misc + (FSC0 + 1))
        fx.ptr_store(hw_rsq(s3 / float(MOE_HIDDEN) + RMS_EPS), misc + (FSC0 + 2))
    lds_barrier()
    stamp(c, 9)  # (front) the token's scalars
    rstd = fx.ptr_load(misc + FSC0)
    rstd2 = fx.ptr_load(misc + (FSC0 + 1))
    rstd3 = fx.ptr_load(misc + (FSC0 + 2))
    if pt:
        # the pooled row's one rounding, then the pre-expert norm (its weight), one bf16 rounding: the expert input
        pv = [bf16_round(rstd2 * (ps[j] + rstd * pa[j])) for j in range(4)]
        out = [pv[j] * rstd3 * xw[j] for j in range(4)]
        pwords = [bf16_pair(out[2 * j], out[2 * j + 1]).bitcast(fx.Int32) for j in range(2)]
        st_words(a["xin"], (t * MOE_HIDDEN + q0) // 2, pwords, CM_DEV)
        if const_expr(c["xq_pre"]):
            # its MX FP8 blocks (32 columns = 8 lanes a block; a wave's 4 blocks' scales one word): ``stage_xn``'s
            vals = [x for w in pwords for x in bf2_f32(w)]
            amax = abs(vals[0])
            for k in range_constexpr(1, 4):
                amax = fx.max(amax, abs(vals[k]))
            amax = butterfly(amax, (1, 2, 4), fx.max)
            e8, inv = mx8_scale(amax)
            base = t * (XQW + XSW)
            bo.buffer_store(fp8_word(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv), rsrc(c["xinq"]), base + q0 // 4, cache_modifier=CM_DEV)  # fmt: skip
            sw = butterfly(e8 << (8 * ((lane // 8) % 4)), (8, 16), _bor)
            if lane == 0:
                bo.buffer_store(sw, rsrc(c["xinq"]), base + XQW + q0 // 128, cache_modifier=CM_DEV)
    stamp(c, 20)  # (front) the part's expert-input columns stored
    if part == 0:
        stage_route(c, t, route_flag)  # (wave 0; its closing barrier: every wave)
    release_stores()
    lds_barrier()
    if tid == 0:
        put(xcf, (t * A_PARTS_MAX + part) * FLAG_STRIDE, fx.Int32(1))
    if part == 0:
        poll_flags(c, [(xcf, t * A_PARTS_MAX * FLAG_STRIDE, A_PARTS, FLAG_STRIDE)])
        release_stores()
        if tid == 0:
            put(xf, t * FLAG_STRIDE, fx.Int32(1))  # the token's expert input: every part's columns out
        stamp(c, 21)  # (front) the token's xin flag (part 0)
    return v, rstd


@flyc.jit
def stage_front_res(c, t, part, v, rstd):
    """(FOLD_FRONT) ``stage_a_part_res`` with the token's rstd known (``stage_front``): the post norm, the stream
    updated in place, the next K1's first half (deferred K1), the (token, part) flag."""
    S, tid = c["S"], c["tid"]
    put, resflag = c["put"], c["resflag"]
    a = c["args"]
    A_PARTS = a_parts(S)
    PAIRS = A_PAIRS_MAX // A_PARTS
    NC = 2 * PAIRS
    e0 = part * (HIDDEN // A_PARTS) + tid * NC
    al = ld_f32(a["alpha"], e0, NC)
    be = ld_f32(a["beta"], e0, NC)
    st = ld_f32(a["res"], t * HIDDEN + e0, NC, CM_DEV)
    if const_expr(c["defer_k1"]):
        npw1 = ld_bf(a["npw"], e0, NC)
        al2 = ld_f32(a["alpha2"], e0, NC)
    n = [bf16_round(v[k] * rstd) for k in range(NC)]
    new = [al[k] * st[k] + be[k] * n[k] for k in range(NC)]
    st_f32(a["res"], t * HIDDEN + e0, new, CM_DEV)
    if const_expr(c["defer_k1"]):
        c1w = [bf16_pair(npw1[2 * k] * al2[2 * k] * new[2 * k], npw1[2 * k + 1] * al2[2 * k + 1] * new[2 * k + 1]).bitcast(fx.Int32) for k in range(PAIRS)]  # fmt: skip
        st_words(c["c1"], (t * HIDDEN + e0) // 2, c1w, CM_DEV)
    release_stores()
    lds_barrier()
    if tid == 0:
        put(resflag, (t * A_PARTS + part) * FLAG_STRIDE, fx.Int32(1))  # the stream's part (and c1) is out


@flyc.jit
def run_k2_fold(c, route_flag, xin_flag, o_flag, QL):
    """``run_k2`` with K2Build.fold: on every CTA the stream terms (``stage_fold_pre``; the ring's first tiles are
    Ps's, then the o tasks', then Pa's), the og rows, the o tasks, the og terms (``stage_fold_og``); then the boundary
    parts (the all-reduce sum, the norm sums, the stream's update) and the route / xn tasks. No router / pooler
    passes, no pred task. The boundary updates the stream in place only once its token's xn task is done: that task
    read every CTA's Ps, each pushed after the CTA's stream loads (``stage_fold_pre``), so no CTA reads the stream
    after the update (without a K3 in the launch, the flag is K2's own ``xinflag``)."""
    assert not K2_XND, "K2_XND: the unfolded K2 only"
    S, bid = c["S"], c["bid"]
    A_PARTS = a_parts(S)
    AP = ap0(S)
    R0 = route0(S)
    xf = xin_flag if const_expr(xin_flag is not None) else c["xinflag"]
    assert XN0 + S <= R0 and R0 + S <= AP, (S, R0, AP)  # (the xn CTAs are not the boundary CTAs that wait for them)
    if const_expr(FOLD_FRONT):
        F0 = front0(S)
        assert F0 % P_PARTS == 0 and F0 + A_PARTS * S <= BLOCKS and (not FOLD_PSE or F0 >= PSE0 + BLOCKS // 2 or F0 + A_PARTS * S <= PSE0), (F0, S)
    tasks, odescs = o_descs(c)
    ps_d, pa_d = fold_descs(c)
    if const_expr(FOLD_PSE):
        pse = (bid >= PSE0) & (bid < PSE0 + BLOCKS // 2)
        if const_expr(FOLD_PA2):
            assert FOLD_PALATE and FOLD_FRONT, "FOLD_PA2: FOLD_PALATE + FOLD_FRONT builds"
            # (a stream-term CTA's two Pa tiles; clamped elsewhere: never issued there)
            j0p = fx.min(fx.max(2 * (bid - PSE0), fx.Int32(0)), fx.Int32(MOE_HIDDEN // ROWS - 2))
            pa2 = [(c["args"]["fold_w"] + fx.Int64(j * (ROWS * Q_K * 2) + kh * K_PER_PART * 2), Q_K * 2) for j in (j0p, j0p + 1) for kh in range(O_KH)]  # fmt: skip
            descs = odescs
        else:
            descs = odescs + pa_d
        it_o = 0
        held = [fx.Float32(0.0) for _ in range(2 * 4 * cdiv(S * (ROWS // 4), THREADS // c["W"]) + 2)]
        if pse:
            # (before the og rows: these CTAs are idle in a sliding layer's attention)
            if const_expr(FOLD_PSDEFER):
                held = stage_fold_ps2(c, odescs if const_expr(FOLD_EARLY) else None, hold=True)
            else:
                stage_fold_ps2(c, odescs if const_expr(FOLD_EARLY) else None)
        skip = pse.select(fx.Int32(1), fx.Int32(0)) if const_expr(FOLD_EARLY) else None
        if const_expr(FOLD_PALATE):
            # (FOLD_CR_EARLY) Pa's tiles (and A_r's row, the plain fold's order) with the o tasks', before the og wait
            stage_fold_head(c, descs, skip, pa=FOLD_CR_EARLY)
            if const_expr(FOLD_PA2):
                if pse:
                    for it in range_constexpr(O_KH):  # Pa tile j0's pieces, behind the o tiles (slots O_KH O_PER_CTA ..)
                        ring_copy(c, O_KH * O_PER_CTA + it, pa2[it])
                    rocdl.sched_barrier(0)
            stamp(c, 42)  # (fold, trace) the og wait starts
            ogb = stage_og_rows(c, o_flag, QL, pse.select(fx.Int32(0), fx.Int32(1)) if const_expr(FOLD_PSE_NOHINT) else None, FOLD_PSE_PLAIN)  # fmt: skip
            if const_expr(FOLD_CR_EARLY):
                pass  # (issued at the head)
            elif const_expr(not FOLD_PA2):
                stage_fold_pa(c, descs)
        elif const_expr(FOLD_OGF):
            assert not OGREG, "OGREG: not with FOLD_OGF (the og rows inside a dynamic branch)"
            ogb = None
            if (bid < ATT_LO) | (bid >= ATT_HI):
                stage_og_rows(c, o_flag, QL)
                stage_fold_head(c, descs, skip)
            else:
                stage_fold_head(c, descs, skip)
                stage_og_rows(c, o_flag, QL)
        else:
            stage_fold_head(c, descs, skip)
            ogb = stage_og_rows(c, o_flag, QL)
    else:
        descs = ps_d + odescs + pa_d
        it_o = O_KH
        stage_fold_pre(c, descs)  # (its loads, Ps's tiles, the pushes, then the ring's later copies)
        ogb = stage_og_rows(c, o_flag, QL)  # (OGREG: the o tasks' and Pa's B operands; else None, B from ``xs``)
    stamp(c, 1)  # the og rows staged
    ch = o_chunk(S)
    for k0 in range_constexpr(0, O_PER_CTA, ch):
        stage_o(c, tasks, descs, k0, min(ch, O_PER_CTA - k0), k0 // ch, it0=it_o, xbs=ogb)
        if const_expr(k0 // ch < 2):
            stamp(c, 16 + k0 // ch)  # o round k0 / ch done
    stamp(c, 2)  # the o tasks done
    if const_expr(FOLD_PSE and FOLD_PSDEFER):
        if pse:
            fold_ps_push(c, held)
    boundary = (bid >= AP) & (bid < AP + A_PARTS * S)
    if const_expr(FOLD_FRONT):
        if const_expr(FOLD_PA2):
            if pse:
                stage_fold_og2(c, odescs + pa2, ogb)
        else:
            stage_fold_og(c, descs, it_o + O_KH * O_PER_CTA, ogb)
        stamp(c, 14)  # (fold) the og terms pushed
        if const_expr(front_single(S)):  # (FRONT_DIES 1) die 0's blocks by JOIN's die map
            # (names apart from the other branch's: the scf.if rewriter takes a name assigned earlier as yielded)
            dd, kk = front_die_pos(bid)
            front1, ft1, fp1 = front_of(dd, kk, S)
            if front1:
                vf1, rf1 = stage_front(c, ft1, fp1, xf, route_flag)
                poll_flags(c, [(xf, ft1 * FLAG_STRIDE, 1)])  # the token's routing and expert input out
                stage_front_res(c, ft1, fp1, vf1, rf1)
        else:
            front = (bid >= F0) & (bid < F0 + A_PARTS * S)
            if front:
                ft = (bid - F0) % S
                fp = (bid - F0) // S
                vf, rf = stage_front(c, ft, fp, xf, route_flag)
                poll_flags(c, [(xf, ft * FLAG_STRIDE, 1)])  # the token's routing and expert input out: no CTA reads the stream
                stage_front_res(c, ft, fp, vf, rf)
        stamp(c, 6)  # the boundary's stream update done (front CTAs)
        stamp(c, 7)  # end
        return
    if const_expr(FOLD_BFIRST):
        v = [fx.Float32(0.0) for _ in range(2 * (A_PAIRS_MAX // A_PARTS))]
        if boundary:
            v = stage_a_part(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS)
        stamp(c, 3)  # the boundary part done (boundary CTAs)
        stage_fold_og(c, descs, it_o + O_KH * O_PER_CTA, ogb)
        stamp(c, 14)  # (fold) the og terms pushed
        if boundary:
            poll_flags(c, [(xf, ((bid - AP) // A_PARTS) * FLAG_STRIDE, 1)])  # the token's xn task done
            stage_a_part_res(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS, v)
    else:
        stage_fold_og(c, descs, it_o + O_KH * O_PER_CTA, ogb)
        stamp(c, 14)  # (fold) the og terms pushed
        if boundary:
            vb = stage_a_part(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS)
            stamp(c, 3)  # the boundary part done (boundary CTAs)
            poll_flags(c, [(xf, ((bid - AP) // A_PARTS) * FLAG_STRIDE, 1)])  # the token's xn task done
            stage_a_part_res(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS, vb)
    stamp(c, 6)  # the boundary's stream update done (boundary CTAs)
    if (bid >= R0) & (bid < R0 + S):
        stage_route(c, bid - R0, route_flag)
    if (bid >= XN0) & (bid < XN0 + S):
        stage_xn(c, bid - XN0, xf)
    stamp(c, 7)  # end


@flyc.jit
def run_k2(c, route_flag=None, xin_flag=None, o_flag=None, QL=8):
    """K2's stages on this CTA. ``route_flag`` / ``xin_flag`` (mailbox regions):
    in a launch that goes on to the experts, the route and xn tasks raise a token's
    flag once its routing / expert input is out. ``o_flag``: the attention ran
    earlier in this launch, a flag a (request of ``QL`` rows, KV head, row tile)
    once its o rows are out."""
    S, bid = c["S"], c["bid"]
    A_PARTS = a_parts(S)
    AP = ap0(S)
    OC = o_ctas(S)
    R0 = route0(S)
    # (B1: LayerBuild.cut) "pre": the o stages only (og join, o GEMV, push), the launch's last stage; "post": the rest
    # (from the o all-reduce's receive on), the next launch's first. "all": both in order
    part = c.get("k2_part", "all")
    assert part in ("all", "pre", "post"), part
    assert part == "all" or not (c["fold"] or O_TILE), "B1's K2 split: the unfolded boundary, stage_o_all"
    if const_expr(part != "post"):
        stamp(c, 0)
    if const_expr(c["fold"]):
        # (O_SENT with the fold: FOLD_FRONT only. The front parts are the o words' only readers (``o_poll``: re-armed
        # as read); their release before the xcf flag orders the re-arm ahead of everything a peer's next push to
        # the word waits on (this rank's xin -> K3 -> fin -> the peer's next attention). The og terms ride their own
        # sentinel regions (k2p_s / k2s_s). Bitwise: the same bf16 values.)
        assert not O_SENT or FOLD_FRONT, "O_SENT with the fold: FOLD_FRONT only (the unfolded boundary's tagged polls)"
        run_k2_fold(c, route_flag, xin_flag, o_flag, QL)
        return
    if const_expr(fused8(c) and part == "all"):
        bear_issue(c)  # (a boundary CTA's pooler tiles, ahead of its o tasks)
    if const_expr(part != "post"):
        if const_expr(O_TILE):
            assert not a_split(S)
            stage_o_tile(c, o_flag, QL)
        elif const_expr(a_split(S)):
            if bid < OC:
                stage_o_all(c, o_flag, QL)
        else:
            stage_o_all(c, o_flag, QL)
        stamp(c, 2)  # the o tasks done
    if const_expr(part == "pre"):
        return
    boundary = (bid >= AP) & (bid < AP + A_PARTS * S)
    NC = 2 * (A_PAIRS_MAX // A_PARTS)
    split = bsplit(c)  # (FANOUT "split") the boundary on waves WAVES / 2 .., two threads' columns a thread
    v = [fx.Float32(0.0) for _ in range(2 * NC if split else NC)]
    if boundary:
        if const_expr(split):
            v = stage_a_part_split(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS)
        else:
            v = stage_a_part(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS)
    stamp(c, 3)  # the boundary part done (boundary CTAs)
    if const_expr(c.get("bfree", False)):
        # K2Build.bfree: the boundary CTAs have no router / pooler job (``pool_skip``): straight to pred
        if (bid < AP) | (bid >= AP + A_PARTS * S):
            run_passes(c)
    else:
        run_passes(c)
    if const_expr(c["pshard"] and PRED_FIRST):
        if boundary:
            stage_pred(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS, A_PARTS)
        stamp(c, 14)  # the pred task done (boundary CTAs)
    if boundary:
        if const_expr(split):
            stage_a_part_res_split(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS, v)
        else:
            stage_a_part_res(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS, v)
    stamp(c, 6)  # the boundary's stream update done (boundary CTAs)
    if const_expr(c["pshard"] and not PRED_FIRST):
        if boundary:
            stage_pred(c, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS, A_PARTS)
        stamp(c, 14)  # the pred task done (boundary CTAs)
    if (bid >= R0) & (bid < R0 + S):
        stage_route(c, bid - R0, route_flag)
    if (bid >= XN0) & (bid < XN0 + S):
        stage_xn(c, bid - XN0, xin_flag)
    if const_expr(K2_XND):
        # (K2_XND) the second copy of token t's xn on block xnd_block(S, t): the other die
        XB, XM = xnd_base(S), xnd_span(S)
        t2 = (bid - XB + (XM - 4)) & (XM - 1)
        if (bid >= XB) & (bid < XB + XM) & (t2 < S):
            stage_xn(c, t2, xin_flag)
    stamp(c, 7)  # end
