# SPDX-License-Identifier: Apache-2.0
"""D-MLP: one DFlash2 draft layer's MLP half as one launch, for S = ``tokens`` rows
(a block of 8 consecutive rows a request), on a rank of a TP group::

    res' = bf16(res + attn_out)                     (the fused add of the post norm)
    h    = RMSNorm(res') w_post                      (eps 1e-5, bf16)
    delta = h W_kp^T                                 (2048: side x tap x group)
    hc   = conv0(h): (base[0][tap] + delta[token, 0, tap, g]) . h[token - tap] in the block
    g, u = hc W_gu^T (3584 gate rows, 3584 up rows a rank), a = silu(g) u (bf16)
    d    = a W_down^T                                (this rank's partial, 8192)
    d    = sum over the ranks (bf16 pairs through the peer regions, rank order)
    out  = conv1(d) with side 1's coefficients        (bf16)

gfx1250 plan (every CTA, ``BLOCKS`` of them): the hidden splits into ``K_PARTS`` K
parts of ``K_PART`` channels, ``RGS = BLOCKS / K_PARTS`` CTAs a K part. S0 the norm
statistics (the K parts' sums of squares through the mailbox) and the coefficient
GEMV (the part's row tiles split in ``RGS`` contiguous ranges; fp32 partials a K
part); S1 the coefficients' reduce (a contiguous row range a CTA); S2 conv0 on this
K part and the gate / up GEMV (K part x row range, fp32 partials); S3 the reduce +
silu (a range of dim pairs a CTA, bf16 pairs); S4 the down GEMV over the whole K of
the CTA's column block (``col_block``: whole convolution groups) against every
token's activations staged in LDS; S5 the push to every rank, the ranks' sum, conv1
and the output.

The GEMVs (``gemv``) stream each wave's weight rows into its own LDS ring by async
copies (16 rows x 128 K a unit, a row's 256 B contiguous, chunk-swizzled), then
read the WMMA A operand from LDS; a lane's B operand (16 tokens a tile) is read from
the stage's LDS rows. Every fp32 partial is summed in a fixed order (wave order,
K-part order, rank order) and rounded where the gfx950 kernels round.
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    fresh,
    hw_exp2,
    hw_rsq,
    lane_gather,
    peer_bases,
    rsrc,
    sum_partials,
    uniform,
    uniform64,
    wmma_bf16,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import POLL_MAX, Addr, Mailbox, preg, shift, sreg
from sgl_amd_mono.muse_spark import (
    TP,  # a build's TP degree unless its key names another (``tp``)
)
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx1250.config import LOG2E, MAX_TOKENS
from sgl_amd_mono.muse_spark.gfx1250.device import (
    TRACE_LAYERS,
    TRACE_SLOTS,
    acquire_loads,
    PF_LINE,
    async_copy16,
    hw_rotation,
    l2_prefetch,
    l2_prefetch_plain_gvs,
    lds_addr,
    lds_load16,
    poll_flags,
    release_stores,
    stamp,
    step_tag,
    wait_lds_dma,
    wstamp,
)
from sgl_amd_mono.muse_spark.gfx1250.die import rank_up

BRIDGE = compat.install()
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

# the draft's s_sleep between re-polls (``Mailbox`` gaps; ``device``'s are the target's): of the words other
# GPUs push (PEER_GAP) and of this GPU's flags (DEV_GAP), from an npes 4 sweep of D-draft at 8 and 16 rows
# (a device gap under 16: slower, the flags every CTA polls)
# SGLANG_AMD_MONO_DRAFT_PEER_GAP / _DRAFT_DEV_GAP override them (read at import, not in a key: a cache dir an arm)
PEER_GAP = int(os.environ.get("SGLANG_AMD_MONO_DRAFT_PEER_GAP", "8"))
DEV_GAP = int(os.environ.get("SGLANG_AMD_MONO_DRAFT_DEV_GAP", "16"))
# SGLANG_AMD_MONO_DRAFT_IPF_KB=<kb> (default 0: off): D-draft's waits prefetch the next kb KB of code into the I$ before
# their first poll, as the merged layer's do (`device.IPF` with PFEN: MODE.SCALAR_PREFETCH_EN set at entry, every
# window checked against the kernel's end). D-draft's layer loop is ~100 KB of code, past the I$: every layer fetches
# it again. SGLANG_AMD_MONO_DRAFT_NOVOPD=1: D-draft compiled without VOPD pairing (`device.NOVOPD`). Both bitwise.
DRAFT_IPF_KB = int(os.environ.get("SGLANG_AMD_MONO_DRAFT_IPF_KB", "0"))
assert DRAFT_IPF_KB % 4 == 0 and 0 <= DRAFT_IPF_KB <= 32, DRAFT_IPF_KB
DRAFT_NOVOPD = os.environ.get("SGLANG_AMD_MONO_DRAFT_NOVOPD", "0") == "1"

# ---------------------------------------------------------------- the draft's shapes (a rank of a TP group)
TP_SIZES = (4, 8)  # the TP degrees the draft kernels build for
INTER = 28672  # the draft's intermediate width (whole)
H = 8192  # hidden
I = INTER // TP  # intermediate a rank at TP (3584 at TP 8; ``inter(tp)`` at another)
GU_ROWS = 2 * I  # the merged gate (first) and up rows
GROUP = 16  # channels a convolution group
GROUPS = H // GROUP  # 512
TAPS = 2
SIDES = 2
COEF_ROWS = (
    SIDES * TAPS * GROUPS
)  # 2048: the kernel projection's rows, (side, tap, group)
BLOCK = 8  # rows a request: the convolution shifts within it
EPS = 1e-5
ROWS = 16  # a WMMA tile's rows
TILE = 16  # tokens a WMMA B operand holds
K_STEP = 32  # the bf16 WMMA's K
ACC = 8  # fp32 accumulator elements a lane of a WMMA tile
K_PARTS = 16  # K parts of the hidden (the norm / conv0 / K-part GEMVs)
K_PART = H // K_PARTS  # 512
RGS = BLOCKS // K_PARTS  # CTAs a K part
CL = K_PART // 8  # channel lanes of a K part: eight channels each
TPP = THREADS // CL  # tokens a pass of the channel lanes
XPAD = 8  # bf16 elements past a token's LDS row (bank spread, 16 B aligned rows)
XP = K_PART + XPAD  # a K part's token row pitch in LDS
MAXG = -(-GROUPS // BLOCKS)  # convolution groups a CTA's column block holds at most
MAXC = MAXG * GROUP  # columns of a column block at most
# the GEMV ring: a wave's unit is ROWS weight rows x KC of K (256 B a row), RING units in LDS
KC = 128
UNIT_BYTES = ROWS * KC * 2
UNIT_CHUNKS = KC * 2 // 16  # 16 B chunks a unit row: 16
COPIES = ROWS * UNIT_CHUNKS // WAVE  # async copies a unit: a 16 B chunk a lane each
RING = 2
RING_DEFAULT = RING
# GL2 prefetches of a stage's next GEMV before its waits: off (they cost more L2 traffic than they hide)
L2PF = False
RING_BYTES = WAVES * RING * UNIT_BYTES
# each GEMV's first ring units issued into the LDS before the waits in front of it (``gemv_head``)
PRE = True
# D-MLP's ring depth where its LDS has room (the K-part down stages a part's activations only): the gate / up
# and down GEMVs keep MLP_RING units a wave in flight (``mlp_ring``)
MLP_RING = 4
# SGLANG_AMD_MONO_MUSE_MLPC=1 (lane DR2 C ring "k8m", default 0 = off): D-MLP's weight stream runs on across its
# GEMVs: the gate / up head goes out with the coefficients' at the stage start (into the ring slots the coefficient
# GEMV leaves free) and into its slots as it frees them, the down head into the gate / up GEMV's last slots as it
# frees them (``gemv``'s ``chain``). Bitwise vs knob off: the same copies and the same arithmetic, earlier.
MLPC = os.environ.get("SGLANG_AMD_MONO_MUSE_MLPC", "0") == "1"
# from this many rows the down GEMV's head goes out after the act stage, not before it: the act's polls
# (gate / up partials of every row) would queue behind the CTA's head copies; below it the head hides the waits
DOWN_HEAD_LATE_ROWS = 8
# the norms' K-part sums of squares in SS_COPIES copies, CTA b polling copy b % SS_COPIES: a line's
# pollers BLOCKS / SS_COPIES CTAs (every CTA polling one line queues its device-scope loads there)
SS_COPIES = 16
RED_FLOATS = (
    4096  # a K-split GEMV round's partial tiles (WAVES tiles x 256 x token tiles <= 16)
)
# the TP groups from this many ranks sum a layer's partials in two hops, a reduce-scatter (a
# column block's owner rank sums it) and an all-gather; a smaller group in one: each rank
# pushes its partial rows to every rank, which sums them all in rank order (the same
# arithmetic as the owner's, the fabric bytes x npes / 2). Above TP 8, the largest group served:
# TP 8 over two nodes sums in one hop too (its hand-off is the latency, not the bytes)
RS_NPES = 16
# the TP groups from this many ranks shard the kernel projections (a rank computes its share
# and pushes it to every rank: a cross-rank hand-off before conv0); a smaller group computes
# every row on every rank (the weights are replicated)
COEF_SHARD_NPES = 8
# SGLANG_AMD_MONO_MUSE_FDR_C1 (lane FDR "C1", default 0 = off): the kernel projections whole on every rank at TP 8
# (no shard, no push / poll before conv0; the TP 4 form). 1 (C1w): the whole GEMV's own K split (``gemv_wk`` of 8
# tiles a CTA: 2 waves a K part), a reduction-order change vs the TP 8 shard. 2 (C1p): whole rows, the K split pinned
# to the TP 8 shard's (``coef_wk``: 4 waves a K part), so each row's sum is the shard's, bitwise.
FDR_C1 = int(os.environ.get("SGLANG_AMD_MONO_MUSE_FDR_C1", "0"))
assert FDR_C1 in (0, 1, 2), FDR_C1
if FDR_C1:
    COEF_SHARD_NPES = 16
# SGLANG_AMD_MONO_MUSE_S1SHARD (lane DR2 "s1", default 0 = off): side 1 of the kernel projections (D-pre's and
# D-MLP's: conv1's deltas, read only at the end of the half) sharded in a group of fewer than COEF_SHARD_NPES ranks.
# 1 (2 <= npes < COEF_SHARD_NPES; elsewhere off): a rank computes side 0 whole (conv0's, on the path) and side 1's
# rows S1_ROW0 + rank S1_ROWS / npes .. only, pushes those to every rank's ``own`` coefficient region (D-MLP ``dmc``,
# D-pre ``dpc``: the TP 8 shard's regions), and conv1 polls side 1 there (``coef_shard_s1``; bitwise, see there).
# 2 = EMU: PERF-ONLY SIZING ARM, WRONG OUTPUTS, never in a digest or check gate; npes 1 only: rank 0's rows of a
# 4-rank shard (side 0 + 256), no push, and conv1 reads side 1 with plain loads (the rows no rank computed: stale).
S1SHARD = int(os.environ.get("SGLANG_AMD_MONO_MUSE_S1SHARD", "0"))
assert S1SHARD in (0, 1, 2), S1SHARD
S1_ROW0 = 1 * TAPS * GROUPS  # 1024: side 1's first coefficient row
S1_ROWS = COEF_ROWS - S1_ROW0
S1_EMU_NPES = 4  # the group EMU sizes rank 0's share for
# up to this many rows the TP sum's push goes out from the CTA's idle waves, a wave to one rank (16 B, four columns
# a store), where the polling threads leave W waves idle (K3's ``fin_push_idle``): a wave's loads wait for the
# acknowledgements of the cross-GPU stores it issued before them, so a thread that pushed to every rank in turn saw
# the ranks' partials late; the polling threads issue no cross-GPU store and the barriers of the sum wait for LDS
# only. Above it every thread pushes its pair to the ranks in turn (the idle waves' 16 B stores leave later there)
PUSH_IDLE_ROWS = 8
# the down GEMV's K parts: a CTA takes one part's K (whole KC units) of H / (BLOCKS / KD) rows, so it stages
# 1 / KD of the activations (every CTA staging all of them reads KD x the bytes, device scope); its fp32 partial
# rows go to ``dpart`` and the TP sum's CTA adds its column block's KD partials in part order. 1: each CTA the
# whole K of its column block (``down_kparts``: where the intermediate does not split so)
DOWN_KPARTS = 8
# SGLANG_AMD_MONO_MUSE_D8MLP (FDR "D8 MLP", default 0 = off): at D8_ROWS rows on TP D8_TP shapes (any
# other width or TP builds as without it) D-MLP runs ``run_dmlp_d8``, die = shard for the gate / up, the act and the
# down GEMV. The front (the norm, the coefficient GEMV) takes K part v % K_PARTS on CTA v = (bid + c) & 255 with
# bits 2 and 4 swapped (c: ``hw_rotation``), so each K part has CTAs on both base dies; CTA v < 2 K_PARTS (one a K
# part a die) runs conv0 and publishes its hc slice (8 KB, ``dm_hc``) and a flag (``dm_hcf``).
# TP 8 (I 3584): today's down GEMV is whole-K a CTA with D8_WK = 7 wave groups of D8_KW K, its fp32 partials summed
# in group order from 0 (``gemv``). Die 0 takes groups 0 .. D8_G0 - 1 (dims 0 .. 2047), die 1 the rest (2048 ..
# 3583), and each die's CTAs own the act dims of its groups: D8_DIMS[die] dims at die rank r (``d8_dims``), their
# gate and up rows over the whole K (wave w: K part w, 16 steps from 0, at the WMMA row slot dim % 16, as today's
# gate / up CTA of K part w with its wk 1), the 16 waves' partials summed in part order from 0 and the act as
# ``stage_act``: the same bits at the same ``act`` pairs, every act a down CTA reads made on its own die. A CTA and
# its twin bid ^ 4 (the other die, the same die rank) both compute their die's groups of both column blocks
# (``d8_down``); die 0 sums its groups in order (s = p0 + .. + p3), die 1 keeps p4, p5, p6, and over a twin hop
# (``dm_twin``) each column block's owner gets the other half: ((s + p4) + p5) + p6, today's order and bits.
D8MLP = os.environ.get("SGLANG_AMD_MONO_MUSE_D8MLP", "0") == "1"


# SGLANG_AMD_MONO_MUSE_FDR_CP (FDR "CP", default 0 = off): where a rank's coefficient rows are all its own
# (``coef_shard`` without peers) and no plain ``coef_out`` tensor is asked for, the readers of the coefficients poll
# the K parts' partials (``cpart``) and sum them in part order from part 0 (``cp_sum``: ``stage_coef_reduce``'s
# arithmetic, the same bits): conv0 side 0, conv1 side 1. One hand-off fewer before conv0 (no reduce stage, no
# ``coef`` region read).
FDR_CP = os.environ.get("SGLANG_AMD_MONO_MUSE_FDR_CP", "0") == "1"
# SGLANG_AMD_MONO_MUSE_FDR_CTS (FDR, default 0 = off; D8MLP + FDR_CP, rows <= 8): the consumer-side TP sum. D-MLP's
# norm does not wait for D-post's attn_out flags: each CTA sums the ranks' pushed pairs of its own K part's 512 columns
# from the D-post box (``sum_partials``, rank order) and applies conv1 over the part's groups as the column owners do
# (``cts_kpart``: the same function a pair), so the owner -> consumer hop is gone and the bits are today's.
FDR_CTS = os.environ.get("SGLANG_AMD_MONO_MUSE_FDR_CTS", "0") == "1"
KG = K_PART // GROUP  # convolution groups a K part (32)

# SGLANG_AMD_MONO_MUSE_DRH_BAR (DRH "D2", default 0 = off): the draft's workgroup barriers that only hand LDS
# over (or end a stage whose LDS the next stage reuses) wait for this wave's LDS operations only (``lds_barrier``).
# ``gpu.barrier`` lowers to s_wait_storecnt (+ dscnt) + s_barrier on gfx1250 (ISA of the served ddraft), so every
# wave waited there for its global stores to be acknowledged: pushes, tagged puts, flag stores (a cross-node round
# trip after a TP-sum push). Kept as ``gpu.barrier``: every barrier that orders global stores before a flag
# (``release_stores`` + barrier + put), the norm's r_out stores before its tagged ss puts (``stage_norm``), the final
# norm and D-FC. The swapped barriers guard LDS only; the data other CTAs read is tagged (data as flag) or flagged
# with its own release, so the bits do not change.
# DRH_BAR=2 adds D2b: after a TP sum in the idle-push form (``tp_sum_conv1``: waves WAVES - W .. only push, the sum and
# conv1's ``out`` stores are in the waves before them), the release before the CTA's flag waits in the storing waves
# only; the pushing waves (their pushes are tagged words their readers poll) do not wait for their cross-node acks.
DRH_BAR = int(os.environ.get("SGLANG_AMD_MONO_MUSE_DRH_BAR", "0"))
assert DRH_BAR in (0, 1, 2), DRH_BAR


def knob_key() -> tuple:
    """The import-time knobs above that are set (``FDR_C1``, ``D8MLP``, ``FDR_CP``), as JIT cache key pairs to append
    to ``key_tuple``'s: none at their defaults, so the default keys are unchanged, and a cache shared between arms
    serves each arm its own kernels."""
    kv = (("fdr_c1", FDR_C1), ("d8mlp", int(D8MLP)), ("fdr_cp", int(FDR_CP)), ("fdr_cts", int(FDR_CTS)), ("drh_bar", DRH_BAR), ("drh_ring3", int(DRH_RING3)), ("drh_pf1", int(DRH_PF1)), ("drh_actf", DRH_ACTF), ("drh_ctsp", int(DRH_CTSP)), ("dfr", DFR), ("dl0t", int(DL0T)))
    return tuple((k, v) for k, v in kv if v)


def dfr_warm_slices(c, widx, n_idle: int):
    """(``DFR`` bit 1) slice ``widx`` of ``n_idle`` of the D-MLP gate / up rows (2 I x H bf16) and coefficient rows
    (COEF_ROWS x H) as SCOPE_SE line prefetches, a line a thread an instruction (lanes past the slice or the matrix
    repeat its last line). ``c``: the MLP context (``w_gu``, ``w_kp``, ``I``, ``tid``)."""
    tid = c["tid"]
    for w, rows in ((c["w_gu"], 2 * c["I"]), (c["w_kp"], COEF_ROWS)):
        lines = rows * H * 2 // PF_LINE
        per = -(-lines // n_idle)
        wb = uniform64(fx.Int64(w))  # (SGPRs: the saddr form)
        first = widx * per
        for p in range_constexpr(-(-per // THREADS)):
            li = fx.min(tid + p * THREADS, fx.Int32(per - 1))
            gl = fx.min(first + li, fx.Int32(lines - 1))  # (< 2^32 / PF_LINE lines: the offset fits 32 bits)
            l2_prefetch_plain_gvs(wb, gl * PF_LINE)


@flyc.jit
def dfr_warm(c, busy_lo: int, busy_hi: int, merge_lo: int):
    """(``DFR`` bit 1) D-attn's prefetch hook: on a CTA outside the attention window's busy CTAs (tasks ``busy_lo`` ..
    ``busy_hi`` - 1, level-2 merges ``merge_lo`` ..), its slice of the D-MLP weights (``dfr_warm_slices``)."""
    bid = c["bid"]
    n_idle = BLOCKS - (busy_hi - busy_lo) - (BLOCKS - merge_lo)
    idle = (bid < busy_lo) | ((bid >= busy_hi) & (bid < merge_lo))
    widx = (bid < busy_lo).select(bid, bid - (busy_hi - busy_lo))
    if idle:
        dfr_warm_slices(c, widx, n_idle)


def cp_on(c: dict) -> bool:
    """(``FDR_CP``) whether this context's coefficient readers poll the K parts' partials (a Python bool)."""
    return bool(c.get("cp")) and c.get("coef_out") is None


def cp_sum(c, cpart, t, row, nf=None):
    """(``FDR_CP``) this rank's coefficient (token ``t``, ``row``): the K parts' partials in ``cpart`` polled in one
    batch, summed in part order from part 0 as ``stage_coef_reduce`` sums them. ``nf`` (``DFR`` N: the producing
    stage's 1 / rms of each token, ``stage_norm_h``'s uniform list): the sum times the token's."""
    got = c["poll"]([(cpart, (kp * MAX_TOKENS + t) * COEF_ROWS + row, 1) for kp in range(K_PARTS)], K_PARTS)
    v = got[0][0].bitcast(fx.Float32)
    for kp in range(1, K_PARTS):
        v = v + got[kp][0].bitcast(fx.Float32)
    if nf is not None:
        v = v * nf_pick(nf, t)
    return v


def dfr_m5_flag(kp, die):
    """(``DFR`` bit 32 probe) the flag index of the first column-block owner of K part ``kp`` (bids kp RGS ..) on die
    ``die`` (the die of bid b: ((b + rot) & (BLOCKS - 1)) >> 2 & 1, ``d8_roles``'s)."""
    rot = hw_rotation()
    base = kp * RGS
    f = base
    for k in range(7, -1, -1):
        f = ((((base + k + rot) & (BLOCKS - 1)) >> 2) & 1 == die).select(base + k, f)
    return f


def nf_pick(nf, t):
    """(``DFR`` N) token ``t``'s entry of the uniform list ``nf`` (``t`` traced)."""
    v = nf[0]
    for k in range(1, len(nf)):
        v = (t == k).select(nf[k], v)
    return v


def dfr_n_on(S: int, tp: int) -> bool:
    """(``DFR`` N) whether a build of S rows at TP tp takes the deferred norm (Python: build-time)."""
    return DFR_N and d8_on(S, tp) and FDR_CP and not FDR_CTS and not DRH_CTSP


def eh_on(S: int, tp: int) -> bool:
    """(``DFR`` EH) whether a D-draft build of S rows at TP tp issues its coefficient heads in the preceding TP sum's
    wait (Python: build-time). The stage launches built alone never do (their callers pass no hook)."""
    return DFR_EH and d8_on(S, tp) and FDR_CP and not FDR_CTS and not DRH_CTSP and not DRH_PF1 and not S1SHARD and not MLPC


def eh_lds_min(S: int, tp: int) -> int:
    """(``DFR`` EH) the LDS byte past which D-post keeps the fields it reads after its TP sum's pushes (dbuf, cf1):
    the end of D-MLP's GEMV ring, where D-post's sum lands D-MLP's coefficient units."""
    return WAVES * mlp_ring(S, tp) * UNIT_BYTES


@flyc.jit
def eh_issue(c, cc, bid, w_kp, live=None):
    """(``DFR`` EH) ``coef_head`` of the coefficient stage context ``cc`` (its ring, its ring depth, its tile split)
    for CTA index ``bid`` and weights ``w_kp``, issued on this CTA's waves < EH_WAVES for themselves and for wave +
    EH_WAVES (where ``live``, a traced flag, holds; None: always). ``c``: the calling stage's context (its lanes)."""
    on = c["wave"] < EH_WAVES
    if const_expr(live is not None):
        on = on & live
    if on:
        # (a loop, not unrolled: the layer loop's body is past the I$, so each copy of the head's code costs its
        # neighbours' fetch [M npes-1 trace: the unrolled form's attention chunk compute +0.9 us/layer])
        for k in range(WAVES // EH_WAVES):
            hc = dict(cc)
            hc.update(lane=c["lane"], wave=c["wave"] + k * EH_WAVES)
            coef_head(hc, bid, w_kp)


@flyc.jit
def eh_head_if(c, bid, w_kp, live):
    """(``DFR`` EH) ``coef_head`` as without the knob (every wave its own units, the GEMV's waits count them) where
    ``live`` (a traced flag) holds: D-pre's first layer, whose front no TP sum precedes."""
    if live:
        coef_head(c, bid, w_kp)


def eh_mlp(c, cm):
    """(``DFR`` EH) D-post's hook after its TP sum's pushes: D-MLP's coefficient head (``cm``: D-MLP's context; the
    D8 front's CTA index ``d8_roles``' v, as ``run_dmlp_d8`` takes it)."""
    v = d8_roles(c)[0]
    eh_issue(c, cm, v, cm["w_kp"])


def eh_pre(c, cp, w_next, live):
    """(``DFR`` EH) D-MLP's hook after its TP sum's pushes: the next layer's D-pre coefficient head (``cp``: this
    layer's D-pre context, the same ring and split; ``w_next``: a thunk of the next layer's W_kp address, loaded
    here; ``live``: a next layer exists)."""
    eh_issue(c, cp, c["bid"], w_next(), live)

D8_ROWS = 8  # the width D8 builds for (S = 8: a token a thread's hc chunk, 512 of them)
D8_TP = 8
# SGLANG_AMD_MONO_MUSE_DRH_RING3 (DRH, default 0 = off): D-MLP's GEMV rings at TP 8 three units a wave
# (``mlp_ring``: 2 today, 4 does not fit) and D8's gate / up ring three (the hc parts then end at exactly LDS_BYTES).
# One more unit in flight a wave: the streams' in-flight bytes a CU go 128 -> 192 KB (gate / up at 73 % of the HBM
# floor, down at 78 % [M]). Only when copies issue changes; every unit is consumed in the same order: bitwise.
DRH_RING3 = os.environ.get("SGLANG_AMD_MONO_MUSE_DRH_RING3", "0") == "1"
# SGLANG_AMD_MONO_MUSE_DRH_PF1 (DRH, default 0 = off): poll first, copies after ([M]
# poll-first 4.32 -> 1.44 us at a target level). D-pre's and D-MLP's coefficient-GEMV ring head goes out after the x-in
# flag poll instead of before it: a gfx1250 poll queues behind the wave's own async copies (16 a wave here, ~1.7 us to
# land), while the K part's 16 producers' flags are in ~0.5-1 us after this CTA's own previous stage. The head stays in
# flight over the norm's ss round. Not with FDR_CTS at D-MLP (its x-in is the cross-node pair poll, which covers the head).
# Only the issue point moves: bitwise.
DRH_PF1 = os.environ.get("SGLANG_AMD_MONO_MUSE_DRH_PF1", "0") == "1"
D8_RING = 3 if DRH_RING3 else 2  # the gate / up ring a wave (units; = the D-MLP ring at TP 8): the hc parts take the LDS past it
D8_WK = 7  # the TP 8 down GEMV's K groups (``gemv_wk(MAXG, 3584)``)
D8_KW = 512  # a group's K
D8_G0 = 4  # groups on die 0 (dims 0 .. D8_G0 D8_KW - 1); die 1 the other D8_WK - D8_G0
D8_DIMS = (16, 12)  # act dims a CTA on die 0 / 1: its groups' K / (BLOCKS / 2)
D8_HC = D8_ROWS * K_PART * 2  # a K part's hc slice (bytes)
D8_HC_LDS = WAVES * D8_RING * UNIT_BYTES  # the hc parts' LDS offset (wave w's part at + w D8_HC)
D8_FLAG = 16  # pairs between two hc flags (a 128 B line a flag)
D8_TW = 2 * ROWS  # rows of a column block (MAXG groups of 16) in a twin message
# SGLANG_AMD_MONO_MUSE_DRH_ACTF (DRH, default 0 = off; D8MLP only): the act hand-off (gate / up owners ->
# their die's down CTAs) as values + one flag a producer CTA ([M npes 1: flags + coarse reads beat
# device-scope tagged pairs, -28.5 us/launch for two such hand-offs]) instead of tagged pairs. A producer (die d, die rank
# r) stores its nd dims of every token as bf16 pairs in slot [layer][d][r][token][16 dims] (a 256 B block: its own two
# lines, so no line mixes values of two flags), waits for every store (release_stores), a barrier, then its flag (a line
# each, the layer's tag). A down CTA polls its die's 128 flags (one a thread), then reads the values: 1 = device-scope
# loads (no cache maintenance), 2 = plain loads after one ``global_inv scope:SCOPE_DEV`` a CTA (the KB acquire_cta form).
# Each layer has its own slot (no address is read twice in a launch). The same values in the same LDS rows: bitwise.
DRH_ACTF = int(os.environ.get("SGLANG_AMD_MONO_MUSE_DRH_ACTF", "0"))
assert DRH_ACTF in (0, 1, 2), DRH_ACTF
ACTF_RANKS = 128  # producers a die (die ranks)
ACTF_ROW = 32  # bytes a (producer, token) row: 16 bf16 dims (die 1 fills 12)
ACTF_SLOT = 2 * ACTF_RANKS * 8 * ACTF_ROW  # a layer's values [die][rank][token][16 dims] at 8 rows: 64 KB
ACTF_SLOTS = 5  # a slot a draft layer (draft_layer.LAYERS)
ACTF_VBYTES = ACTF_SLOTS * ACTF_SLOT
ACTF_FL = 16  # pairs between two flags (a 128 B line a flag)
# SGLANG_AMD_MONO_MUSE_DRH_CTSP (DRH, default 0 = off; needs FDR_CP, D8MLP, the one-hop TP sum): FDR_CTS at
# the D-pre front. In layers 1-4 D-pre does not wait for the previous layer's out flags: each CTA sums its K part's columns
# from the previous D-MLP's box (the ranks' pushed pairs, rank order, ``sum_partials``) and applies that D-MLP's conv1 (its
# side-1 coefficient partials, ``cp_sum``, and the previous layer's base taps) as the column owners do (``cts_kpart``), into
# the LDS rows the norm reads. Its polls take the previous layer's tag. The owners still store out (the final norm reads it).
# The same function a pair as the owners': bitwise.
DRH_CTSP = os.environ.get("SGLANG_AMD_MONO_MUSE_DRH_CTSP", "0") == "1"
# SGLANG_AMD_MONO_MUSE_DFR ("DFR", the draft fused-level rewrite; bitmask, default 0 = off).
# Bit 1 (W): in a rows-8 TP-8 launch the CTAs that are idle in the attention window
# (not D-attn's task CTAs nor its level-2 merge CTAs: draft_layer passes their static ranges) warm the layer's D-MLP
# gate / up and coefficient weights in the memory-side cache from D-attn's prefetch hook (``dfr_warm``): SCOPE_SE line
# prefetches in the served saddr form, one contiguous slice of each matrix a CTA. Loads only: the bits are unchanged.
DFR = int(os.environ.get("SGLANG_AMD_MONO_MUSE_DFR", "0"))
# SGLANG_AMD_MONO_MUSE_DL0T=1 (bitwise): the draft block is [bonus, MASK x 7], so the draft kernel's layer-0 front
# depends only on the bonus id; the kernel fills a per-token table and later steps read it (``draft_attn_half``).
DL0T = os.environ.get("SGLANG_AMD_MONO_MUSE_DL0T", "0") == "1"
assert 0 <= DFR < 256, DFR
# Bit 8 (N, draft-numerics class #1, approved 12-25): in the D8 shapes (rows 8, TP 8, FDR_CP, no FDR_CTS / DRH_CTSP)
# the coefficient GEMV of D-pre and D-MLP runs on u = bf16(sum w) (the fp32 sum res + x times the norm weight, no
# 1 / rms) right after the K part's rows are in, before the sums of squares are polled (``stage_norm_u``); the norm
# then finishes (``stage_norm_h``: h exactly as ``stage_norm``'s) and every coefficient reader scales the K parts'
# summed partials by the token's 1 / rms (``cp_sum`` with ``nf``). The ss round leaves the coefficient path; hc, the
# GEMVs and everything after a coefficient are the same arithmetic. Only the coefficients' rounding point moves.
DFR_N = bool(DFR & 8)
# Bit 32 (M5 bound probe, TIMING ONLY, WRONG OUTPUTS: never in a digest or check gate, npes 1 only): at the D-MLP and
# D-pre x-in hand-offs a front CTA polls ONE producer flag of its K part on its own die (``dfr_m5_flag``) instead of
# the K part's RGS column-block owners on both dies, then reads the rows as usual (half may be stale). The Δ bounds
# what any die-local form of these two hand-offs can save. Refused at import unless the bench harness says so
# (DRAFT_TIMING_PROBE=1), and at build unless npes == 1: no served, kit or E2E path can take it.
DFR_M5 = bool(DFR & 32)
# Bit 2 (P-hc, bitwise: issue order only): a D8 hc owner issues its gate / up ring head after its hc parts' polls and
# copies, not between its publish and its polls (its polls queued behind ~1.4 us of head copies [M]).
# Bit 64 (P-act, bitwise: issue order only): the D8 down GEMV's head goes out after the act rows' poll, not before.
# Bit 4 (SSP, bitwise): the norm's sums of squares go out from every CTA of the K part (CTA j: copy j; each computed
# the same sums from the same rows) instead of all SS_COPIES copies from the part's first CTA, which also stores res'
# (skew read-out [M]: the 16 publishers reached their put 0.3-0.55 us after the part's other CTAs).
DFR_SSP = bool(DFR & 4)
DFR_PHC = bool(DFR & 2)
DFR_PACT = bool(DFR & 64)
# Bit 128 (EH, bitwise: issue time and LDS placement only; 12-26): in D-draft's D8 shapes the two
# coefficient GEMVs' heads (a CTA's whole share, 2 units a wave) go out in the PRECEDING TP sum's wait, after its
# pushes: D-MLP's in D-post's sum, the next layer's D-pre in D-MLP's sum (layers 0 .. LAYERS - 2; layer 0's D-pre
# keeps its head at its start). Today each front issues its head right before its x-in poll, so the poll and the
# front's first stores wait for ~128 KB of the CU's own copy issue, HBM-throttled when all CTAs issue at once
# [M npes-1 per-CTA stamps: late-head consumers see the flag 2.2-2.5 us after their K part's last producer, early-head
# ones 1.3-1.7]; the TP sum's wait is a remote round (>= 2 us, HBM idle on the CU). Waves < EH_WAVES issue the units
# of waves w and w + EH_WAVES (the idle-push form's pushing waves never issue: their loads would wait for their
# cross-GPU stores' acks); the front waits for them (``wait_lds_dma(0)``) before its norm's barriers. The units land
# in the slots the front's ``gemv`` reads them from (the same ring, slot and swizzle), so the GEMV's bits are today's;
# D-post's dbuf / cf1 move past D-MLP's ring (``eh_lds_min``) so the copies land on no live LDS.
DFR_EH = bool(DFR & 128)
EH_WAVES = 8  # the issuing waves (each its own units and those of wave + EH_WAVES)
assert not DFR_M5 or os.environ.get("DRAFT_TIMING_PROBE") == "1", (
    "SGLANG_AMD_MONO_MUSE_DFR bit 32 is a timing-only probe with wrong outputs: set DRAFT_TIMING_PROBE=1 (bench harness only)"
)
assert D8_DIMS[0] * (BLOCKS // 2) == D8_G0 * D8_KW and D8_DIMS[1] * (BLOCKS // 2) == (D8_WK - D8_G0) * D8_KW
assert K_PARTS * K_PART == H and BLOCKS % K_PARTS == 0 and GROUPS % K_PARTS == 0
assert THREADS % CL == 0 and UNIT_CHUNKS == 16 and COPIES * WAVE == ROWS * UNIT_CHUNKS
# a K part's columns are exactly the column blocks of its RGS CTAs (``col_block``)
assert (
    all((kp * (GROUPS // K_PARTS) * BLOCKS) % GROUPS == 0 for kp in range(K_PARTS))
    and (GROUPS // K_PARTS) * BLOCKS // GROUPS == RGS
)


def inter(tp: int) -> int:
    """The intermediate width a rank of a TP ``tp`` group holds."""
    assert tp in TP_SIZES, tp
    return INTER // tp


def down_kparts(tp: int = TP) -> int:
    """The down GEMV's K parts at TP ``tp`` (``DOWN_KPARTS``, or 1 where the
    intermediate is no whole number of KC units a part)."""
    kd = DOWN_KPARTS
    ok = kd > 1 and inter(tp) % (kd * KC) == 0 and BLOCKS % kd == 0
    return (
        kd if ok and (H // ROWS) % (BLOCKS // kd) == 0 and GROUPS % BLOCKS == 0 else 1
    )


def d8_on(tokens: int, tp: int = TP) -> bool:
    """Whether a D-MLP of ``tokens`` rows at TP ``tp`` runs ``run_dmlp_d8`` (``D8MLP``)."""
    return (
        D8MLP and not MLPC and tokens == D8_ROWS and tp == D8_TP and down_kparts(tp) == 1
        and down_chunks(tokens, tp) == 1 and inter(tp) == D8_WK * D8_KW and gemv_wk(MAXG, inter(tp)) == D8_WK
        and BLOCKS == 256 and WAVES == K_PARTS and WAVE == 32 and GROUPS == 2 * BLOCKS and MAXG == 2
        and mlp_ring(tokens, tp) == D8_RING and D8_HC_LDS + K_PARTS * D8_HC <= LDS_BYTES
        and WAVES // D8_G0 >= 2 * MAXG and WAVES // (D8_WK - D8_G0) >= 2 * MAXG
    )  # fmt: skip


def token_tiles(s: int) -> int:
    return -(-s // TILE)


def span(i, n: int, parts: int):
    """Range i of ``n`` items split in ``parts`` contiguous ranges: (first, count)."""
    lo = i * n // parts
    return lo, (i + 1) * n // parts - lo


def col_block(bid):
    """CTA ``bid``'s column block of the hidden (the down / o GEMV rows, the TP sum and
    conv1): whole convolution groups, (first group, groups)."""
    return span(bid, GROUPS, BLOCKS)


def _wk(max_tiles: int, klen: int, wk=None) -> int:
    """``gemv_wk``, or a pinned ``wk`` (``coef_wk``): K ranges of whole KC units, WAVES / wk tile strides."""
    if wk is None:
        return gemv_wk(max_tiles, klen)
    assert klen % (wk * KC) == 0 and WAVES // wk >= 1, (klen, wk)
    return wk


def gemv_wk(max_tiles: int, klen: int) -> int:
    """The waves a GEMV splits its K over: the most (up to 8) that still give each of a
    CTA's row tiles its own waves, so that a CTA of few tiles keeps its waves streaming
    distinct weights (the WAVES - WT WK waves past them, if any, load the last tile
    again and are not summed)."""
    for wk in range(8, 1, -1):
        if klen % (wk * KC) == 0 and WAVES // wk >= max_tiles:
            return wk
    return 1


def dm_scratch_layout(tp: int = TP) -> dict:
    """D-MLP's scratch regions (pairs), sized for MAX_TOKENS: the K parts' sums of
    squares, the coefficient partials and sums, the gate / up partials, the
    activations (bf16 pairs), the trace."""
    i = inter(tp)
    regions = [
        ("dm_ss", SS_COPIES * K_PARTS * MAX_TOKENS),
        ("dm_cpart", K_PARTS * MAX_TOKENS * COEF_ROWS),
        ("dm_coef", MAX_TOKENS * COEF_ROWS),
        ("dm_gpart", K_PARTS * MAX_TOKENS * 2 * i),
        ("dm_act", MAX_TOKENS * i // 2),
        ("dm_dpart", DOWN_KPARTS * MAX_TOKENS * H),
        ("dm_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS),
    ]
    if D8MLP and tp == D8_TP:
        # (``D8MLP``, past the others: their offsets as without it) the owners' hc slices [die][K part] (raw bf16, no
        # tags: ordered by the flags) and their flags (a line each)
        regions += [("dm_hc", 2 * K_PARTS * D8_HC // 8), ("dm_hcf", 2 * K_PARTS * D8_FLAG)]
        # the twin messages: receiver CTA b's [3][D8_ROWS][D8_TW] fp32 values (die 0 sends one, die 1 three)
        regions += [("dm_twin", BLOCKS * 3 * D8_ROWS * D8_TW)]
    return pair_layout(regions, align=256)


def dm_sym_layout(npes: int) -> dict:
    """A rank's peer-symmetric regions: ``dm`` [source rank][token][H / 2] bf16 pairs,
    ``dmc`` the coefficients [token][COEF_ROWS] (each rank pushes its rows), ``dmo``
    out [token][H / 2] bf16 pairs (each column block's owner pushes it)."""
    return pair_layout(
        [
            ("dm", npes * MAX_TOKENS * H // 2),
            ("dmc", MAX_TOKENS * COEF_ROWS),
            ("dmo", MAX_TOKENS * H // 2),
        ],
        align=256,
    )


def owner_of(c: dict, bid):
    """The rank that sums CTA ``bid``'s column block of a TP sum (``BLOCKS / W`` blocks a
    rank), and whether it is this one."""
    owner = bid // (BLOCKS // c["W"])
    return owner, c["rank"] == owner


def rank_region(regions, rank):
    """``regions[rank]`` (one a rank) for a traced ``rank``."""
    v = regions[0].value
    for pe in range(1, len(regions)):
        v = (rank == pe).select(regions[pe].value, v)
    return Addr(regions[0].region, regions[0].space, v)


def coef_shard(c: dict, npes: int, rank, own=None, peers=None) -> dict:
    """``c`` with its coefficient GEMV's share: with ``peers`` (the ranks'
    ``own``-like regions) this rank computes rows ``COEF_ROWS / npes`` rank .. of
    the kernel projection and pushes them to every rank (the weights are
    replicated); ``own`` is polled. Else the rows are all its own, in ``c["coef"]``
    (scratch): a group of fewer than ``COEF_SHARD_NPES`` ranks."""
    rows = COEF_ROWS // npes if peers is not None else COEF_ROWS
    assert rows % ROWS == 0
    c.update(c_rows=rows, c_tiles=rows // ROWS)
    if peers is None:
        c.update(coef_row0=0, coef_puts=[c["coef"]])
        if FDR_CP:
            c["cp"] = True  # (``cp_on``: unless a plain ``coef_out`` is asked for)
        if FDR_C1 == 2 and c["tp"] == 8:
            # (C1p) the TP 8 shard's K split: its CTAs' row tiles, 8 ranks' share
            c["coef_wk"] = gemv_wk(-(-(COEF_ROWS // 8) // ROWS // RGS), K_PART)
    else:
        c.update(coef_row0=rank * rows, coef=own, coef_puts=peers)
    return c


def s1_mode(npes: int) -> int:
    """The ``S1SHARD`` mode a launch of ``npes`` ranks builds: 0 off, 1 the side 1 shard, 2 EMU (npes 1 only)."""
    if S1SHARD == 2:
        assert npes == 1, "S1SHARD=2 (EMU) is the npes 1 perf-only sizing arm (WRONG OUTPUTS)"
        return 2
    return 1 if S1SHARD == 1 and 2 <= npes < COEF_SHARD_NPES else 0


def coef_shard_s1(c: dict, npes: int, rank, own=None, peers=None) -> dict:
    """(``S1SHARD``) ``c`` with its coefficient GEMV's share in a group of fewer than ``COEF_SHARD_NPES`` ranks:
    side 0 whole (rows 0 .. S1_ROW0, conv0's: to ``c["coef"]`` as without the knob) and side 1's rows S1_ROW0 +
    rank sh .. + sh (sh = S1_ROWS / npes), pushed to every rank's ``own`` region (``peers``; the reduce's masked
    puts, ``stage_coef_reduce_s1``); conv1 polls side 1 in ``own`` (``c["coef1"]``). The GEMV and the reduce run
    over S1_ROW0 + sh "virtual" rows: v < S1_ROW0 is row v, else row v + rank sh (``s1_row`` / ``coef_tmap``: whole
    16-row tiles). EMU (no ``peers``, npes 1): rank 0's rows of an ``S1_EMU_NPES`` shard, contiguous (no map), no
    push (``stage_coef_reduce`` as without the knob), ``s1_emu``: conv1 reads ``c["coef"]`` with plain loads.

    Bitwise vs the knob off (b): a row's value depends only on its own arithmetic, and the row count does not
    change it. The GEMV (``stage_coef``): CTA bid takes K part bid % K_PARTS and a contiguous range of the row
    tiles, 8 a CTA in b (128 tiles / RGS 16) and 5 here at TP 4 (80 / 16); ``gemv_wk`` gives WK = 2 for both (16
    waves / 2 >= 8 and >= 5; WK = 4 would need <= 4 tiles), asserted below. So in both, wave pair wt takes one
    tile (one round, MAXW = 1) and its two waves the K part's halves (wave wk: K 256 wk .. + 256, units j = 0, 1 of
    128, each four WMMA K steps in order into an accumulator from 0), the halves summed 0 + half 0 + half 1 through
    ``red``. The same A tile (the shard is whole tiles: a row keeps its tile and its place in it), the same B
    operand (h of the K part), the same steps in the same order: b's fp32 partial [kp][token][row]. Which CTA and
    wave pair take a tile, and the waves past a CTA's tiles (they load its last tile again, unpublished, as in
    every ``gemv``), do not enter a value. The reduce: the K_PARTS partials of a (row, token) summed in part order
    0 .. 15 whichever CTA takes the row: b's value; side 0 is put to ``c["coef"]`` as b puts it, side 1 is pushed as
    its 32-bit word next to the tag (``put``: the bits as they are) and polled back as that word, so conv0 and conv1
    consume b's fp32 values."""
    emu = peers is None
    assert emu == (npes == 1), (npes, emu)
    sh = S1_ROWS // (S1_EMU_NPES if emu else npes)
    assert sh % ROWS == 0 and S1_ROWS % sh == 0, (npes, sh)
    rows = S1_ROW0 + sh
    wk = gemv_wk(-(-COEF_ROWS // ROWS // RGS), K_PART)
    assert gemv_wk(-(-rows // ROWS // RGS), K_PART) == wk, "S1SHARD: the shard's GEMV must keep b's K split"
    c.update(c_rows=rows, c_tiles=rows // ROWS, coef_row0=0, coef_puts=[c["coef"]])
    if emu:
        c["s1_emu"] = True
    else:
        toff = rank * (sh // ROWS)  # the shard's tile offset past side 0 (traced)
        c.update(s1_toff=toff, s1_off=toff * ROWS, coef1=own, s1_peers=peers, put_live=c["put"].__self__.put_live)
    return c


def s1_row(r, off):
    """(``S1SHARD``) virtual coefficient row ``r``'s row (``off``: the shard's row offset past side 0; None: ``r``)."""
    if off is None:
        return r
    return r + (r >= S1_ROW0).select(off, fx.Int32(0))


def coef_tmap(c):
    """(``S1SHARD``) the coefficient GEMV's virtual -> real row tile map, or None (the tiles as they are)."""
    toff = c.get("s1_toff")
    if toff is None:
        return None
    return lambda t: t + (t >= S1_ROW0 // ROWS).select(toff, fx.Int32(0))


def dm_sym_bytes(npes: int) -> int:
    from sgl_amd_mono.muse_spark.gfx1250.layout import scratch_bytes

    return scratch_bytes(dm_sym_layout(npes))


LDS_BYTES = 320 * 1024  # a gfx1250 workgroup's LDS
DRAFT_ROWS = 16  # the most rows a draft step takes (``draft.DRAFT_WIDTHS``)


def act_cols(tp: int, chunks: int) -> int:
    """A token's LDS row of the activations the down GEMV stages (a K part's, or a
    chunk's of the whole K), with its pad."""
    return inter(tp) // max(down_kparts(tp), chunks) + XPAD


def _xa_cols(tp: int, chunks: int) -> int:
    return max(act_cols(tp, chunks), 2 * XP)  # (h and hc in the same rows first)


def _lds_bytes(S: int, tp: int, chunks: int, ring: int = RING) -> int:
    return WAVES * ring * UNIT_BYTES + RED_FLOATS * 4 + S * _xa_cols(tp, chunks) * 2 + (S * K_PARTS + 2 * S + S + S * MAXC + S * TAPS * MAXG) * 4 + 8 * 16  # fmt: skip


def mlp_ring(tokens: int, tp: int = TP) -> int:
    """D-MLP's GEMV ring depth: ``MLP_RING`` where its LDS has room, else ``RING``."""
    ch = down_chunks(tokens, tp)
    if _lds_bytes(tokens, tp, ch, MLP_RING) <= LDS_BYTES:
        return MLP_RING
    if DRH_RING3 and _lds_bytes(tokens, tp, ch, 3) <= LDS_BYTES:
        return 3
    return RING


def down_chunks(tokens: int, tp: int = TP) -> int:
    """The K chunks the down GEMV stages the activations in (LDS rows of a chunk's K
    each): one, or two where a draft step's whole K does not fit beside the ring
    (TP 4 at 16 rows, whole K a CTA)."""
    if (
        down_kparts(tp) > 1
        or _lds_bytes(tokens, tp, 1) <= LDS_BYTES
        or tokens > DRAFT_ROWS
    ):
        return 1
    return 2


def dm_lds(tokens: int, tp: int = TP):
    S = tokens
    XI = _xa_cols(tp, down_chunks(S, tp))  # a token's LDS row: h and hc, later a
    RB = WAVES * mlp_ring(S, tp) * UNIT_BYTES
    if d8_on(S, tp):
        # (``D8MLP``) today's fields and a pad to D8_HC_LDS + K_PARTS D8_HC: in the gate / up phase the waves'
        # rings take the first D8_HC_LDS bytes and the hc parts the rest (over red, xa, the small fields and the
        # pad, none live then)
        KCF = S * TAPS * KG if FDR_CTS else 0  # (``FDR_CTS``) side 1's deltas of the K part's groups
        used = RB + RED_FLOATS * 4 + S * XI * 2 + (S * K_PARTS + 2 * S + S + S * MAXC + S * TAPS * MAXG + KCF) * 4
        PAD = max(16, (D8_HC_LDS + K_PARTS * D8_HC - used + 15) // 16 * 16)
        assert used % 16 == 0 and S * XI * 2 % 16 == 0 and D8_HC_LDS <= RB and used + PAD <= LDS_BYTES, (used, PAD)

        if FDR_CTS:

            @fx.struct
            class LdsD8C:
                ring: fx.Array[fx.Int32, RB // 4, 16]
                red: fx.Array[fx.Float32, RED_FLOATS, 16]
                xa: fx.Array[fx.BFloat16, S * XI, 16]
                ssl: fx.Array[fx.Float32, S * K_PARTS, 16]
                ssw: fx.Array[fx.Float32, S * 2, 16]
                nf: fx.Array[fx.Float32, S, 16]
                dbuf: fx.Array[fx.Float32, S * MAXC, 16]
                cf1: fx.Array[fx.Float32, S * TAPS * MAXG, 16]
                kcf1: fx.Array[fx.Float32, KCF, 16]
                d8pad: fx.Array[fx.Int32, PAD // 4, 16]

            return LdsD8C

        @fx.struct
        class LdsD8:
            ring: fx.Array[fx.Int32, RB // 4, 16]
            red: fx.Array[fx.Float32, RED_FLOATS, 16]
            xa: fx.Array[fx.BFloat16, S * XI, 16]
            ssl: fx.Array[fx.Float32, S * K_PARTS, 16]
            ssw: fx.Array[fx.Float32, S * 2, 16]
            nf: fx.Array[fx.Float32, S, 16]
            dbuf: fx.Array[fx.Float32, S * MAXC, 16]
            cf1: fx.Array[fx.Float32, S * TAPS * MAXG, 16]
            d8pad: fx.Array[fx.Int32, PAD // 4, 16]

        return LdsD8

    @fx.struct
    class Lds:
        ring: fx.Array[fx.Int32, RB // 4, 16]  # the GEMVs' weight rings
        red: fx.Array[fx.Float32, RED_FLOATS, 16]  # a K-split GEMV round's partials
        xa: fx.Array[fx.BFloat16, S * XI, 16]  # h (then hc at hc_off), later a
        ssl: fx.Array[fx.Float32, S * K_PARTS, 16]  # the K parts' sums of squares
        ssw: fx.Array[fx.Float32, S * 2, 16]  # a token's two waves' sums of squares
        nf: fx.Array[fx.Float32, S, 16]  # 1 / rms a token
        dbuf: fx.Array[fx.Float32, S * MAXC, 16]  # the CTA's column block of d
        cf1: fx.Array[fx.Float32, S * TAPS * MAXG, 16]  # side 1 deltas of its groups

    return Lds


def dm_lds_bytes(tokens: int, tp: int = TP) -> int:
    if d8_on(tokens, tp):  # (``D8MLP``: ``dm_lds``'s padded struct)
        used = _lds_bytes(tokens, tp, down_chunks(tokens, tp), mlp_ring(tokens, tp)) - 8 * 16
        return used + max(16, (D8_HC_LDS + K_PARTS * D8_HC - used + 15) // 16 * 16)
    return _lds_bytes(tokens, tp, down_chunks(tokens, tp), mlp_ring(tokens, tp))


# ---------------------------------------------------------------- shared pieces
def frag_a(buf, lane, kc):
    """The WMMA A operand of step ``kc`` from a ring unit (byte address ``buf``): row
    l % 16, K 16 (l / 16) .. + 16 of the step (two chunks, swizzled by the row)."""
    rr = lane % 16
    h = lane // 16
    a = lds_load16(buf + rr * (KC * 2) + (((kc * 4 + 2 * h) ^ rr) * 16))
    b = lds_load16(buf + rr * (KC * 2) + (((kc * 4 + 2 * h + 1) ^ rr) * 16))
    return fx.Vector.from_elements(
        [a[i] for i in range(4)] + [b[i] for i in range(4)], fx.Int32
    ).bitcast(fx.BFloat16)


def lds_rows_b(c, base, pitch):
    """B operands from LDS bf16 token rows (``pitch`` elements a row): ``xb_of(tt, k)``
    is token 16 tt + l % 16 (clamped to S - 1), K k + 16 (l / 16) .. + 16."""
    S, lane = c["S"], c["lane"]
    V8B = fx.Vector.make_type(8, fx.BFloat16)

    def xb_of(tt, k):
        tok = fx.min(tt * TILE + lane % 16, S - 1)
        p = base + (tok * pitch + k + 16 * (lane // 16))
        lo = fx.Vector(fx.ptr_load(p, result_type=V8B))
        hi = fx.Vector(fx.ptr_load(p + 8, result_type=V8B))
        return lo.shuffle(hi, list(range(16)))

    return xb_of


def _gemv_units(c, w, width: int, k0, klen: int, tile_lo, n_tiles, max_tiles: int, slot0: int = 0, tmap=None, wk=None):
    """A ``gemv``'s weight stream on this wave: (WK, WT, its units (round i, K step
    j), ``issue(u)``: unit u's async copies into its ring slot (u + ``slot0``) % RING,
    the ring depth). ``tmap`` (``S1SHARD``): a tile index -> the row tile it loads."""
    lane, wave = c["lane"], c["wave"]
    RING = c.get("ring_depth", RING_DEFAULT)
    WK = _wk(max_tiles, klen, wk)
    WT = WAVES // WK
    KW = klen // WK
    NKC = KW // KC
    MAXW = -(-max_tiles // WT)
    wk, wt = wave % WK, wave // WK
    mine = lds_addr(c["ring"]) + wave * (RING * UNIT_BYTES)
    wg = fx.Int64(w)
    last = tile_lo + fx.max(n_tiles - 1, fx.Int32(0))
    units = [(i, j) for i in range(MAXW) for j in range(NKC)]

    def issue(u):
        i, j = units[u]
        tile = fx.min(tile_lo + wt + WT * i, last)  # (a tile past the range: the last, unused)
        if tmap is not None:
            tile = tmap(tile)
        row0 = tile * ROWS
        kk = k0 + wk * KW + j * KC
        buf = mine + ((u + slot0) % RING) * UNIT_BYTES
        for q in range_constexpr(COPIES):
            row = q * (WAVE // UNIT_CHUNKS) + lane // UNIT_CHUNKS
            ch = lane % UNIT_CHUNKS
            g = (
                wg
                + (fx.Int64(row0 + row) * width + fx.Int64(kk)) * 2
                + fx.Int64(ch * 16)
            )
            async_copy16(g, buf + row * (KC * 2) + ((ch ^ row) * 16))

    return WK, WT, units, issue, RING


def gemv_head(
    c, w, width: int, k0, klen: int, tile_lo, n_tiles, max_tiles: int, n_units=None, slot0: int = 0, tmap=None,
    wk=None,
):
    """The first ring's units of the ``gemv`` of the same arguments, issued ahead (before
    a stage's waits: the async copies land meanwhile; the ring is the GEMV's from here,
    and the ``gemv`` call takes ``pre=True``). The copies are not counted by the
    compiler, so the barriers in between do not wait for them."""
    if not PRE:
        return
    _, _, units, issue, RING = _gemv_units(c, w, width, k0, klen, tile_lo, n_tiles, max_tiles, slot0, tmap, wk)  # fmt: skip
    for u in range_constexpr(min(RING, len(units)) if n_units is None else n_units):
        issue(u)
    rocdl.sched_barrier(0)


def gemv_units_of(max_tiles: int, klen: int) -> int:
    """The units a wave streams in a ``gemv`` of ``max_tiles`` row tiles over K ``klen``."""
    WK = gemv_wk(max_tiles, klen)
    return -(-max_tiles // (WAVES // WK)) * (klen // WK // KC)


@flyc.jit
def publish_lines(c, rows_at, tile, acc):
    """A wave's row tile ``tile`` of fp32 GEMV outputs (``acc``: its WMMA accumulators,
    a token tile each; lane l holds rows 8 (l / 16) .. + 8 of token l % 16) as tagged
    pairs with rows contiguous: ``rows_at(tok)`` = (region, the pair index of row 0 of
    token ``tok``). Scattered 8 B stores (two rows of 16 tokens an instruction) cost
    the gate / up GEMV ~7 us at 8 rows; here lanes swap values first (ds_bpermute) so
    that store s has lane L write token 4 s + L / 8's rows 16 tile + 2 m, + 1 (m = L %
    8) in one 16 B store: eight lanes a token's 16 rows, a whole 128 B line."""
    S, lane, put_words = c["S"], c["lane"], c["put_words"]
    m = lane % 8
    e = m % 4
    for s in range_constexpr(-(-S // 4)):
        t = 4 * s + lane // 8
        src = t % TILE + 16 * (m // 4)  # the lane holding token t's rows 2 m, 2 m + 1
        a = acc[(4 * s) // TILE]
        vals = [
            lane_gather(fx.Float32(a[r]).bitcast(fx.Int32), src) for r in range(ACC)
        ]
        lo_w, hi_w = vals[0], vals[1]
        for q in range_constexpr(1, 4):
            lo_w = (e == q).select(vals[2 * q], lo_w)
            hi_w = (e == q).select(vals[2 * q + 1], hi_w)
        region, base = rows_at(fx.min(t, S - 1))
        if const_expr(4 * s + 4 <= S):
            put_words(region, base + tile * ROWS + 2 * m, [lo_w, hi_w])
        else:
            if t < S:
                put_words(region, base + tile * ROWS + 2 * m, [lo_w, hi_w])


@flyc.jit
def gemv(
    c, w, width: int, k0, klen: int, tile_lo, n_tiles, max_tiles: int, xb_of, publish, pre=False, rows_at=None,
    slot0: int = 0, chain=None, tmap=None, wk=None, fold=None,
):  # fmt: skip
    """Rows ``16 tile_lo`` .. ``16 (tile_lo + n_tiles)`` of the row-major bf16 matrix
    ``w`` [*, width] over K ``k0`` .. ``k0 + klen`` against every token (``xb_of``:
    the B operands, K relative to ``k0``): ``publish(row, token, v)`` a fp32 value of
    every (row, token). The waves split the K in ``WK`` (``gemv_wk``) ranges and the
    row tiles in WAVES / WK strides; each wave streams its units (16 rows x KC) into
    its LDS ring, RING units ahead. With WK > 1 the K ranges' partials are summed in
    wave order through ``red``, a round of tiles at a time (two barriers a round), and
    published rows fastest (16 lanes: a token's 16 rows). ``pre``: the first ring's
    units were issued by ``gemv_head`` (and ``PRE`` is on). ``rows_at`` (WK = 1): the
    outputs go out as tagged pairs with rows contiguous instead (``publish_lines``),
    whole lines a store; ``publish`` is then the WK > 1 path's only. ``c["wt_gemv"]``:
    per-wave trace stamps (``wstamp``: 0 unit 0 landed, 1 unit RING landed, 2 the last
    unit landed, 3 done). ``slot0``: unit u's ring slot is (u + slot0) % RING. ``chain`` (``MLPC``):
    (n_pre, issue_next, n_next) of the next GEMV on this ring: its units 0 .. n_pre - 1 are in flight
    (issued after this GEMV's head, into the slots it leaves free); each slot this GEMV frees with no unit
    of its own left takes the next GEMV's following unit, up to n_next in all (the next GEMV's slot0 =
    (NU + slot0) % RING, its ``pre`` head). A unit's wait counts the next GEMV's copies issued so far. ``tmap``
    (``S1SHARD``): tile index -> the row tile its units load (``publish`` gets the tile index's rows). ``fold``
    (``D8MLP``, WK > 1): ``fold(i, at)`` in place of round i's wave-order sum and publish, between the round's two
    barriers; ``at(wtt, k, tk, rr)``: the LDS address of K range k's fp32 partial of (tile wtt of the round, token
    tk, row rr)."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    red = c["red"]
    wstamps = c.get("wt_gemv", False)
    assert tmap is None or rows_at is None, "tmap: the publish callback maps its rows"
    WK, WT, units, issue, RING = _gemv_units(c, w, width, k0, klen, tile_lo, n_tiles, max_tiles, slot0, tmap, wk)  # fmt: skip
    KW = klen // WK
    NKC = KW // KC
    TT = token_tiles(S)
    assert WK == 1 or WT * WK * TT * 256 <= RED_FLOATS
    wk, wt = wave % WK, wave // WK
    mine = lds_addr(c["ring"]) + wave * (RING * UNIT_BYTES)  # (``_gemv_units``' slots)
    NU = len(units)
    if const_expr(not (pre and PRE)):
        for u in range_constexpr(min(RING, NU)):
            issue(u)
    rocdl.sched_barrier(0)
    nxt = 0 if chain is None else chain[0]  # the next GEMV's units issued so far
    acc = []
    for u in range_constexpr(NU):
        i, j = units[u]
        issued = min(NU, u + RING)
        wait_lds_dma((issued - u - 1 + nxt) * COPIES)
        if const_expr(wstamps and u == 0):
            wstamp(c, 0)
        if const_expr(wstamps and u == RING):
            wstamp(c, 1)
        if const_expr(wstamps and u == NU - 1):
            wstamp(c, 2)
        buf = mine + ((u + slot0) % RING) * UNIT_BYTES
        if const_expr(j == 0):
            acc = [fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(TT)]
        for kc in range_constexpr(KC // K_STEP):
            f = frag_a(buf, lane, kc)
            for tt in range_constexpr(TT):
                acc[tt] = wmma_bf16(
                    f, xb_of(tt, wk * KW + j * KC + kc * K_STEP), acc[tt]
                )
        if const_expr(u + RING < NU):
            rocdl.s_wait_dscnt(
                0
            )  # this unit's reads are done before its slot's next copy
            issue(u + RING)
            rocdl.sched_barrier(0)
        if const_expr(chain is not None and u + RING >= NU and nxt < chain[2]):
            rocdl.s_wait_dscnt(0)  # (this unit's slot -> the next GEMV's unit nxt)
            chain[1](nxt)
            nxt = nxt + 1
            rocdl.sched_barrier(0)
        if const_expr(j == NKC - 1):
            t_i = wt + WT * i  # the wave's tile of round i
            if const_expr(WK == 1 and rows_at is not None):
                if t_i < n_tiles:
                    publish_lines(c, rows_at, tile_lo + t_i, acc)
            elif const_expr(WK == 1):
                if t_i < n_tiles:
                    for tt in range_constexpr(TT):
                        tok = tt * TILE + lane % 16
                        if tok < S:
                            for r in range_constexpr(ACC):
                                publish(
                                    (tile_lo + t_i) * ROWS + r + 8 * (lane // 16),
                                    tok,
                                    fx.Float32(acc[tt][r]),
                                )
            else:
                if const_expr(WT * WK < WAVES):
                    if wave < WT * WK:
                        for tt in range_constexpr(TT):
                            fx.ptr_store(acc[tt], red + (((wt * WK + wk) * TT + tt) * 256 + lane * ACC))  # fmt: skip
                else:
                    for tt in range_constexpr(TT):
                        fx.ptr_store(
                            acc[tt],
                            red + (((wt * WK + wk) * TT + tt) * 256 + lane * ACC),
                        )
                hand_barrier()
                if const_expr(fold is not None):

                    def at(wtt, k, tk, rr):
                        return red + (((wtt * WK + k) * TT + tk // TILE) * 256 + ((rr // 8) * 16 + tk % TILE) * ACC + rr % 8)  # fmt: skip

                    fold(i, at)
                else:
                    n_out = WT * ROWS * S
                    for p in range_constexpr(-(-n_out // THREADS)):
                        idx = tid + p * THREADS
                        # rows fastest: 16 lanes store a token's 128 B of pairs
                        rr = idx % ROWS
                        tk = (idx // ROWS) % S
                        wtt = idx // (S * ROWS)
                        if (idx < n_out) & (wtt + WT * i < n_tiles):
                            ln = (rr // 8) * 16 + tk % TILE
                            v = fx.Float32(0.0)
                            for k in range_constexpr(WK):
                                v = v + fx.ptr_load(
                                    red
                                    + (
                                        ((wtt * WK + k) * TT + tk // TILE) * 256
                                        + ln * ACC
                                        + rr % 8
                                    )
                                )
                            publish((tile_lo + wtt + WT * i) * ROWS + rr, tk, v)
                hand_barrier()  # ``red`` is reused by the next round
    if const_expr(wstamps):
        wstamp(c, 3)
    rocdl.s_wait_dscnt(0)
    hand_barrier()  # the B rows and the rings are free for the next stage


def gemv_prefetch(
    c, w, width: int, k0, klen: int, tile_lo, n_tiles, max_tiles: int, n_units=None, tmap=None, wk=None
):
    """GL2 prefetches of this wave's first ``n_units`` (None: all) units of the ``gemv``
    of the same arguments, a line a lane (no data back, no counter): issued before a
    stage's wait, the GEMV's first loads after it hit the L2."""
    if not L2PF:
        return
    lane, wave = c["lane"], c["wave"]
    WK = _wk(max_tiles, klen, wk)
    WT = WAVES // WK
    KW = klen // WK
    NKC = KW // KC
    MAXW = -(-max_tiles // WT)
    units = [(i, j) for i in range(MAXW) for j in range(NKC)]
    n = len(units) if n_units is None else min(n_units, len(units))
    wk, wt = wave % WK, wave // WK
    last = tile_lo + fx.max(n_tiles - 1, fx.Int32(0))
    # a unit's 16 rows x 256 B: two lines a row, lane l row l / 2
    lane_b = fx.Int64((lane // 2) * (width * 2) + (lane % 2) * 128)
    wg = fx.Int64(w)
    for u in range_constexpr(n):
        i, j = units[u]
        tile = fx.min(tile_lo + wt + WT * i, last)
        if tmap is not None:
            tile = tmap(tile)
        row0 = tile * ROWS
        kk = k0 + wk * KW + j * KC
        l2_prefetch(wg + (fx.Int64(row0) * width + fx.Int64(kk)) * 2 + lane_b)


def coef_prefetch(c, bid, w_kp, cc=None):
    """``gemv_prefetch`` of the whole of this CTA's share of ``stage_coef`` (``w_kp``
    the projection's weights; ``cc``: the coefficient stage's context, if not ``c``)."""
    cc = c if cc is None else cc
    kp, lo, n, mt = kpart_tiles(c, cc["c_tiles"], bid)
    w = fx.Int64(w_kp) + fx.Int64(cc["coef_row0"] * H * 2)
    gemv_prefetch(c, w, H, kp * K_PART, K_PART, lo, n, mt, tmap=coef_tmap(cc), wk=cc.get("coef_wk"))


def kpart_prefetch(c, bid, w, rows: int, n_units=RING):
    """``gemv_prefetch`` of the first units of this CTA's share of a K-part GEMV of
    ``rows`` rows (the gate / up, the qkv)."""
    kp, lo, n, mt = kpart_tiles(c, rows // ROWS, bid)
    gemv_prefetch(c, w, H, kp * K_PART, K_PART, lo, n, mt, n_units)


def coef_head(c, bid, w_kp):
    """``gemv_head`` of this CTA's ``stage_coef`` (``w_kp`` the projection's weights)."""
    kp, lo, n, mt = kpart_tiles(c, c["c_tiles"], bid)
    w = fx.Int64(w_kp) + fx.Int64(c["coef_row0"] * H * 2)
    gemv_head(c, w, H, kp * K_PART, K_PART, lo, n, mt, tmap=coef_tmap(c), wk=c.get("coef_wk"))


def kpart_head(c, bid, w, rows: int):
    """``gemv_head`` of this CTA's share of a K-part GEMV of ``rows`` rows (the gate /
    up, the qkv); without ``PRE`` the GL2 prefetch of its first units."""
    if not PRE:
        kpart_prefetch(c, bid, w, rows)
        return
    kp, lo, n, mt = kpart_tiles(c, rows // ROWS, bid)
    gemv_head(c, w, H, kp * K_PART, K_PART, lo, n, mt)


def down_head(c, bid):
    """``gemv_head`` of this CTA's down GEMV (its K part's, or its column block's first
    chunk); without ``PRE`` the GL2 prefetch of its first units."""
    use = gemv_head if PRE else (lambda *a: gemv_prefetch(*a, RING))
    if const_expr(c["KD"] > 1):
        kd, j = bid % c["KD"], bid // c["KD"]
        IK, tiles = c["I"] // c["KD"], H // ROWS // (BLOCKS // c["KD"])
        use(c, c["w_down"], c["I"], kd * IK, IK, j * tiles, fx.Int32(tiles), tiles)
    else:
        g_lo, n_g = col_block(bid)
        use(c, c["w_down"], c["I"], 0, c["I"] // c["DCH"], g_lo, n_g, MAXG)


def down_args(c, bid):
    """(``MLPC``) the stream arguments of this CTA's first down ``gemv`` (``down_head``'s)."""
    if c["KD"] > 1:
        kd, j = bid % c["KD"], bid // c["KD"]
        IK, tiles = c["I"] // c["KD"], H // ROWS // (BLOCKS // c["KD"])
        return (c["w_down"], c["I"], kd * IK, IK, j * tiles, fx.Int32(tiles), tiles)
    g_lo, n_g = col_block(bid)
    return (c["w_down"], c["I"], 0, c["I"] // c["DCH"], g_lo, n_g, MAXG)


def mlpc_plan(c, bid):
    """(``MLPC``) the ring's GEMV chain coef -> gate / up -> down on this CTA: per GEMV its units a
    wave and ring slot0, the gate / up units issued with the coefficients' head (n_pre), and the
    gate / up and down ``issue(u)`` into their own slots."""
    RING = c.get("ring_depth", RING_DEFAULT)
    _, _, _, mt_c = kpart_tiles(c, c["c_tiles"], bid)
    nu_c = gemv_units_of(mt_c, K_PART)
    kp_g, lo_g, n_g, mt_g = kpart_tiles(c, 2 * c["I"] // ROWS, bid)
    nu_g = gemv_units_of(mt_g, K_PART)
    s_g = nu_c % RING
    _, _, ug, issue_g, _ = _gemv_units(c, c["w_gu"], H, kp_g * K_PART, K_PART, lo_g, n_g, mt_g, s_g)
    da = down_args(c, bid)
    s_d = (nu_g + s_g) % RING
    _, _, ud, issue_d, _ = _gemv_units(c, *da, s_d)
    assert len(ug) == nu_g, (len(ug), nu_g)
    n_pre = max(0, RING - nu_c)
    n_g_head = min(RING, nu_g)
    n_d_head = min(RING, len(ud))
    # every GEMV after the first finds exactly its head (min(RING, NU) units) in flight at its start
    assert n_pre + min(nu_c, RING) >= n_g_head and min(nu_g, RING) >= n_d_head, (nu_c, nu_g, len(ud))
    return {
        "s_g": s_g, "s_d": s_d, "n_pre": min(n_pre, n_g_head), "issue_g": issue_g, "issue_d": issue_d,
        "n_g_head": n_g_head, "n_d_head": n_d_head,
    }  # fmt: skip


@flyc.jit
def poll_items(c, n, nmax: int, specs_of, use):
    """Items 0 .. n (at most ``nmax``) polled a batch a thread on every thread:
    ``specs_of(idx)`` its mailbox specs, ``use(idx, got)`` its values."""
    tid = c["tid"]
    for q in range_constexpr(-(-nmax // THREADS)):
        idx = tid + q * THREADS
        if idx < n:
            use(idx, c["poll"](specs_of(idx)))


@flyc.jit
def poll_items_split(c, n, nmax: int, specs_of, use, ways: int):
    """``poll_items`` with an item's specs split over ``ways`` adjacent lanes, each
    lane's part one poll batch (one round trip, not one a ``POLL_MAX`` specs); the
    item's first lane gathers the others' words (lane gathers: no LDS, no barrier) and
    runs ``use(idx, got)``. The specs at a position of the parts share a region and a
    width (a lane picks its part's index). Every lane of a wave calls it (a pass's
    lanes past ``n`` poll the last item again)."""
    tid, lane = c["tid"], c["lane"]
    assert WAVE % ways == 0, ways
    IPP = THREADS // ways  # items a pass
    w, slot = tid % ways, tid // ways
    specs0 = specs_of(fx.Int32(0))
    NS = len(specs0)
    per = -(-NS // ways)
    assert per <= POLL_MAX, (NS, ways)
    for q in range_constexpr(-(-nmax // IPP)):
        live = slot + q * IPP < n
        idx = fx.min(slot + q * IPP, n - 1)
        specs = specs_of(idx)
        mine = []
        for jj in range_constexpr(per):
            ks = [k for k in range(ways) if k * per + jj < NS]
            reg, at, wd = specs[ks[0] * per + jj]
            at = fx.Int32(at)
            for k in ks[1:]:
                r2, i2, w2 = specs[k * per + jj]
                assert r2 is reg and w2 == wd, (k, jj)
                at = (w == k).select(fx.Int32(i2), at)
            mine.append((reg, at, wd))
        got_mine = c["poll"](mine)
        got = []
        for i in range_constexpr(NS):
            src = lane - w + i // per  # the item's lane holding spec i
            got.append(
                [lane_gather(got_mine[i % per][e], src) for e in range(specs[i][2])]
            )
        if (w == 0) & live:
            use(idx, got)


def chan_lanes(c):
    """This thread's channel lane of a K part (eight channels) and its tokens'
    first: a pass covers TPP tokens, thread (token wave pair, lane)."""
    cl = c["tid"] % CL
    return cl, c["tid"] // CL


# ---------------------------------------------------------------- S0: the norm, the coefficient GEMV
@flyc.jit
def stage_norm(c, kp, add_first=None, nb=None, xk=None, xk_global=None):
    """res' = bf16(res + attn_out) on this K part (``add_first``: a traced flag, res'
    is x itself when set), written out by the part's first CTA, the K part's sums of
    squares published by it, every part's polled; h = RMSNorm(res + attn_out) w ->
    ``xh`` (LDS rows of XP). As SGLang's fused add + RMSNorm (aiter's), the norm reads
    the fp32 sum, not res': the bf16 rounding of a massive channel's residual moves
    every h by its share of the sum of squares and that channel's h by up to 2^-9.
    Arguments: ``c["norm"]`` = (res, x, w, res_out) addresses. ``nb`` (``D8MLP``): the
    CTA index the part's CTAs are counted by (``run_dmlp_d8``'s v), not ``bid``."""
    S, tid, bid = c["S"], c["tid"], c["bid"]
    if const_expr(nb is not None):
        bid = nb
    put, ssl, ssw, nf, xh = c["put"], c["ssl"], c["ssw"], c["nf"], c["xh"]
    a_res, a_x, a_w, a_out = c["norm"]
    cl, t0 = chan_lanes(c)
    ch = kp * K_PART + 8 * cl
    xcm, ocm = c.get("in_cm", 0), c.get("xcm", 0)
    r_res, r_x, r_out = rsrc(a_res), rsrc(a_x), rsrc(a_out)
    wv = fx.Vector(
        bo.buffer_load(rsrc(a_w), ch // 2, vec_width=4, dtype=T.i32)
    ).bitcast(fx.BFloat16)
    NP = -(-S // TPP)
    rp = []
    for j in range_constexpr(NP):
        t = fx.min(t0 + TPP * j, S - 1)
        if const_expr(xk is None):
            xv = fx.Vector(bo.buffer_load(r_x, (t * H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=xcm)).bitcast(fx.BFloat16)  # fmt: skip
        elif const_expr(xk_global is None):  # (``FDR_CTS``) the K part's x rows this CTA summed (LDS, pitch XP)
            xv = fx.Vector(fx.ptr_load(xk + (t * XP + 8 * cl), result_type=fx.Vector.make_type(8, fx.BFloat16)))
        else:  # (``DRH_CTSP``) the LDS rows, or x itself where ``xk_global`` (a traced flag: the first layer) holds
            xg = fx.Vector(bo.buffer_load(r_x, (t * H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=xcm)).bitcast(fx.BFloat16)  # fmt: skip
            xl = fx.Vector(fx.ptr_load(xk + (t * XP + 8 * cl), result_type=fx.Vector.make_type(8, fx.BFloat16)))
            xv = fx.Vector.from_elements([xk_global.select(xg[e], xl[e]) for e in range(8)], fx.BFloat16)
        rv = fx.Vector(bo.buffer_load(r_res, (t * H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=xcm)).bitcast(fx.BFloat16)  # fmt: skip
        if const_expr(add_first is None):
            s8 = [fx.Float32(rv[e]) + fx.Float32(xv[e]) for e in range(8)]
        else:
            s8 = [add_first.select(fx.Float32(xv[e]), fx.Float32(rv[e]) + fx.Float32(xv[e])) for e in range(8)]  # fmt: skip
        r8 = [bf16_round(v) for v in s8]  # res'
        ss = s8[0] * s8[0]
        for e in range_constexpr(1, 8):
            ss = ss + s8[e] * s8[e]
        ss = butterfly(ss, (1, 2, 4, 8, 16))  # a wave's 32 lanes
        live = t0 + TPP * j < S
        if live:
            if bid < K_PARTS:
                bo.buffer_store(fx.Vector.from_elements(r8, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32), r_out, (t * H + ch) // 2, cache_modifier=ocm)  # fmt: skip
            if c["lane"] == 0:
                fx.ptr_store(ss, ssw + (t * 2 + cl // WAVE))
        rp.append(s8)
    gpu.barrier()
    if const_expr(DFR_SSP and SS_COPIES == RGS):
        # (``DFR`` SSP) every CTA of the part computed the same sums: CTA j of the part puts copy j (a token a thread)
        if tid < S:
            put(
                c["ss"],
                ((bid // K_PARTS) * K_PARTS + kp) * MAX_TOKENS + tid,
                fx.ptr_load(ssw + 2 * tid) + fx.ptr_load(ssw + (2 * tid + 1)),
            )
    elif bid < K_PARTS:
        # every copy of the part's sums (a token and a copy a thread)
        for q in range_constexpr(-(-S * SS_COPIES // THREADS)):
            idx = tid + q * THREADS
            t = idx % S
            if idx < S * SS_COPIES:
                put(
                    c["ss"],
                    ((idx // S) * K_PARTS + kp) * MAX_TOKENS + t,
                    fx.ptr_load(ssw + 2 * t) + fx.ptr_load(ssw + (2 * t + 1)),
                )
    stamp(c, 12)  # the part's rows in and its sum of squares out
    # every part's sum of squares of every token (this CTA's copy)
    cp0 = (bid % SS_COPIES) * K_PARTS
    poll_items(
        c, S * K_PARTS, S * K_PARTS,
        lambda idx: [(c["ss"], (cp0 + idx % K_PARTS) * MAX_TOKENS + idx // K_PARTS, 1)],
        lambda idx, got: fx.ptr_store(got[0][0].bitcast(fx.Float32), ssl + idx),
    )  # fmt: skip
    hand_barrier()
    stamp(c, 13)  # every part's sums of squares in
    if tid < S:
        tot = fx.ptr_load(ssl + tid * K_PARTS)
        for p in range_constexpr(1, K_PARTS):
            tot = tot + fx.ptr_load(ssl + (tid * K_PARTS + p))
        fx.ptr_store(hw_rsq(tot / float(H) + EPS), nf + tid)
    hand_barrier()
    for j in range_constexpr(NP):
        t = t0 + TPP * j
        if t < S:
            f = fx.ptr_load(nf + t)
            hv = fx.Vector.from_elements(
                [rp[j][e] * f * fx.Float32(wv[e]) for e in range(8)], fx.Float32
            ).to(fx.BFloat16)
            fx.ptr_store(hv, xh + (t * XP + 8 * cl))
    hand_barrier()


@flyc.jit
def stage_norm_u(c, kp, add_first=None, nb=None):
    """(``DFR`` N) ``stage_norm``'s first half: res' out and the K part's sums of squares out as there, then
    u = bf16(sum w) (the fp32 sum res + x, the norm weight, no 1 / rms) -> ``xh``: the coefficient GEMV's B. Returns
    (the fp32 sums, w) for ``stage_norm_h``."""
    S, tid, bid = c["S"], c["tid"], c["bid"]
    if const_expr(nb is not None):
        bid = nb
    put, ssw, xh = c["put"], c["ssw"], c["xh"]
    a_res, a_x, a_w, a_out = c["norm"]
    cl, t0 = chan_lanes(c)
    ch = kp * K_PART + 8 * cl
    xcm, ocm = c.get("in_cm", 0), c.get("xcm", 0)
    r_res, r_x, r_out = rsrc(a_res), rsrc(a_x), rsrc(a_out)
    wv = fx.Vector(
        bo.buffer_load(rsrc(a_w), ch // 2, vec_width=4, dtype=T.i32)
    ).bitcast(fx.BFloat16)
    NP = -(-S // TPP)
    rp = []
    for j in range_constexpr(NP):
        t = fx.min(t0 + TPP * j, S - 1)
        xv = fx.Vector(bo.buffer_load(r_x, (t * H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=xcm)).bitcast(fx.BFloat16)  # fmt: skip
        rv = fx.Vector(bo.buffer_load(r_res, (t * H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=xcm)).bitcast(fx.BFloat16)  # fmt: skip
        if const_expr(add_first is None):
            s8 = [fx.Float32(rv[e]) + fx.Float32(xv[e]) for e in range(8)]
        else:
            s8 = [add_first.select(fx.Float32(xv[e]), fx.Float32(rv[e]) + fx.Float32(xv[e])) for e in range(8)]  # fmt: skip
        r8 = [bf16_round(v) for v in s8]  # res'
        ss = s8[0] * s8[0]
        for e in range_constexpr(1, 8):
            ss = ss + s8[e] * s8[e]
        ss = butterfly(ss, (1, 2, 4, 8, 16))  # a wave's 32 lanes
        live = t0 + TPP * j < S
        if live:
            if bid < K_PARTS:
                bo.buffer_store(fx.Vector.from_elements(r8, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32), r_out, (t * H + ch) // 2, cache_modifier=ocm)  # fmt: skip
            if c["lane"] == 0:
                fx.ptr_store(ss, ssw + (t * 2 + cl // WAVE))
        rp.append(s8)
    gpu.barrier()
    if const_expr(DFR_SSP and SS_COPIES == RGS):
        # (``DFR`` SSP) every CTA of the part computed the same sums: CTA j of the part puts copy j (a token a thread)
        if tid < S:
            put(
                c["ss"],
                ((bid // K_PARTS) * K_PARTS + kp) * MAX_TOKENS + tid,
                fx.ptr_load(ssw + 2 * tid) + fx.ptr_load(ssw + (2 * tid + 1)),
            )
    elif bid < K_PARTS:
        # every copy of the part's sums (a token and a copy a thread)
        for q in range_constexpr(-(-S * SS_COPIES // THREADS)):
            idx = tid + q * THREADS
            t = idx % S
            if idx < S * SS_COPIES:
                put(
                    c["ss"],
                    ((idx // S) * K_PARTS + kp) * MAX_TOKENS + t,
                    fx.ptr_load(ssw + 2 * t) + fx.ptr_load(ssw + (2 * t + 1)),
                )
    stamp(c, 12)  # the part's rows in and its sum of squares out
    for j in range_constexpr(NP):
        t = t0 + TPP * j
        if t < S:
            uv = fx.Vector.from_elements(
                [rp[j][e] * fx.Float32(wv[e]) for e in range(8)], fx.Float32
            ).to(fx.BFloat16)
            fx.ptr_store(uv, xh + (t * XP + 8 * cl))
    hand_barrier()
    return rp, wv


@flyc.jit
def stage_norm_h(c, kp, rp, wv, nb=None):
    """(``DFR`` N) ``stage_norm``'s second half, after the coefficient GEMV read u: every part's sums of squares
    polled, 1 / rms a token (the same sum order), h = RMSNorm(sum) w -> ``xh`` as ``stage_norm`` makes it. Returns
    the S tokens' 1 / rms as wave-uniform values (the coefficient readers' ``nf``)."""
    S, tid, bid = c["S"], c["tid"], c["bid"]
    if const_expr(nb is not None):
        bid = nb
    ssl, nf, xh = c["ssl"], c["nf"], c["xh"]
    cl, t0 = chan_lanes(c)
    NP = -(-S // TPP)
    hand_barrier()  # (the coefficient GEMV's last reads of u are done)
    cp0 = (bid % SS_COPIES) * K_PARTS
    poll_items(
        c, S * K_PARTS, S * K_PARTS,
        lambda idx: [(c["ss"], (cp0 + idx % K_PARTS) * MAX_TOKENS + idx // K_PARTS, 1)],
        lambda idx, got: fx.ptr_store(got[0][0].bitcast(fx.Float32), ssl + idx),
    )  # fmt: skip
    hand_barrier()
    stamp(c, 13)  # every part's sums of squares in
    if tid < S:
        tot = fx.ptr_load(ssl + tid * K_PARTS)
        for p in range_constexpr(1, K_PARTS):
            tot = tot + fx.ptr_load(ssl + (tid * K_PARTS + p))
        fx.ptr_store(hw_rsq(tot / float(H) + EPS), nf + tid)
    hand_barrier()
    for j in range_constexpr(NP):
        t = t0 + TPP * j
        if t < S:
            f = fx.ptr_load(nf + t)
            hv = fx.Vector.from_elements(
                [rp[j][e] * f * fx.Float32(wv[e]) for e in range(8)], fx.Float32
            ).to(fx.BFloat16)
            fx.ptr_store(hv, xh + (t * XP + 8 * cl))
    hand_barrier()
    return [fx.Int32(uniform(fx.ptr_load(nf + k).bitcast(fx.Int32))).bitcast(fx.Float32) for k in range(S)]


def kpart_tiles(c, total_tiles: int, bid):
    """This CTA's share of a K-part GEMV of ``total_tiles`` row tiles: (K part, first
    tile, tiles, the most tiles a CTA takes)."""
    kp, j = bid % K_PARTS, bid // K_PARTS
    lo, n = span(j, total_tiles, RGS)
    return kp, lo, n, -(-total_tiles // RGS)


@flyc.jit
def stage_coef(c, bid, pre=False, chain=None):
    """The coefficient GEMV task: this CTA's row tiles of this rank's W_kp rows over its
    K part against h; fp32 partials to ``cpart`` [kp][token][row] (``pre``: its head
    issued, ``coef_head``)."""
    put, cpart = c["put"], c["cpart"]
    kp, lo, n, mt = kpart_tiles(c, c["c_tiles"], bid)
    row0 = c["coef_row0"]
    off = c.get("s1_off")  # (``S1SHARD``: ``r`` is a virtual row, ``coef_shard_s1``)

    def publish(r, tk, v):
        put(cpart, (kp * MAX_TOKENS + tk) * COEF_ROWS + row0 + s1_row(r, off), v)

    gemv(c, fx.Int64(c["w_kp"]) + fx.Int64(row0 * H * 2), H, kp * K_PART, K_PART, lo, n, mt, lds_rows_b(c, c["xh"], XP), publish, pre, chain=chain, tmap=coef_tmap(c), wk=c.get("coef_wk"))  # fmt: skip


# ---------------------------------------------------------------- S1: the coefficients
@flyc.jit
def stage_coef_reduce(c, bid):
    """This CTA's range of this rank's coefficient rows for every token: the K parts'
    partials summed in part order -> every ``coef_puts`` region [token][row] (fp32)
    and, with a ``coef_out`` argument (D-pre: D-post reads it), the plain fp32
    [S, COEF_ROWS] tensor."""
    S = c["S"]
    put, cpart = c["put"], c["cpart"]
    rows = c["c_rows"]
    lo, n = span(bid, rows, BLOCKS)
    row0 = c["coef_row0"] + lo
    cout = c.get("coef_out")

    def specs_of(idx):
        j, t = idx % n, idx // n
        return [
            (cpart, (kp * MAX_TOKENS + t) * COEF_ROWS + row0 + j, 1)
            for kp in range(K_PARTS)
        ]

    def use(idx, got):
        j, t = idx % n, idx // n
        row = row0 + j
        v = got[0][0].bitcast(fx.Float32)
        for kp in range_constexpr(1, K_PARTS):
            v = v + got[kp][0].bitcast(fx.Float32)
        for dst in c["coef_puts"]:
            put(dst, t * COEF_ROWS + row, v)
        if const_expr(cout is not None):
            bo.buffer_store(v, rsrc(cout), t * COEF_ROWS + row, cache_modifier=CM_DEV)

    poll_items_split(c, n * S, -(-rows // BLOCKS) * S, specs_of, use, 2)


@flyc.jit
def stage_coef_reduce_s1(c, bid):
    """(``S1SHARD`` shard) ``stage_coef_reduce`` over the virtual rows (``coef_shard_s1``): this CTA's range of
    them, each (row, token) the K parts' partials summed in part order as there; side 0's -> ``c["coef"]``, the
    shard's side 1 rows -> every rank's ``own`` (``s1_peers``). One poll pass as there: a thread's item is of one
    side or the other (a CTA's range may span both), so each put is masked (``Mailbox.put_live``: the other's store
    goes past the buffer, no traffic)."""
    S = c["S"]
    put_live, cpart = c["put_live"], c["cpart"]
    rows, off = c["c_rows"], c["s1_off"]
    assert c["coef_row0"] == 0 and c.get("coef_out") is None
    lo, n = span(bid, rows, BLOCKS)

    def specs_of(idx):
        j, t = idx % n, idx // n
        row = s1_row(lo + j, off)
        return [(cpart, (kp * MAX_TOKENS + t) * COEF_ROWS + row, 1) for kp in range(K_PARTS)]

    def use(idx, got):
        j, t = idx % n, idx // n
        side0, side1 = lo + j < S1_ROW0, lo + j >= S1_ROW0
        row = s1_row(lo + j, off)
        v = got[0][0].bitcast(fx.Float32)
        for kp in range_constexpr(1, K_PARTS):
            v = v + got[kp][0].bitcast(fx.Float32)
        put_live(c["coef"], t * COEF_ROWS + row, v, side0)
        for dst in c["s1_peers"]:
            put_live(dst, t * COEF_ROWS + row, v, side1)

    poll_items_split(c, n * S, -(-rows // BLOCKS) * S, specs_of, use, 2)


# ---------------------------------------------------------------- S2: conv0, the gate / up GEMV
def conv0_base(c, kp):
    """Side 0's base coefficients of this thread's eight channels of K part ``kp``."""
    r_base = rsrc(c["base"])
    cl, _ = chan_lanes(c)
    ch = kp * K_PART + 8 * cl
    return [
        fx.Vector(bo.buffer_load(r_base, ((0 * TAPS + tap) * H + ch) // 2, vec_width=4, dtype=T.i32)).bitcast(fx.BFloat16)
        for tap in range(TAPS)
    ]  # fmt: skip


@flyc.jit
def cp_conv0_deltas(c, kp):
    """(``FDR_CP``) side 0's deltas of K part ``kp``'s groups for every token -> ``red`` [token][tap][group of the
    part] (fp32), a thread an item (``cp_sum``)."""
    S, tid, red = c["S"], c["tid"], c["red"]
    GP = K_PART // GROUP
    N = S * TAPS * GP
    hand_barrier()  # (the coefficient GEMV's last reads of ``red`` are done)
    for q in range_constexpr(-(-N // THREADS)):
        idx = fx.min(tid + q * THREADS, N - 1)
        t, tap, g = idx // (TAPS * GP), (idx // GP) % TAPS, idx % GP
        v = cp_sum(c, c["cpart"], t, (0 * TAPS + tap) * GROUPS + kp * GP + g, nf=c.get("dfr_nf"))
        if tid + q * THREADS < N:
            fx.ptr_store(v, red + idx)
    hand_barrier()
    stamp(c, 20)  # (trace) the K parts' coefficient partials in (CP)


@flyc.jit
def stage_conv0(c, kp, b0):
    """``xhc`` <- conv0(``xh``) on this K part: coefficient = base[0][tap][channel]
    (``b0``: ``conv0_base``) + delta[token][0][tap][group], tap 1 reads the block's
    previous row; each thread polls the two deltas it uses."""
    S, poll, xh, xhc = c["S"], c["poll"], c["xh"], c["xhc"]
    GP = K_PART // GROUP
    V8B = fx.Vector.make_type(8, fx.BFloat16)
    cl, t0 = chan_lanes(c)
    g = cl // 2  # the thread's group within the part (eight channels: half a group)
    if const_expr(cp_on(c)):
        cp_conv0_deltas(c, kp)
    for j in range_constexpr(-(-S // TPP)):
        t = fx.min(t0 + TPP * j, S - 1)
        tp = fx.max(t - 1, fx.Int32(0))
        if const_expr(cp_on(c)):
            d0 = fx.ptr_load(c["red"] + ((t * TAPS + 0) * GP + g))
            d1 = fx.ptr_load(c["red"] + ((t * TAPS + 1) * GP + g))
        else:
            got = poll(
                [(c["coef"], t * COEF_ROWS + (0 * TAPS + tap) * GROUPS + kp * GP + g, 1) for tap in range(TAPS)]
            )  # fmt: skip
            d0, d1 = got[0][0].bitcast(fx.Float32), got[1][0].bitcast(fx.Float32)
        hv = fx.Vector(fx.ptr_load(xh + (t * XP + 8 * cl), result_type=V8B))
        pv = fx.Vector(fx.ptr_load(xh + (tp * XP + 8 * cl), result_type=V8B))
        has_prev = (t % BLOCK) >= 1
        vals = []
        for e in range_constexpr(8):
            c0 = fx.Float32(b0[0][e]) + d0
            c1 = fx.Float32(b0[1][e]) + d1
            vals.append(
                c0 * fx.Float32(hv[e])
                + has_prev.select(c1 * fx.Float32(pv[e]), fx.Float32(0.0))
            )
        if t0 + TPP * j < S:
            fx.ptr_store(
                fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16),
                xhc + (t * XP + 8 * cl),
            )
    hand_barrier()


@flyc.jit
def stage_gu(c, bid, pre=False, slot0=0, chain=None):
    """The gate / up GEMV task: this CTA's row tiles of W_gu over its K part against
    hc; fp32 partials to ``gpart`` [kp][token][row] (``pre``: its head issued)."""
    put, gpart, gu_rows = c["put"], c["gpart"], 2 * c["I"]
    kp, lo, n, mt = kpart_tiles(c, gu_rows // ROWS, bid)

    def publish(r, tk, v):
        put(gpart, (kp * MAX_TOKENS + tk) * gu_rows + r, v)

    def rows_at(tk):
        return gpart, (kp * MAX_TOKENS + tk) * gu_rows

    c["wt_gemv"] = True  # (trace builds: the per-wave stamps of this GEMV)
    gemv(
        c,
        c["w_gu"],
        H,
        kp * K_PART,
        K_PART,
        lo,
        n,
        mt,
        lds_rows_b(c, c["xhc"], XP),
        publish,
        pre,
        rows_at,
        slot0=slot0,
        chain=chain,
    )
    c["wt_gemv"] = False


# ---------------------------------------------------------------- S3: the activations
def sigmoid(z):
    """Triton's ``tl.sigmoid``: 1 / (1 + exp2(-z log2(e)))."""
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))


@flyc.jit
def stage_act(c, bid):
    """This CTA's range of intermediate dim pairs for every token: the K parts' gate
    and up partials summed in part order, rounded to bf16, a = silu(g) u -> ``act``
    [token][dim] bf16 pairs (two dims a thread)."""
    S, put_bf, I = c["S"], c["put_bf"], c["I"]
    gpart, act = c["gpart"], c["act"]
    lo, n = span(bid, I // 2, BLOCKS)

    def specs_of(idx):
        j, t = idx % n, idx // n
        d0 = 2 * (lo + j)
        return [(gpart, (kp * MAX_TOKENS + t) * 2 * I + d0, 2) for kp in range(K_PARTS)] + [
            (gpart, (kp * MAX_TOKENS + t) * 2 * I + I + d0, 2) for kp in range(K_PARTS)
        ]  # fmt: skip

    def use(idx, gu):
        j, t = idx % n, idx // n
        d0 = 2 * (lo + j)
        g0, g1, u0, u1 = (
            fx.Float32(0.0),
            fx.Float32(0.0),
            fx.Float32(0.0),
            fx.Float32(0.0),
        )
        for kp in range_constexpr(K_PARTS):
            g0 = g0 + gu[kp][0].bitcast(fx.Float32)
            g1 = g1 + gu[kp][1].bitcast(fx.Float32)
            u0 = u0 + gu[K_PARTS + kp][0].bitcast(fx.Float32)
            u1 = u1 + gu[K_PARTS + kp][1].bitcast(fx.Float32)
        g0, g1, u0, u1 = bf16_round(g0), bf16_round(g1), bf16_round(u0), bf16_round(u1)
        a0 = bf16_round(g0 * sigmoid(g0)) * u0
        a1 = bf16_round(g1 * sigmoid(g1)) * u1
        put_bf(act, t * I + d0, [a0, a1])

    poll_items_split(c, n * S, -(-(I // 2) // BLOCKS) * S, specs_of, use, 4)


# ---------------------------------------------------------------- S4: the down GEMV
@flyc.jit
def stage_down(c, bid, pre=False, slot0=0):
    """The down GEMV task: this CTA's column block of W_down rows over the whole K
    (I) against every token's activations (polled bf16 pairs, staged in LDS rows,
    ``DCH`` K chunks one after the other: a chunk's fp32 sums added to the previous
    chunks' in chunk order); the rank's fp32 partial rows -> ``dbuf`` [token][MAXC]."""
    S, tid, poll, xa, dbuf = c["S"], c["tid"], c["poll"], c["xa"], c["dbuf"]
    act, I, DCH = c["act"], c["I"], c["DCH"]
    IC = I // DCH  # a chunk's K
    XI = IC + XPAD
    Q = IC // 8  # 16 B (four pairs) a thread item
    N = S * Q
    g_lo, n_g = col_block(bid)
    for ck in range_constexpr(DCH):
        for q in range_constexpr(-(-N // THREADS)):
            idx = fx.min(tid + q * THREADS, N - 1)
            t, k8 = idx // Q, idx % Q
            got = poll([(act, (t * I + ck * IC + 8 * k8) // 2 + 2 * h, 2) for h in range(2)])  # fmt: skip
            if tid + q * THREADS < N:
                v = fx.Vector.from_elements(
                    [fx.Int32(w) for h in range(2) for w in got[h]], fx.Int32
                )
                fx.ptr_store(v.bitcast(fx.BFloat16), xa + (t * XI + 8 * k8))
        hand_barrier()
        if const_expr(ck == 0):
            stamp(c, 9)  # the activations in (the GEMV after)

        def publish(r, tk, v):
            at = dbuf + (tk * MAXC + r - g_lo * GROUP)
            if const_expr(ck == 0):
                fx.ptr_store(v, at)
            else:
                fx.ptr_store(fx.ptr_load(at) + v, at)

        gemv(c, c["w_down"], I, ck * IC, IC, g_lo, n_g, MAXG, lds_rows_b(c, xa, XI), publish, pre and ck == 0, slot0=slot0 if ck == 0 else 0)  # fmt: skip
    hand_barrier()


@flyc.jit
def stage_down_kp(c, bid, pre=False, slot0=0):
    """The down GEMV task in K parts (``KD``): part ``bid % KD`` of the K (IK = I / KD)
    of row tiles ``tiles (bid / KD)`` .. + tiles (H / (BLOCKS / KD) rows) against every
    token's activations of the part (polled bf16 pairs, staged in LDS rows); the fp32
    partial rows -> ``dpart`` [part][token][row]."""
    S, tid, poll, put, xa = c["S"], c["tid"], c["poll"], c["put"], c["xa"]
    act, I, KD, dpart = c["act"], c["I"], c["KD"], c["dpart"]
    IK = I // KD
    XI = _xa_cols(c["tp"], 1)
    Q = IK // 8  # 16 B (four pairs) a thread item
    N = S * Q
    kd, j = bid % KD, bid // KD
    k0 = kd * IK
    # every item of the thread in one poll batch (one round trip)
    NQ = -(-N // THREADS)
    assert 2 * NQ <= POLL_MAX, (S, NQ)
    items, specs = [], []
    for q in range_constexpr(NQ):
        idx = fx.min(tid + q * THREADS, N - 1)
        t, k8 = idx // Q, idx % Q
        items.append((q, t, k8))
        specs += [(act, (t * I + k0 + 8 * k8) // 2 + 2 * h, 2) for h in range(2)]
    got = poll(specs)
    for q, t, k8 in items:
        if tid + q * THREADS < N:
            v = fx.Vector.from_elements(
                [fx.Int32(w) for h in range(2) for w in got[2 * q + h]], fx.Int32
            )
            fx.ptr_store(v.bitcast(fx.BFloat16), xa + (t * XI + 8 * k8))
    hand_barrier()
    stamp(c, 9)  # the activations in (the GEMV after)
    tiles = H // ROWS // (BLOCKS // KD)

    def publish(r, tk, v):
        put(dpart, (kd * MAX_TOKENS + tk) * H + r, v)

    def rows_at(tk):
        return dpart, (kd * MAX_TOKENS + tk) * H

    gemv(c, c["w_down"], I, k0, IK, j * tiles, fx.Int32(tiles), tiles, lds_rows_b(c, xa, XI), publish, pre, rows_at, slot0=slot0)  # fmt: skip
    hand_barrier()


@flyc.jit
def down_reduce(c, bid):
    """The CTA's column block of the rank's down partial for every token: the K parts'
    partials (``dpart``) summed in part order -> ``dbuf`` [token][MAXC] (a KD-way
    K-split GEMV's order), the TP sum's input."""
    S, tid, poll, dbuf, dpart, KD = c["S"], c["tid"], c["poll"], c["dbuf"], c["dpart"], c["KD"]  # fmt: skip
    g_lo, _ = col_block(bid)  # (MAXC columns: GROUPS a multiple of BLOCKS)
    N = S * MAXC
    for p in range_constexpr(-(-N // THREADS)):
        idx = fx.min(tid + p * THREADS, N - 1)
        t, j = idx // MAXC, idx % MAXC
        col = g_lo * GROUP + j
        got = poll([(dpart, (kd * MAX_TOKENS + t) * H + col, 1) for kd in range(KD)])
        v = fx.Float32(0.0)
        for kd in range_constexpr(KD):
            v = v + got[kd][0].bitcast(fx.Float32)
        if tid + p * THREADS < N:
            fx.ptr_store(v, dbuf + (t * MAXC + j))
    hand_barrier()


def lds_barrier():
    """A workgroup barrier for an LDS hand-off only: waits for this wave's LDS operations, not for its global
    stores (``gpu.barrier`` waits for those too: a wave's cross-GPU pushes until they are acknowledged)."""
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def hand_barrier():
    """An LDS hand-off barrier: ``lds_barrier`` with ``DRH_BAR``, else ``gpu.barrier`` (the served form)."""
    if DRH_BAR:
        lds_barrier()
    else:
        gpu.barrier()


def inv_dev():
    """``global_inv scope:SCOPE_DEV`` and its wait (the agent acquire): this wave drops its CU's / XCD's clean lines, so
    its later plain loads read what other CTAs stored at device scope before (``DRH_ACTF`` 2)."""
    llvm.inline_asm(None, [], "global_inv scope:SCOPE_DEV\n s_wait_loadcnt 0x0", "", has_side_effects=True)


def idle_push_waves(c, rs_box):
    """The first pushing wave of ``tp_sum_conv1``'s idle-push form for this build (``rs_box``: the call's third box),
    or None where the call takes another form. Static: the same test as ``tp_sum_conv1``'s ``idle``."""
    S, W = c["S"], c["W"]
    NMAX = MAXG * (GROUP // 2) * S
    idle = rs_box is None and 1 < W and S <= PUSH_IDLE_ROWS and NMAX <= (WAVES - W) * WAVE
    return WAVES - W if idle else None


@flyc.jit
def _release_below(c, wp):
    """(D2b) ``release_stores`` in the waves before ``wp`` only."""
    if c["wave"] < wp:
        release_stores()


def flag_release(c, wp):
    """Before a CTA's flag put: every wave's stores out, then the barrier (``release_stores`` + ``gpu.barrier``, the
    served form). With ``DRH_BAR`` 2 and ``wp`` (``idle_push_waves``) the waves from ``wp`` on (they stored only their
    tagged pushes) skip the wait and the barrier is an LDS one: the flag still follows every ``out`` store."""
    if DRH_BAR >= 2 and wp is not None:
        _release_below(c, wp)
        lds_barrier()
    else:
        release_stores()
        gpu.barrier()


# ---------------------------------------------------------------- S5: the TP sum, conv1, out
@flyc.jit
def tp_sum_conv1(c, bid, out, coef_cf1, boxes):
    """The CTA's column block of a rank partial (``dbuf`` [token][MAXC] fp32) for every
    token: pushed as bf16 pairs to every rank's ``own`` region (``boxes``: (own,
    peers, rs_box, peer_box)), the ranks' summed in rank order (two columns a thread),
    conv1 with side 1's coefficients (``coef_cf1(idx)``: the delta of (token, tap,
    group) item ``idx`` of the block) over the block, -> ``out`` (bf16). With a
    ``rs_box`` (``RS_NPES`` ranks or more) the sum is a reduce-scatter and an all-gather: the partials
    go to the block's owner rank only, which sums them, applies conv1 and pushes the
    bf16 pairs to every rank's box; every rank stores its block from its box."""
    S, W, tid, poll, put_bf = c["S"], c["W"], c["tid"], c["poll"], c["put_bf"]
    own, peers, rs_box, peer_box = boxes
    rs = rs_box is not None
    if const_expr(rs):
        owner, mine = owner_of(c, bid)
    dbuf, cf1 = c["dbuf"], c["cf1"]
    rank = c["rank"]
    g_lo, n_g = col_block(bid)
    xcm = c.get("xcm", 0)
    r_out = rsrc(out)
    PAIRS = n_g * (GROUP // 2)
    N = PAIRS * S
    NMAX = MAXG * (GROUP // 2) * S

    def pair_item(p):
        """(pair in the block, token, column, live) of this thread's pair of pass ``p``
        (a dead thread repeats the last pair)."""
        idx = fx.min(tid + p * THREADS, N - 1)
        j, t = idx % PAIRS, idx // PAIRS
        return j, t, g_lo * GROUP + 2 * j, tid + p * THREADS < N

    # (``PUSH_IDLE_ROWS``: waves WAVES - W .. push, the threads of the sum below are in the waves before them)
    idle = not rs and 1 < W and S <= PUSH_IDLE_ROWS and NMAX <= (WAVES - W) * WAVE
    # the pushes first: the coefficients' polls below (a round trip, their data long in)
    # go out over the pushes' flight
    if const_expr(idle):
        WP = WAVES - W
        NG4 = MAXC // 4  # four-column items a token
        if c["wave"] >= WP:
            dest = uniform(fx.min(c["wave"] - WP, W - 1))
            region = rank_region(peers, dest)
            for q in range_constexpr(-(-S * NG4 // WAVE)):
                k = fx.min(c["lane"] + WAVE * q, S * NG4 - 1)
                t, g4 = k // NG4, k % NG4
                v4 = [fx.ptr_load(dbuf + (t * MAXC + 4 * g4 + e)) for e in range(4)]
                if (c["lane"] + WAVE * q < S * NG4) & (4 * g4 < n_g * GROUP):
                    put_bf(region, (rank * MAX_TOKENS + t) * H + g_lo * GROUP + 4 * g4, v4)
        lds_barrier()  # (the pushing waves' reads of ``dbuf`` are done before the sum rewrites it)
    else:
        for p in range_constexpr(-(-NMAX // THREADS)):
            j, t, col, live = pair_item(p)
            v0 = fx.ptr_load(dbuf + (t * MAXC + 2 * j))
            v1 = fx.ptr_load(dbuf + (t * MAXC + 2 * j + 1))
            if live:
                if const_expr(rs):
                    put_bf(
                        rank_region(peers, owner),
                        (rank * MAX_TOKENS + t) * H + col,
                        [v0, v1],
                    )
                else:
                    for pe in range_constexpr(W):
                        put_bf(peers[pe], (rank * MAX_TOKENS + t) * H + col, [v0, v1])
    stamp(c, 15)  # (trace) the pushes issued
    eh = c.get("eh_issue")
    if const_expr(eh is not None):
        eh(c)  # (``DFR`` EH) the next front's coefficient head, over this sum's remote round
    # side 1's deltas of this block's groups: (token, tap, group) a thread
    N1 = S * TAPS * MAXG
    for p in range_constexpr(-(-N1 // THREADS)):
        idx = tid + p * THREADS
        g = idx % MAXG
        if (idx < N1) & (g < n_g):
            fx.ptr_store(coef_cf1(idx, g_lo), cf1 + idx)
    for p in range_constexpr(-(-NMAX // THREADS)):
        j, t, col, live = pair_item(p)

        def pair_at(src):
            return ((src * MAX_TOKENS + t) * H + col) // 2

        if const_expr(rs):
            if mine:
                d0, d1 = sum_partials(poll, own, pair_at, W)
                hand_barrier()  # every thread's reads of ``dbuf`` are done before it is rewritten
                if live:
                    fx.ptr_store(d0, dbuf + (t * MAXC + 2 * j))
                    fx.ptr_store(d1, dbuf + (t * MAXC + 2 * j + 1))
        elif const_expr(idle):
            # (only the pairs' threads poll: the pushing waves' loads would wait for their pushes)
            if live:
                d0, d1 = sum_partials(poll, own, pair_at, W)
                if const_expr(p == 0):
                    stamp(c, 16)  # (trace) the first pass's partials in
                fx.ptr_store(d0, dbuf + (t * MAXC + 2 * j))
                fx.ptr_store(d1, dbuf + (t * MAXC + 2 * j + 1))
        else:
            d0, d1 = sum_partials(poll, own, pair_at, W)
            if const_expr(p == 0):
                stamp(c, 16)  # (trace) the first pass's partials in
            hand_barrier()  # every thread's reads of ``dbuf`` are done before it is rewritten
            if live:
                fx.ptr_store(d0, dbuf + (t * MAXC + 2 * j))
                fx.ptr_store(d1, dbuf + (t * MAXC + 2 * j + 1))
    if const_expr(idle):
        lds_barrier()
    else:
        hand_barrier()
    stamp(c, 10)  # the ranks' partials summed (an owner's, with a reduce-scatter)
    if const_expr(rs):
        if mine:
            conv1_out(
                c,
                bid,
                lambda t, col, vals: [
                    put_bf(box, t * H + col, vals) for box in peer_box
                ],
            )
        # this rank's block of out from its owner
        for p in range_constexpr(-(-NMAX // THREADS)):
            idx = fx.min(tid + p * THREADS, N - 1)
            j, t = idx % PAIRS, idx // PAIRS
            col = g_lo * GROUP + 2 * j
            got = poll([(rs_box, (t * H + col) // 2, 1)])
            if tid + p * THREADS < N:
                bo.buffer_store(
                    got[0][0], r_out, (t * H + col) // 2, cache_modifier=xcm
                )
    else:
        conv1_out(c, bid, lambda t, col, vals: bo.buffer_store(fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0], r_out, (t * H + col) // 2, cache_modifier=xcm))  # fmt: skip


@flyc.jit
def conv1_out(c, bid, emit):
    """conv1 with side 1's coefficients (``cf1``) over the block's summed rows
    (``dbuf``): ``emit(token, column, [two f32])`` a pair of columns a thread."""
    S, tid, dbuf, cf1 = c["S"], c["tid"], c["dbuf"], c["cf1"]
    g_lo, n_g = col_block(bid)
    PAIRS = n_g * (GROUP // 2)
    N = PAIRS * S
    NMAX = MAXG * (GROUP // 2) * S
    r_base = rsrc(c["base"])
    for p in range_constexpr(-(-NMAX // THREADS)):
        idx = fx.min(tid + p * THREADS, N - 1)
        j, t = idx % PAIRS, idx // PAIRS
        col = g_lo * GROUP + 2 * j
        g = (2 * j) // GROUP
        bw = [bf2_f32(fx.Int32(bo.buffer_load(r_base, ((1 * TAPS + tap) * H + col) // 2, vec_width=1, dtype=T.i32))) for tap in range(TAPS)]  # fmt: skip
        has_prev = (t % BLOCK) >= 1
        tp = fx.max(t - 1, fx.Int32(0))
        vals = []
        for e in range_constexpr(2):
            b0e, b1e = bw[0][e], bw[1][e]
            c0 = b0e + fx.ptr_load(cf1 + ((t * TAPS + 0) * MAXG + g))
            c1 = b1e + fx.ptr_load(cf1 + ((t * TAPS + 1) * MAXG + g))
            cur = fx.ptr_load(dbuf + (t * MAXC + 2 * j + e))
            prev = fx.ptr_load(dbuf + (tp * MAXC + 2 * j + e))
            vals.append(c0 * cur + has_prev.select(c1 * prev, fx.Float32(0.0)))
        if tid + p * THREADS < N:
            emit(t, col, vals)


def cf1_item(idx):
    """(token, tap, group in the block) of a ``tp_sum_conv1`` delta item."""
    return idx // (TAPS * MAXG), (idx // MAXG) % TAPS, idx % MAXG


# ---------------------------------------------------------------- D8MLP: die = shard for the gate / up, act and down
# (FDR 12-24, TP 8 form of an earlier parked draft; ``run_dmlp_sel`` dispatches here only with SGLANG_AMD_MONO_MUSE_D8MLP=1)
def d8_roles(c):
    """(``D8MLP``) this CTA's roles: (v, kp, die, d0, nd). v: the front's CTA index, (bid + c) & 255 with bits 2
    and 4 swapped (a bijection: K part v % K_PARTS, its RGS row ranges v / K_PARTS as ``kpart_tiles``), so a K
    part's CTAs are 8 on each base die (the die is bit 2 of bid + c, ``die.die_of``: bit 4 of v); v < 2 K_PARTS
    owns (K part v % K_PARTS, die v / K_PARTS)'s hc slice. d0, nd: the act dims this CTA computes, ``d8_dims``."""
    bid = c["bid"]
    rot = hw_rotation()
    u = (bid + rot) & (BLOCKS - 1)
    v = (u & 0xEB) | (((u >> 2) & 1) << 4) | (((u >> 4) & 1) << 2)
    die = (u >> 2) & 1
    d0, nd = d8_dims(bid, rot, die)
    return v, v & (K_PARTS - 1), die, d0, nd


def d8_dims(bid, rot, die):
    """(``D8MLP``) CTA ``bid``'s act dims (first, count): its die's rank r (``die.rank_up``, 0 .. 127) takes
    D8_DIMS[die] dims from its die's first (die 0: 16 r; die 1: D8_G0 D8_KW + 12 r), so every act a down CTA reads
    (its die's groups' K) is made on its die."""
    r = rank_up(bid, rot)
    d0 = (die == 0).select(r * D8_DIMS[0], fx.Int32(D8_G0 * D8_KW) + r * D8_DIMS[1])
    nd = (die == 0).select(fx.Int32(D8_DIMS[0]), fx.Int32(D8_DIMS[1]))
    return d0, nd


@flyc.jit
def d8_gu_act(c, kp, die, v, d0, nd):
    """(``D8MLP``) the gate / up GEMV and the act of this CTA's nd dims d0 .. for every token.

    The owners (v < 2 K_PARTS) run conv0 on K part ``kp`` (``stage_conv0``) and publish hc as slice v of
    ``dm_hc`` (a thread a 16 B chunk: [r][token] chunks, r = 4 ks + 2 e + h holding channels 8 (4 ks + 2 h + e) ..
    + 8: the B operand of WMMA step ks, lane half h, its 16 B half e), whole lines, then their stores' wait, then
    the flag (``dm_hcf``, under the layer tag). Wave w polls its die's owner of part w and copies that slice into
    its own LDS part (device scope), then streams its units: tile ti (0 gate rows d0 .., 1 up rows I + d0 ..) x K
    unit j (128 of part w), a ring of D8_RING; dim d0 + j lands in row slot (d0 + j) % 16 (its slot in today's
    tile); a slot past the nd live rows (die 1) loads the last live row again (its output is not read). Each tile:
    16 WMMA steps from 0 over part w (today's gate / up CTA of K part w on that tile, wk 1). The partials go over
    the rings [tile][wave][lane], and thread (pair i, token t) sums the 16 waves' in wave order from 0 and runs
    ``stage_act``'s arithmetic -> ``act``."""
    S, tid, lane, wave, I = c["S"], c["tid"], c["lane"], c["wave"], c["I"]
    put_bf, act, put = c["put_bf"], c["act"], c["put"]
    assert S == D8_ROWS and THREADS == S * (K_PART // 8)
    R = D8_RING
    ring = lds_addr(c["ring"])
    mine = ring + wave * (R * UNIT_BYTES)
    wg = fx.Int64(c["w_gu"])
    xr = lane // UNIT_CHUNKS  # the copy's row of its pair
    ch = lane % UNIT_CHUNKS
    sb = (d0 + xr) & (ROWS - 1)  # copy q's row slot: (sb + 2 q) % 16
    units = [(ti, j) for ti in range(2) for j in range(K_PART // KC)]
    NU = len(units)

    def issue(u):
        ti, j = units[u]
        kk = fx.Int64(wave * K_PART + j * KC)
        buf = mine + (u % R) * UNIT_BYTES
        for q in range_constexpr(COPIES):
            slot = (sb + 2 * q) & (ROWS - 1)
            ro = fx.min(xr + 2 * q, nd - 1)  # copy q's dim past d0 (clamped to the live rows)
            g = wg + (fx.Int64(ti * I + d0 + ro) * H + kk) * 2 + fx.Int64(ch * 16)
            async_copy16(g, buf + slot * (KC * 2) + ((ch ^ slot) * 16))

    def head():
        for u in range_constexpr(min(R, NU)):
            issue(u)
        rocdl.sched_barrier(0)

    def publish_hc():  # (a function: the dynamic if below only calls)
        stage_conv0(c, kp, conv0_base(c, kp))
        hr = tid >> 3
        ht = tid & 7
        ci = (hr & -4) | ((hr & 1) << 1) | ((hr >> 1) & 1)
        V8B = fx.Vector.make_type(8, fx.BFloat16)
        hv = fx.Vector(fx.ptr_load(c["xhc"] + (ht * XP + 8 * ci), result_type=V8B))
        bo.buffer_store(hv.bitcast(fx.Int32), rsrc(c["hc"].value), v * (D8_HC // 4) + tid * 4, cache_modifier=CM_DEV)  # fmt: skip
        release_stores()
        gpu.barrier()
        if tid == 0:
            put(c["hcf"], v * D8_FLAG, fx.Int32(1))
        stamp(c, 21)  # (trace) the owner's hc slice and flag out

    reader = v >= 2 * K_PARTS
    owner = v < 2 * K_PARTS
    if reader:
        head()  # (over the owners' conv0: nothing of this CTA waits before the hc flags)
    if owner:
        publish_hc()
        if const_expr(not DFR_PHC):
            head()  # (after the publish: conv0's polls do not queue behind it)
    stamp(c, 4)
    # wave w's hc part: its die's owner of K part w, polled by the wave, then 16 copies (device scope) into its part
    c["poll"]([(c["hcf"], (K_PARTS * die + wave) * D8_FLAG, 1)])
    acquire_loads()
    gsl = fx.Int64(c["hc"].value) + fx.Int64((K_PARTS * die + wave) * D8_HC + lane * 16)
    lsl = fresh(ring + D8_HC_LDS + wave * D8_HC + lane * 16)  # (opaque: no LDS offset over 16 bits folded)
    for m in range_constexpr(D8_HC // (WAVE * 16)):
        async_copy16(gsl + fx.Int64(m * WAVE * 16), lsl + m * WAVE * 16, CM_DEV)
    wait_lds_dma(0)
    if const_expr(DFR_PHC):
        if owner:
            head()  # (``DFR`` P-hc: after the hc parts are in; the loop's counts hold: nothing else is in flight)
    # the B operand of step ks: token min(l % 16, S - 1), lane half h = l / 16: [r][token] chunks r = 4 ks + 2 e + h
    hcb = fresh(ring + D8_HC_LDS + wave * D8_HC + (lane // 16) * 128 + fx.min(lane % 16, S - 1) * 16)

    def xb(ks):
        lo = lds_load16(hcb + ks * 512)
        hi = lds_load16(hcb + (ks * 512 + 256))
        return fx.Vector.from_elements(
            [lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32
        ).bitcast(fx.BFloat16)

    acc = [None] * 2
    for u in range_constexpr(NU):
        ti, j = units[u]
        issued = min(NU, u + R)
        wait_lds_dma((issued - u - 1) * COPIES)  # (units 0 .. R - 1: in already, the hc copies after them)
        buf = mine + (u % R) * UNIT_BYTES
        if const_expr(j == 0):
            acc[ti] = fx.Vector.filled(ACC, 0.0, fx.Float32)
        for kc in range_constexpr(KC // K_STEP):
            acc[ti] = wmma_bf16(frag_a(buf, lane, kc), xb(j * (KC // K_STEP) + kc), acc[ti])
        if const_expr(u + R < NU):
            rocdl.s_wait_dscnt(0)  # this unit's reads are done before its slot's next copy
            issue(u + R)
            rocdl.sched_barrier(0)
    rocdl.s_wait_dscnt(0)
    hand_barrier()  # every wave's ring and hc reads done: the partials go over the rings
    rp = c["ring"]
    for ti in range_constexpr(2):
        fx.ptr_store(acc[ti].bitcast(fx.Int32), rp + ((ti * WAVES + wave) * WAVE + lane) * ACC)
    lds_barrier()
    V2I = fx.Vector.make_type(2, fx.Int32)
    pi = tid & (ROWS // 2 - 1)  # the dim pair (live: 2 pi < nd)
    pt = tid // (ROWS // 2)

    def act_pair(i, t):  # (a function: the dynamic if below only calls)
        m = (d0 + 2 * i) & (ROWS - 1)  # the pair's row slot (even: both dims in one lane, elements m % 8, + 1)
        at = ((m >> 3) * 16 + t) * ACC + (m & 7)
        g0, g1, u0, u1 = fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0), fx.Float32(0.0)
        for w in range_constexpr(WAVES):
            pg = fx.Vector(fx.ptr_load(rp + (w * WAVE * ACC + at), result_type=V2I))
            pu = fx.Vector(fx.ptr_load(rp + ((WAVES + w) * WAVE * ACC + at), result_type=V2I))
            g0 = g0 + pg[0].bitcast(fx.Float32)
            g1 = g1 + pg[1].bitcast(fx.Float32)
            u0 = u0 + pu[0].bitcast(fx.Float32)
            u1 = u1 + pu[1].bitcast(fx.Float32)
        g0, g1, u0, u1 = bf16_round(g0), bf16_round(g1), bf16_round(u0), bf16_round(u1)
        a0 = bf16_round(g0 * sigmoid(g0)) * u0
        a1 = bf16_round(g1 * sigmoid(g1)) * u1
        if const_expr(DRH_ACTF):
            # (``DRH_ACTF``) the pair's word in this producer's block of the layer's slot (device scope)
            at_b = (((c["layer"] * 2 + die) * ACTF_RANKS + ar) * D8_ROWS + t) * ACTF_ROW + 4 * i
            bo.buffer_store(bf16_pair(a0, a1).bitcast(fx.Int32), rsrc(c["actv"].value), at_b // 4, cache_modifier=CM_DEV)  # fmt: skip
        else:
            put_bf(act, t * I + d0 + 2 * i, [a0, a1])

    if const_expr(DRH_ACTF):
        ar = (die == 0).select(d0 // D8_DIMS[0], (d0 - D8_G0 * D8_KW) // D8_DIMS[1])  # this CTA's die rank
    if (tid < (ROWS // 2) * S) & (2 * pi < nd):
        act_pair(pi, pt)
    if const_expr(DRH_ACTF):
        # (``DRH_ACTF``) every value out, then this producer's flag (the layer's tag)
        release_stores()
        gpu.barrier()
        if tid == 0:
            put(c["actf"], (die * ACTF_RANKS + ar) * ACTF_FL, fx.Int32(1))
    else:
        lds_barrier()  # (the partials' reads done before the down GEMV's head lands over them)


def d8_twin_at(recv, j, tk, rl):
    """(``D8MLP``) pair index of twin value j (die 0: 0 = its groups' sum; die 1: j = its group 4 + j's partial) of
    (token tk, row rl of the column block) in receiver CTA ``recv``'s ``dm_twin`` slots."""
    return ((recv * 3 + j) * D8_ROWS + tk) * D8_TW + rl


@flyc.jit
def d8_down_die(c, d: int, bid):
    """(``D8MLP``) the down GEMV on die ``d`` (a Python int: one instantiation a die): this die's groups of the K
    (die 0: groups 0 .. D8_G0 - 1, die 1 the rest) of both column blocks of the twin pair (this CTA's, tiles 0 /
    1, and its twin bid ^ 4's, tiles 2 / 3), one wave a (group, tile) as today's down CTA streams it (``gemv``
    with wk = the die's groups and ``tmap``); its act rows polled first-hand from its die's act owners. Then the
    twin hop (``fold``): die 0 sums its groups in order (s = p0 + .. + p3), die 1 keeps p4 .. p6; each sends the
    twin's column block its part and the column block's owner folds ((s + p4) + p5) + p6 into ``dbuf``, today's
    sum in today's order."""
    S, tid, I, put, poll = c["S"], c["tid"], c["I"], c["put"], c["poll"]
    act, xa, dbuf, twin = c["act"], c["xa"], c["dbuf"], c["twin"]
    g0, ng = (0, D8_G0) if d == 0 else (D8_G0, D8_WK - D8_G0)
    k0, klen = g0 * D8_KW, ng * D8_KW
    tw = bid ^ 4  # the twin: the other die, the same die rank (``die.block_up``), whatever the rotation
    lo0, lo1 = bid * MAXG, tw * MAXG  # the column blocks' first row tiles (``col_block``: MAXG groups a CTA)
    NT = 2 * MAXG

    def tmap(t):
        return (t < MAXG).select(lo0 + t, lo1 + (t - MAXG))

    use = gemv_head if PRE else (lambda *a, **k: gemv_prefetch(*a, RING, **k))
    if const_expr(not DFR_PACT):
        use(c, c["w_down"], I, k0, klen, fx.Int32(0), fx.Int32(NT), NT, tmap=tmap, wk=ng)
    XI = _xa_cols(c["tp"], 1)
    if const_expr(DRH_ACTF):
        # (``DRH_ACTF``) the die's 128 producer flags (one a thread; a barrier and an acquire), then its values
        poll_flags(c, [(c["actf"], d * ACTF_RANKS * ACTF_FL, ACTF_RANKS, ACTF_FL)])
        if const_expr(DRH_ACTF == 2):
            if c["wave"] == 0:
                inv_dev()
            lds_barrier()
        vcm = CM_DEV if DRH_ACTF == 1 else 0
        vb = rsrc(c["actv"].value)
        slot_b = (c["layer"] * 2 + d) * (ACTF_RANKS * D8_ROWS * ACTF_ROW)
        ND = D8_DIMS[d]
        W8 = 8 if ND % 8 == 0 else 4  # dims an item: an item never spans two producers (16 = 2 x 8, 12 = 3 x 4)
        Q = klen // W8
        N = S * Q
        for q in range_constexpr(-(-N // THREADS)):
            idx = fx.min(tid + q * THREADS, N - 1)
            t, kq = idx // Q, idx % Q
            kk = W8 * kq
            r, j = kk // ND, kk % ND
            at_b = slot_b + (r * D8_ROWS + t) * ACTF_ROW + 2 * j
            vv = fx.Vector(bo.buffer_load(vb, at_b // 4, vec_width=W8 // 2, dtype=T.i32, cache_modifier=vcm))
            if tid + q * THREADS < N:
                fx.ptr_store(vv.bitcast(fx.BFloat16), xa + (t * XI + kk))
    else:
        Q = klen // 8  # 16 B (four pairs) a thread item
        N = S * Q
        NQ = -(-N // THREADS)
        assert 2 * NQ <= POLL_MAX, (S, NQ)
        items, specs = [], []
        for q in range_constexpr(NQ):
            idx = fx.min(tid + q * THREADS, N - 1)
            t, k8 = idx // Q, idx % Q
            items.append((q, t, k8))
            specs += [(act, (t * I + k0 + 8 * k8) // 2 + 2 * h, 2) for h in range(2)]
        got = poll(specs)
        for q, t, k8 in items:
            if tid + q * THREADS < N:
                vv = fx.Vector.from_elements([fx.Int32(w) for h in range(2) for w in got[2 * q + h]], fx.Int32)
                fx.ptr_store(vv.bitcast(fx.BFloat16), xa + (t * XI + 8 * k8))
    hand_barrier()
    if const_expr(DFR_PACT):
        use(c, c["w_down"], I, k0, klen, fx.Int32(0), fx.Int32(NT), NT, tmap=tmap, wk=ng)  # (``DFR`` P-act: after the act poll)
    stamp(c, 9)  # the activations in (the GEMV after)

    def fold(i, at):
        # (the dynamic ifs below only call: a branch that assigns a name would have to yield it)
        assert i == 0 and NT * ROWS * S == THREADS
        rr = tid % ROWS
        tk = (tid // ROWS) % S
        wtt = tid // (S * ROWS)  # 0 / 1: this CTA's column block, 2 / 3: the twin's
        rl = (wtt % MAXG) * ROWS + rr
        own = wtt < MAXG
        NR = D8_WK - D8_G0

        def mine_sum(s0):
            for k in range_constexpr(ng):
                s0 = s0 + fx.ptr_load(at(wtt, k, tk, rr))
            return s0

        def fold_own0():  # die 0, its column block: (s + p4) + p5) + p6, p4 .. from the twin
            tv = poll([(twin, d8_twin_at(bid, j, tk, rl), 1) for j in range(NR)])
            s1 = mine_sum(fx.Float32(0.0))
            for j in range_constexpr(NR):
                s1 = s1 + tv[j][0].bitcast(fx.Float32)
            fx.ptr_store(s1, dbuf + (tk * MAXC + rl))

        def send0():  # die 0, the twin's column block: s
            put(twin, d8_twin_at(tw, 0, tk, rl), mine_sum(fx.Float32(0.0)))

        def fold_own1():  # die 1, its column block: s from the twin, then + p4 + p5 + p6
            tv = poll([(twin, d8_twin_at(bid, 0, tk, rl), 1)])
            fx.ptr_store(mine_sum(tv[0][0].bitcast(fx.Float32)), dbuf + (tk * MAXC + rl))

        def send1():  # die 1, the twin's column block: p4, p5, p6
            for k in range_constexpr(ng):
                put(twin, d8_twin_at(tw, k, tk, rl), fx.ptr_load(at(wtt, k, tk, rr)))

        if const_expr(d == 0):
            if own:
                fold_own0()
            else:
                send0()
        else:
            if own:
                fold_own1()
            else:
                send1()

    def no_publish(r, tk, v):
        raise AssertionError("d8_down_die: fold only")

    gemv(c, c["w_down"], I, k0, klen, fx.Int32(0), fx.Int32(NT), NT, lds_rows_b(c, xa, XI), no_publish, True, tmap=tmap, wk=ng, fold=fold)  # fmt: skip


@flyc.jit
def d8_down(c, die, bid):
    """(``D8MLP``) ``d8_down_die`` of this CTA's die."""
    if die == 0:
        d8_down_die(c, 0, bid)
    else:
        d8_down_die(c, 1, bid)


@flyc.jit
def cts_kpart(c, kp, own, W, base, coef_cf1):
    """(``FDR_CTS``) K part ``kp``'s x rows on this CTA, as the part's column owners make them in ``tp_sum_conv1``:
    every (token, column pair) of the part's K_PART columns polled from ``own`` (the D-post box) and summed over the
    ``W`` ranks in rank order (``sum_partials``), fp32 -> ``c["red"]`` [token][K_PART]; side 1's deltas of the part's
    KG groups (``coef_cf1(t, tap, group)``) -> ``c["kcf1"]``; conv1 with ``base`` side 1's taps as ``conv1_out``
    computes it (the same expression a pair) -> bf16 ``c["xhc"]`` rows (pitch XP; free until conv0 writes hc)."""
    S, tid, poll = c["S"], c["tid"], c["poll"]
    kbuf, kcf1, xk = c["red"], c["kcf1"], c["xhc"]
    assert S * K_PART <= RED_FLOATS, S
    PAIRS = K_PART // 2
    N = PAIRS * S
    c_lo = kp * K_PART
    N1 = S * TAPS * KG
    for p in range_constexpr(-(-N1 // THREADS)):
        idx = tid + p * THREADS
        if idx < N1:
            t, tap, g = idx // (TAPS * KG), (idx // KG) % TAPS, idx % KG
            fx.ptr_store(coef_cf1(t, tap, kp * KG + g), kcf1 + idx)
    for p in range_constexpr(-(-N // THREADS)):
        idx = fx.min(tid + p * THREADS, N - 1)
        j, t = idx % PAIRS, idx // PAIRS
        col = c_lo + 2 * j

        def pair_at(src):
            return ((src * MAX_TOKENS + t) * H + col) // 2

        d0, d1 = sum_partials(poll, own, pair_at, W)
        if tid + p * THREADS < N:
            fx.ptr_store(d0, kbuf + (t * K_PART + 2 * j))
            fx.ptr_store(d1, kbuf + (t * K_PART + 2 * j + 1))
    gpu.barrier()
    r_base = rsrc(base)
    for p in range_constexpr(-(-N // THREADS)):
        idx = fx.min(tid + p * THREADS, N - 1)
        j, t = idx % PAIRS, idx // PAIRS
        col = c_lo + 2 * j
        g = (2 * j) // GROUP
        bw = [bf2_f32(fx.Int32(bo.buffer_load(r_base, ((1 * TAPS + tap) * H + col) // 2, vec_width=1, dtype=T.i32))) for tap in range(TAPS)]  # fmt: skip
        has_prev = (t % BLOCK) >= 1
        tp = fx.max(t - 1, fx.Int32(0))
        vals = []
        for e in range_constexpr(2):
            b0e, b1e = bw[0][e], bw[1][e]
            c0 = b0e + fx.ptr_load(kcf1 + ((t * TAPS + 0) * KG + g))
            c1 = b1e + fx.ptr_load(kcf1 + ((t * TAPS + 1) * KG + g))
            cur = fx.ptr_load(kbuf + (t * K_PART + 2 * j + e))
            prev = fx.ptr_load(kbuf + (tp * K_PART + 2 * j + e))
            vals.append(c0 * cur + has_prev.select(c1 * prev, fx.Float32(0.0)))
        if tid + p * THREADS < N:
            fx.ptr_store(fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16), xk + (t * XP + 2 * j))
    gpu.barrier()


@flyc.jit
def run_dmlp_d8(c):
    """(``D8MLP``) ``run_dmlp`` at D8_ROWS rows on TP D8_TP (every stage, no ``MLPC``): the front on the relabelled
    CTA v (``d8_roles``), ``d8_gu_act`` for the gate / up GEMV and the act, ``d8_down`` for the down GEMV, then the
    TP sum as ``run_dmlp`` (``bid``)."""
    bid = c["bid"]
    v, kp, die, d0, nd = d8_roles(c)
    stamp(c, 0)
    aflag = c.get("aflag")
    cts = c.get("cts_own")
    pf1 = DRH_PF1 and cts is None and aflag is not None  # (``DRH_PF1``: the head after the x-in poll)
    eh = eh_on(c["S"], c["tp"]) and cts is None and aflag is not None  # (``DFR`` EH: D-post's sum issued the head)
    if const_expr(not pf1 and not eh):
        coef_head(c, v, c["w_kp"])  # (in flight over the waits of the norm)
    if const_expr(cts is not None):
        # (``FDR_CTS``) no attn_out flags: this K part's x from the D-post box (its pairs are the poll)
        cpd = c["cts_cpart"]
        cts_kpart(c, kp, cts, c["cts_w"], c["cts_base"], lambda t, tap, g: cp_sum(c, cpd, t, (1 * TAPS + tap) * GROUPS + g))  # fmt: skip
        c["in_cm"] = CM_DEV
    elif const_expr(aflag is not None):
        if const_expr(DFR_M5):  # (bound probe, wrong outputs: one die-local producer's flag)
            poll_flags(c, [(aflag, dfr_m5_flag(kp, die), 1)])
        else:
            poll_flags(c, [(aflag, kp * RGS, RGS)])
        c["in_cm"] = CM_DEV
    if const_expr(pf1):
        coef_head(c, v, c["w_kp"])  # (``DRH_PF1``: after the x-in poll, in flight over the norm's ss round)
    if const_expr(eh):
        # (``DFR`` EH) the coefficient units waves < EH_WAVES issued in D-post's sum: in (the norm's barriers hand
        # them to the other waves); nothing else of this CTA's is in flight here
        wait_lds_dma(0)
    stamp(c, 14)
    nfr = None
    if const_expr(dfr_n_on(c["S"], c["tp"])):
        # (``DFR`` N) the coefficient GEMV on u over the ss round, then the norm's end
        rp, wv = stage_norm_u(c, kp, nb=v)
        stamp(c, 1)
        stage_coef(c, v, True)
        nfr = stage_norm_h(c, kp, rp, wv, nb=v)
        c["dfr_nf"] = nfr
    else:
        stage_norm(c, kp, nb=v, xk=c["xhc"] if cts is not None else None)
        stamp(c, 1)
        stage_coef(c, v, True)
    stamp(c, 2)
    if const_expr(c.get("s1_peers") is not None):
        stage_coef_reduce_s1(c, bid)
    elif const_expr(not cp_on(c)):
        stage_coef_reduce(c, bid)
    stamp(c, 3)
    d8_gu_act(c, kp, die, v, d0, nd)
    stamp(c, 5)
    stamp(c, 6)
    d8_down(c, die, bid)
    stamp(c, 7)

    def coef_cf1(idx, g_lo):
        t, tap, g = cf1_item(idx)
        if const_expr(cp_on(c)):
            return cp_sum(c, c["cpart"], t, (1 * TAPS + tap) * GROUPS + g_lo + g, nf=nfr)
        if const_expr(c.get("s1_emu", False)):
            # (``S1SHARD`` EMU, perf-only: side 1 as it is in ``coef``, no tag check; WRONG OUTPUTS)
            at = t * COEF_ROWS + (1 * TAPS + tap) * GROUPS + g_lo + g
            return fx.Float32(bo.buffer_load(rsrc(c["coef"].value), at * 2, vec_width=1, dtype=T.f32, cache_modifier=CM_DEV))  # fmt: skip
        got = c["poll"](
            [(c.get("coef1", c["coef"]), t * COEF_ROWS + (1 * TAPS + tap) * GROUPS + g_lo + g, 1)]
        )  # (``S1SHARD`` shard: side 1 in ``own``)
        return got[0][0].bitcast(fx.Float32)

    tp_sum_conv1(
        c,
        bid,
        c["out"],
        coef_cf1,
        (c["own_dm"], c["peer_dm"], c.get("out_box"), c.get("peer_out")),
    )
    xflag, put_next = c.get("xflag"), c.get("put_next")
    if const_expr(xflag is not None):
        # this CTA's out columns are out: its flag under the next layer's tag (its D-pre)
        flag_release(c, idle_push_waves(c, c.get("out_box")))
        if c["tid"] == 0:
            put_next(xflag, bid, fx.Int32(1))
    stamp(c, 8)


# ---------------------------------------------------------------- the launch
@flyc.jit
def run_dmlp(c):
    """The stages in order; ``c["stages"]`` (a build's, for bisecting) stops after
    that many."""
    bid, n = c["bid"], c["stages"]
    kp = bid % K_PARTS
    stamp(c, 0)
    mc = MLPC and n > 7
    if const_expr(n > 1):
        coef_head(c, bid, c["w_kp"])  # (in flight over the waits of the norm)
    if const_expr(mc):
        # the gate / up head's first units into the ring slots the coefficients leave free
        pl = mlpc_plan(c, bid)
        for u in range_constexpr(pl["n_pre"]):
            pl["issue_g"](u)
        rocdl.sched_barrier(0)
    aflag = c.get("aflag")
    if const_expr(aflag is not None):
        # res and attn_out from this launch (D-pre's and D-post's CTAs of this K part)
        poll_flags(c, [(aflag, kp * RGS, RGS)])
        c["in_cm"] = CM_DEV
    stamp(c, 14)  # the K part's input flags in
    stage_norm(c, kp)
    stamp(c, 1)
    if const_expr(mc):
        stage_coef(c, bid, True, chain=(pl["n_pre"], pl["issue_g"], pl["n_g_head"]))
    elif const_expr(n > 1):
        stage_coef(c, bid, True)
    b0 = conv0_base(c, kp)
    stamp(c, 2)
    if const_expr(n > 2 and c.get("s1_peers") is not None):
        stage_coef_reduce_s1(c, bid)
    elif const_expr(n > 2 and not cp_on(c)):
        stage_coef_reduce(c, bid)
    stamp(c, 3)
    if const_expr(n > 4 and not mc):
        # (over conv0's waits; not over the reduce's: a CTA's polls queue behind its copies
        # issued before them, here MLP_RING units a wave)
        kpart_head(c, bid, c["w_gu"], 2 * c["I"])
    if const_expr(n > 3):
        stage_conv0(c, kp, b0)
    stamp(c, 4)
    if const_expr(mc):
        stage_gu(c, bid, True, slot0=pl["s_g"], chain=(0, pl["issue_d"], pl["n_d_head"]))
    elif const_expr(n > 4):
        stage_gu(c, bid, True)
    stamp(c, 5)
    late = c["S"] >= DOWN_HEAD_LATE_ROWS
    if const_expr((n > 6) and not late and not mc):
        down_head(c, bid)  # (over the activations' waits)
    if const_expr(n > 5):
        stage_act(c, bid)
    stamp(c, 6)
    if const_expr((n > 6) and late and not mc):
        down_head(c, bid)  # (over the staged activations' waits only)
    s_d = 0
    if const_expr(mc):
        s_d = pl["s_d"]
    if const_expr(n > 6):
        if const_expr(c["KD"] > 1):
            stage_down_kp(c, bid, True, slot0=s_d)
        else:
            stage_down(c, bid, True, slot0=s_d)
    stamp(c, 7)
    if const_expr(n > 7):
        if const_expr(c["KD"] > 1):
            down_reduce(c, bid)
            stamp(c, 11)

        def coef_cf1(idx, g_lo):
            t, tap, g = cf1_item(idx)
            if const_expr(cp_on(c)):
                return cp_sum(c, c["cpart"], t, (1 * TAPS + tap) * GROUPS + g_lo + g)
            if const_expr(c.get("s1_emu", False)):
                # (``S1SHARD`` EMU, perf-only: side 1 as it is in ``coef``, no tag check; WRONG OUTPUTS)
                at = t * COEF_ROWS + (1 * TAPS + tap) * GROUPS + g_lo + g
                return fx.Float32(bo.buffer_load(rsrc(c["coef"].value), at * 2, vec_width=1, dtype=T.f32, cache_modifier=CM_DEV))  # fmt: skip
            got = c["poll"](
                [(c.get("coef1", c["coef"]), t * COEF_ROWS + (1 * TAPS + tap) * GROUPS + g_lo + g, 1)]
            )  # (``S1SHARD`` shard: side 1 in ``own``)
            return got[0][0].bitcast(fx.Float32)

        tp_sum_conv1(
            c,
            bid,
            c["out"],
            coef_cf1,
            (c["own_dm"], c["peer_dm"], c.get("out_box"), c.get("peer_out")),
        )
    xflag, put_next = c.get("xflag"), c.get("put_next")
    if const_expr(xflag is not None):
        # this CTA's out columns are out: its flag under the next layer's tag (its D-pre)
        flag_release(c, idle_push_waves(c, c.get("out_box")))
        if c["tid"] == 0:
            put_next(xflag, bid, fx.Int32(1))
    stamp(c, 8)


def run_dmlp_sel(c):
    """``run_dmlp_d8`` where ``d8_on`` holds for the launch (every stage), else ``run_dmlp``."""
    if d8_on(c["S"], c["tp"]) and c["stages"] > 7:
        return run_dmlp_d8(c)
    return run_dmlp(c)


class DMLPBuild(msgspec.Struct, frozen=True):
    tokens: int
    npes: int = 8
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    stages: int = 8  # the stages run (fewer: a bisection build)
    tp: int = TP  # the TP degree the shapes are a rank of (npes: the ranks this launch sums over)


def symbol_params(key) -> dict:
    """A build's kernel symbol parameters beyond the stem's: its TP degree unless 8."""
    return {} if key.tp == 8 else {"tp": key.tp}


def tp_shapes(tp: int, tokens: int) -> dict:
    """The ``c`` entries of a rank's TP-dependent widths (D-MLP's)."""
    return {
        "tp": tp,
        "I": inter(tp),
        "DCH": down_chunks(tokens, tp),
        "KD": down_kparts(tp),
    }


def mlp_shapes(tp: int, tokens: int) -> dict:
    """``tp_shapes`` and D-MLP's ring depth (its context's only: the stages that share
    ``tp_shapes`` keep their own rings)."""
    return {**tp_shapes(tp, tokens), "ring_depth": mlp_ring(tokens, tp)}


def dmlp_context(key: DMLPBuild, lds, args: dict, scratch, sym, peers, rank, tag, layout: dict, sym_layout: dict, layer=None) -> dict:  # fmt: skip
    s, npes = key.tokens, key.npes
    tid = fx.thread_idx.x
    mb = Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP)
    bases = peer_bases(peers, npes)
    dm_off = sym_layout["dm"][0]
    c = {
        "S": s, "W": npes, "tid": tid, "bid": fx.block_idx.x, "lane": tid % WAVE, "wave": tid // WAVE,
        "ring": lds.ring.ptr, "red": lds.red.ptr, "xh": lds.xa.ptr, "xhc": lds.xa.ptr + s * XP,
        "xa": lds.xa.ptr, "ssl": lds.ssl.ptr, "ssw": lds.ssw.ptr, "nf": lds.nf.ptr, "dbuf": lds.dbuf.ptr,
        "cf1": lds.cf1.ptr, "kcf1": lds.kcf1.ptr if FDR_CTS and d8_on(s, key.tp) else None, "put": mb.put, "put_bf": mb.put_bf, "put_words": mb.put_words, "poll": mb.poll, "rank": rank,
        **mlp_shapes(key.tp, s),
        "trace_on": key.trace, "layer": layer, "stages": key.stages,
        "own_dm": preg(sym, dm_off, "dm"), "peer_dm": [preg(base, dm_off, "dm") for base in bases],
        "norm": (args["res"], args["attn_out"], args["w_post"], args["res_out"]),
        "w_kp": args["w_kp"], "base": args["base"], "w_gu": args["w_gu"], "w_down": args["w_down"],
        "out": args["out"],
    }  # fmt: skip
    for region, (off, _) in layout.items():
        c[region[3:]] = sreg(scratch, off, region)  # "dm_cpart" -> c["cpart"]
    if const_expr(DRH_ACTF and d8_on(s, key.tp)):
        # (``DRH_ACTF``) in dm_gpart's bytes, which D8's gate / up does not use: the value slots, then the flags
        assert layout["dm_gpart"][1] >= ACTF_VBYTES + 2 * ACTF_RANKS * ACTF_FL * 8, layout["dm_gpart"]
        c["actv"] = c["gpart"]
        c["actf"] = shift(c["gpart"], ACTF_VBYTES)
    dmc, dmo = sym_layout["dmc"][0], sym_layout["dmo"][0]
    if npes >= RS_NPES:
        c.update(
            out_box=preg(sym, dmo, "dmo"),
            peer_out=[preg(base, dmo, "dmo") for base in bases],
        )
    if npes >= COEF_SHARD_NPES:
        return coef_shard(
            c,
            npes,
            rank,
            preg(sym, dmc, "dmc"),
            [preg(base, dmc, "dmc") for base in bases],
        )
    s1 = s1_mode(npes)
    if s1 == 1:
        return coef_shard_s1(c, npes, rank, preg(sym, dmc, "dmc"), [preg(base, dmc, "dmc") for base in bases])
    if s1 == 2:
        return coef_shard_s1(c, npes, rank)
    return coef_shard(c, npes, rank)


def build_dmlp(key: DMLPBuild):
    """``@flyc.jit`` launcher of D-MLP for ``key.tokens`` rows on a rank of a
    ``key.npes``-way TP group (the shapes a rank's of TP ``key.tp``: I = 28672 / tp).
    Arguments: ``res`` / ``attn_out`` bf16 [S, H],
    ``w_post`` bf16 [H], ``w_kp`` bf16 [2048, H], ``base`` bf16 [2, 2, H], ``w_gu``
    bf16 [2 I, H], ``w_down`` bf16 [H, I], ``res_out`` / ``out`` bf16 [S, H],
    ``scratch`` (``dm_scratch_layout`` bytes), ``sym`` (this rank's peer buffer),
    ``peers`` (the ranks' peer bases, int64 [npes]), ``rank``, ``epoch``, ``layer``."""
    S, npes, tp = key.tokens, key.npes, key.tp
    assert S % BLOCK == 0 and 1 <= S <= MAX_TOKENS
    assert dm_lds_bytes(S, tp) <= LDS_BYTES, (
        f"D-MLP at {S} rows: {dm_lds_bytes(S, tp)} B of LDS, over {LDS_BYTES}: draft.DRAFT_WIDTHS"
    )
    name = kernel_symbol(
        "muse_spark_dmlp", s=S, w=npes, f=key.fault_site, t=int(key.trace), n=key.stages, **symbol_params(key)
    )  # fmt: skip
    keyed = key_tuple(key, SOURCES) + knob_key()
    fault_site, fault_after = key.fault_site, key.fault_after
    layout, sym_layout = dm_scratch_layout(tp), dm_sym_layout(npes)
    Lds = dm_lds(S, tp)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dmlp(
        res: Int64, attn_out: Int64, w_post: Int64, w_kp: Int64, base: Int64, w_gu: Int64, w_down: Int64,
        res_out: Int64, out: Int64, scratch: Int64, sym: Int64, peers: Int64, rank: Int32, epoch: Int64, layer: Int32,
    ):  # fmt: skip
        with guard.scope(
            guard.Guard(epoch, fault_site=fault_site or None, fault_after=fault_after)
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            args = {
                "res": res, "attn_out": attn_out, "w_post": w_post, "w_kp": w_kp, "base": base,
                "w_gu": w_gu, "w_down": w_down, "res_out": res_out, "out": out,
            }  # fmt: skip
            c = dmlp_context(key, lds, args, scratch, sym, peers, rank, step_tag(epoch, layer), layout, sym_layout, layer=layer)  # fmt: skip
            run_dmlp_sel(c)

    @flyc.jit
    def launch(
        res: Int64, attn_out: Int64, w_post: Int64, w_kp: Int64, base: Int64, w_gu: Int64, w_down: Int64,
        res_out: Int64, out: Int64, scratch: Int64, sym: Int64, peers: Int64, rank: Int32, epoch: Int64, layer: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        dmlp(
            res, attn_out, w_post, w_kp, base, w_gu, w_down, res_out, out, scratch, sym, peers, rank, epoch, layer,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch
