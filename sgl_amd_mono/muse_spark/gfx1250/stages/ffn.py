# SPDX-License-Identifier: Apache-2.0
"""K3 on gfx1250: one Muse Spark layer from the experts' input to the next layer's
attention input, for S = ``tokens`` rows on a rank of the TP 8 / EP 8 group. Per
token and each of its picks this rank holds, the chain of the normal gfx1250 expert
path (aiter's A8W4 TDM grouped MoE + Muse's finalize) on the experts as SGLang keeps
them on gfx1250 (``prepare_gfx1250_a8w4_weights``: w13 gate / up rows interleaved
then 16 x 16 byte-tile shuffled, w2 tile shuffled, n32k4 E8M0 scales)::

    x (bf16: K2's pre-expert-normed pooled input)
      -> MX FP8 (E4M3, E8M0 a 32-value block, RoundUp; ``stages.mxfp4``)
      -> gate / up on the scaled FP4 x FP8 WMMA (fp32)
      -> silu(gate) up in fp32 (sigmoid through tanh, as aiter's epilogue)
      -> MX FP8 again (no bf16 rounding first)
      -> down on the scaled WMMA -> y (bf16, a row a (token, slot))
      -> the finalize: v = bf16(y pen_w), out += score v / sqrt(mean v^2 + 1e-8)
         over the slots in order -> bf16 partial rows
      -> pushed to every rank, summed in rank order (the one-stage all-reduce) -> bf16
      -> the unpooler (rank r's rows r HIDDEN / npes .., bf16 after the fp32 sum),
         gathered into every rank
      -> the FFN boundary: post_input = bf16(branch pfw), nb = bf16(post_input
         rstd) (eps 1e-8), stream = alpha stream + beta nb (fp32, in place), the
         next layer's pre-attention norm (eps 1e-5, weight npw) -> bf16; on the
         last layer the stream is rounded to bf16 before that norm

The experts' work is grouped by expert. Every CTA builds the step's plan in LDS
(a ballot a local expert over rounds of WAVE picks; a pick's column is its rank
among its expert's picks), then the picked experts' columns are cut into column
tiles of 16 (a WMMA's N). The ug items (64 interleaved w13 rows: 32 mids) and the dn
items (32 w2 rows) are tile-major, spread as contiguous ranges over the CTAs; the
waves split K (UG_CHUNKS chunks of 128 a wave) and their accumulators are summed in
wave order through LDS. A WMMA takes the weights as A (FP4, rows = M) and the staged
columns as B (FP8, columns = N); a 32-row super-row's E8M0 scales are one word a
lane (n32k4), tile 0 / 1 selected by the scale lane half.

Stages (CTA map in ``k3_bases``; every wait points to an earlier stage, all CTAs
co-resident)::

    plan    every CTA
    ug      n_tiles x UG_T items: mids -> ``k3_mid`` blocks (FP8 codes + scale)
    dn      n_tiles x DN_T items: y rows -> ``k3_y``
    fin     S x AR_PARTS tasks on CTAs S ..: the finalize, the push to every rank's
            ``ffn`` region, the rank-ordered sum -> ``k3_fbuf`` + a flag
    unpool  the rank's row tiles on the CTAs past the fin tasks: rows pushed to every
            rank's ``unp`` region
    bnd     S tasks on CTAs 0 ..: the whole row's boundary -> stream, attention input
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.guard import FLAG_BYTES
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    CM_SYS,
    WAVE_OFFSETS,
    ballot,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    fp8_words_to_bf16_pk8,
    fresh,
    hw_rsq,
    lane_gather,
    load_ptr64,
    popcount,
    read_lane_i32,
    clock,
    rsrc,
    uniform,
    uniform64,
    wave_incl_scan,
    wmma_bf16,
)
from sgl_amd_mono.common.plan import BLOCKS, PAIR_BYTES, THREADS, WAVES, cdiv, pair_layout
from sgl_amd_mono.common.sync import MASK_OOB, POLL_MAX, Addr, Mailbox, _spin, preg, shift
from sgl_amd_mono.muse_spark.gfx1250.config import (
    FP8R,
    LAYERS,
    TP,
    EXPERTS,
    HIDDEN,
    INTER,
    LAYER_SLOTS,
    LOCAL_EXPERTS,
    MAX_TOKENS,
    MOE_HIDDEN,
    MXFP4_GROUP,
    POST_EPS,
    RMS_EPS,
    TOP_K,
)
from sgl_amd_mono.muse_spark.gfx1250.device import (
    ATTNX_OROT,
    OROT_T,
    ROT,
    TRACE_WAITS,
    K2_XND,
    ATTN_COLS,
    FLAG_STRIDE,
    PF_LINE,
    PIPE2,
    PUSH_SET,
    acquire_loads,
    async_copy4,
    async_copy4_at,
    async_copy16,
    async_copy16_at,
    hw_rotation,
    l2_prefetch_gvs,
    lds_addr,
    lds_dma_16,
    lds_load4,
    lds_load16,
    pin64,
    pin_add,
    poll_flags,
    rank_base,
    release_stores,
    stamp,
    wait_lds_dma,
    wait_xcnt,
    wave_rank,
    wstamp,
)
from sgl_amd_mono.muse_spark.gfx1250.die import DIE_BLOCKS, XCDS, cta_die, rank_up, xcd_of
from sgl_amd_mono.muse_spark.gfx1250.layout import BND2, BX, K1_XDAF, K1_XMB_PAIRS, K1_XREP, K1_XSN, K1_XSN_WORDS, TRACE_LAYERS, TRACE_SLOTS, XINS_W, k1_scratch_layout
from sgl_amd_mono.muse_spark.gfx1250.stages.mxfp4 import (
    fp8_byte,
    fp8_word,
    lanes_before,
    mx8_scale,
)

POOL_PARTS = 8  # the pooler's K parts (post_attn.P_PARTS)
# weight super-rows a CTA keeps in flight in the ug / dn loops: 2 (two register slots) or 4
K3_SLOTS = int(os.environ.get("SGLANG_AMD_MONO_K3_SLOTS", "2"))
# SGLANG_AMD_MONO_RSAG3=1: the experts' all-reduce (fin) as a reduce-scatter + all-gather, as post_attn's: a fin
# thread pushes its partial pair to the rank owning those columns (MOE_HIDDEN / npes a rank) only; the owner sums
# the ranks' partials (rank order, one rounding) and pushes the result to every rank's ``fred``.
RSAG = os.environ.get("SGLANG_AMD_MONO_RSAG3", "0") == "1"
# SGLANG_AMD_MONO_UNP_FULL=1: every rank unpools whole rows (all UNP_TASKS row tiles of the unpooler, which the
# model keeps replicated: ``post_expert_proj``) into its own scratch ``k3_unpl``, on every CTA (a fin CTA after its
# fin task), and the boundary reads them there: the unpooled rows take no exchange (no AG4). The rank reads the
# whole unpooler (67 MB) instead of its slice (8.4 MB). SGLANG_AMD_MONO_PF_UNP=1 (with it): the CTAs without a fin
# task prefetch the unpooler into GL2 while the fin tasks wait for the ranks' partials, once every fin task saw
# its token's y rows (``k3_pflag``: the rank's dn reads are over).
# (lane VXKT V1 tree: replicated unpool on by default at TP4; SGLANG_AMD_MONO_UNP_FULL=0 is the AG form)
# (config.FP8R sets it: the W8A16 unpooler is replicated)
UNP_FULL = FP8R or os.environ.get("SGLANG_AMD_MONO_UNP_FULL", "1" if TP == 4 else "0") == "1"
# SGLANG_AMD_MONO_K3_FINV (TP4; default 0): the unpool CTAs read the experts' all-reduce result (``k3_fbuf``: every
# unpool CTA all of it, 64 KB at 8 rows) as plain loads after wave 0 drops the CTA's cached lines below device scope
# (``inv_dev``), instead of device-scope loads.
K3_FINV = TP == 4 and os.environ.get("SGLANG_AMD_MONO_K3_FINV", "0") == "1"
# SGLANG_AMD_MONO_K3_FREP (TP4; default 1): the fin CTAs store ``k3_fbuf`` this many times, unpool CTA b reads copy
# (b / 8) % FREP (an XCD's CTAs over the copies, if CTAs go to the XCDs in turn).
K3_FREP = int(os.environ.get("SGLANG_AMD_MONO_K3_FREP", "1")) if TP == 4 else 1
assert K3_FREP in (1, 2, 4, 8), K3_FREP
# SGLANG_AMD_MONO_K3_FSYM (TP4; default 0): ``k3_fbuf`` in this rank's uncached peer buffer (``fbs``), stored and
# staged at system scope (every unpool CTA's copies from memory past the L2s, as the fork's FIN staging), instead of
# the L2-cached scratch.
K3_FSYM = TP == 4 and os.environ.get("SGLANG_AMD_MONO_K3_FSYM", "0") == "1"
assert not (K3_FSYM and K3_FREP > 1), "fbs holds one copy"
# SGLANG_AMD_MONO_K3_UROT (TP4; default 0): unpool CTA b stages the pass's rows starting at row (b / 8) % rows, so an
# XCD's CTAs do not all request the same lines at once.
K3_UROT = TP == 4 and os.environ.get("SGLANG_AMD_MONO_K3_UROT", "0") == "1"
FBUF_REP_W = MAX_TOKENS * MOE_HIDDEN // 2  # dwords a copy of ``k3_fbuf``
# SGLANG_AMD_MONO_K3_PLAIN (default 1 at every TP size): a standalone K3 launch (no routing flag: K2 ran
# in an earlier launch) reads the picks, the scores and K2's MX FP8 expert input with plain loads. A launch starts with
# its caches invalidated, so the data of earlier launches needs no device scope, and every CTA reads the same 33 KB of
# input (8 rows): plain, an XCD's L2 serves its CTAs after the first; device-scope, each CTA's reads go to memory.
K3_PLAIN = os.environ.get("SGLANG_AMD_MONO_K3_PLAIN", "1") == "1"
# SGLANG_AMD_MONO_K3_UNPW_BAR (default 1 at every TP size): an unpool CTA's first job's weights (128 KB a
# CTA into registers) go out once every wave of the CTA is past its dn items (a barrier), not as each wave finishes.
# Without it, at 8 rows the 128 unpool CTAs ended their dn items ~3.5 us after the fin and idle CTAs (real routing, same
# dn work): their early waves' unpooler loads shared the CU's memory path with the late waves' dn streams. Measured
# (node-e, K3 alone, npes=4, 8 rows, us/layer p50): uniform 52.75 / 53.48 -> 50.73 / 50.56, real 45.54 / 45.42 -> 41.05
# / 43.19, correlated20 41.06 -> 37.11; bit-identical
K3_UNPW_BAR = os.environ.get("SGLANG_AMD_MONO_K3_UNPW_BAR", "1") == "1"
# SGLANG_AMD_MONO_K3_FINQ (TP4; default 0): at S >= 8 (WA == TOP_K) only the fin CTA's WA active waves poll the
# token's y rows / sums of squares / scores; the idle waves (the push's, ``FIN_IDLE``) issue no polls (they re-polled
# one clamped column of every y row and the token's ss / score lines, at device scope, with the 4 part CTAs).
K3_FINQ = int(os.environ.get("SGLANG_AMD_MONO_K3_FINQ", "0")) if TP == 4 else 0
PF_UNP = UNP_FULL and os.environ.get("SGLANG_AMD_MONO_PF_UNP", "0") == "1"
# SGLANG_AMD_MONO_K3_UP3 (TP4, with UNP_FULL; default 0): UNP_FULL v3, every unpooler byte read before the fin flags.
# v1 issued them after the flags on every CU (~72 GB/s a CU), ahead of the fin result's staging: the fin CTAs'
# whole two jobs, the other CTAs' second job and a dead tile's loads joined into the first (a forced wait), so the
# rows landed 4-6 us after the flags instead of ~1.2 [measured, node-e uf13, real +2.2 us/layer]. v3: the jobs go
# on the CTAs without a fin task only (slot s: jobs s, s + stride, s + 2 stride, ``ku`` <= 3); job 0's weights
# into registers behind the dn items (``K3_UNPW_BAR``) as before; once the rank's dn reads are over (``k3_pflag``,
# put by every fin task once its token's y rows are in) job 1's into registers and job 2's by async copies into
# the wave's ring (free after the dn; a live job only: a CTA-uniform branch, no address past the unpooler). After
# the flags: the rows' staging, then the jobs' WMMAs and own-row stores. Bitwise (the same products and sums).
# (MONO-A S4, FIN1) SGLANG_AMD_MONO_K3_UP3_TP8 (default 0): v3 at TP 8 too (the TP-4 job geometry: at 8 rows both TPs
# run 4 fin tasks a token, 32 fin CTAs, the jobs on the 224 others)
K3_UP3_TP8 = TP == 8 and os.environ.get("SGLANG_AMD_MONO_K3_UP3_TP8", "0") == "1"
K3_UP3 = (TP == 4 or K3_UP3_TP8) and UNP_FULL and os.environ.get("SGLANG_AMD_MONO_K3_UP3", "1") == "1"
UP3_PITCH = MOE_HIDDEN // WAVES * 2 + 16  # LDS bytes a staged unpooler row's wave slice (16 B skew)
# SGLANG_AMD_MONO_K3_UP3_GUARD (diagnostic, with K3_UP3; default 0): every UP3 copy's global range and every UP3
# put's index is checked against its buffer first; a lane out of range skips it and writes (1, address, gtask,
# layer) to its CTA's slot of site 0 (job 2's weights) / 1 (the rows) / 2 (the unpl puts) / 3 (the pflag put) in
# ``k3_up3g`` (int64 [BLOCKS][4 sites][4]).
K3_UP3G = K3_UP3 and os.environ.get("SGLANG_AMD_MONO_K3_UP3_GUARD", "0") == "1"
# SGLANG_AMD_MONO_K3_UP3E (with K3_UP3; default 0, lane VXKT): jobs 1 / 2's weights go out right after the CTA's own dn
# items (behind job 0's), not once the rank's dn reads are over (``k3_pflag``). On a rank whose dn ends before the
# busiest rank's (EP skew ~7.5 us at real picks) HBM idles until the busiest rank's y rows arrive; v3 loaded the
# unpooler (~256 KB a CTA at ~72 GB/s a CU: ~3.5 us) only after them, so the fin flags found the weights still in
# flight and the flags' poll queued behind them. On the busiest rank the weights now share HBM with its own dn tail.
# Same products, same sums: bitwise.
K3_UP3E = K3_UP3 and os.environ.get("SGLANG_AMD_MONO_K3_UP3E", "1") == "1"
# SGLANG_AMD_MONO_K3_UP3J2 (with K3_UP3; default 0, lane VXKT): the 2 BLOCKS unpool jobs go 2 a CTA on every CTA, fin
# CTAs too, job bid + BLOCKS k. Job 0's weights sit in registers and job 1's in the wave's ring, so a CTA holds 64
# VGPRs of unpooler weights a lane, where UP3 holds 128 (its jobs 0 / 1). That room is for the next K1's tiles.
#   1: a fin CTA issues its jobs' weights after its fin task.
#   2: it issues them at its own dn end, before the fin task's polls, which then queue behind the 256 KB.
#   3: 1 on the busiest rank (the most expert tiles: its peers' y rows are in by its own dn end, so its fin runs at
#      once and its weights after), else 2 (the fin waits for the busiest rank's y rows: the weights drain meanwhile).
#      Every CTA's plan counts each rank's distinct picked experts (``plan_busiest``), so no rank waits on another.
# Same products and sums, so bitwise.
K3_UP3J2 = int(os.environ.get("SGLANG_AMD_MONO_K3_UP3J2", "3")) if K3_UP3 else 0
assert K3_UP3J2 in (0, 1, 2, 3), K3_UP3J2
J3_BM = EXPERTS - 16  # (K3_UP3J2 = 3) ``cnt_of``'s unused tail: the picked experts' bitmap (EXPERTS / 32 words) ..
J3_FLAG = EXPERTS - 1  # .. and this rank's busiest flag (1: run the fin task before the unpool weights)
J3S_FLAG = EXPERTS - 2  # (K3_J3S) .. and this rank's near-busiest flag (its own word: J3_FLAG's meaning is frozen)
# SGLANG_AMD_MONO_K3_J3S (default 0 = off; K3_UP3J2 = 3), the H2 lever "skew-aware fin gating": a rank within that many
# expert tiles of the busiest count (``plan_busiest``: own >= max - K3_J3S, the busiest itself included) is "near": its
# EP skew is small, so the busiest rank's y lands while its fin CTAs' weights still drain and their y polls queue
# behind them (up to ~1.3 us). There a fin CTA issues only job 1's ring copies (128 KiB) before its fin task and job
# 0's register loads after it; far ranks keep both before, the busiest keeps both after. Same weights, same rows,
# only the issue time moves: bitwise.
K3_J3S = int(os.environ.get("SGLANG_AMD_MONO_K3_J3S", "0")) if K3_UP3J2 == 3 else 0
assert 0 <= K3_J3S <= 64, K3_J3S
# SGLANG_AMD_MONO_K3_UP3J2F (with K3_UP3J2; default 0): the 2 jobs share one K loop. The fin rows (the WMMAs' B) are
# read from LDS once a step for both jobs, where the job-by-job loop reads them twice; job 1's weights are read a step
# from the ring. It costs a second accumulator live in the loop. Each job's sums are taken in the same order: bitwise.
K3_UP3J2F = K3_UP3J2 > 0 and os.environ.get("SGLANG_AMD_MONO_K3_UP3J2F", "1") == "1"
# SGLANG_AMD_MONO_K3_LEAF (with K3_UP3; default 0, lane VXKT, for the next K1's post norm): each unpool job publishes
# ``stage_bnd``'s first-norm thread leaf of its 16-row tile for every token it holds. pp_k = bf16(u_k fw_k), with u_k
# the bf16 the job stores to ``unpl`` and fw_k = pfw[16 gtask + k]; leaf = pp_0 pp_0 + pp_1 pp_1 + .. + pp_15 pp_15,
# summed in that order with a separate multiply and add (stage_bnd's own chain, so bitwise against bnd thread gtask's
# sum). One tagged pair a (tile, token) in ``k3_leaf``, pair gtask MAX_TOKENS + token (a K1 thread's 8 tokens: 64
# contiguous bytes), stored after the job's rows; no flag.
#   1: one leaf a (tile, token).
#   2 (K3_UP3J2): a CTA's 2 tiles are stage_bnd lanes l and l + 16 of one wave w (slot s = 16 w + l, its block): the
#      CTA adds them, leaf(32 w + l) + leaf(32 w + l + 16) (stage_bnd's xor-16 level, same operands), and publishes
#      one pair a (slot, token), pair s MAX_TOKENS + token: a K1 polls 2048 pairs (256 slots x 8 tokens).
#   3: 2, with the slots placed by die (s = 128 die + rank on the die, ``die.rank_up``: a wave group's 16 CTAs on one
#      die), and the group's first CTA (l = 0) combines them: one wave polls the group's 16 x 8 pairs (die-local),
#      takes stage_bnd's xor 8 / 4 / 2 / 1 levels (``butterfly``, same lanes: lane l holds slot 16 w + l) and stores
#      the wave sums, a pair a (w, token), in ``k3_leafw`` (pair w MAX_TOKENS + token; one copy: per-die copies gained
#      nothing, K1b g8): a K1 polls 128 pairs (16 waves x 8 tokens) and sums them in w order. The combiner re-polls
#      at s_sleep ``LEAF_GAP``, its done pairs masked: one wave a group polls (not DEV_GAP's every-CTA flags).
K3_LEAF = int(os.environ.get("SGLANG_AMD_MONO_K3_LEAF", "3")) if K3_UP3 else 0  # (UNP_FULL: K3_UP3 implies it)
assert K3_LEAF in (0, 1, 2, 3), K3_LEAF
assert not (K3_LEAF and K3_UP3G), "K3_LEAF: the guarded unpool puts (K3_UP3_GUARD) are not covered"
assert K3_LEAF < 2 or K3_UP3J2, "K3_LEAF 2 / 3: a CTA's 2 sibling tiles (K3_UP3J2)"
# SGLANG_AMD_MONO_K3_L4 (default 0; K3_LEAF = 3), the V2SK contract's L4, K-part-aligned unpool jobs: leaf slot
# s = 32 (bid & 7) + (bid >> 3), so u's K1 K part q (rows 1024 q .., slots 32 q .. 32 q + 31) comes from the 32 CTAs
# bid = q (mod 8) -- one XCD, the XCD of K1's K-part q CTAs (``pre_attn``: bid = kpart mod K_PARTS) -- and a wave
# group's 16 slots sit on one XCD (die-local). Which CTA computes a slot moves; every slot's tiles and leaf words
# stay: bitwise.
K3_L4 = K3_LEAF == 3 and os.environ.get("SGLANG_AMD_MONO_K3_L4", "1") == "1"
assert not K3_L4 or BLOCKS == 32 * 8, BLOCKS  # (32 CTAs an XCD: slot 32 (bid & 7) + (bid >> 3) covers 0 .. BLOCKS - 1)
# SGLANG_AMD_MONO_K3_PH7 (default 0; K3_UP3, not K3_FCHUNK), the contract's L1, progressive h7: each wave polls only
# the fin part holding its K slice (tokens 0 .. S - 1, a lane each), copies its slice's rows and runs its WMMAs, with
# no CTA-wide wait for the last part (a wave reads only the rows it copied; the ring is per wave). A wave's K order
# and the wave-order sum are unchanged: bitwise.
K3_PH7 = K3_UP3 and os.environ.get("SGLANG_AMD_MONO_K3_PH7", "0") == "1"
# SGLANG_AMD_MONO_K3_L3 (default 0; K3_DRF with K3_UP3J2 at 8 rows), the contract's L3, rank-aware fin roles: the
# fin CTAs (2 S AP = 64 at 8 rows: AP = 4) start at 16, not 8. At 8 rows K2's xn / route tasks run on CTAs 0 .. 15
# (late into K3: SKEW +0.45 ug / +0.36 dn) and ``item_range`` gives CTAs 128 .. 255 an extra ug item whenever this
# layer's n_tiles is odd (UG_T = BLOCKS / 2); CTAs 16 .. 127 carry neither, so the 64 fin CTAs fit there whatever the
# count (the rank-aware choice is the same every layer at this shape). The bnd tasks stay on today's CTAs (the die-1
# blocks of 8 .. 8 + 2 S: ``k1_late``'s list is unchanged). A fin task's work and its buffer positions (t, part) do
# not depend on its CTA: bitwise.
K3_L3 = K3_UP3J2 > 0 and os.environ.get("SGLANG_AMD_MONO_K3_L3", "1") == "1"
# SGLANG_AMD_MONO_K3_H2HOLD (default 0; K3_UP3J2 = 3), the H2 lever "push before drain": on the plan's busiest rank
# (``cnt_of[J3_FLAG]``, CTA-uniform) a CTA without a fin task holds its unpool weights' issue for about that many
# shader cycles after its dn items (its y pushes are issued by then), so its 256 KiB burst does not queue the pushes'
# landing on the peers (the HOP2 harness: loads issued right after a producer's pushes raise H2 ~1.3 us even at
# npes 1). s_sleep units of 64 cycles, no poll: bounded by construction. Only the issue time moves: bitwise.
K3_H2HOLD = int(os.environ.get("SGLANG_AMD_MONO_K3_H2HOLD", "0")) if K3_UP3J2 == 3 else 0
assert 0 <= K3_H2HOLD <= 20000, K3_H2HOLD
# SGLANG_AMD_MONO_K3_FDR (default 0; K3_UP3J2 = 3 without K3_J3S), the fin-drain lever: on the plan's busiest rank a
# fin CTA issues the first K3_FDR of the 16 rows of its job-1 ring copies right after its dn items (before its fin
# task), and the other rows with job 0's loads after it, so less of its 256 KiB streams after the last fin task. The
# same copies into the same LDS rows; only their issue times move: bitwise.
K3_FDR = int(os.environ.get("SGLANG_AMD_MONO_K3_FDR", "0")) if K3_UP3J2 == 3 else 0
assert 0 <= K3_FDR <= 16 and not (K3_FDR and K3_J3S), (K3_FDR, K3_J3S)  # (16: the whole ring before the fin task)


def h2_hold():
    """(K3_H2HOLD) about K3_H2HOLD shader cycles of s_sleep (64 cycles a unit, at most 127 units an instruction); no
    loop variable at the call site (the caller is a dynamic if's body)."""
    n = K3_H2HOLD // 64
    for _ in range_constexpr(n // 127):
        rocdl.s_sleep(127)
    if const_expr(n % 127 > 0):
        rocdl.s_sleep(n % 127)
# SGLANG_AMD_MONO_K3_FDJ0 (default 0; K3_UP3J2 = 3 without K3_J3S), the fin-drain lever's job-0 form: on the plan's
# busiest rank a fin CTA issues the first K3_FDJ0 of job 0's UNP_STEPS register loads (K steps) right after its dn items
# (before its fin task), the other steps after it, so less of its 256 KiB streams after the last fin task. The same
# loads into the same registers; only their issue times move: bitwise. (The busy = 0 branch already carries w0 through
# the fin task.) With K3_FDR (job 1's ring rows) the two forms add up: FDR 16 + FDJ0 8 = the whole block before it.
K3_FDJ0 = int(os.environ.get("SGLANG_AMD_MONO_K3_FDJ0", "8")) if K3_UP3J2 == 3 else 0
# SGLANG_AMD_MONO_K3_UP3J2_PROBE / _PROBEK (ISA probe builds, never run): that many VGPRs a lane (a multiple of 4; K1
# tiles' fragments are 16 a tile) loaded before the CTA's unpool (PROBE) or before its ug / dn items (PROBEK) and
# consumed after the unpool, to read the register room off the merged-layer ISA.
K3_UP3J2_PROBE = int(os.environ.get("SGLANG_AMD_MONO_K3_UP3J2_PROBE", "0")) if K3_UP3J2 else 0
K3_UP3J2_PROBEK = int(os.environ.get("SGLANG_AMD_MONO_K3_UP3J2_PROBEK", "0")) if K3_UP3J2 else 0
assert K3_UP3J2_PROBE % 4 == 0 and K3_UP3J2_PROBEK % 4 == 0, (K3_UP3J2_PROBE, K3_UP3J2_PROBEK)
assert not (K3_UP3 and (K3_FSYM or K3_FINV or K3_UROT or K3_FREP > 1 or PF_UNP)), "K3_UP3 stages k3_fbuf as default"
# SGLANG_AMD_MONO_K3_SENT (default 3 at every TP size), a bit mask of K3's cross-GPU hand-offs as
# sentinel words (``sync.Mailbox``
# ``put_sent_*`` / ``poll_sent_words``: a bf16 pair a 4 B word, no tag word, half the bytes): 1 the fin partials
# (``ffn_s``, read and re-armed by the fin thread of those columns), 2 the unpooled rows (``unp_s``, by the bnd
# thread). The re-arm lands before the readers' release (the fin flag; the bnd's x flag or the launch's end), which
# every rank's next push to the word follows. The host arms the regions (``post_attn.sym_init``): a runner must
# call it. Bit 2 excludes defer_k1 and bnd32 (``build_k3`` asserts). [measured, node-e, 8 rows, gap 8] bitwise (the
# outputs' shas equal SENT=0's; 100k-call stress errs 0); K3 alone real -0.8 us/layer; merged layer full 32K -0.95,
# sliding -0.15. Nothing in the fin or unpool push / poll reads the TP size (W sources a word, the same element
# order and sums; ``k3_sym_layout`` holds ``ffn_s`` / ``unp_s`` at every TP size); TP8 / EP8 is unmeasured (its
# first npes-8 runs gate it). Default 1 with UNP_FULL (VXKT V1 tree: no unp_s with UNP_FULL), else 3, at every TP size.
K3_SENT = int(os.environ.get("SGLANG_AMD_MONO_K3_SENT", "1" if UNP_FULL else "3"))
assert K3_SENT in (0, 1, 2, 3), K3_SENT
# SGLANG_AMD_MONO_K3_FIN_LATE (K3_SENT bit 1; default 0; JOIN B2, any TP size: nothing in it reads the TP size): a fin
# thread re-arms its ``ffn_s`` words after the fin flag, then releases them, instead of right after its poll: the
# re-arm stores (SYS scope) no longer sit in the fbuf release that gates the fin flag (the unpool CTAs' wait).
# Bitwise (store order only).
K3_FIN_LATE = os.environ.get("SGLANG_AMD_MONO_K3_FIN_LATE", "0") == "1"
assert not K3_FIN_LATE or K3_SENT & 1, K3_SENT
# SGLANG_AMD_MONO_K3_BND_LATE (lane HOP2's 197b00b form, carried with K3_BNDJ; K3_SENT bit 2; default 0; any TP size):
# the bnd thread re-arms its ``unp_s`` words after its x pushes and attn_out stores, right before the stream stores and
# the release that already ends the task, instead of right after its poll: the re-arm stores (SYS scope, 16 B pieces)
# no longer sit ahead of x in the wave's store queue. The same release orders them ahead of every rank's next push to
# the words. Bitwise (store order only).
K3_BND_LATE = os.environ.get("SGLANG_AMD_MONO_K3_BND_LATE", "0") == "1"
assert not K3_BND_LATE or K3_SENT & 2, K3_SENT
# (layout.BX) the next K1 reads the unpooled rows: every word has many readers, so no sentinel unp (no re-arm)
assert not BX or not (K3_SENT & 2 or UNP_FULL), ("BX: the unp rows as tagged pairs (K3_SENT bit 2 off, UNP_FULL 0)", K3_SENT)
# (layout.BND2) two readers of every unpooled word (the bnd task once a die): no sentinel unp (no re-arm), the BND_FIN map
assert not BND2 or not (K3_SENT & 2 or UNP_FULL or K3_BND_LATE), ("BND2: the unp rows as tagged pairs (K3_SENT bit 2 off)", K3_SENT)
# (MONO-A M1b) SGLANG_AMD_MONO_K3_BND_NOREL (K1_XDAF, without BND_LATE; default 0): in a merged launch whose layer ends
# with the launch (``c["ends_launch"]``, set by ``layer.build_layer``), the bnd does not wait for its stream (``res``)
# stores: their only reader is the next launch's K2 boundary, which stream order already puts after them, and the next
# K1 reads x from the pairs (data as flag), not from ``res``. Saves the wait on the bnd CTAs, which run K1 head tasks
# next. Bitwise (the same stores). Never in a layer loop (its next layer reads ``res`` in the same launch).
K3_BND_NOREL = os.environ.get("SGLANG_AMD_MONO_K3_BND_NOREL", "0") == "1"
# SGLANG_AMD_MONO_MUSE_FOLD (TP4 / TP8; default "": off; the runner's fold kinds): the peer buffer carries the K2 fold's
# partial regions (``k2p_s`` / ``k2s_s``, K2Build.fold), after the guard flags that follow the layout's other
# regions. Off: the T3 layout. On or off: the same guard flag offset (a build constant), so a non-fold launch's ISA
# is the T3 layout's
FOLD_SYM = TP in (4, 8) and os.environ.get("SGLANG_AMD_MONO_MUSE_FOLD", "") != ""
# SGLANG_AMD_MONO_K3_XFIRST (default 1) / K3_MIDFIRST (TP4; default 0; A/B): a CU's loads queue behind its own earlier async
# copies (~72 GB/s a CU, the draft agent's node-e probe), so a poll or a staged read issued right behind a ring
# prologue (16 waves x 8 KB) waits ~1.8 us for it. XFIRST: the ug's x loads (``xq_all_loads``) go out before the ug
# prologue; MIDFIRST: the dn's mids poll (``stage_mid_q``) runs before the dn prologue (which then streams after the
# mids). Bitwise (the same loads and products, issued in another order). [measured, node-e hof13, d34, 8 rows,
# us/layer p50, two rounds] real b0 41.27 / 41.24, XFIRST 40.52 / 40.66, MIDFIRST 41.88 / 41.93 (the dn weights
# then land after the mids); uniform b0 50.04, XFIRST 49.83, MIDFIRST 50.74. MIDFIRST=2: only the mids poll's first
# round goes out ahead of the dn prologue (``poll_issue``), its re-polls after (``poll_wait``): a CTA whose mids
# are all in when it gets there (the tile's latest ug CTA, whose dn is the tile's last) sees them at once, and the
# dn weights still stream during the wait (<= POLL_MAX specs a thread: 8 rows; else the default order).
K3_XFIRST = os.environ.get("SGLANG_AMD_MONO_K3_XFIRST", "1") == "1"  # default on at every TP size (main, hof13)
K3_MIDFIRST = int(os.environ.get("SGLANG_AMD_MONO_K3_MIDFIRST", "0")) if TP == 4 else 0
assert K3_MIDFIRST in (0, 1, 2), K3_MIDFIRST
# SGLANG_AMD_MONO_K3_UGPRE / K3_DNPRE (lane KS2, default 0 = off): only this many of a wave's ring-prologue chunks go
# out before the expert input's wait (ug, K3_PFX 2's hold path, the K-split rounds) / the dn's mids poll (the dn
# K-split rounds); the prologue's other chunks go out right after it. A CU's later loads queue behind its own async
# copies (~72 GB/s a CU): x's DMA / the mids poll wait for the whole prologue (16 waves x 8.5 KB) before they
# land. Bitwise: the same copies into the same ring slots in the same order, only split around the wait.
# (any TP size, opt-in: nothing here reads the TP size; TP8 / EP8 unmeasured, its CPU spill gate and npes-8 runs gate it)
K3_UGPRE = int(os.environ.get("SGLANG_AMD_MONO_K3_UGPRE", "0"))
K3_DNPRE = int(os.environ.get("SGLANG_AMD_MONO_K3_DNPRE", "0"))
assert K3_UGPRE >= 0 and K3_DNPRE >= 0, (K3_UGPRE, K3_DNPRE)
assert not (K3_DNPRE and K3_MIDFIRST), "K3_DNPRE splits the default order's prologue"
# SGLANG_AMD_MONO_K3_DNJ (lane KS2 (d), default 0 = off; bits): the dn's mids poll (``stage_mid_q``) as a masked poll
# (``Mailbox.poll_issue_masked`` / ``poll_wait_masked``, JOIN): 1 its re-polls load only the specs still stale (the
# others read past the buffer: no traffic), so a CTA's re-poll rounds (512 threads x 72 B at 8 rows, ~23 CTAs on
# one tile's lines) stop queueing in front of its own ring copies; 2 the first round as plain loads (no device-scope
# serialization on the lines the tile's CTAs all read; a stale copy fails the tag, the re-polls are device scope).
# Bitwise: the same words land (a skipped spec keeps the words it already had with the current tag).
K3_DNJ = int(os.environ.get("SGLANG_AMD_MONO_K3_DNJ", "0"))  # (any TP size, opt-in: the mids are this GPU's)
assert K3_DNJ in (0, 1, 3), K3_DNJ
assert not (K3_DNJ and K3_MIDFIRST == 2), "K3_MIDFIRST 2 issues the unmasked first round"
# SGLANG_AMD_MONO_MUSE_FFNJ (default 0; bits; any TP size): the dn K-split rounds' mids hand-off in the
# per-k-block form (an FC2 k-block waits only for the FC1 tiles it reads).
# 1: the mids poll's first round goes out ahead of the dn ring prologue and is waited after it (the K3_MIDK form,
# masked under K3_DNJ): the poll's round trip no longer queues behind the prologue's copies. 2: a K range waits only
# for its own mids: wave w stages the mid blocks of K quarter w // 4 (columns w % 4 and w % 4 + 4), counts itself in
# its quarter's LDS word, and a K-split wave streams once the quarters of its K range are counted, with no workgroup
# barrier. Bitwise: the same words land in the same LDS slots and the same products accumulate in the same order.
FFNJ = int(os.environ.get("SGLANG_AMD_MONO_MUSE_FFNJ", "0"))
assert FFNJ in (0, 1, 2, 3), FFNJ
# SGLANG_AMD_MONO_MUSE_FFNJ_DNPRE=1 (default 0; any TP size; read at import, not in a build key: a cache dir
# an arm): under FFNJ bit 1 (the mids poll's first round ahead of the dn ring prologue, its wait after it) only K3_DNPRE
# of a wave's prologue chunks go out between that first round and the wait, the rest right after the wait (K3_DNPRE's
# split, which the FFNJ 1 order otherwise skips). A CU's re-polls of the mids then queue behind those chunks only, not
# behind every wave's whole prologue (~8.5 KB a wave). Bitwise: the same copies into the same ring slots in the same
# order, only split around the wait.
FFNJ_DNPRE = os.environ.get("SGLANG_AMD_MONO_MUSE_FFNJ_DNPRE", "0") == "1"
assert not FFNJ_DNPRE or (FFNJ & 1 and K3_DNPRE > 0), "SGLANG_AMD_MONO_MUSE_FFNJ_DNPRE splits FFNJ 1's prologue by K3_DNPRE"
# SGLANG_AMD_MONO_MUSE_L1FFN=1 (default 0; NUMERICS CLASS (approved 12-25): the split-K
# join-free down projection): K3's experts without the ug -> dn join (``K3_WAVE`` 2, <= 8 rows). A CTA keeps its ug
# items' mids (its contiguous range of (tile, 32-mid block) units) in LDS (``l1m``), streams W2's K-slice of those
# blocks for all of the tile's rows and stores fp32 partial y rows a (segment, super-row) (``stage_l1_dn``,
# ``k3_l1p``), flagged once a segment (``k3_l1f``). The dn items' CTAs (``dn_tile_slot``) sum a super-row's partials
# in K order (producer slots ascending, VR's byte-cut order) and finish it as ``dn_epilogue`` (``stage_l1_red``): the
# y rows and sums of squares the fin task reads, so fin, buddy and FIN_PARTS are unchanged. A step with more than
# ``L1_TILES`` column tiles takes the join form (every CTA computes the same plan, so the branch is grid-uniform).
L1FFN = os.environ.get("SGLANG_AMD_MONO_MUSE_L1FFN", "0") == "1"
L1_TILES = 8  # (<= 4 items a CTA: a segment's blocks fit two 128-K chunks; <= 4 dn items a CTA: one item a wave group)
# SGLANG_AMD_MONO_K3_UGROT (TP4; DIAGNOSTIC, default 0): the ug item ranges rotated by this many CTA slots (CTA bid
# takes slot (bid + UGROT) % BLOCKS's items), to tell whether a CTA's persistently late ug stream follows its items
# (memory side) or stays with the CTA (CU side). Not bitwise at odd item counts (a moved item may change K split).
K3_UGROT = int(os.environ.get("SGLANG_AMD_MONO_K3_UGROT", "0")) if TP == 4 else 0
assert 0 <= K3_UGROT < 256, K3_UGROT
# SGLANG_AMD_MONO_K3_DIESLOT=1 (TP4, under a constant role rotation SGLANG_AMD_MONO_MUSE_ROT=0..7; default 0): the
# expert item slots (ug ``item_range``, dn ``item_range`` / ``dn_tile_slot``) go to the CTAs by base die, die 1's
# CTAs slots 0 .. BLOCKS / 2 - 1 and die 0's the rest, each die's in die rank order (``k3_slot``). A slot's range,
# its count and so its K split are unchanged; only the CU that runs it moves (bitwise). A tile's ug producers and dn
# consumers then share a die but at the tile that straddles the halves, and at an odd tile count the last
# ``total % BLOCKS`` slots' extra item runs on die 0 alone: die 0 hosts the router front under
# SGLANG_AMD_MONO_MUSE_FOLD_FRONT_DIES=1, so its K3 CTAs see the picks a die crossing earlier.
# (any TP size, opt-in: the remap reads BLOCKS and ROT only, the expert items per slot are the plan's at every EP size)
K3_DIESLOT = os.environ.get("SGLANG_AMD_MONO_K3_DIESLOT", "0") == "1"
assert not K3_DIESLOT or ROT in tuple("01234567"), f"K3_DIESLOT needs a constant SGLANG_AMD_MONO_MUSE_ROT (got {ROT!r})"
# SGLANG_AMD_MONO_K3_FDIE (any TP size, the UNP_FULL=0 fin / unpool form without K3_DRF / K3_UP3, under a constant
# SGLANG_AMD_MONO_MUSE_ROT; default 0): the roles after the dn (fin tasks, unpool jobs, bnd tasks) are numbered by die,
# ``k3_fslot``: die FDIE - 1's CTAs take ids 0 .. BLOCKS / 2 - 1 in die rank order (``k3_slot``'s rank), the other
# die's CTAs the rest. ``k3_bases``' fin tasks (ids S .. S + S AP) and unpool jobs (ids 0 .. S, S + S AP ..) then sit
# on one die while they fit its BLOCKS / 2 CTAs (8 rows: 32 + 64), so an unpool CTA's poll of the S AP fin flags has
# no cross-die producer (np8 trace: fin summed -> every unpool CTA's flags in, 2.0 us p50; a die-local fan-in
# is ~0.9 us loaded and any cross-die member ~2.3 [M]), and the staged fin rows were written on the same
# die. Only the CU that runs a task moves: bitwise. 1 = die 0, 2 = die 1.
K3_FDIE = int(os.environ.get("SGLANG_AMD_MONO_K3_FDIE", "0"))
assert K3_FDIE in (0, 1, 2), K3_FDIE
assert not K3_FDIE or ROT in tuple("01234567"), f"K3_FDIE needs a constant SGLANG_AMD_MONO_MUSE_ROT (got {ROT!r})"


def k3_slot(bid):
    """CTA role ``bid``'s expert item slot: ``bid``, or under ``K3_DIESLOT`` its die-major slot. Role R runs on XCD
    (R - ROT) & 7 (device.py), XCDs 0-3 on die 0 (die.py); its die rank is (R >> 3) * 4 + XCD % 4."""
    if not K3_DIESLOT:
        return bid
    x = (bid - fx.Int32(int(ROT))) & 7
    rank = (bid >> 3) * 4 + (x & 3)
    return (x < 4).select(rank + fx.Int32(BLOCKS // 2), rank)


def k3_fslot(bid):
    """(``K3_FDIE``) CTA role ``bid``'s id for the roles after the dn: die FDIE - 1's CTAs 0 .. BLOCKS / 2 - 1 in die
    rank order (``k3_slot``'s), the other die's BLOCKS / 2 ..; a bijection on 0 .. BLOCKS - 1."""
    x = (bid - fx.Int32(int(ROT))) & 7
    rank = (bid >> 3) * 4 + (x & 3)
    on = (x < 4) if K3_FDIE == 1 else (x >= 4)
    return on.select(rank, rank + fx.Int32(BLOCKS // 2))
# SGLANG_AMD_MONO_K3_WPAD / K3_SPAD (TP4; BENCH-ONLY, default 0): bytes added to the per-expert stride of the MXFP4
# weights (w13 and w2) / of their E8M0 scales (s13 and s2), so the same expert items sit at other addresses (k3bench
# --wpad / --spad lays the tables out to match): does a persistently late ug item stay late at another address?
K3_WPAD = int(os.environ.get("SGLANG_AMD_MONO_K3_WPAD", "0")) if TP == 4 else 0
K3_SPAD = int(os.environ.get("SGLANG_AMD_MONO_K3_SPAD", "0")) if TP == 4 else 0
assert K3_WPAD % 256 == 0 and K3_SPAD % 256 == 0, (K3_WPAD, K3_SPAD)
assert not (K3_SENT & 1 and RSAG), "RSAG3's owner pushes and polls tagged pairs"
assert not (K3_SENT & 2 and UNP_FULL), "UNP_FULL pushes no unpooled rows"
# (FP8R) the W8A16 unpooler uses UNP_FULL's register-load form on every CTA
assert not FP8R or (UNP_FULL and not K3_UP3 and not PF_UNP), (
    "SGLANG_AMD_MONO_MUSE_FP8R: SGLANG_AMD_MONO_UNP_FULL=1 without K3_UP3 / PF_UNP", UNP_FULL, K3_UP3, PF_UNP,
)
# W8A16 unpooler forms, each bitwise against the plain form (same weights, rows, sums and order):
#   BPRE: a boundary CTA issues its own loads with the unpooler's first weights, before the fin flags' wait.
#   STE: a boundary CTA stages its fp32 stream in ``xcol`` (``STE_OFF``) after its WMMAs.
#   FUSE: a CTA's two jobs share one pass over the staged rows (``unp_fused``), one push round.
#   PIPE (8 tokens): row copies in WMMA step order; each step pair waits for its own copies only.
#   PFB: the fin CTAs also store the fin result in PIPE's copy order (``k3_fbufp``), 512 contiguous bytes a copy.
STE_OFF = 8 * (MOE_HIDDEN // 2 + 4)  # (STE) the stream's first float in xcol: past 8 staged rows (UNP_PITCH each)


def pipe_on(tokens: int) -> bool:
    """(PIPE) the rows' copies in WMMA step order (8 tokens a pass)."""
    return all((unp_tokens(tokens) == 8, WAVE == 32, not (K3_FCHUNK and not UNP_FULL), MOE_HIDDEN // WAVES == 32 * UNP_STEPS, UNP_STEPS % 2 == 0))  # fmt: skip


def pfb_on(tokens: int, b: dict, fp8: bool) -> bool:
    """(PFB) Whether the fin CTAs also store the fin result in PIPE's copy order (``k3_fbufp``)."""
    return all((FP8R, K3_FREP == 1, not K3_FSYM, not b.get("drf", False), pipe_on(tokens), unp_fuse_on(b, fp8)))  # fmt: skip


def unp_fuse_on(b: dict, fp8: bool) -> bool:
    """(FUSE) the CTA's two jobs in one pass: two one-pass fp8 jobs, job 1's wave tiles in xcol."""
    return all((fp8, b["ku"] == 2, b["unp_passes"] == 1, K3_PUBXP == 1, not K3_UROT, k3_lds_floats()["xcol"] >= RED_SLOT_FLOATS))  # fmt: skip

# ---------------------------------------------------------------- the plan
COLS = MAX_TOKENS  # picking columns an expert can have: a token picks it at most once
TILE_COLS = 16  # columns an expert item takes: the WMMA's N
TILES_PER_EXPERT = COLS // TILE_COLS  # 4
MAX_TILES = LOCAL_EXPERTS * TILES_PER_EXPERT
# Ring-buddy experts (``K3Build.buddy``, EP4 and EP8): rank r also holds a copy of rank r - 1's LOCAL_EXPERTS experts
# (their addresses in ``k3_budtab``), and every rank derives the same owner of each picked expert from the step's
# picks (``plan_buddy_map``): x[h] of home h's distinct picked experts (its highest-indexed) go to rank h + 1, the x
# minimising the busiest rank's count. An expert's whole y is computed on its owner, so the hops are EP's; which
# rank's bf16 partial an expert's term joins changes with the routing. A rank owns at most LOCAL_EXPERTS experts a
# step (the cap never exceeds the busiest home's count), so the plan keeps EP's slots: the owned experts in global
# order, slot -> expert in ``cnt_of[BUD_RAW ..]`` (own expert e: e, the copy of rank r - 1's expert e:
# LOCAL_EXPERTS + e).
# SGLANG_AMD_MONO_MUSE_K3_BUDDY=1: the runner loads the copies (integ) and builds K3 / the layer with buddy=True
K3_BUDDY_ENV = os.environ.get("SGLANG_AMD_MONO_MUSE_K3_BUDDY", "0") == "1"
BUD_MAP = LOCAL_EXPERTS + MAX_TOKENS * TOP_K  # buddy ``cnt_of``: counts, the held table, the expert -> slot map (EXPERTS) ..
BUD_RAW = BUD_MAP + EXPERTS  # .. then the slot -> local expert table (LOCAL_EXPERTS)
# SGLANG_AMD_MONO_MUSE_K3_PLANREG (default 0): the K3 plan from registers. Buddy builds take the owner map on every
# wave (``plan_buddy_map_reg``: no LDS map, none of its three barriers); at S <= TILE_COLS every build lists its
# tiles (one an expert) from registers before the plan's one barrier (no second barrier, no count reload + scan).
# Same map, tiles, counts and picks: outputs unchanged. (Lane SKEW's kp3d 30d9510 + kp3f 98d0e22, whole copies only.)
K3_PLANREG = os.environ.get("SGLANG_AMD_MONO_MUSE_K3_PLANREG", "0") == "1"


# ---------------------------------------------------------------- the experts
CHUNK = 128  # k of one scaled WMMA
UG_CHUNKS = MOE_HIDDEN // CHUNK // WAVES  # chunks a wave: the waves split K
DN_CHUNKS = INTER // CHUNK // WAVES
XS_LDS_MAX = 16  # tokens an unpool pass stages in LDS
XQW = MOE_HIDDEN // 4  # FP8 code words of a staged column (four codes a word)
XQP = XQW + 4  # LDS words a staged column: the 16 B skew spreads the columns' banks
XSW = MOE_HIDDEN // MXFP4_GROUP // 4  # its E8M0 scales, four a word (a 128-K chunk's)
XS_BASE = TILE_COLS * XQP  # the staged scales' first word in ``xcol``
MID_W = 9  # mailbox pairs a mid block: eight words of four FP8 codes, the E8M0 code
UG_T = (
    INTER // 32
)  # ug items a column tile: 32 mids each (64 interleaved gate / up rows)
DN_T = MOE_HIDDEN // 32  # dn items a column tile: 32 y rows each (one super-row)
MID_PAIRS = UG_T * MID_W  # a (token, slot)'s mid blocks
W_ROW_BYTES = MOE_HIDDEN // 2  # a packed FP4 row (w13 and w2 alike: K = 4096)
W_SCALE_COLS = MOE_HIDDEN // MXFP4_GROUP  # a row's E8M0 scales
TILE_BYTES = 16 * W_ROW_BYTES  # a 16-row byte tile of the shuffled weights
SR_SCALE_BYTES = 32 * W_SCALE_COLS  # a 32-row n32k4 scale super-row
ACC = 8  # fp32 accumulator values a lane (16 x 16 / WAVE)
RED_WT = (
    WAVE * ACC + ACC
)  # a wave's tile in ``red`` (floats): 32 lanes x 8, lanes 16.. 32 B further
RED_SLOT_FLOATS = (
    WAVES * RED_WT + 64
)  # one tile's accumulators of every wave, padded 256 B
RED_SLOTS = 8  # two parities x four tiles (ug); dn uses 2 x 2
assert (
    RED_SLOT_FLOATS % 64 == 0
    and 48 + (WAVES - 1) * RED_WT + WAVE * ACC + ACC <= RED_SLOT_FLOATS
)
# (L1FFN) partial segments: a CTA slot's first tile (id = the slot), then tile boundary b's straddling slot (id
# BLOCKS + b, b < L1_TILES - 1: a slot's <= 4 items span <= 2 tiles)
L1_COLS = 8  # a tile's columns at <= 8 rows
L1_SEGS = BLOCKS + L1_TILES
L1_SR_FLOATS = 2 * 2 * L1_COLS * 8  # a segment's super-row partial: [tile t][half h][column][8 rows] fp32
L1P_BYTES = L1_SEGS * DN_T * L1_SR_FLOATS * 4
L1M_CODE_WORDS = 2 * 2 * L1_COLS * 32  # ``l1m``: [segment][chunk slot][column][a 128-K chunk's 32 code words] ..
L1M_WORDS = L1M_CODE_WORDS + 2 * 2 * L1_COLS  # .. then the chunk scale words [segment][chunk slot][column]
W2_BYTES = MOE_HIDDEN * W_ROW_BYTES  # an expert's W2 codes: the dn K-slice loads' buffer range (past it: 0, no traffic)


def red_at(slot, w, lane):
    """Wave ``w``'s lane ``lane`` accumulators of tile slot ``slot`` in ``red`` (float index).
    The lanes past 16 sit 32 B further and slot k of a group of four 64 B further, so the 32
    lanes of one column's reduction (four slots x two lane halves x four row pairs) read 64
    distinct banks."""
    return (
        slot * RED_SLOT_FLOATS
        + (slot % 4) * 16
        + w * RED_WT
        + lane * ACC
        + (lane // 16) * ACC
    )


# ---------------------------------------------------------------- fin / unpool / bnd
AR_PARTS_MAX = 8
UNP_ROWS = 16  # unpooler rows an unpool task: the WMMA's M
UNP_TASKS = HIDDEN // UNP_ROWS  # 512 row tiles, 1 / npes of them a rank
LEAF_SIB = WAVE // 2  # (K3_LEAF >= 2) slots a stage_bnd wave (its 32 tiles: lanes l, l + 16)
LEAF_GROUPS = UNP_TASKS // WAVE  # stage_bnd's waves over the row tiles (16)
LEAF_CW = 2  # (K3_LEAF = 3) the combiner's wave (waves 0 / 1 fold the leaves)
LEAF_GAP = 2  # (K3_LEAF = 3) the combiner's re-poll s_sleep (~128 clocks; DEV_GAP 16 is ~0.6 us at 1.72 GHz)
LEAF_TS = 16  # (K3_LEAF = 3, trace builds) int64 stamps a group a layer in ``k3_leaft`` (``leaf_combine``)
assert K3_LEAF < 2 or (BLOCKS * 2 == UNP_TASKS and LEAF_GROUPS * LEAF_SIB == BLOCKS), (BLOCKS, UNP_TASKS)
assert K3_LEAF < 2 or WAVE_OFFSETS[0] == LEAF_SIB, WAVE_OFFSETS  # (the CTA's add is stage_bnd's first level)
assert K3_LEAF < 3 or (DIE_BLOCKS % LEAF_SIB == 0 and LEAF_CW < WAVES), DIE_BLOCKS
UNP_STEPS = MOE_HIDDEN // WAVES // 32  # bf16 WMMA steps a wave
# (K3_FDJ0 = UNP_STEPS: the whole of job 0 before the fin task)
assert 0 <= K3_FDJ0 <= UNP_STEPS and not (K3_FDJ0 and K3_J3S), (K3_FDJ0, K3_J3S)
UNP_PITCH = MOE_HIDDEN // 2 + 4  # LDS floats a staged unpool row (16 B skew)
BND_ELEMS = HIDDEN // THREADS  # 16 elements a thread of a token's row
assert WAVE == 32, "the gfx1250 K3 maps a 32-value MX block onto a wave32"
assert XQW == 2 * THREADS and INTER == MOE_HIDDEN and UG_CHUNKS >= 1 and DN_CHUNKS >= 1
assert MOE_HIDDEN % (CHUNK * WAVES) == 0 and XSW * 4 * 32 == MOE_HIDDEN
assert MOE_HIDDEN == 8 * THREADS and HIDDEN == 16 * THREADS and TOP_K == 8
assert LOCAL_EXPERTS % WAVES == 0 and UNP_STEPS >= 1
assert MAX_TOKENS % TILE_COLS == 0 and BND_ELEMS == 16 and DN_T % (4 * WAVE) == 0
MAX_PICKS = MAX_TOKENS * TOP_K


def tile_cols(tokens: int) -> int:
    """Columns a tile can hold at this width: a tile's rounds of x / mid staging."""
    return min(TILE_COLS, tokens)


# SGLANG_AMD_MONO_FIN_PARTS: fin tasks a token at S <= 8 (default 4; 8: twice the CTAs push the experts'
# all-reduce, half the unpool CTAs take two jobs each)
FIN_PARTS = int(os.environ.get("SGLANG_AMD_MONO_FIN_PARTS", "0"))
assert FIN_PARTS in (0, 2, 4, 8), FIN_PARTS
FIN8_MAX = 4  # 8 fin tasks a token up to this width (FIN_PARTS=0: 8, then 4 up to FIN4_MAX rows, then 2)
# (4 tasks a token keep ``fin_push_idle`` and leave the unpool a third of the CTAs at 16 rows, two jobs each: the
# layer bench is faster at 9, 12 and 16 rows than with 2 tasks a token, with the same output bits)
FIN4_MAX = 16
# A wave's loads wait for the acknowledgements of the cross-GPU stores it issued before them, so a
# task that pushes and then polls its peers sees their data late. Two role splits (default on; 0: the first forms):
# SGLANG_AMD_MONO_FIN_IDLE: a fin task's partial goes out from the CTA's idle waves (``fin_push_idle``, where the
# part leaves enough of them: 4 tasks a token); the waves that poll the ranks' partials issue no cross-GPU store.
FIN_IDLE = os.environ.get("SGLANG_AMD_MONO_FIN_IDLE", "1") == "1"
# SGLANG_AMD_MONO_BND_FIN: the bnd tasks on the first S fin CTAs (their pushes are long acknowledged by
# then) instead of CTAs 0 .. S, whose unpool job pushes its rows right before the bnd's poll.
BND_FIN = os.environ.get("SGLANG_AMD_MONO_BND_FIN", "1") == "1"
# SGLANG_AMD_MONO_BND_DRES (TP4; default 0): a bnd task followed by the next layer's K1 in the launch stores the
# fp32 stream after its x flag (``stage_bnd``), so the release before the flag waits for attn_out alone
BND_DRES = TP == 4 and os.environ.get("SGLANG_AMD_MONO_BND_DRES", "0") == "1"
# K1_XDAF (layout.py): the x pairs' region, from the x flag's (both in K1's scratch)
K1_XMB_DELTA = (k1_scratch_layout()["k1_xmb"][0] - k1_scratch_layout()["k1_xflag"][0]) if K1_XDAF else 0
# (NEXTL_XS) the sentinel x words' region, from the x flag's
K1_XSN_DELTA = (k1_scratch_layout()["k1_xsn_s"][0] - k1_scratch_layout()["k1_xflag"][0]) if K1_XSN else 0


def ar_parts(tokens: int) -> int:
    """fin / AR tasks a token (``MOE_HIDDEN / parts`` columns each): S x parts CTAs
    spread the pushes and polls; every other CTA (the S bnd CTAs too) unpools."""
    if FIN_PARTS and tokens <= 8:
        return FIN_PARTS
    return 8 if tokens <= FIN8_MAX else (4 if tokens <= FIN4_MAX else 2)


def unp_tokens(tokens: int) -> int:
    """Tokens an unpool pass (a job's B columns)."""
    return min(tokens, XS_LDS_MAX)


def fin_ppt(parts: int) -> int:
    """Column pairs a fin thread (1 or 2: a poll spec of at most two pairs). ``SGLANG_AMD_MONO_FIN_PPT2=1``: two
    whenever the part's columns allow, so each push is a 16 B store (a CTA's remote stores stream faster than
    with 8 B ones), on half the threads."""
    ppt = cdiv(MOE_HIDDEN // parts // 2, THREADS)
    if (
        os.environ.get("SGLANG_AMD_MONO_FIN_PPT2", "1") == "1"
        and (MOE_HIDDEN // parts) % 4 == 0
    ):
        ppt = 2
    assert ppt in (1, 2), ppt
    return ppt


def k3_bases(tokens: int, npes: int, yd: bool = True) -> dict:
    """K3's CTA map: the bnd tasks on CTAs 0 .. S, the fin tasks (``ar_parts`` a
    token) from ``fin0`` to ``unp0``; the unpool jobs on every other CTA (unpool slot
    u: CTAs 0 .. S, then ``unp0`` ..), ``unp_stride`` slots taking ``ku`` jobs each,
    so a fin CTA's polls wait behind no unpool weights. ``UNP_FULL``: every row tile,
    on every CTA (job bid + BLOCKS k). ``yd`` (K3_DRF): the build's K3 key takes the YD fin form."""
    parts = ar_parts(tokens)
    fin0 = tokens
    drf = drf_on(tokens, yd)
    nfin = tokens * parts * (2 if drf else 1)  # (K3_DRF: a copy of every fin task a die)
    unp0 = fin0 + nfin
    stride = BLOCKS if (UNP_FULL and not K3_UP3) or K3_UP3J2 else BLOCKS - nfin
    tasks = UNP_TASKS if UNP_FULL else UNP_TASKS // npes
    passes = cdiv(tokens, unp_tokens(tokens))  # token passes: a job each
    assert UNP_TASKS % npes == 0 and stride > 0, (
        f"K3 at {tokens} rows needs more than the {BLOCKS} resident CTAs"
    )
    if K3_UP3:
        assert passes == 1 and cdiv(tasks, stride) <= 3, (tokens, passes, tasks, stride)
    if K3_UP3J2:  # (every CTA's 2 jobs live: no dead-job branch)
        assert tasks * passes == 2 * BLOCKS, (tasks, passes)
    return {
        "ar_parts": parts,
        "fin0": fin0,
        "bnd0": fin0 if BND_FIN else 0,  # the bnd tasks' first CTA
        "unp0": unp0,
        "unp_stride": stride,
        "unp_tasks": tasks,
        "unp_passes": passes,
        "unp_jobs": tasks * passes,  # (row tile, token pass) pairs over the unpool CTAs
        "ku": cdiv(tasks * passes, stride),
        **({"drf": True} if drf else {}),
    }


def k3_scratch_layout() -> dict:
    """K3's scratch regions, name -> (byte offset, bytes), sized for MAX_TOKENS: the
    mid blocks and y rows a (token, slot), a flag a (token, AR part), the dn items'
    sums of squares of the finalized values a (token, slot, item), and the
    all-reduce's result as plain bf16 words (``k3_fbuf``, read by async LDS copies)."""
    return pair_layout(
        [
            ("k3_mid", MAX_TOKENS * TOP_K * MID_PAIRS),
            ("k3_y", MAX_TOKENS * TOP_K * MOE_HIDDEN // 2),
            ("k3_fflag", MAX_TOKENS * AR_PARTS_MAX * (2 if K3_DRF else 1)),  # (K3_DRF: a copy a die)
            ("k3_ss", MAX_TOKENS * TOP_K * DN_T),
            ("k3_fbuf", K3_FREP * MAX_TOKENS * MOE_HIDDEN // 4 * (2 if K3_DRF else 1)),  # (K3_DRF: a copy a die)
            ("k3_nscal", MAX_TOKENS * 2),  # a token's (post rstd, pre rstd) for the next K1 (deferred)
            ("k3_ugq", 2),  # (unused on gfx1250: no ug queue)
            ("k3_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS),
            ("k3_unpl", MAX_TOKENS * HIDDEN // 2),  # UNP_FULL: this rank's whole unpooled rows (tagged bf16 pairs)
            ("k3_pflag", MAX_TOKENS * AR_PARTS_MAX),  # PF_UNP: a fin task's flag once its token's y rows are in
        ]
        # ``K3Build.buddy`` (EP4 and EP8): a layer's row (layer % LAYER_SLOTS) of the buddy copies' addresses, w13 /
        # s13 / w2 / s2 of rank r - 1's experts, int64, written by the host once the copies are loaded
        + [("k3_budtab", LAYER_SLOTS * 4)]
        + ([("k3_up3g", BLOCKS * 16)] if K3_UP3G else [])
        # (L1FFN) the partial y rows [segment][super-row][t][h][column][8 rows] fp32, then a tagged flag a segment
        + ([("k3_l1p", L1_SEGS * DN_T * L1_SR_FLOATS // 2), ("k3_l1f", L1_SEGS)] if L1FFN else [])
        # (K3_LEAF) leaf pairs: 1 [row tile][token]; 2 / 3 [slot][token]; 3 also the wave sums, [w][token]
        + ([("k3_leaf", (UNP_TASKS if K3_LEAF == 1 else BLOCKS) * MAX_TOKENS)] if K3_LEAF else [])
        + ([("k3_leafw", LEAF_GROUPS * MAX_TOKENS)] if K3_LEAF == 3 else [])
        # (K3_LEAF = 3, trace builds) the combiners' cycle stamps, [layer % TRACE_LAYERS][w][LEAF_TS] int64
        + ([("k3_leaft", TRACE_LAYERS * LEAF_GROUPS * LEAF_TS)] if K3_LEAF == 3 else [])
        # (layout.BND2) a token's flag (FLAG_STRIDE pairs apart): its second bnd copy has read the old stream (``res``)
        + ([("k3_bnd2f", MAX_TOKENS * FLAG_STRIDE)] if BND2 else [])
        # (PFB) the fin result for 8 tokens in PIPE's copy order (last: no other region moves)
        + ([("k3_fbufp", 8 * MOE_HIDDEN // 4)] if FP8R else []),
        align=256,
    )  # fmt: skip


def k3_sym_layout(npes: int) -> dict:
    """A rank's peer-symmetric regions, name -> (byte offset, bytes): ``attn`` and
    ``ffn`` [source rank][token][width / 2] bf16 pairs, ``unp`` [token][HIDDEN / 2]
    (each rank's unpooled rows from that rank), then K2's regions. Must equal
    post_attn.sym_layout (the same names, order and formula). The guard's flags
    (``FLAG_BYTES``) sit at ``k3_sym_flags(npes)``, the end of the regions below;
    ``FOLD_SYM``'s regions follow the flags, so the flags' offset (a build constant)
    and every non-fold build of a fold server stay the T3 layout's."""
    base = _k3_sym_base(npes)
    out = dict(base)
    if FOLD_SYM:
        fold = pair_layout(
            [
                # (FOLD_SYM) ``K2Build.fold``: K2's fold partials as fp32 sentinel words (post_attn ``fold_ix``), two
                # layer-parity copies of [source][token][MOE_HIDDEN + EXPERTS]: ``k2p_s`` the og terms (pooled, then
                # logits), ``k2s_s`` the stream terms
                ("k2p_s", npes * MAX_TOKENS * (MOE_HIDDEN + EXPERTS)),
                ("k2s_s", npes * MAX_TOKENS * (MOE_HIDDEN + EXPERTS)),
            ],
            align=256,
            start=k3_sym_flags(npes) + FLAG_BYTES,
        )
        out.update(fold)
    if ATTNX_OROT:
        # (ATTNX_OROT) the o all-reduce's sentinel words, per-layer slots rotated by step: [step % 3][layer][source]
        # [o CTA][token < OROT_T][slot][16 columns] bf16 pairs a 4 B word (a pair here holds two words). After the
        # flags and any FOLD_SYM region: the flags' offset (a build constant of every K2 / K3 build) stays
        start = max([k3_sym_flags(npes) + FLAG_BYTES] + [o + b for k, (o, b) in out.items() if k not in base])
        out.update(pair_layout([("attn_rot_s", 3 * LAYERS * npes * OROT_T * ATTN_COLS // 4)], align=256, start=start))
    return out


def k3_sym_flags(npes: int) -> int:
    """The guard flags' byte offset in a rank's peer buffer (``flags_offset``): the end of the non-fold regions."""
    return max(off + nbytes for off, nbytes in _k3_sym_base(npes).values())


def k3_sym_bytes(npes: int) -> int:
    """A rank's peer buffer bytes: the regions and the guard's flags."""
    return max([k3_sym_flags(npes) + FLAG_BYTES] + [off + nbytes for off, nbytes in k3_sym_layout(npes).values()])


def _k3_sym_base(npes: int) -> dict:
    """``k3_sym_layout`` without ``FOLD_SYM``'s regions (the T3 layout)."""
    return pair_layout(
        [
            ("attn", npes * MAX_TOKENS * ATTN_COLS // 2),
            ("ffn", npes * MAX_TOKENS * MOE_HIDDEN // 2),
            ("unp", MAX_TOKENS * HIDDEN // 2),
            # (TP-expert regions of the gfx950 build; kept so the offsets match post_attn's)
            ("midx", MAX_TOKENS * TOP_K * MID_PAIRS),
            # (the gfx950 build's y-direct regions; here) ``K3_YD``'s [half][token][slot][MOE_HIDDEN / 2] y rows as
            # sentinel words (bf16 pairs; the region holds twice that: its pair size kept the offsets) and
            # [half][token][slot][DN_T] sums of squares as tagged pairs (not a sentinel region: a fin part each
            # reads them), two layer-parity halves of YD_HALF tokens
            ("yd_s", MAX_TOKENS * TOP_K * MOE_HIDDEN // 2),
            ("ssd", MAX_TOKENS * TOP_K * DN_T),
            # (a region of the gfx950 build's sharded pooler, not written here; kept so the offsets stay)
            ("poolx", POOL_PARTS * MAX_TOKENS * MOE_HIDDEN // 2),
            # the K-sharded boundary (post_attn ``kshard``)
            ("kss", MAX_TOKENS * POOL_PARTS * 8 * 4),
            ("vx2", MAX_TOKENS * HIDDEN // 2),
            ("lgx", POOL_PARTS * MAX_TOKENS * EXPERTS),
            ("poolq", POOL_PARTS * MAX_TOKENS * MOE_HIDDEN // 4),
            ("poolf", MAX_TOKENS * MOE_HIDDEN // 2),
            ("scx", MAX_TOKENS * TOP_K),
            # the attention all-reduce's all-gather half (``SGLANG_AMD_MONO_RSAG``): [token][HIDDEN / 2], each
            # rank's reduced column block from that rank
            ("ared", MAX_TOKENS * HIDDEN // 2),
            # the experts' all-reduce's all-gather half (``SGLANG_AMD_MONO_RSAG``): [token][MOE_HIDDEN / 2]
            ("fred", MAX_TOKENS * MOE_HIDDEN // 2),
            # the sharded pooler: every rank's rows of the pooled row, summed over the K parts on their rank:
            # [token][MOE_HIDDEN], an fp32 value a pair
            ("poolr", MAX_TOKENS * MOE_HIDDEN),
        ]
        + [
            # (at every TP size: one layout, TP4's offsets as they were) K2's partial o rows as sentinel words
            # (post_attn): two layer-parity copies of [source][o CTA][token][slot][8 words]
            ("attn_s", npes * MAX_TOKENS * ATTN_COLS // 2),
            # ``K3_FSYM``: the experts' all-reduce result (``k3_fbuf``'s layout) in the uncached buffer
            ("fbs", MAX_TOKENS * MOE_HIDDEN // 4),
            # ``K3_SENT``: ``ffn`` and ``unp`` as sentinel words (a bf16 pair a word, the same element order)
            ("ffn_s", npes * MAX_TOKENS * MOE_HIDDEN // 4),
            ("unp_s", MAX_TOKENS * HIDDEN // 4),
        ],
        align=256,
    )


# SGLANG_AMD_MONO_K3_WAVE: how a CTA's waves take the expert (ug / dn) items. 0 (this module's default): the waves
# split an item's K and their accumulators are summed through LDS; 1: a wave runs whole items over the full K,
# the next chunks' weights in a register FIFO; 2 (the server's default, ``muse_spark/spec.py``): the same with the
# weights through the wave's own LDS ring of async copies (it reads K2's staged MX FP8 input, so it needs an
# ``xq_pre`` build, as the runner's layer is).
K3_WAVE = int(os.environ.get("SGLANG_AMD_MONO_K3_WAVE", "0"))
# the wave-owned items' async LDS ring (``K3_WAVE == 2``): a wave's weights stream through
# its own ring of chunk slots (``global_load_async_to_lds``: no VGPRs in flight, counted by asynccnt);
# a super-row's chunk takes tiles 0 / 1 (lo, hi) x 32 lanes x 16 B, then its 32 scale words
SR_SLOT_BYTES = 4 * 512 + 128
K3W_RING_UG = int(
    os.environ.get("SGLANG_AMD_MONO_K3W_RING_UG", "2")
)  # ug chunks a wave holds (3: the item form's ring a half deeper, at <= 8 rows: the unpool rows' xcol sized to the
# width pays for it; the raw ring then runs laps that do not divide an item's chunks, ``raw_order``)
RING_W_BYTES = (
    K3W_RING_UG * 2 * SR_SLOT_BYTES
)  # a wave's ring (dn: twice the chunks, one super-row each)


def k3_lds_floats(bf16_exp: bool = False, buddy: bool = False, tokens: int = 0) -> dict:
    """K3's LDS, name -> floats (ints for the plan), independent of the width (``buddy``: ``cnt_of`` as
    ``BUD_MAP`` / ``BUD_RAW`` lay it out) except with K3W_RING_UG > 2 (``tokens``: the unpool rows' share of
    ``xcol``, one pass of the width)."""
    use_ring = K3_WAVE == 2 or bf16_exp
    unp_rows = XS_LDS_MAX
    if K3W_RING_UG > 2:
        assert 0 < tokens <= 8, f"K3W_RING_UG={K3W_RING_UG}: a deeper ring fits LDS at <= 8 rows ({tokens})"
        unp_rows = unp_tokens(tokens)
    assert not K3_BNDJ or unp_rows * UNP_PITCH >= WAVES * BNDJ_WAVE_FLOATS, "K3_BNDJ: the bnd waves' LDS in xcol"
    return {
        # (the LDS ring build reduces nothing across waves: fin / unpool use one slot)
        "red": (1 if use_ring else RED_SLOTS) * RED_SLOT_FLOATS,
        # a tile's FP8 columns + their scales; the unpool passes' rows
        "xcol": max(XS_BASE + TILE_COLS * XSW, unp_rows * UNP_PITCH),
        "misc": max(UNP_ROWS * XS_LDS_MAX, 2 * WAVES * TILE_COLS),  # dn's wave partials
        "sums": 2 * WAVES,  # ``block_sum``'s wave sums
        "pick_of": LOCAL_EXPERTS
        * COLS,  # expert e's column j: its pick (token TOP_K + slot)
        "cnt_of": BUD_RAW + LOCAL_EXPERTS if buddy else EXPERTS,  # expert e's picks (then the held table ..)
        "start_of": 4,  # (unused on gfx1250)
        "tile_of": MAX_TILES,  # column tile i: e COLS + its first column
        "nt": 4,
        "pw": MOE_HIDDEN
        // 2,  # the post-expert norm weight (bf16 pairs), staged by the plan
        "ring": WAVES * RING_W_BYTES // 4 if use_ring else 4,
        # ``K3_YDBM``: a CTA's staged y words ([pick][item][64 B]) and sums of squares ([pick][item])
        **({"ystg": YDBM_STG_FLOATS} if K3_YDBM else {}),
        # (L1FFN) the CTA's own mids, the dn K-slice's B operand: [segment][chunk slot][column][32 words], then the
        # chunks' scale words [segment][chunk slot][column]
        **({"l1m": L1M_WORDS} if L1FFN else {}),
    }


def k3_lds_bytes(tokens: int, bf16_exp: bool = False, buddy: bool = False) -> int:
    return 4 * sum(k3_lds_floats(bf16_exp, buddy, tokens).values())


def k3_lds(tokens: int, bf16_exp: bool = False, buddy: bool = False):
    """K3's LDS: the tiles' accumulators, a tile's staged columns (also the
    unpool passes' rows), the reductions, the step's plan."""
    f = k3_lds_floats(bf16_exp, buddy, tokens)
    n_red, n_xcol, n_misc, n_sums = f["red"], f["xcol"], f["misc"], f["sums"]
    n_pick_of, n_cnt_of, n_start_of = f["pick_of"], f["cnt_of"], f["start_of"]
    n_tile_of, n_nt, n_pw, n_ring = f["tile_of"], f["nt"], f["pw"], f["ring"]
    n_ystg = f.get("ystg", 0)
    n_l1m = f.get("l1m", 0)

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, n_red, 16]
        xcol: fx.Array[fx.Float32, n_xcol, 16]
        misc: fx.Array[fx.Float32, n_misc, 16]
        sums: fx.Array[fx.Float32, n_sums, 16]
        pick_of: fx.Array[fx.Int32, n_pick_of, 16]
        cnt_of: fx.Array[fx.Int32, n_cnt_of, 16]
        start_of: fx.Array[fx.Int32, n_start_of, 16]
        tile_of: fx.Array[fx.Int32, n_tile_of, 16]
        nt: fx.Array[fx.Int32, n_nt, 16]
        pw: fx.Array[fx.Int32, n_pw, 16]
        ring: fx.Array[fx.Int32, n_ring, 16]
        if K3_YDBM:
            ystg: fx.Array[fx.Int32, n_ystg, 16]
        if L1FFN:
            l1m: fx.Array[fx.Float32, n_l1m, 16]

    return Lds


# ---------------------------------------------------------------- device helpers
def _v(n, ty=fx.Float32):
    return fx.Vector.make_type(n, ty)


def silu_mul(g, u):
    """silu(g) u as aiter's stage-1 epilogue: g (0.5 (1 + tanh(g / 2))) u."""
    th = fx.Float32(rocdl.tanh(T.f32, (g * fx.Float32(0.5)).ir_value()))
    sig = fx.Float32(0.5) * (fx.Float32(1.0) + th)
    return g * sig * u


def bor(x, y):
    return x | y


def cat(parts):
    """Concatenate equal-length vectors (in order)."""
    while len(parts) > 1:
        n = 2 * len(fx.Vector(parts[0]))
        parts = [
            fx.Vector(parts[i]).shuffle(fx.Vector(parts[i + 1]), list(range(n)))
            for i in range(0, len(parts), 2)
        ]
    return fx.Vector(parts[0])


def ld4(r, i, cm=0):
    return fx.Vector(bo.buffer_load(r, i, vec_width=4, dtype=T.i32, cache_modifier=cm))


def xnd_flag0(c):
    """(K2_XND) the first of this CTA's die's ``k2_xinflag`` flags (0: one copy)."""
    return cta_die() * (MAX_TOKENS * FLAG_STRIDE) if K2_XND else 0


def xnd_word0(c):
    """(K2_XND) the first dword of this CTA's die's ``k2_xinq`` copy (0: one copy)."""
    return cta_die() * (MAX_TOKENS * (XQW + XSW)) if K2_XND else 0


def inv_dev():
    """``global_inv scope:SCOPE_DEV`` and its wait (the agent acquire): this wave drops the clean lines of its CU's
    caches and its XCD's L2 (the XCDs' L2s are not coherent), so a plain load after it reads what was stored at
    device scope before. The wait covers the wave's earlier loads too."""
    llvm.inline_asm(
        None, [], "global_inv scope:SCOPE_DEV\n s_wait_loadcnt 0x0", "", has_side_effects=True
    )


def lds_barrier():
    """A workgroup barrier for an LDS hand-off only: waits for this wave's LDS
    operations, not for its global loads (``gpu.barrier`` drains those too, which
    stalls every weight prefetch in flight)."""
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)


def acc_pair(red, slot, m, j):
    """Rows m, m + 1 (m even) of tile ``slot``, column j: the waves' WMMA accumulators
    summed in wave order (wave w's lane l at ``red + red_at(slot, w, l)``)."""
    lane = j + 16 * (m // 8)
    a0 = fx.Float32(0.0)
    a1 = fx.Float32(0.0)
    for w in range_constexpr(WAVES):
        v = fx.Vector(
            fx.ptr_load(
                red + (red_at(slot, w, lane) + m % 8),
                result_type=_v(2),
            )
        )
        a0 = a0 + fx.Float32(v[0])
        a1 = a1 + fx.Float32(v[1])
    return a0, a1


def tile_store(c, slot, acc):
    """This wave's accumulator of tile ``slot`` into ``red``."""
    fx.ptr_store(acc, c["red"] + red_at(slot, c["wave"], c["lane"]))


@flyc.jit
def block_sum(c, v, slot):
    """The CTA's sum of ``v`` through ``sums`` row ``slot`` (one barrier)."""
    lane, wave, sums = c["lane"], c["wave"], c["sums"]
    ws = butterfly(v, WAVE_OFFSETS)
    if lane == 0:
        fx.ptr_store(ws, sums + (slot * WAVES + wave))
    lds_barrier()
    tot = fx.ptr_load(sums + slot * WAVES)
    for w in range_constexpr(1, WAVES):
        tot = tot + fx.ptr_load(sums + (slot * WAVES + w))
    return tot


def pick_at(c, e, col):
    """Expert e's column ``col``'s pick: token TOP_K + slot."""
    return fx.ptr_load(c["pick_of"] + (e * COLS + col))


def tile_info(c, ti, n_tiles):
    """Column tile ``ti``'s (local expert, first column, columns), clamped to valid
    values past the plan (a CTA with no item still issues loads: expert 0's)."""
    tc = fx.max(fx.min(ti, n_tiles - 1), fx.Int32(0))
    packed = uniform(fx.ptr_load(c["tile_of"] + tc))
    packed = fx.max(fx.min(packed, fx.Int32(LOCAL_EXPERTS * COLS - 1)), fx.Int32(0))
    e = packed // COLS
    col0 = packed % COLS
    cnt = uniform(fx.ptr_load(c["cnt_of"] + e))
    n = fx.max(fx.min(cnt - col0, fx.Int32(TILE_COLS)), fx.Int32(1))
    return e, col0, n


def sr_loads(c, r_w, r_s, srow, chunks):
    """This lane's loads of the 32-row super-row from weight row ``srow`` (a multiple
    of 32) over the wave's ``chunks`` k chunks, in flight: [tile 0 words, tile 1
    words, scale words], a tile's words a chunk the 8 dwords of its WMMA A operand.
    The shuffled layout keeps a row's 32-value block b at byte (row / 16) TILE_BYTES
    + 256 b + 16 (row % 16): lane (m, h) of a tile takes blocks 4 kc + h and 4 kc + 2
    + h of chunk kc; the n32k4 scales a lane's word of super-row row ``lane``."""
    lane, wave = c["lane"], c["wave"]
    l16, h = lane % 16, lane // 16
    # the scale words first: a wait for them leaves the weight words in flight
    scs = [
        fx.Int32(
            bo.buffer_load(
                r_s,
                ((srow // 32) * SR_SCALE_BYTES + (wave * chunks + kc) * 128 + lane * 4) // 4,
                vec_width=1,
                dtype=T.i32,
            )
        )
        for kc in range(chunks)
    ]  # fmt: skip
    tiles = []
    for t in range(2):
        base = (srow // 16 + t) * TILE_BYTES + l16 * 16
        ws = []
        for kc in range(chunks):
            kcg = wave * chunks + kc
            lo = ld4(r_w, (base + (4 * kcg + h) * 256) // 4)
            hi = ld4(r_w, (base + (4 * kcg + 2 + h) * 256) // 4)
            ws.append(cat([lo, hi]))
        tiles.append(ws)
    return [tiles[0], tiles[1], scs]


def tile_wmmas(ld, t, xb):
    """Tile t's (0 / 1 of the super-row loads ``ld``) fp32 accumulator over the
    wave's chunks: the scaled FP4 x FP8 WMMA on the weights against the staged
    column blocks ``xb[kc]`` = (16 words, scale word)."""
    acc = fx.Vector.filled(ACC, 0.0, fx.Float32)
    for kc in range(len(xb)):
        acc = fx.Vector(
            rocdl.wmma_scale_f32_16x16x128_f8f6f4(
                T.vec(ACC, T.f32), ld[t][kc], xb[kc][0], acc, ld[2][kc], xb[kc][1],
                fmtA=4, fmtB=0, scaleAType=t, scaleBType=0,
            )
        )  # fmt: skip
    return acc


def w_addrs(c, e, dn, resolved=False):
    """Expert e's w13 (``dn`` false) or w2 weight and scale base addresses (buddy: ``e`` is a slot, or with
    ``resolved`` the slot's local expert already, as ``cnt_of[BUD_RAW ..]`` holds it)."""
    a = c["args"]
    rows = MOE_HIDDEN if dn else 2 * INTER
    w = a["w2"] if dn else a["w13"]
    s = a["s2"] if dn else a["s13"]
    if const_expr(c.get("buddy", False)):
        # the slot's expert: 64 .. 127 are the copies of rank r - 1's experts
        if const_expr(not resolved):
            e = uniform(fx.ptr_load(c["cnt_of"] + (BUD_RAW + e)))
        own = e < LOCAL_EXPERTS
        w = own.select(w, a["w2b"] if dn else a["w13b"])
        s = own.select(s, a["s2b"] if dn else a["s13b"])
        e = own.select(e, e - LOCAL_EXPERTS)
    return w + fx.Int64(e) * (rows * W_ROW_BYTES + K3_WPAD), s + fx.Int64(e) * (
        rows * W_SCALE_COLS + K3_SPAD
    )


def bf16_w_base(c, e, dn):
    """BF16 experts: expert e's w13 (``dn`` false) or w2 base address and its index there (buddy slots: the
    copies')."""
    a = c["args"]
    w = a["w2"] if dn else a["w13"]
    if const_expr(c.get("buddy", False)):
        e = uniform(fx.ptr_load(c["cnt_of"] + (BUD_RAW + e)))
        own = e < LOCAL_EXPERTS
        w = own.select(w, a["w2b"] if dn else a["w13b"])
        e = own.select(e, e - LOCAL_EXPERTS)
    return w, e


W_ALL = 0xFFFFFFFF  # a live slot's buffer range (the expert's rows; offsets stay below 4 GB)


def ug_slot_loads(c, q, pr, dq, n_tiles, use_dn, live):
    """ug item ``q``'s super-row ``pr``, or (``use_dn``) dn item ``dq``'s super-row, as
    ``ug_or_dn_pair_loads``; ``live`` false: no item (a dead slot of the unrolled loops), the
    loads read a zero-size buffer, zeros and no memory traffic."""
    e_u, _, _ = tile_info(c, q // UG_T, n_tiles)
    e_d, _, _ = tile_info(c, dq // DN_T, n_tiles)
    wu, su = w_addrs(c, e_u, False)
    wd, sd = w_addrs(c, e_d, True)
    srow = use_dn.select((dq % DN_T) * 32, (q % UG_T) * 64 + pr * 32)
    nb = live.select(fx.Int64(W_ALL), fx.Int64(0))
    w = use_dn.select(wd, wu)
    sc = use_dn.select(sd, su)
    return sr_loads(c, rsrc(w, nb), rsrc(sc, nb), srow, UG_CHUNKS)


def dn_slot_loads(c, d0, dn_n, pos, n_tiles):
    """dn position ``pos`` of the range from item ``d0`` (``dn_n`` items): its super-row's
    loads, or none past the range (zeros, no traffic)."""
    dq = d0 + fx.max(fx.min(pos, dn_n - 1), fx.Int32(0))
    return ug_slot_loads(c, d0, 0, dq, n_tiles, fx.Int32(0) == fx.Int32(0), pos < dn_n)


def ug_or_dn_pair_loads(c, q, pr, dq, n_tiles, use_dn):
    """ug item ``q``'s super-row ``pr`` (interleaved w13 rows 64 (q % UG_T) + 32 pr ..),
    or (``use_dn``) dn item ``dq``'s super-row: the same load shape (w13 and w2 rows
    are both MOE_HIDDEN = INTER wide), so the ug loop's last prefetch fetches the dn
    stage's first weights."""
    e_u, _, _ = tile_info(c, q // UG_T, n_tiles)
    e_d, _, _ = tile_info(c, dq // DN_T, n_tiles)
    wu, su = w_addrs(c, e_u, False)
    wd, sd = w_addrs(c, e_d, True)
    srow = use_dn.select((dq % DN_T) * 32, (q % UG_T) * 64 + pr * 32)
    return sr_loads(
        c, rsrc(use_dn.select(wd, wu)), rsrc(use_dn.select(sd, su)), srow, UG_CHUNKS
    )


def dn_pair_loads(c, q, n_tiles):
    """dn item q's super-row: 32 rows of the expert's down weight."""
    e, _, _ = tile_info(c, q // DN_T, n_tiles)
    w, s = w_addrs(c, e, True)
    return sr_loads(c, rsrc(w), rsrc(s), (q % DN_T) * 32, DN_CHUNKS)


def xq_loads(c, e, col0, n):
    """The bf16 x of expert e's columns col0 .. col0 + n, every round's load at
    once (in flight): round i is column i, eight values a thread. A column past n
    reads the last one's (its store is skipped); the token is clamped to the step's
    rows, as a rank no pick reached stages its (unused) first tile from a plan it
    never wrote."""
    S, tid = c["S"], c["tid"]
    r_xin = rsrc(c["args"]["xin"])

    def x_unit(i):
        tk = pick_at(c, e, col0 + fx.min(fx.Int32(i), n - 1)) // TOP_K
        tk = fx.max(fx.min(tk, fx.Int32(S - 1)), fx.Int32(0))
        return ld4(r_xin, tk * (MOE_HIDDEN // 2) + tid * 4, CM_DEV)

    return [x_unit(i) for i in range(tile_cols(S))]


def xq_all_loads(c):
    """Every token's MX FP8 blocks (K2's ``xinq``: XQW code words then XSW scale words a
    token), 16 B a thread a round, in flight (S <= TILE_COLS)."""
    S, tid = c["S"], c["tid"]
    n4 = S * (XQW + XSW) // 4
    r = rsrc(c["args"]["xinq"])
    cm = 0 if c.get("entry_plain") else CM_DEV
    if const_expr(K2_XND):
        w0 = xnd_word0(c)  # (K2_XND) this die's copy
        return [ld4(r, w0 + 4 * fx.min(tid + THREADS * i, n4 - 1), cm) for i in range(cdiv(n4, THREADS))]  # fmt: skip
    return [ld4(r, 4 * fx.min(tid + THREADS * i, n4 - 1), cm) for i in range(cdiv(n4, THREADS))]  # fmt: skip


@flyc.jit
def stage_xq_all(c, xv):
    """The blocks (``xq_all_loads``) into LDS: token t's code words at xcol[t XQP ..],
    its scale words at xcol[XS_BASE + t XSW ..] (a 16 B unit never straddles)."""
    S, tid, xcol = c["S"], c["tid"], c["xcol"]
    W_TOK = XQW + XSW
    n4 = S * W_TOK // 4
    for i in range_constexpr(len(xv)):
        v = tid + THREADS * i
        if v < n4:
            d = 4 * v
            tk, o = d // W_TOK, d % W_TOK
            at = (o < XQW).select(tk * XQP + o, XS_BASE + tk * XSW + (o - XQW))
            fx.ptr_store(fx.Vector(xv[i]).bitcast(fx.Float32), xcol + at)
    lds_barrier()


def xq_b(c, col, chunks, kc):
    """This lane's B operand of chunk ``kc`` from staged LDS column ``col``: the 16
    words of K 32 j + 16 h .. (j = 0 .. 3, h the lane half) and the chunk's scale word."""
    lane, wave, xcol = c["lane"], c["wave"], c["xcol"]
    kcg = wave * chunks + kc
    base = col * XQP + kcg * 32 + (lane // 16) * 4
    parts = [fx.ptr_load(xcol + (base + 8 * j), result_type=_v(4)) for j in range(4)]
    q = cat(parts).bitcast(fx.Int32)
    sc = fx.ptr_load(xcol + (XS_BASE + col * XSW + kcg)).bitcast(fx.Int32)
    return q, sc


def lane_col(c, n, cb=0):
    """The staged LDS column of this lane's tile column (lane % 16; past n: the last)."""
    return cb + fx.min(c["lane"] % 16, n - 1)


def lane_token(c, e, col0, n):
    """The token of this lane's column (lane % 16) of a tile (the last column's past n)."""
    tk = pick_at(c, e, col0 + fx.min(c["lane"] % 16, n - 1)) // TOP_K
    return fx.max(fx.min(tk, fx.Int32(c["S"] - 1)), fx.Int32(0))


def leaf_slot(c):
    """(``K3_LEAF`` >= 2) this CTA's leaf slot: its block (2), or (3) 128 die + its rank on the die (``rank_up``, the
    launch's rotation ``leaf_rot``), so a wave group's 16 slots run on one die."""
    if K3_LEAF == 3:
        bid, rot = c["bid"], c["leaf_rot"]
        if K3_L4:
            # (K3_L4) slot 32 (bid & 7) + (bid >> 3): K part q's slots on the CTAs bid = q (mod 8), one XCD
            return (bid & (XCDS - 1)) * (BLOCKS // XCDS) + (bid >> 3)
        return (xcd_of(bid, rot) >> 2) * DIE_BLOCKS + rank_up(bid, rot)
    return c["bid"]


def unp_gtask(c, k, before_fin=False):
    """CTA ``bid``'s k-th unpool job: (its index among the rank's jobs, its row tile of
    the unpooler, its token pass; outside the rank's jobs: the tile past the buffer, no
    traffic). ``UNP_FULL``: job bid + BLOCKS k of every row tile; ``before_fin``: a fin
    CTA has none yet (its first job's weights go out after its fin task; FP8R: FINE, it has its jobs). (``K3_FDIE``:
    ``bid`` = the post-dn id.)"""
    b = c["bases"]
    bid = c.get("fbid", c["bid"])
    fin = (bid >= b["fin0"]) & (bid < b["unp0"])
    if UNP_FULL and not K3_UP3:
        job = bid + BLOCKS * k
        if before_fin and not FP8R:  # (FP8R: FINE, a fin CTA's weights go out before its fin task too)
            job = fin.select(fx.Int32(-1), job)
        live = (job >= 0) & (job < b["unp_jobs"])
        return (
            job,
            live.select(job // b["unp_passes"], fx.Int32(UNP_TASKS)),
            job % b["unp_passes"],
        )
    if K3_UP3J2:  # every CTA, fin CTAs too: jobs bid, bid + BLOCKS (all live, k3_bases asserts)
        job = bid + BLOCKS * k
        if K3_LEAF >= 2:
            # (K3_LEAF >= 2) slot s's row tiles: stage_bnd wave s / 16's lanes s % 16 (k = 0) and s % 16 + 16 (k = 1)
            sl = leaf_slot(c)
            return job, (sl // LEAF_SIB) * WAVE + sl % LEAF_SIB + LEAF_SIB * k, job % b["unp_passes"]
        return job, job, job % b["unp_passes"]
    slot = (bid < b["fin0"]).select(bid, bid - (b["unp0"] - b["fin0"]))
    job = fin.select(fx.Int32(-1), slot + b["unp_stride"] * k)
    live = (job >= 0) & (job < b["unp_jobs"])
    tile = job // b["unp_passes"]
    ps = job % b["unp_passes"]
    if K3_UP3:  # every row tile on this rank
        return job, live.select(tile, fx.Int32(UNP_TASKS)), ps
    return job, live.select(c["rank"] * b["unp_tasks"] + tile, fx.Int32(UNP_TASKS)), ps


def unp_w_loads(c, gtask):
    """A lane's loads of unpooler row tile ``gtask`` (16 rows x MOE_HIDDEN, row-major
    bf16): row l16, this wave's K slice, 16 contiguous values a step (lane half h holds
    K 16 h .. of a 32-K step); in flight."""
    lane, wave = c["lane"], c["wave"]
    l16, h = lane % 16, lane // 16
    if c.get("fp8_unpool", False):
        return unp_w_loads8(c, gtask)
    r_u = rsrc(
        c["args"]["w_unpool"], HIDDEN * MOE_HIDDEN * 2
    )  # a tile past the last: zeros
    row = gtask * UNP_ROWS + l16
    out = []
    for kc in range(UNP_STEPS):
        k0 = wave * (MOE_HIDDEN // WAVES) + kc * 32 + 16 * h
        at = (row * MOE_HIDDEN + k0) // 2
        out.append(cat([ld4(r_u, at, CM_NT), ld4(r_u, at + 4, CM_NT)]))
    return out


def unp_w_loads8(c, gtask):
    """(FP8R) ``unp_w_loads`` on the packed W8A16 unpooler (``fp8_quant.pack_fp8_unpool_gfx1250``): a step's 16
    codes in one 16 B load (512 contiguous bytes a wave), then this thread's two row scales. Tiles past the last read zeros."""
    lane, wave, tid = c["lane"], c["wave"], c["tid"]
    w_u = c["args"]["w_unpool"]
    r_u = rsrc(w_u, HIDDEN * MOE_HIDDEN)
    out = []
    for kc in range(UNP_STEPS):
        blk = (gtask * WAVES + wave) * UNP_STEPS + kc
        out.append(ld4(r_u, blk * (WAVE * 4) + lane * 4, CM_NT))
    r_s = rsrc(fx.Int64(w_u) + fx.Int64(HIDDEN * MOE_HIDDEN), HIDDEN * 4)
    srow = gtask * UNP_ROWS + (tid % (UNP_ROWS // 2)) * 2
    out.append(fx.Vector(bo.buffer_load(r_s, srow, vec_width=2, dtype=T.i32)))
    return out


def unp_wmma_a(c, w):
    """An unpool step's WMMA A operand: the bf16 weights, or (FP8R) the 16 codes decoded to bf16 exactly."""
    if c.get("fp8_unpool", False):
        v = fx.Vector(w)
        return fp8_words_to_bf16_pk8([v[j] for j in range(4)])  # (PK8: ``fp8_words_to_bf16``'s bits)
    return fx.Vector(w).bitcast(fx.BFloat16)


def unp_w_loads_steps(c, gtask, k0: int, k1: int):
    """(``K3_FDJ0``) ``unp_w_loads``' K steps ``k0`` .. ``k1 - 1`` only: the same loads, in the same order."""
    assert 0 <= k0 < k1 <= UNP_STEPS, (k0, k1)
    lane, wave = c["lane"], c["wave"]
    l16, h = lane % 16, lane // 16
    r_u = rsrc(c["args"]["w_unpool"], HIDDEN * MOE_HIDDEN * 2)
    row = gtask * UNP_ROWS + l16
    out = []
    for kc in range(k0, k1):
        kk = wave * (MOE_HIDDEN // WAVES) + kc * 32 + 16 * h
        at = (row * MOE_HIDDEN + kk) // 2
        out.append(cat([ld4(r_u, at, CM_NT), ld4(r_u, at + 4, CM_NT)]))
    return out


def unp_prefetch(c, slot, n_slots: int):
    """``PF_UNP``: CTA ``slot`` of ``n_slots``' share of the whole unpooler (HIDDEN x MOE_HIDDEN bf16, row-major)
    into GL2, in row order, a line a thread and instruction."""
    total = HIDDEN * MOE_HIDDEN * 2 // PF_LINE
    per = -(-total // (n_slots * THREADS)) * THREADS
    start = slot * per
    if n_slots * per != total:
        # (TP8X R1) the shares overrun the unpooler at this slot count (TEP8, 8 rows: BLOCKS - S AP = 224 slots of
        # 2560 lines over 524288): a share past the end slides back to end there ([total - per, total), lines a
        # lower slot prefetches too: GL2 hits), so the run keeps the exact path's SGPR-base form below.
        assert total >= per, (total, per)
        start = fx.min(fx.Int32(start), fx.Int32(total - per))
    base = uniform64(fx.Int64(c["args"]["w_unpool"]) + fx.Int64(start) * PF_LINE)
    for i in range(per // THREADS):
        l2_prefetch_gvs(base, c["tid"] * PF_LINE, i * THREADS * PF_LINE)


# ---------------------------------------------------------------- 0. the plan
def plan_pw_loads(c):
    """The post-expert norm weight's loads of ``stage_plan`` (16 B a thread), in flight. K3's entry issues them
    before it waits for its flags: loads return in issue order, and these come from HBM, so issued inside the
    plan they held the picks' loads back."""
    PW4 = MOE_HIDDEN // 2 // 4  # 16 B units
    tid = c["tid"]
    return [
        ld4(rsrc(c["args"]["pen_w"]), 4 * fx.min(tid + THREADS * i, PW4 - 1))
        for i in range(cdiv(PW4, THREADS))
    ]


# SGLANG_AMD_MONO_PLAN_IDX=1 (default; a merged launch): the plan takes the picks from K2's tagged ``idx`` pairs (the
# route task puts them right after its top-8), and K3's entry waits for the expert input alone. The routing flag
# comes later (the route task's plain stores drained, a barrier, the flag, a poll): with it the experts wait for
# the routing whenever the logits arrive last.
PLAN_IDX = os.environ.get("SGLANG_AMD_MONO_PLAN_IDX", "1") == "1"
# SGLANG_AMD_MONO_PLAN_OVL (1 / 0; default auto: at <= PLAN_OVL_MAX rows; with PLAN_IDX and the entry's x staging):
# wave 0 polls the tagged picks (every round's pairs in one round trip) while the expert input's staging loads are
# in flight, and the staging's LDS barrier hands both over (after the staging, the picks' poll, a round trip a
# round, its barrier and the reads came on top although the picks had landed).
PLAN_OVL = os.environ.get("SGLANG_AMD_MONO_PLAN_OVL", "auto")
assert PLAN_OVL in ("0", "1", "auto"), PLAN_OVL
PLAN_OVL_MAX = 8  # auto: up to 8 rows (overlaps batch=2 pick poll with xq_all_loads)


def plan_ovl(tokens: int) -> bool:
    return PLAN_OVL == "1" or (PLAN_OVL == "auto" and tokens <= PLAN_OVL_MAX)


@flyc.jit
def plan_picks_poll(c):
    """``PLAN_OVL``: wave 0's poll of the tagged picks into ``misc`` (a lane a pick a round); the caller's next LDS
    barrier publishes them (``stage_plan`` then reads them: ``picks_staged``)."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    PICKS = S * TOP_K
    ROUNDS = cdiv(PICKS, WAVE)
    if wave == 0:
        got = c["poll"](
            [
                (c["plan_idx"], fx.min(rr * WAVE + lane, PICKS - 1), 1)
                for rr in range(ROUNDS)
            ],
            batch=ROUNDS,
        )
        for rr in range_constexpr(ROUNDS):
            fx.ptr_store(
                fx.Int32(got[rr][0]).bitcast(fx.Float32), c["misc"] + (rr * WAVE + lane)
            )


def _lfold(vals, op):
    """((v0 op v1) op v2) .. (Python at trace time: the DSL ops in the order a written-out chain issues them)."""
    acc = vals[0]
    for v in vals[1:]:
        acc = op(acc, v)
    return acc


def _tfold(vals, op):
    """op(op(v0, v1), op(v2, v3)) ..: a balanced tree, left half first."""
    if len(vals) == 1:
        return vals[0]
    h = len(vals) // 2
    return op(_tfold(vals[:h], op), _tfold(vals[h:], op))


BUD_ITS = 7  # the cap search's fixpoint iterations (six updates of rank 0's intake): optimal vs max-flow at EP4
# (n in [0, 12]^4) and EP8 (the s1b picks' 11,940 step-layers, 20k random loads; k3work/ep8bal.py)


@flyc.jit
def plan_buddy_map(c, p_ids, PICKS: int, local_start):
    """Buddy builds: the step's global expert -> local slot map at ``cnt_of[BUD_MAP ..]`` (every CTA the same).
    Home h's distinct picked experts n[h] (the NP = EXPERTS / LOCAL_EXPERTS EP ranks' LOCAL_EXPERTS each); x[h] of
    them, home h's highest-indexed, go to rank h + 1. Lane i of wave 0 tries the cap T = min(T0 + i, max n)
    (T0 = ceil(sum n / NP)): the fewest moves under T by a fixpoint on x[NP - 1] (rank 0's intake), the first
    feasible lane's x wins (none: no moves). This rank keeps its home's first n - x and takes home r - 1's last
    x[r - 1]: its slots, in global expert order, and each slot's local expert (``BUD_RAW``: LOCAL_EXPERTS + e for
    the copy of rank r - 1's expert e)."""
    lane, wave, tid, cnt_of = c["lane"], c["wave"], c["tid"], c["cnt_of"]
    mp = cnt_of + BUD_MAP
    NP = EXPERTS // LOCAL_EXPERTS  # homes: 4 (EP4), 8 (EP8)
    NR = EXPERTS // WAVE  # rounds of 32 experts: 8
    HR = LOCAL_EXPERTS // WAVE  # rounds a home: 2 (EP4), 1 (EP8)
    if tid < EXPERTS:
        fx.ptr_store(fx.Int32(0), mp + tid)
    lds_barrier()
    if wave == 0:
        for rr in range_constexpr(cdiv(PICKS, WAVE)):
            if rr * WAVE + lane < PICKS:
                fx.ptr_store(fx.Int32(1), mp + fx.max(fx.min(p_ids[rr], fx.Int32(EXPERTS - 1)), fx.Int32(0)))
    lds_barrier()
    if wave == 0:
        ms = [ballot(fx.ptr_load(mp + (i * WAVE + lane)) != 0) for i in range(NR)]
        pcs = [uniform(popcount(m)) for m in ms]
        n = [_lfold([pcs[h * HR + j] for j in range(HR)], lambda p, q: p + q) for h in range(NP)]
        tot = _lfold(n, lambda p, q: p + q)
        mx = _tfold(n, fx.max)
        cap = fx.min((tot + (NP - 1)) // NP + lane, mx)
        a = fx.Int32(0)
        x = []  # x[r]: home r's moves to rank r + 1 under rank 0's intake a
        for it in range_constexpr(BUD_ITS):  # fixpoint rounds on rank 0's intake a, then the moves under it
            x = []
            prev = a
            for r in range_constexpr(NP):
                prev = fx.max(n[r] + prev - cap, fx.Int32(0))
                x.append(prev)
            if const_expr(it < BUD_ITS - 1):
                a = fx.max(a, x[NP - 1])
        ok = x[0] <= n[0]
        for r in range_constexpr(1, NP - 1):
            ok = ok & (x[r] <= n[r])
        feas = ballot(ok & (a <= n[NP - 1]) & (x[NP - 1] <= a))
        first = uniform(popcount((feas & (fx.Int64(0) - feas)) - fx.Int64(1)))  # the lowest feasible lane
        some = feas != fx.Int64(0)
        sel = fx.min(first, fx.Int32(WAVE - 1))
        xs = [some.select(read_lane_i32(v, sel), fx.Int32(0)) for v in x[: NP - 1] + [a]]
        home = local_start // LOCAL_EXPERTS
        bhome = (home + (NP - 1)) % NP
        base = fx.Int32(0)  # slots taken by the earlier rounds (the owned experts in global order)
        for i in range_constexpr(NR):
            h = i // HR
            m = ms[i]
            picked = ((m >> fx.Int64(lane)) & fx.Int64(1)) != fx.Int64(0)
            rk = lanes_before(m, lane)
            for j in range_constexpr(i % HR):
                rk = rk + pcs[i - 1 - j]
            keep = n[h] - xs[h]
            e_in = (i % HR) * WAVE + lane
            own = picked & (home == h) & (rk < keep)
            bud = picked & (bhome == h) & (rk >= keep)
            mine = own | bud
            am = ballot(mine)
            slot = base + lanes_before(am, lane)
            fx.ptr_store(mine.select(slot, fx.Int32(-1)), mp + (i * WAVE + lane))
            if mine:
                fx.ptr_store(
                    own.select(fx.Int32(e_in), fx.Int32(LOCAL_EXPERTS + e_in)),
                    cnt_of + (BUD_RAW + fx.min(slot, fx.Int32(LOCAL_EXPERTS - 1))),
                )
            base = base + uniform(popcount(am))
    lds_barrier()


BUD_ITS_REG = 2  # (``K3_PLANREG``) rank 0's intake after one update is the least fixpoint (``plan_buddy_map_reg``)


@flyc.jit
def plan_buddy_map_reg(c, p_ids, PICKS: int, local_start):
    """(``K3_PLANREG``) ``plan_buddy_map``'s owner map, in registers on every wave (no LDS map, no barrier; every
    wave and CTA computes the same). Returns (am, base): round i's owned experts (expert i WAVE + l owned: bit l of
    am[i]; its slot: base[i] + the owned lanes below l), uniform. Wave 0 writes each slot's local expert to
    ``cnt_of[BUD_RAW ..]`` (LOCAL_EXPERTS + e for the copy of rank r - 1's expert e); its readers come after
    ``stage_plan``'s barrier. The intake: home r's moves under rank 0's intake a are x[r] = max(0, n[r] - T +
    x[r - 1]) (x[-1] = a), so x[NP - 1] = max(A, a + sum n - NP T) with A its value at a = 0; sum n <= NP T, so a = A
    is the least fixpoint: one update from a = 0 (``BUD_ITS_REG``), the map ``BUD_ITS`` reaches."""
    lane, wave, cnt_of = c["lane"], c["wave"], c["cnt_of"]
    NP = EXPERTS // LOCAL_EXPERTS  # homes: 4 (EP4), 8 (EP8)
    NR = EXPERTS // WAVE  # rounds of 32 experts: 8
    HR = LOCAL_EXPERTS // WAVE  # rounds a home: 2 (EP4), 1 (EP8)
    assert WAVE == 32 and EXPERTS % WAVE == 0, (WAVE, EXPERTS)
    # the picked experts' presence, word i = experts i WAVE ..: each lane ORs its picks' bits, then a butterfly OR
    # over the wave (a pick id clamped to [0, EXPERTS), as the pick walk reads it)
    gids = [fx.max(fx.min(p_ids[rr], fx.Int32(EXPERTS - 1)), fx.Int32(0)) for rr in range(cdiv(PICKS, WAVE))]
    gval = [(fx.Int32(rr * WAVE) + lane) < PICKS for rr in range(len(gids))]
    ms = []
    for i in range_constexpr(NR):
        w = fx.Int32(0)
        for rr in range_constexpr(len(gids)):
            w = w | (gval[rr] & ((gids[rr] >> 5) == i)).select(fx.Int32(1) << (gids[rr] & 31), fx.Int32(0))
        ms.append(fx.Int64(fx.Uint32(uniform(butterfly(w, WAVE_OFFSETS, bor)))))
    am_l, base_l = [], []
    pcs = [uniform(popcount(m)) for m in ms]
    n = [_lfold([pcs[h * HR + j] for j in range(HR)], lambda p, q: p + q) for h in range(NP)]
    tot = _lfold(n, lambda p, q: p + q)
    mx = _tfold(n, fx.max)
    cap = fx.min((tot + (NP - 1)) // NP + lane, mx)
    a = fx.Int32(0)
    x = []  # x[r]: home r's moves to rank r + 1 under rank 0's intake a
    for it in range_constexpr(BUD_ITS_REG):  # fixpoint rounds on rank 0's intake a, then the moves under it
        x = []
        prev = a
        for r in range_constexpr(NP):
            prev = fx.max(n[r] + prev - cap, fx.Int32(0))
            x.append(prev)
        if const_expr(it < BUD_ITS_REG - 1):
            a = fx.max(a, x[NP - 1])
    ok = x[0] <= n[0]
    for r in range_constexpr(1, NP - 1):
        ok = ok & (x[r] <= n[r])
    feas = ballot(ok & (a <= n[NP - 1]) & (x[NP - 1] <= a))
    first = uniform(popcount((feas & (fx.Int64(0) - feas)) - fx.Int64(1)))  # the lowest feasible lane
    some = feas != fx.Int64(0)
    sel = fx.min(first, fx.Int32(WAVE - 1))
    xs = [some.select(read_lane_i32(v, sel), fx.Int32(0)) for v in x[: NP - 1] + [a]]
    home = local_start // LOCAL_EXPERTS
    bhome = (home + (NP - 1)) % NP
    base = fx.Int32(0)  # slots taken by the earlier rounds (the owned experts in global order)
    for i in range_constexpr(NR):
        h = i // HR
        m = ms[i]
        picked = ((m >> fx.Int64(lane)) & fx.Int64(1)) != fx.Int64(0)
        e_in = (i % HR) * WAVE + lane
        rk = lanes_before(m, lane)
        for j in range_constexpr(i % HR):
            rk = rk + pcs[i - 1 - j]
        keep = n[h] - xs[h]
        own = picked & (home == h) & (rk < keep)
        bud = picked & (bhome == h) & (rk >= keep)
        mine = own | bud
        am = fx.Int64(fx.Uint32(uniform(fx.Int32(ballot(mine)))))
        slot = base + lanes_before(am, lane)
        if (wave == 0) & mine:
            fx.ptr_store(
                own.select(fx.Int32(e_in), fx.Int32(LOCAL_EXPERTS + e_in)),
                cnt_of + (BUD_RAW + fx.min(slot, fx.Int32(LOCAL_EXPERTS - 1))),
            )
        am_l.append(am)
        base_l.append(base)
        base = base + uniform(popcount(am))
    return am_l, base_l


# SGLANG_AMD_MONO_K3_BUD2=1 (buddy builds with ``K3_PLANREG`` at one round of experts a home, EP8; default 0; read at
# import, not in a key: a cache dir an arm): this rank owns experts of two homes only, its own and rank r - 1's, so the
# owner map keeps those two words; ``plan_buddy_map_reg`` derives all eight homes' in turn, each round's base from the
# round before (a dependent chain on the layer's critical path: the plan step 1.5 us against 0.4 without buddy, the
# same with wave 0 alone computing it). Same moves, slots and ``BUD_RAW`` words: bitwise.
K3_BUD2 = os.environ.get("SGLANG_AMD_MONO_K3_BUD2", "0") == "1"
assert not K3_BUD2 or (K3_PLANREG and LOCAL_EXPERTS == WAVE), "K3_BUD2: K3_PLANREG, 32 experts a rank"


@flyc.jit
def plan_buddy_map_two(c, p_ids, PICKS: int, local_start):
    """(``K3_BUD2``) ``plan_buddy_map_reg``'s map as the two homes this rank takes experts of: (home, the home before
    it, their owned masks, their first slots, the owned count), uniform; ``BUD_RAW`` written by wave 0."""
    lane, wave, cnt_of = c["lane"], c["wave"], c["cnt_of"]
    NP = EXPERTS // LOCAL_EXPERTS
    gids = [fx.max(fx.min(p_ids[rr], fx.Int32(EXPERTS - 1)), fx.Int32(0)) for rr in range(cdiv(PICKS, WAVE))]
    gval = [(fx.Int32(rr * WAVE) + lane) < PICKS for rr in range(len(gids))]
    bits = [gval[rr].select(fx.Int32(1) << (gids[rr] & 31), fx.Int32(0)) for rr in range(len(gids))]
    ms = []
    for i in range_constexpr(NP):
        w = fx.Int32(0)
        for rr in range_constexpr(len(gids)):
            w = w | ((gids[rr] >> 5) == i).select(bits[rr], fx.Int32(0))
        ms.append(uniform(butterfly(w, WAVE_OFFSETS, bor)))
    n = [uniform(popcount(m)) for m in ms]
    tot = _tfold(n, lambda p, q: p + q)
    cap = fx.min((tot + (NP - 1)) // NP + lane, _tfold(n, fx.max))
    a = fx.Int32(0)
    x = []  # (x[r]: home r's moves to rank r + 1 under rank 0's intake a, as ``plan_buddy_map_reg``)
    for it in range_constexpr(BUD_ITS_REG):
        x = []
        prev = a
        for r in range_constexpr(NP):
            prev = fx.max(n[r] + prev - cap, fx.Int32(0))
            x.append(prev)
        if const_expr(it < BUD_ITS_REG - 1):
            a = fx.max(a, x[NP - 1])
    ok = (x[0] <= n[0]) & (a <= n[NP - 1]) & (x[NP - 1] <= a)
    for r in range_constexpr(1, NP - 1):
        ok = ok & (x[r] <= n[r])
    feas = ballot(ok)
    first = uniform(popcount((feas & (fx.Int64(0) - feas)) - fx.Int64(1)))
    some = feas != fx.Int64(0)
    sel = fx.min(first, fx.Int32(WAVE - 1))
    home = uniform(local_start // LOCAL_EXPERTS)
    bhome = uniform((home + (NP - 1)) % NP)
    mv = x[: NP - 1] + [a]
    m_o, m_b, n_o, n_b, x_o, x_b = ms[0], ms[0], n[0], n[0], mv[0], mv[0]
    for i in range_constexpr(1, NP):
        m_o, n_o, x_o = (home == i).select(ms[i], m_o), (home == i).select(n[i], n_o), (home == i).select(mv[i], x_o)
        m_b, n_b, x_b = (bhome == i).select(ms[i], m_b), (bhome == i).select(n[i], n_b), (bhome == i).select(mv[i], x_b)
    keep_o = n_o - some.select(read_lane_i32(x_o, sel), fx.Int32(0))
    keep_b = n_b - some.select(read_lane_i32(x_b, sel), fx.Int32(0))
    low = (fx.Int32(1) << lane) - 1
    own = (((m_o >> lane) & 1) != 0) & (popcount(m_o & low) < keep_o)
    bud = (((m_b >> lane) & 1) != 0) & (popcount(m_b & low) >= keep_b)
    am_o = uniform(fx.Int32(ballot(own)))
    am_b = uniform(fx.Int32(ballot(bud)))
    c_o, c_b = uniform(popcount(am_o)), uniform(popcount(am_b))
    # (slots in global expert order: the home before this one comes first, but rank 0's is the last home)
    b_o = (home == 0).select(fx.Int32(0), c_b)
    b_b = (home == 0).select(c_o, fx.Int32(0))
    if (wave == 0) & own:
        fx.ptr_store(lane, cnt_of + (BUD_RAW + fx.min(b_o + popcount(am_o & low), fx.Int32(LOCAL_EXPERTS - 1))))
    if (wave == 0) & bud:
        fx.ptr_store(LOCAL_EXPERTS + lane, cnt_of + (BUD_RAW + fx.min(b_b + popcount(am_b & low), fx.Int32(LOCAL_EXPERTS - 1))))  # fmt: skip
    return home, bhome, am_o, am_b, b_o, b_b, c_o + c_b


def bud_slot_two(m, gid):
    """(``K3_BUD2``) ``bud_slot`` on ``plan_buddy_map_two``'s two words."""
    home, bhome, am_o, am_b, b_o, b_b, _ = m
    i, b = gid >> 5, gid & 31
    hit_o = i == home
    am, bs = hit_o.select(am_o, am_b), hit_o.select(b_o, b_b)
    own = (hit_o | (i == bhome)) & (((am >> b) & 1) != 0)
    return own.select(bs + popcount(am & ((fx.Int32(1) << b) - 1)), fx.Int32(-1))

def bud_slot(am_l, base_l, gid):
    """(``K3_PLANREG``) expert ``gid``'s local slot under ``plan_buddy_map_reg``'s (am, base), or -1 (not owned):
    its round's mask and base picked by selects (gid / WAVE varies across lanes)."""
    i, b = gid >> 5, gid & 31
    am, bs = fx.Int32(am_l[0]), base_l[0]
    for k in range(1, len(am_l)):
        hit = i == k
        am = hit.select(fx.Int32(am_l[k]), am)
        bs = hit.select(base_l[k], bs)
    own = ((am >> b) & 1) != 0
    return own.select(bs + popcount(am & ((fx.Int32(1) << b) - 1)), fx.Int32(-1))


def plan_presence(c, p_ids, PICKS: int, local_start):
    """(``K3_PLANREG``) the picked local experts, uniform: word er = local experts er WAVE .. (bit l picked); each
    lane ORs its picks' bits, then a butterfly OR over the wave."""
    lane = c["lane"]
    pres = []
    for er in range(LOCAL_EXPERTS // WAVE):
        w = fx.Int32(0)
        for rr in range(len(p_ids)):
            le = p_ids[rr] - local_start
            hit = ((rr * WAVE + lane) < PICKS) & (le >= er * WAVE) & (le < (er + 1) * WAVE)
            w = w | hit.select(fx.Int32(1) << (le & (WAVE - 1)), fx.Int32(0))
        pres.append(uniform(butterfly(w, WAVE_OFFSETS, bor)))
    return pres


def lds_atomic_or(ptr, val):
    """Atomic OR of ``val`` into the LDS word at ``ptr`` (workgroup scope), no result."""
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp._or, ptr.llvm_ptr, as_ir_value(fx.Int32(val)), llvm.AtomicOrdering.monotonic,
        syncscope="workgroup",
    )  # fmt: skip


@flyc.jit
def plan_busiest(c, local_start):
    """(``K3_UP3J2`` = 3, one wave, after the plan's barrier; ``K3_PLANREG``: the bitmap's wave, before its one barrier)
    whether this rank holds the most expert tiles of the step:
    lane r < NR counts rank r's distinct picked experts in the bitmap (an expert's picks fit one tile at S <= 16, so
    that is its tiles); this rank's count against their maximum -> ``cnt_of[J3_FLAG]`` (ties: every tied rank is the
    busiest). The plan's last barrier orders it before any reader."""
    cnt_of, lane = c["cnt_of"], c["lane"]
    NR, WR = EXPERTS // LOCAL_EXPERTS, LOCAL_EXPERTS // 32
    assert LOCAL_EXPERTS % 32 == 0 and NR <= WAVE, (LOCAL_EXPERTS, NR)
    r = fx.min(lane, fx.Int32(NR - 1))
    cnt = popcount(fx.ptr_load(cnt_of + (J3_BM + r * WR)))
    for k in range_constexpr(1, WR):
        cnt = cnt + popcount(fx.ptr_load(cnt_of + (J3_BM + r * WR + k)))
    mx = uniform(butterfly((lane < NR).select(cnt, fx.Int32(0)), WAVE_OFFSETS, fx.max))
    me = uniform(local_start // LOCAL_EXPERTS)
    own = popcount(fx.ptr_load(cnt_of + (J3_BM + me * WR)))
    for k in range_constexpr(1, WR):
        own = own + popcount(fx.ptr_load(cnt_of + (J3_BM + me * WR + k)))
    if lane == 0:
        fx.ptr_store((uniform(own) >= mx).select(fx.Int32(1), fx.Int32(0)), cnt_of + J3_FLAG)
    if const_expr(K3_J3S > 0):
        if lane == 0:
            fx.ptr_store((uniform(own) + K3_J3S >= mx).select(fx.Int32(1), fx.Int32(0)), cnt_of + J3S_FLAG)


@flyc.jit
def stage_plan(c):
    """The step's plan in LDS, the same on every CTA: wave w owns local experts
    EPW w .. EPW w + EPW and walks every pick (token p / TOP_K, slot p % TOP_K) in
    rounds of WAVE; a pick's column is its rank among its expert's picks in pick
    order (a ballot an expert a round, the count a uniform scalar); then wave 0
    lists the experts' column tiles of 16 in expert order. Returns the tiles."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    pick_of, cnt_of, tile_of, nt = c["pick_of"], c["cnt_of"], c["tile_of"], c["nt"]
    a = c["args"]
    local_start = a["local_start"]
    buddy = c.get("buddy", False)
    SLOTS, PC = LOCAL_EXPERTS, COLS
    EPW = SLOTS // WAVES
    r_ids = rsrc(a["ids"])
    PICKS = S * TOP_K
    ROUNDS = cdiv(PICKS, WAVE)
    # the post-expert norm weight into LDS (dn reads a word an item from there: a global load
    # inside the dn loop would make its wait drain every weight stream issued before it)
    PW4 = MOE_HIDDEN // 2 // 4  # 16 B units
    tid = c["tid"]
    pw_v = c.get("pw_loads")
    if pw_v is None:
        pw_v = plan_pw_loads(c)
    if const_expr(c.get("plan_idx") is not None):
        # the tagged picks (``PLAN_IDX``): wave 0 polls them (a lane a pick a round, until its tag is this launch's)
        # and hands them to the CTA's waves through LDS. Every wave of the GPU polling (re-reading the same lines)
        # saw the picks later than a few threads a CTA do
        if const_expr(
            not c.get("picks_staged")
        ):  # (``PLAN_OVL``: polled and published at K3's entry)
            if wave == 0:
                for rr in range_constexpr(ROUNDS):
                    got = c["poll"](
                        [(c["plan_idx"], fx.min(rr * WAVE + lane, PICKS - 1), 1)]
                    )
                    fx.ptr_store(
                        fx.Int32(got[0][0]).bitcast(fx.Float32),
                        c["misc"] + (rr * WAVE + lane),
                    )
            lds_barrier()
        p_ids = [
            fx.ptr_load(c["misc"] + (rr * WAVE + lane)).bitcast(fx.Int32)
            for rr in range(ROUNDS)
        ]
    else:
        p_ids = [
            fx.Int32(
                bo.buffer_load(
                    r_ids, fx.min(rr * WAVE + lane, PICKS - 1), vec_width=1, dtype=T.i32,
                    cache_modifier=0 if c.get("entry_plain") else CM_DEV,
                )
            )
            for rr in range(ROUNDS)
        ]  # fmt: skip
    stamp(c, 19)  # the picks arrived (the tagged pairs' poll, or the plain loads)
    if const_expr(K3_UP3J2 == 3):
        # (K3_UP3J2 = 3) the last wave ORs the picked experts into a bitmap in ``cnt_of``'s unused tail
        # (``plan_busiest`` counts it after the barrier, beside wave 0's tile scan)
        assert not buddy and S <= TILE_COLS and SLOTS + PICKS <= J3_BM and EXPERTS % 32 == 0, (buddy, S, PICKS)
        if wave == WAVES - 1:
            if lane < EXPERTS // 32:
                fx.ptr_store(fx.Int32(0), cnt_of + (J3_BM + lane))
            for rr in range_constexpr(ROUNDS):
                gid = fx.max(fx.min(p_ids[rr], fx.Int32(EXPERTS - 1)), fx.Int32(0))
                if rr * WAVE + lane < PICKS:
                    lds_atomic_or(cnt_of + (J3_BM + gid // 32), fx.Int32(1) << (gid % 32))
    cnts = [
        fx.Int32(0) for _ in range(EPW)
    ]  # this wave's experts' picks so far (uniform)
    if const_expr(buddy):
        assert EXPERTS == TP * LOCAL_EXPERTS and LOCAL_EXPERTS % WAVE == 0 and PICKS <= MAX_TOKENS * TOP_K, (S, TP)
        if const_expr(K3_PLANREG):
            bp = c.get("bud_plan")  # (K3_MASKF: the mask-first prologue's map, from the same staged picks)
            if const_expr(bp is not None):
                bud_am, bud_base = bp
            elif const_expr(K3_BUD2):
                bud_two = plan_buddy_map_two(c, p_ids, PICKS, local_start)
            else:
                bud_am, bud_base = plan_buddy_map_reg(c, p_ids, PICKS, local_start)
        else:
            plan_buddy_map(c, p_ids, PICKS, local_start)
    else:
        assert PICKS <= EXPERTS - LOCAL_EXPERTS, (
            "the picks' table takes cnt_of's unused words"
        )
    for rr in range_constexpr(ROUNDS):
        p = rr * WAVE + lane
        if const_expr(buddy):
            gid = fx.max(fx.min(p_ids[rr], fx.Int32(EXPERTS - 1)), fx.Int32(0))
            if const_expr(K3_BUD2):
                le = bud_slot_two(bud_two, gid)
            elif const_expr(K3_PLANREG):
                le = bud_slot(bud_am, bud_base, gid)
            else:
                le = fx.ptr_load(cnt_of + (BUD_MAP + gid))
            ok = (p < PICKS) & (le >= 0)
        else:
            le = p_ids[rr] - local_start
            ok = (p < PICKS) & (le >= 0) & (le < LOCAL_EXPERTS)
        if (wave == 0) & (p < PICKS):
            # pick p's local expert, or -1 (``fin_held``: the fin tasks' slots, from the picks this plan took)
            fx.ptr_store(ok.select(le, fx.Int32(-1)), cnt_of + (SLOTS + p))
        col = fx.Int32(0)
        mine = fx.Int32(0) == fx.Int32(1)
        for k in range_constexpr(EPW):
            hit = ok & (le == wave * EPW + k)
            m = ballot(hit)
            col = hit.select(cnts[k] + lanes_before(m, lane), col)
            cnts[k] = cnts[k] + uniform(popcount(m))
            mine = mine | hit
        if mine & (col < PC):
            fx.ptr_store(p, pick_of + (le * PC + col))
    for k in range_constexpr(EPW):
        if lane == 0:
            fx.ptr_store(cnts[k], cnt_of + (wave * EPW + k))
    for i in range_constexpr(len(pw_v)):
        if tid + THREADS * i < PW4:
            fx.ptr_store(fx.Vector(pw_v[i]), c["pw"] + 4 * (tid + THREADS * i))
    if const_expr(K3_PLANREG and S <= TILE_COLS):
        # an expert's picks fit one column tile (a token picks an expert once): the tiles are the picked local
        # experts (buddy: the owned slots, dense from 0) in slot order, one each, which every wave knows from its
        # registers; wave 0 lists them before the plan's one barrier (names of their own: the dynamic ``if wave == 0``
        # below assigns n_tiles / e / er, which FlyDSL would then yield from before it)
        assert SLOTS % WAVE == 0, SLOTS
        if const_expr(buddy):
            # (the owned slots: 0 .. nt_r - 1)
            nt_r = bud_two[-1] if K3_BUD2 else bud_base[-1] + uniform(popcount(bud_am[-1]))
            for er_r in range_constexpr(SLOTS // WAVE):
                e_r = er_r * WAVE + lane
                if (wave == 0) & ((e_r < nt_r) | (e_r == 0)):
                    fx.ptr_store(e_r * PC, tile_of + e_r)  # (an empty plan's first tile: expert 0, column 0)
        else:
            pres = plan_presence(c, p_ids, PICKS, local_start)  # the picked local experts, a word a round
            nt_r = fx.Int32(0)
            for er_r in range_constexpr(SLOTS // WAVE):
                e_r = er_r * WAVE + lane
                has = ((pres[er_r] >> lane) & 1) != 0
                ti = nt_r + popcount(pres[er_r] & ((fx.Int32(1) << lane) - 1))
                if (wave == 0) & has:
                    fx.ptr_store(e_r * PC, tile_of + ti)
                nt_r = nt_r + uniform(popcount(pres[er_r]))
            if (wave == 0) & (lane == 0) & (nt_r == 0):
                fx.ptr_store(fx.Int32(0), tile_of)  # an empty plan's first tile is expert 0, column 0
        if const_expr(K3_UP3J2 == 3):
            # (K3_UP3J2 = 3) one barrier here: the bitmap's own wave counts it before it, beside wave 0's tile list
            # (a wave's LDS operations are performed in order, so its ORs land before its loads); the barrier
            # orders the flags before their readers
            if wave == WAVES - 1:
                plan_busiest(c, local_start)
        lds_barrier()
        return nt_r
    lds_barrier()
    if const_expr(K3_UP3J2 == 3):
        if wave == WAVES - 1:
            plan_busiest(c, local_start)
    if wave == 0:
        # rounds of WAVE experts (one round up to EP8's 32): lane l of round r is expert r WAVE + l; its count,
        # its tiles and their first index past the earlier rounds' tiles. One round is the EP8 code as it was.
        rounds = cdiv(SLOTS, WAVE)
        done = None  # tiles of the earlier rounds
        for er in range_constexpr(rounds):
            e = er * WAVE + lane
            mine0 = e < SLOTS
            cnt = mine0.select(
                fx.ptr_load(cnt_of + fx.min(e, SLOTS - 1)), fx.Int32(0)
            )
            tiles = mine0.select(
                (fx.min(cnt, PC) + TILE_COLS - 1) // TILE_COLS, fx.Int32(0)
            )
            incl = wave_incl_scan(tiles, lane)
            if const_expr(done is None):
                tile0 = incl - tiles
                n_tiles = read_lane_i32(incl, WAVE - 1)
            else:
                tile0 = done + incl - tiles
                n_tiles = done + read_lane_i32(incl, WAVE - 1)
            if const_expr(er == 0 or er == rounds - 1):
                if lane == 0:
                    if const_expr(er == 0):
                        # an empty plan's first tile is expert 0, column 0 (a later real tile 0 wins)
                        fx.ptr_store(fx.Int32(0), tile_of)
                    if const_expr(er == rounds - 1):
                        fx.ptr_store(n_tiles, nt)
            for j in range_constexpr(TILES_PER_EXPERT):
                if j < tiles:
                    fx.ptr_store(e * PC + j * TILE_COLS, tile_of + (tile0 + j))
            done = n_tiles
    lds_barrier()
    return uniform(fx.ptr_load(nt))


# ---------------------------------------------------------------- 1 + 2. the experts
@flyc.jit
def stage_xq_cols(c, e, col0, n, xv=None):
    """Expert e's columns col0 .. col0 + n as MX FP8 blocks into LDS: column j's
    code words at xcol[j XQP ..], its scale words at xcol[XS_BASE + j XSW ..]; a
    32-value block is four lanes' (``xv``: the loads, already in flight)."""
    S, tid, xcol = c["S"], c["tid"], c["xcol"]
    if const_expr(xv is None):
        xv = xq_loads(c, e, col0, n)
    for i in range_constexpr(tile_cols(S)):
        vb = fx.Vector(xv[i]).bitcast(fx.BFloat16).to(fx.Float32)
        vals = [fx.Float32(vb[k]) for k in range(8)]
        amax = abs(vals[0])
        for k in range_constexpr(1, 8):
            amax = fx.max(amax, abs(vals[k]))
        amax = butterfly(amax, (1, 2), fx.max)
        e8, inv = mx8_scale(amax)
        q = [v * inv for v in vals]
        w0 = fp8_word(q[0], q[1], q[2], q[3])
        w1 = fp8_word(q[4], q[5], q[6], q[7])
        sw = butterfly(e8 << (8 * ((tid // 4) % 4)), (4, 8), bor)
        if fx.Int32(i) < n:
            fx.ptr_store(
                fx.Vector.from_elements([w0, w1], fx.Int32).bitcast(fx.Float32),
                xcol + (i * XQP + 2 * tid),
            )
            if (tid % 16) == 0:
                fx.ptr_store(
                    sw.bitcast(fx.Float32), xcol + (XS_BASE + i * XSW + tid // 16)
                )
    lds_barrier()


# (FFNJ 2) the K quarters' mids counters: four LDS words in ``xcol``'s last column, which the dn never stages at
# <= 8 rows; a quarter is in once its four staging waves have each added one a lane
FFNJ_CNT = (TILE_COLS - 1) * XQP
FFNJ_QUARTER = 4 * WAVE


def ffnj_q_on(S: int, kp_val: int) -> bool:
    """(FFNJ 2) whether a dn K-split round of ``kp_val`` waves an item at ``S`` rows takes the per-quarter mids
    readiness: wave w stages K quarter w // 4 (``ffnj_v``), which needs 4 waves of 32 lanes a quarter of 32 blocks."""
    return bool(FFNJ & 2) and kp_val in (2, 4) and tile_cols(S) <= 8 and UG_T == 4 * WAVE and WAVES == 16


def ffnj_v(c, i: int):
    """(FFNJ 2) the staged mid block of thread (wave w, lane l), round i, as ``stage_mid_q``'s index v (block
    v % UG_T of column v / UG_T): block 32 (w // 4) + l of column w % 4 + 4 i."""
    wave, lane = c["wave"], c["lane"]
    return (wave // 4) * WAVE + lane + UG_T * (wave % 4 + 4 * i)


def ffnj_arrive(c):
    """(FFNJ 2) this wave's staged mids are in LDS: count them in its quarter's word (every lane adds one)."""
    rocdl.s_wait_dscnt(0)
    rocdl.sched_barrier(0)
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add, (c["xcol"] + (FFNJ_CNT + c["wave"] // 4)).llvm_ptr, as_ir_value(fx.Int32(1)),
        llvm.AtomicOrdering.monotonic, syncscope="workgroup",
    )  # fmt: skip
    rocdl.s_wait_dscnt(0)


def ffnj_wait(c, qs):
    """(FFNJ 2) wait until the K quarters ``qs`` (traced indices) are staged: their counters at ``FFNJ_QUARTER``
    (volatile LDS loads: the stream's operand loads are volatile too, so none moves above the wait)."""
    base = lds_addr(c["xcol"]) + FFNJ_CNT * 4

    def load_all():
        return fx.Vector.from_elements([lds_load4(base + q * 4) for q in qs], fx.Int32)

    def pending(v):
        bad = v[0] < fx.Int32(FFNJ_QUARTER)
        for k in range_constexpr(1, len(qs)):
            bad = bad | (v[k] < fx.Int32(FFNJ_QUARTER))
        return bad

    _spin(load_all, pending)
    rocdl.sched_barrier(0)


@flyc.jit
def stage_mid_q(c, e, col0, n, first=None, issue_only=False, qmap=False):
    """Expert e's columns col0 .. col0 + n's mid blocks (MX FP8, from the ug items)
    into LDS in ``stage_xq_cols``' layout; every round polled in one spin (a column
    past n polls the last one's, its store skipped). ``issue_only``: issue the poll's
    first round and return its words (``Mailbox.poll_issue``); ``first``: those words
    (``Mailbox.poll_wait``). ``qmap`` (FFNJ 2): the threads take ``ffnj_v``'s blocks and each wave
    counts itself in its K quarter's word (``ffnj_arrive``) instead of the workgroup barrier."""
    S, tid, xcol, poll, mid = c["S"], c["tid"], c["xcol"], c["poll"], c["mid"]
    XR = cdiv(tile_cols(S) * UG_T, THREADS)
    assert not qmap or XR <= 2, XR

    def v_at(i):
        return ffnj_v(c, i) if qmap else tid + THREADS * i

    def specs(i):
        v = v_at(i)  # block v % UG_T of column v / UG_T
        j = fx.min(v // UG_T, n - 1)
        base = (pick_at(c, e, col0 + j) * UG_T + v % UG_T) * MID_W
        return [(mid, base + 2 * w, 2) for w in range(4)] + [(mid, base + 8, 1)]

    all_specs = [sp for i in range(XR) for sp in specs(i)]
    if const_expr(issue_only):
        if const_expr(K3_DNJ and FFNJ & 1):
            return c["mb"].poll_issue_masked(all_specs, plain=(K3_DNJ & 2) != 0, limit=len(all_specs))
        return c["mb"].poll_issue(all_specs)
    if const_expr(first is not None):
        if const_expr(K3_DNJ and FFNJ & 1):
            # (the DNJ re-polls of the default order below, from the first round issued ahead of the prologue)
            if const_expr(PIPE2 & 4):
                got = c["mb"].poll_masked_pipe(all_specs, limit=len(all_specs), first=first)
            else:
                got = c["mb"].poll_wait_masked(all_specs, first, limit=len(all_specs))
        else:
            got = c["mb"].poll_wait(all_specs, first)
    elif const_expr(K3_DNJ):
        mb, ns = c["mb"], len(all_specs)
        w0 = mb.poll_issue_masked(all_specs, plain=(K3_DNJ & 2) != 0, limit=ns)
        if const_expr(PIPE2 & 4):
            got = mb.poll_masked_pipe(all_specs, limit=ns, first=w0)  # (PIPE2 bit 4) two rounds in flight
        else:
            got = mb.poll_wait_masked(all_specs, w0, limit=ns)
    else:
        got = poll(all_specs, batch=5 * XR)
    for i in range_constexpr(XR):
        v = v_at(i)
        g = 5 * i
        blk = v % UG_T
        sw = butterfly((got[g + 4][0] & 0xFF) << (8 * (blk % 4)), (1, 2), bor)
        if v < n * UG_T:
            words = [got[g + w // 2][w % 2] for w in range(8)]
            at = (v // UG_T) * XQP + blk * 8
            fx.ptr_store(
                fx.Vector.from_elements(words[:4], fx.Int32).bitcast(fx.Float32),
                xcol + at,
            )
            fx.ptr_store(
                fx.Vector.from_elements(words[4:], fx.Int32).bitcast(fx.Float32),
                xcol + (at + 4),
            )
            if (blk % 4) == 0:
                fx.ptr_store(
                    sw.bitcast(fx.Float32),
                    xcol + (XS_BASE + (v // UG_T) * XSW + blk // 4),
                )
    if const_expr(qmap):
        ffnj_arrive(c)
    else:
        lds_barrier()


@flyc.jit
def put_mid_block(c, blk, e, col0, n, par):
    """Each column's 32 mids of block ``blk`` as one MX FP8 block to ``k3_mid``:
    wave j = column, lane r = mid r of the block (a whole wave a block). Mid r is
    the item's interleaved rows 2 r (gate) and 2 r + 1 (up): super-row r / 16, tile
    (r % 16) / 8, rows M = 2 (r % 8), M + 1 of that tile."""
    lane, wave, put, mid, red = c["lane"], c["wave"], c["put"], c["mid"], c["red"]
    j = wave
    r = lane
    slot = 4 * par + 2 * (r // 16) + (r % 16) // 8
    gate, up = acc_pair(red, slot, 2 * (r % 8), fx.min(j, n - 1))
    act = silu_mul(gate, up)
    amax = butterfly(abs(act), WAVE_OFFSETS, fx.max)
    e8, inv = mx8_scale(amax)
    word = butterfly(fp8_byte(act * inv) << (8 * (r % 4)), (1, 2), bor)
    if (j < n) & ((r % 4) == 0):
        base = (pick_at(c, e, col0 + j) * UG_T + blk) * MID_W
        put(mid, base + r // 4, word)
        if r == 0:
            put(mid, base + 8, e8)


@flyc.jit
def put_rows(c, region, width, r, rows, e, col0, n, vals_of):
    """Thread (column j = tid % 16, row pair rp = tid / 16): rows 2 rp, + 1 of the
    item's ``rows`` for column j < n -> ``region`` (``width`` elements a row) at
    the column's pick's row, ``vals_of(row, j)`` the value, bf16 pairs."""
    tid, put_bf = c["tid"], c["put_bf"]
    j = tid % TILE_COLS
    for g in range_constexpr(cdiv(rows // 2, THREADS // TILE_COLS)):
        rp = tid // TILE_COLS + g * (THREADS // TILE_COLS)
        if (j < n) & (rp < rows // 2):
            p = pick_at(c, e, col0 + j)
            put_bf(region, p * width + r * rows + 2 * rp, [vals_of(2 * rp, j), vals_of(2 * rp + 1, j)])  # fmt: skip


def item_range(slot, total):
    """The first item and the item count of CTA slot ``slot`` of ``total`` items in
    contiguous ranges: the last ``total % BLOCKS`` slots take one item more. The dn
    ranges go to the slots in reverse (``BLOCKS - 1 - bid``)."""
    m, r = total // BLOCKS, total % BLOCKS
    first = slot * m + fx.max(slot - (BLOCKS - r), 0)
    return first, m + (slot >= BLOCKS - r).select(fx.Int32(1), fx.Int32(0))


@flyc.jit
def stage_ug(c, n_tiles):
    """This CTA's contiguous range of the ug items (tile, 32-mid block), two a loop turn in
    four fixed register slots (two super-rows an item): each slot's next super-row, two
    items ahead, is issued right after its WMMAs, so two items (four super-rows) stream while
    one computes and no loop-carried register is copied (a copy waits for its load). An odd
    range's last turn has a dead second item (zeros, no traffic, nothing published). The
    tile's x is restaged at a tile boundary; after both super-rows the SwiGLU mids of the 32
    rows leave as an MX FP8 block. The reduction rows alternate between the turn's two
    items: one barrier an item. Returns the dn stage's first four items' weights, in flight
    (the slots' prefetch past the ug range)."""
    bid = c["bid"]
    TU = n_tiles * UG_T
    q0, n_items = item_range(k3_slot(bid), TU)
    t0 = q0 // UG_T
    e0, c0, n0 = tile_info(c, t0, n_tiles)
    pre = c["xq_pre"]
    xv0 = xq_all_loads(c) if pre else xq_loads(c, e0, c0, n0)
    TD = n_tiles * DN_T
    dq0, dn_n = item_range(BLOCKS - 1 - k3_slot(bid), TD)
    NE = ((n_items + 1) // 2) * 2  # positions the loop covers (an odd range: one dead)

    def pos_loads(pos, pr):
        """Slot ``pr`` (super-row) of range position ``pos``: an ug item's super-row, none
        (a dead position), or past the loop the dn stage's items 2 (pos - NE) + pr."""
        dpos = 2 * (pos - NE) + pr
        dq = dq0 + fx.max(fx.min(dpos, dn_n - 1), fx.Int32(0))
        is_dn = pos >= NE
        live = (pos < n_items) | (is_dn & (dpos < dn_n))
        return ug_slot_loads(
            c,
            q0 + fx.max(fx.min(pos, n_items - 1), fx.Int32(0)),
            pr,
            dq,
            n_tiles,
            is_dn,
            live,
        )

    a0 = pos_loads(fx.Int32(0), 0)
    a1 = pos_loads(fx.Int32(0), 1)
    b0 = pos_loads(fx.Int32(1), 0)
    b1 = pos_loads(fx.Int32(1), 1)
    if const_expr(pre):
        stage_xq_all(c, xv0)
    else:
        stage_xq_cols(c, e0, c0, n0, xv0)

    def item(pos, par, s0, s1, cur_t):
        """Position ``pos`` (reduction rows ``par``) from slots ``s0`` / ``s1``; their next
        weights (position pos + 2) and the staged tile."""
        live = pos < n_items
        q = q0 + fx.max(fx.min(pos, n_items - 1), fx.Int32(0))
        ti = q // UG_T
        e, col0, n = tile_info(c, ti, n_tiles)
        if const_expr(not pre):
            if ti != cur_t:
                lds_barrier()  # every thread is done with the previous tile's columns
                stage_xq_cols(c, e, col0, n)
                cur_t = ti
        if const_expr(pre):
            col = lane_token(c, e, col0, n)
        else:
            col = lane_col(c, n)
        xb = [xq_b(c, col, UG_CHUNKS, kc) for kc in range(UG_CHUNKS)]
        for t in range_constexpr(2):
            tile_store(c, 4 * par + t, tile_wmmas(s0, t, xb))
        n0_ = pos_loads(pos + 2, 0)
        for t in range_constexpr(2):
            tile_store(c, 4 * par + 2 + t, tile_wmmas(s1, t, xb))
        n1_ = pos_loads(pos + 2, 1)
        lds_barrier()
        if live:
            put_mid_block(c, q % UG_T, e, col0, n, par)
        return n0_, n1_, cur_t

    cur_t = t0
    for k in range(0, NE // 2):
        a0, a1, cur_t = item(2 * k, 0, a0, a1, cur_t)
        b0, b1, cur_t = item(2 * k + 1, 1, b0, b1, cur_t)
    return a0, a1, b0, b1


@flyc.jit
def stage_dn(c, n_tiles, first=None):
    """This CTA's contiguous range of the dn items (tile, 32-row block), four a loop
    turn in four fixed register slots (each slot's item four ahead issued after its
    WMMAs; past the range a dead item: zeros, no traffic, nothing published): the tile's
    mid blocks restaged at a tile boundary, each item's 32 y rows of its columns to
    ``k3_y``, and their finalized values' sums of squares (v = bf16(bf16(y) pen_w), a
    wave partial a column in LDS, summed and published an item later, behind that item's
    barrier) to ``k3_ss``. ``first``: the first four items' weights, in flight."""
    bid, red = c["bid"], c["red"]
    TD = n_tiles * DN_T
    q0, n_items = item_range(BLOCKS - 1 - k3_slot(bid), TD)
    slots = (
        list(first)
        if first is not None
        else [dn_slot_loads(c, q0, n_items, fx.Int32(j), n_tiles) for j in range(4)]
    )
    tid, lane, wave, misc, put = c["tid"], c["lane"], c["wave"], c["misc"], c["put"]
    j16, rp = tid % TILE_COLS, tid // TILE_COLS

    def publish_ss(par, pq, pe, pc0, pn):
        if (pq >= 0) & (tid < TILE_COLS) & (tid < pn):
            tot = fx.ptr_load(misc + (par * (WAVES * TILE_COLS) + tid))
            for w in range_constexpr(1, WAVES):
                tot = tot + fx.ptr_load(
                    misc + (par * (WAVES * TILE_COLS) + w * TILE_COLS + tid)
                )
            put(c["ss"], pick_at(c, pe, pc0 + tid) * DN_T + pq % DN_T, tot)

    def item(pos, par, w, cur_t, prev):
        """dn item at range position ``pos`` (its weights ``w``; past the range: dead),
        reduction rows / ss partials by the position's parity ``par``. Returns (the slot's
        next weights, the staged tile, this item as ``prev``)."""
        live = pos < n_items
        q = q0 + fx.max(fx.min(pos, n_items - 1), fx.Int32(0))
        ti = q // DN_T
        e, col0, n = tile_info(c, ti, n_tiles)
        if ti != cur_t:
            lds_barrier()  # every thread is done with the previous tile's columns
            stage_mid_q(c, e, col0, n)
            stamp(c, 12)  # a tile's mids arrived (the CTA's last tile's survives)
            cur_t = ti
        rr = 2 * fx.min(rp, fx.Int32(15))  # this thread's row pair of the item
        pw = bf2_f32(fx.ptr_load(c["pw"] + (((q % DN_T) * 32 + rr) // 2)))
        col = lane_col(c, n)
        xb = [xq_b(c, col, DN_CHUNKS, kc) for kc in range(DN_CHUNKS)]
        for t in range_constexpr(2):
            tile_store(c, 2 * par + t, tile_wmmas(w, t, xb))
        nxt = dn_slot_loads(c, q0, n_items, pos + 4, n_tiles)
        lds_barrier()
        publish_ss(1 - par, *prev)
        n_pub = live.select(n, fx.Int32(0))  # a dead item publishes nothing
        ya, yb = acc_pair(red, 2 * par + rr // 16, rr % 16, j16)
        put_rows(c, c["y"], MOE_HIDDEN, q % DN_T, 32, e, col0, n_pub, lambda row, j: (row % 2 == 0).select(ya, yb))  # fmt: skip
        # (row pairs 16 .. 31 are no rows of the item: threads 256 .. 511 add 0)
        v0 = bf16_round(bf16_round(ya) * pw[0])
        v1 = bf16_round(bf16_round(yb) * pw[1])
        ss = ((j16 < n_pub) & (rp < 16)).select(v0 * v0 + v1 * v1, fx.Float32(0.0))
        ss = butterfly(ss, (16,))  # the wave's two row pairs of column j16
        if lane < TILE_COLS:
            fx.ptr_store(
                ss, misc + (par * (WAVES * TILE_COLS) + wave * TILE_COLS + lane)
            )
        return nxt, cur_t, live.select(q, fx.Int32(-1)), e, col0, n_pub

    s0, s1, s2, s3 = slots
    cur_t = fx.Int32(-1)
    pq, pe, pc0, pn = fx.Int32(-1), fx.Int32(0), fx.Int32(0), fx.Int32(0)
    for k in range(0, (n_items + 3) // 4):
        s0, cur_t, pq, pe, pc0, pn = item(4 * k, 0, s0, cur_t, (pq, pe, pc0, pn))
        s1, cur_t, pq, pe, pc0, pn = item(4 * k + 1, 1, s1, cur_t, (pq, pe, pc0, pn))
        s2, cur_t, pq, pe, pc0, pn = item(4 * k + 2, 0, s2, cur_t, (pq, pe, pc0, pn))
        s3, cur_t, pq, pe, pc0, pn = item(4 * k + 3, 1, s3, cur_t, (pq, pe, pc0, pn))
    lds_barrier()  # ``red`` is reused by the fin and unpool stages; the last item's partials are in
    # the last turn's last item (parity 1; past the range: dead, and its predecessor published)
    publish_ss(fx.Int32(1), pq, pe, pc0, pn)


# ---------------------------------------------------------------- 3. fin + all-reduce
@flyc.jit
def stage_ug2(c, n_tiles):
    """This CTA's contiguous range of the ug items (tile, 32-mid block), each two
    super-rows held in two fixed register slots: a slot's next super-row (the next
    item's) is issued right after its WMMAs, so two super-rows stream while the
    other computes and no loop-carried register is copied (a copy waits for its
    load). The tile's x is restaged at a tile boundary; after both super-rows the
    SwiGLU mids of the 32 rows leave as an MX FP8 block. The reduction rows
    alternate between items: one barrier an item. Returns the dn stage's first two
    items' weights, in flight (the last item's prefetch)."""
    bid = c["bid"]
    TU = n_tiles * UG_T
    q0, n_items = item_range(k3_slot(bid), TU)
    t0 = q0 // UG_T
    e0, c0, n0 = tile_info(c, t0, n_tiles)
    pre = c["xq_pre"]
    xv0 = xq_all_loads(c) if pre else xq_loads(c, e0, c0, n0)
    TD = n_tiles * DN_T
    dq0, dn_n = item_range(BLOCKS - 1 - k3_slot(bid), TD)
    dq1 = dq0 + fx.min(
        fx.Int32(1), dn_n - 1
    )  # dn's second item (its first again in a range of one)
    none = n_items == 0  # a CTA without ug items: dn's first two items first thing
    cur0 = ug_or_dn_pair_loads(c, q0, 0, dq0, n_tiles, none)
    cur1 = ug_or_dn_pair_loads(c, q0, 1, dq1, n_tiles, none)
    if const_expr(pre):
        stage_xq_all(c, xv0)
    else:
        stage_xq_cols(c, e0, c0, n0, xv0)
    cur_t = t0
    for i in range(0, n_items):
        q = q0 + i
        ti = q // UG_T
        e, col0, n = tile_info(c, ti, n_tiles)
        if const_expr(not pre):
            if ti != cur_t:
                lds_barrier()  # every thread is done with the previous tile's columns
                stage_xq_cols(c, e, col0, n)
                cur_t = ti
        last = i + 1 >= n_items
        if const_expr(pre):
            col = lane_token(c, e, col0, n)
        else:
            col = lane_col(c, n)
        xb = [xq_b(c, col, UG_CHUNKS, kc) for kc in range(UG_CHUNKS)]
        par = i % 2
        for t in range_constexpr(2):
            tile_store(c, 4 * par + t, tile_wmmas(cur0, t, xb))
        nxt0 = ug_or_dn_pair_loads(c, q + 1, 0, dq0, n_tiles, last)
        for t in range_constexpr(2):
            tile_store(c, 4 * par + 2 + t, tile_wmmas(cur1, t, xb))
        nxt1 = ug_or_dn_pair_loads(c, q + 1, 1, dq1, n_tiles, last)
        lds_barrier()
        put_mid_block(c, q % UG_T, e, col0, n, par)
        cur0 = nxt0
        cur1 = nxt1
    return cur0, cur1


@flyc.jit
def stage_dn2(c, n_tiles, first=None):
    """This CTA's contiguous range of the dn items (tile, 32-row block), two a loop
    turn in two fixed register slots (each slot's item two ahead issued after its
    WMMAs; an odd range's last turn recomputes its last item, publishing the same
    values again): the tile's mid blocks restaged at a tile boundary, each item's
    32 y rows of its columns to ``k3_y``, and their finalized values' sums of squares
    (v = bf16(bf16(y) pen_w), a wave partial a column in LDS, summed and published
    an item later, behind that item's barrier) to ``k3_ss``. ``first``: the first
    two items' weights, in flight."""
    bid, red = c["bid"], c["red"]
    TD = n_tiles * DN_T
    q0, n_items = item_range(BLOCKS - 1 - k3_slot(bid), TD)
    cur_a, cur_b = (
        first
        if first is not None
        else (
            dn_pair_loads(c, q0, n_tiles),
            dn_pair_loads(c, q0 + fx.min(fx.Int32(1), n_items - 1), n_tiles),
        )
    )
    tid, lane, wave, misc, put = c["tid"], c["lane"], c["wave"], c["misc"], c["put"]
    j16, rp = tid % TILE_COLS, tid // TILE_COLS

    def publish_ss(par, pq, pe, pc0, pn):
        if (pq >= 0) & (tid < TILE_COLS) & (tid < pn):
            tot = fx.ptr_load(misc + (par * (WAVES * TILE_COLS) + tid))
            for w in range_constexpr(1, WAVES):
                tot = tot + fx.ptr_load(
                    misc + (par * (WAVES * TILE_COLS) + w * TILE_COLS + tid)
                )
            put(c["ss"], pick_at(c, pe, pc0 + tid) * DN_T + pq % DN_T, tot)

    def item(pos, w, cur_t, prev):
        """dn item at range position ``pos`` (its weights ``w``; past the range: the
        last item again), reduction rows / ss partials by the position's parity.
        Returns (the slot's next weights, the staged tile, this item as ``prev``)."""
        q = q0 + fx.min(pos, n_items - 1)
        ti = q // DN_T
        e, col0, n = tile_info(c, ti, n_tiles)
        if ti != cur_t:
            lds_barrier()  # every thread is done with the previous tile's columns
            stage_mid_q(c, e, col0, n)
            stamp(c, 12)  # a tile's mids arrived (the CTA's last tile's survives)
            cur_t = ti
        rr = 2 * fx.min(rp, fx.Int32(15))  # this thread's row pair of the item
        pw = bf2_f32(fx.ptr_load(c["pw"] + (((q % DN_T) * 32 + rr) // 2)))
        par = pos % 2
        col = lane_col(c, n)
        xb = [xq_b(c, col, DN_CHUNKS, kc) for kc in range(DN_CHUNKS)]
        for t in range_constexpr(2):
            tile_store(c, 2 * par + t, tile_wmmas(w, t, xb))
        nxt = dn_pair_loads(c, q0 + fx.min(pos + 2, n_items - 1), n_tiles)
        lds_barrier()
        publish_ss(1 - par, *prev)
        ya, yb = acc_pair(red, 2 * par + rr // 16, rr % 16, j16)
        put_rows(c, c["y"], MOE_HIDDEN, q % DN_T, 32, e, col0, n, lambda row, j: (row % 2 == 0).select(ya, yb))  # fmt: skip
        # (row pairs 16 .. 31 are no rows of the item: threads 256 .. 511 add 0)
        v0 = bf16_round(bf16_round(ya) * pw[0])
        v1 = bf16_round(bf16_round(yb) * pw[1])
        ss = ((j16 < n) & (rp < 16)).select(v0 * v0 + v1 * v1, fx.Float32(0.0))
        ss = butterfly(ss, (16,))  # the wave's two row pairs of column j16
        if lane < TILE_COLS:
            fx.ptr_store(
                ss, misc + (par * (WAVES * TILE_COLS) + wave * TILE_COLS + lane)
            )
        return nxt, cur_t, q, e, col0, n

    cur_t = fx.Int32(-1)
    pq, pe, pc0, pn = fx.Int32(-1), fx.Int32(0), fx.Int32(0), fx.Int32(0)
    for k in range(0, (n_items + 1) // 2):
        cur_a, cur_t, pq, pe, pc0, pn = item(2 * k, cur_a, cur_t, (pq, pe, pc0, pn))
        cur_b, cur_t, pq, pe, pc0, pn = item(2 * k + 1, cur_b, cur_t, (pq, pe, pc0, pn))
    lds_barrier()  # ``red`` is reused by the fin and unpool stages; the last item's partials are in
    # the last turn's second item (parity 1; past an odd range: the last item again)
    publish_ss(fx.Int32(1), pq, pe, pc0, pn)


# ---------------------------------------------------------------- 3. fin + all-reduce
# ---------------------------------------------------------------- wave-owned expert items
# K3_WAVE = 1: a wave runs whole ug / dn items over the full K (no cross-wave K split): no ``red``
# reduction and no CTA barrier per item, and a FIFO of the next chunks' weights in flight per wave
# (``K3W_DEPTH_UG`` / ``K3W_DEPTH_DN`` chunks of 128 K).
K3W_DEPTH_UG = int(os.environ.get("SGLANG_AMD_MONO_K3W_DEPTH_UG", "4"))
K3W_DEPTH_DN = int(os.environ.get("SGLANG_AMD_MONO_K3W_DEPTH_DN", "8"))
K_CHUNKS = MOE_HIDDEN // CHUNK  # 32 chunks of 128 over the full K (w13 and w2 alike)
# items a wave takes at most: a CTA's range of at most cdiv(LOCAL_EXPERTS UG_T, BLOCKS) items
# (S <= 16: an expert has one column tile), split over the waves
K3W_ITEMS = cdiv(cdiv(LOCAL_EXPERTS * max(UG_T, DN_T), BLOCKS), WAVES)
# SGLANG_AMD_MONO_K3_WSLOT: which wave takes a CTA's k-th expert item (ring build). A CTA at a narrow step has
# fewer items than waves, and the waves that stream share the CU's SIMDs: an item takes longer the more waves of
# its CU are busy, and the ring depth hardly matters: the stream is bound by the waves' share of a SIMD, not by
# memory. 0: item k on wave k (the first waves); 1: the waves in the order 0, 4, 8, 12, 1, 5, .. (one a group of four first); 2 (default):
# 0, 5, 10, 15, 1, 6, 11, 12, .. (the first four differ in both wave / 4 and wave % 4, and so does every next four).
K3_WSLOT = int(os.environ.get("SGLANG_AMD_MONO_K3_WSLOT", "2"))
# SGLANG_AMD_MONO_K3_PUBX / K3_PUBXP=N (timing probes, results bit-identical): the item form's local publishes (ug
# mid blocks, dn y rows and sums of squares: scattered tagged stores, a pick a lane) / the cross-GPU pushes (fin
# partials, unpooled rows) issued N times (the same words): the time a publish costs, from N = 2 vs 1
K3_PUBX = int(os.environ.get("SGLANG_AMD_MONO_K3_PUBX", "1"))
K3_PUBXP = int(os.environ.get("SGLANG_AMD_MONO_K3_PUBXP", "1"))
assert K3_PUBX in (1, 2) and K3_PUBXP in (1, 2), (K3_PUBX, K3_PUBXP)
# PUBXP's repeats push the words again as tokens past the step's; with K3_SENT those are sentinel words that no reader
# re-arms (the readers re-arm only the step's tokens), so a later step could read a stale one as landed
assert not (K3_PUBXP == 2 and K3_SENT), f"K3_PUBXP=2 needs K3_SENT=0 (got {K3_SENT}): its extra sentinel words are never re-armed"
PUBX_PICKS = 8 * TOP_K  # a repeat's pick offset (8 rows' picks: the probe runs at <= 8 rows)
# SGLANG_AMD_MONO_K3_YD=1 (TP4, opt-in A/B; KT-a V1 / d1 "A1" y-direct): the dn epilogue pushes its y rows (bf16
# pairs) as sentinel words to every rank's ``yd_s`` and the columns' sums of squares as tagged pairs to every rank's
# ``ssd`` (its own last), in the layer's parity half; every rank's fin task then rebuilds each rank's partial itself
# (the slot-order terms of
# the picks that rank's experts took, zero for the others: the terms that rank's fin summed), rounds each to bf16 and
# sums them in rank order: the ``ffn`` all-reduce's result bit for bit, with no partial exchange. Each y word has one
# reader (an active fin wave's thread), which re-arms it; a sum of squares has one reader a fin part (each part's
# rms needs the whole row's), so those are tagged pairs, never re-armed. The halves alternate by layer: a rank pushes to a half
# again two layers on, after its fin of the layer between polled the reader's pushes of that layer, which the reader
# issued after the release (before its fin flag) that followed its re-arms. Ring builds at 8 rows (the fin's S >= 8
# form, WA == TOP_K), MXFP4 experts; not with buddy (the owners follow the home map: expert // LOCAL_EXPERTS).
# (lane VXKT: on by default at TP4 on this branch; SGLANG_AMD_MONO_K3_YD=0 is the base path for A/Bs)
K3_YD = os.environ.get("SGLANG_AMD_MONO_K3_YD", "1" if TP == 4 else "0") == "1"
assert not (K3_YD and (TP != 4 or K3_FINQ or K3_PUBX != 1 or K3_PUBXP != 1 or K3_FSYM or K3_FREP != 1 or RSAG)), "K3_YD alone"
FINM_SC = TOP_K * WAVES + WAVES  # (K3_YD fin) the scores' LDS floats in ``red`` (after the fin's rinv words)
YD_HALF = MAX_TOKENS // 2  # tokens a parity half of ``yd_s`` / ``ssd``
assert FINM_SC + 2 * TOP_K <= RED_SLOT_FLOATS


# SGLANG_AMD_MONO_K3_YDBM=1 (with K3_YD; lane RO-V1, the ypx2 probe's ydb form): K3_YD's push block-major. A tile's
# CTAs take contiguous dn items in 128 B-aligned pairs where every block keeps the strided map's K split (``ydbm_map``;
# the K split is chosen on the strided map's item count, as without the knob, so each block's sums are the base's
# bits); else the strided map (64 B pieces). Each item's epilogue stages its y words and sums of squares in LDS
# (``ystg``: [pick][item][64 B], then [pick][item] floats); past the CTA's items one barrier, then the CTA pushes its
# items of each pick's row, 512 B a store instruction (32 lanes x 16 B of one row), each wave looping over the ranks
# (the peers first, own last). The words are K3_YD's. A tile whose staging passes YDBM_STG_BYTES takes K3_YD's push.
K3_YDBM = os.environ.get("SGLANG_AMD_MONO_K3_YDBM", "1" if K3_YD else "0") == "1"
assert not K3_YDBM or K3_YD, "K3_YDBM: K3_YD's push form"
# SGLANG_AMD_MONO_K3_YDIW=1 (with K3_YDBM; default on): on the fin CTAs the staged y rows go out from the waves that
# hold no fin result (waves >= YDIW_W0 = the fin's WA), and only the fin's active waves (fbuf stores, y re-arms) wait
# for their stores before the fin flag. One store counter covers local and remote stores, so a wave that pushed y to
# the peers and then releases waits for the remote acks (~4.2 us after issue vs ~1.4 local: lane RO-V1's probe, ydb
# issue -> performed); K3_YDBM put that wait on every fin CTA's release, inside the fin -> unpool hand-off. The same
# split as the base fin's FIN_IDLE push. Same words, same addresses: bitwise.
K3_YDIW = os.environ.get("SGLANG_AMD_MONO_K3_YDIW", "1" if K3_YDBM else "0") == "1"
assert not K3_YDIW or K3_YDBM, "K3_YDIW: K3_YDBM's push"
YDIW_W0 = TOP_K  # the fin's active waves at 8 rows (``stage_fin_yd``: WA == TOP_K); wave WA polls loads only
YDBM_STG_BYTES = 8192  # the served picks' largest tile x items staging is 5,120 B (picks_s1b, 200 steps x 62 layers)
YDBM_SS = YDBM_STG_BYTES // 64  # a staged (pick, item)'s sum of squares
YDBM_STG_FLOATS = YDBM_STG_BYTES // 4 + YDBM_SS
# push instructions a wave takes at most: n picks x ceil(span / 512) over the stagings that fit
YDBM_UMAX = cdiv(
    max(n * cdiv(nd * 64, 512) for n in range(1, TILE_COLS + 1) for nd in range(1, YDBM_STG_BYTES // (64 * n) + 1)),
    WAVES,
)


def ydbm_kp_bounds(S: int):
    """The strided map's K-split classes in ``stage_dn_r`` at ``S`` rows: (the item-count bounds between classes, the
    lowest count whose K split depends on the item's position in the CTA, or None)."""
    if K3_BAL and 3 <= S <= 16 and K3_RAW and not PF_DN:
        return (WAVES // 4, WAVES // 2), (WAVES // 2 + 1 if S <= 4 else None)
    if 3 <= S <= 8 and K3_RAW and not PF_DN:
        return (WAVES // 2,), (WAVES // 2 + 1 if S <= 4 else None)
    return (), None


def ydbm_pair_cpts(S: int) -> list:
    """The ``my_cpt`` values whose tiles take ``K3_YDBM``'s pair map at ``S`` rows: every block's K split as the
    strided map's (the tile's strided counts in one class, no position-dependent split) and the pair counts within
    that class's capacity."""
    bounds, pos = ydbm_kp_bounds(S)
    cap = {0: WAVES // 4, 1: WAVES // 2} if len(bounds) == 2 else ({0: WAVES // 2} if bounds else {})
    out = []
    for m in range(1, DN_T // 2 + 1):
        lo_n, hi_n = DN_T // m, cdiv(DN_T, m)
        pr = 2 * cdiv(DN_T // 2, m)
        cls = [sum(n > b for b in bounds) for n in (lo_n, hi_n)]
        if cls[0] != cls[1] or (pos is not None and hi_n >= pos and lo_n <= WAVES // 2 + WAVES // 4):
            continue
        if pr > cap.get(cls[0], WAVES * K3W_ITEMS) or hi_n > WAVES * K3W_ITEMS:
            continue
        out.append(m)
    return out


def ydbm_map(S: int, sub_, my_cpt):
    """``K3_YDBM``'s dn items of a tile's CTA ``sub_`` of ``my_cpt``: (first block, block step, items). Where
    ``my_cpt`` is one of ``ydbm_pair_cpts`` the CTA takes contiguous blocks from a 128 B-aligned ``b0`` (pairs of
    blocks, spread as evenly as the strided map's counts allow); else the strided map (blocks ``sub_ + my_cpt j``)."""
    half = DN_T // 2
    my = fx.max(my_cpt, fx.Int32(1))
    m, rr = fx.Int32(half) // my, fx.Int32(half) % my
    lo = my - rr  # CTAs with m pairs; the rest take m + 1
    extra = (sub_ >= lo).select(fx.Int32(1), fx.Int32(0))
    b0p = 2 * (sub_ * m + fx.max(sub_ - lo, fx.Int32(0)))
    ndp = 2 * (m + extra)
    pair = my_cpt == fx.Int32(-1)
    for v in ydbm_pair_cpts(S):
        pair = pair | (my_cpt == fx.Int32(v))
    nds = (fx.Int32(DN_T - 1) - sub_) // my + 1
    return pair.select(b0p, sub_), pair.select(fx.Int32(1), my_cpt), pair.select(ndp, nds)


def yd_pick(c, p):
    """Pick ``p``'s row in ``yd_s`` / ``ssd``: this layer's parity half."""
    return p + (c["layer"] % 2) * (YD_HALF * TOP_K)


def yd_ss_specs(c, pp, lane):
    """The poll specs of half-row pick ``pp``'s sums of squares in this rank's ``ssd`` a lane of the fin wave
    (``DN_T // WAVE`` consecutive pairs, two a load)."""
    SSL = DN_T // WAVE
    return [(c["own_ssd"], pp * DN_T + SSL * lane + 2 * k, 2) for k in range(SSL // 2)]


PUBX_MID = PUBX_PICKS * UG_T * MID_W  # the same in mid pairs
# SGLANG_AMD_MONO_K3_NOMATH=1 (a timing probe, wrong results): the raw ring's items wait for their chunks' copies
# and refill the ring as always, but read only the scale words from LDS and run no WMMAs (is the expert stream bound
# by its math and LDS reads, or by the copies and how they are driven?)
K3_NOMATH = os.environ.get("SGLANG_AMD_MONO_K3_NOMATH", "0") == "1"
# TIMING PROBE ONLY (wrong results below 4): tiles of a ug item a wave streams: 4 (the item), 2 (one super-row:
# half the copies and WMMAs), 1 (one super-row's copies, one tile's WMMA). What a wave's stream costs when the
# item's tiles go to several waves.
K3_PROBE_TILES = int(os.environ.get("SGLANG_AMD_MONO_K3_PROBE_TILES", "4"))
assert K3_PROBE_TILES in (1, 2, 4)
assert K3_WSLOT in (0, 1, 2) and WAVES == 16, (K3_WSLOT, WAVES)
# SGLANG_AMD_MONO_K3_BAL (default 1 at every TP size): the K-split ug / dn rounds from 3 to 16 rows (the
# ring build had them at 3-8 rows only): a CTA with n <= 4 items splits K in four (all 16 waves stream), n <= 8 in two;
# 9-12 items two rounds (8 split in two, the rest in four) at <= 4 rows only, else whole items. [measured, g07 npes=1,
# us/layer] 16 rows correlated20 54.5 -> 48.7 (5-6 items a CTA ran whole items on 5-6 of 16 waves), 8 rows correlated20
# 41.8 -> 41.2; the two-round form at 8 rows uniform (8 or 9 items) ended the 9-item CTAs' ug at 21.2 against 18.2 whole
# (its second round streams 8 chunks on 4 waves after a barrier), so above 4 rows 9-12 items stay whole. The K-split
# items sum their parts' fp32 accumulators in part order (the S <= 4 forms' order). K3_PLAIN, K3_UNPW_BAR and K3_BAL
# read no TP size (a CTA's items, its waves, the launch's inputs): the TP4 served K3 at every TP size (TP8 unmeasured:
# its first npes-8 runs gate it).
K3_BAL = os.environ.get("SGLANG_AMD_MONO_K3_BAL", "1") == "1"


def wave_slot(c):
    """This wave's item slot in its CTA (``K3_WSLOT``): the wave takes items slot + WAVES i of the CTA's range."""
    wave = c["wave"]
    if K3_WSLOT == 0:
        return wave
    if K3_WSLOT == 1:
        return (wave % 4) * 4 + wave // 4
    return ((wave % 4 - wave // 4 + 4) % 4) * 4 + wave // 4


def chunk_loads(c, r_w, r_s, srow, kc):
    """This lane's loads of super-row ``srow``'s chunk ``kc`` (k 128 kc ..), in flight: the two
    tiles' A operands (8 dwords each, the shuffled layout as ``sr_loads``) and the chunk's
    n32k4 scale word."""
    lane = c["lane"]
    l16, h = lane % 16, lane // 16
    sc = fx.Int32(
        bo.buffer_load(r_s, ((srow // 32) * SR_SCALE_BYTES + kc * 128 + lane * 4) // 4, vec_width=1, dtype=T.i32)
    )  # fmt: skip
    ts = []
    for t in range(2):
        base = (srow // 16 + t) * TILE_BYTES + l16 * 16
        lo = ld4(r_w, (base + (4 * kc + h) * 256) // 4)
        hi = ld4(r_w, (base + (4 * kc + 2 + h) * 256) // 4)
        ts.append(cat([lo, hi]))
    return ts[0], ts[1], sc


def xq_b_at(c, xcol, col, kc):
    """This lane's B operand of chunk ``kc`` (of the full K) from LDS column ``col`` of the
    staged region ``xcol``: 16 code words and the chunk's scale word (``xq_b`` layout)."""
    lane = c["lane"]
    base = col * XQP + kc * 32 + (lane // 16) * 4
    parts = [fx.ptr_load(xcol + (base + 8 * j), result_type=_v(4)) for j in range(4)]
    q = cat(parts).bitcast(fx.Int32)
    sc = fx.ptr_load(xcol + (XS_BASE + col * XSW + kc)).bitcast(fx.Int32)
    return q, sc


def wmma_s(a, b, acc, sa, sb, t):
    return fx.Vector(
        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
            T.vec(ACC, T.f32), a, b, acc, sa, sb, fmtA=4, fmtB=0, scaleAType=t, scaleBType=0
        )
    )  # fmt: skip


def stream_rows(c, srcs, xcol, col, depth):
    """The full-K product of the super-rows ``srcs`` [(r_w, r_s, srow)] with LDS column ``col``
    of ``xcol``: per super-row the two tiles' fp32 accumulators. The weights stream through a
    FIFO ``depth`` chunks deep (each chunk's loads issued ``depth`` chunks before its WMMAs; the
    loads of a chunk complete in issue order, so a chunk's wait leaves the later ones in flight)."""
    accs = [[fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(2)] for _ in srcs]
    fifo = []
    for kc in range_constexpr(min(depth, K_CHUNKS)):
        fifo.append([chunk_loads(c, rw, rs, sr, kc) for (rw, rs, sr) in srcs])
    rocdl.sched_barrier(0)
    for kc in range_constexpr(K_CHUNKS):
        cur = fifo.pop(0)
        if kc + depth < K_CHUNKS:
            fifo.append(
                [chunk_loads(c, rw, rs, sr, kc + depth) for (rw, rs, sr) in srcs]
            )
            rocdl.sched_barrier(0)
        xb, xs = xq_b_at(c, xcol, col, kc)
        for i in range_constexpr(len(srcs)):
            a0, a1, sa = cur[i]
            accs[i][0] = wmma_s(a0, xb, accs[i][0], sa, xs, 0)
            accs[i][1] = wmma_s(a1, xb, accs[i][1], sa, xs, 1)
    return accs


# SGLANG_AMD_MONO_K3_GVS=1 (default): the experts' async copies in the instruction's SGPR-base form. An item's
# weight / scale bases are made wave-uniform once (``u_srcs``: SGPRs); a copy's address is base + this lane's
# fixed offset (one register for every weight copy of the kernel) + a constant (the offset field). The first form
# rebuilt a per-lane 32-bit offset for every copy: 12 VALU ops a ug chunk of 53 instructions, and no-ops behind the
# WMMAs whose operand registers they rewrote. A wave's stream is bound by its instruction rate.
K3_GVS = os.environ.get("SGLANG_AMD_MONO_K3_GVS", "0") == "1"


def u_srcs(srcs):
    """The super-rows [(w, s, srow)] with wave-uniform bases (``K3_GVS``): [(w + the super-row's first tile, s + its
    scale words, None)]; as they are otherwise, or when already so."""
    if not K3_GVS or srcs is None:
        return srcs
    out = []
    for w, s, srow in srcs:
        if srow is None:
            out.append((w, s, None))
        else:
            out.append((uniform64(w + fx.Int64((srow // 16) * TILE_BYTES)), uniform64(s + fx.Int64((srow // 32) * SR_SCALE_BYTES)), None))  # fmt: skip
    return out


def ring_dst(c, n, sn):
    """This lane's LDS byte addresses of a chunk's copies in ring slot ``sn`` (items of ``n`` super-rows), each
    pinned in a register (an opaque move: the compiler otherwise rebuilds every one behind the chunk's WMMAs, and
    a VALU write to a WMMA's operand register right behind it costs eight no-ops): (the weight halves [4 i + 2 t +
    hf], the scale words [i])."""
    lane = c["lane"]
    slot = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES + sn * n * SR_SLOT_BYTES
    return [fresh(slot + j * 512 + lane * 16) for j in range(4 * n)], [fresh(slot + n * 2048 + i * 128 + lane * 4) for i in range(n)]  # fmt: skip


def ring_issue(c, srcs, kc, slot, dst=None):
    """Async copies of chunk ``kc`` of the super-rows ``srcs`` [(w, s, srow): weight / scale base
    addresses, or ``u_srcs``' uniform bases] into the ring slot at LDS byte address ``slot``
    (``chunk_loads``' bytes); ``dst``: the slot's pinned addresses (``ring_dst``)."""
    lane = c["lane"]
    l16, h = lane % 16, lane // 16
    n = len(srcs)
    lw = fx.Int64(
        fx.Uint32(l16 * 16 + h * 256)
    )  # this lane's fixed offset in a tile's chunk half
    ls = fx.Int64(fx.Uint32(lane * 4))
    for i, (w, s, srow) in enumerate(srcs):
        if srow is None:
            for t in range(2):
                for hf in range(2):
                    j = 4 * i + 2 * t + hf
                    async_copy16(w + lw + fx.Int64(t * TILE_BYTES + (4 * kc + 2 * hf) * 256), slot + j * 512 + lane * 16 if dst is None else dst[0][j], CM_NT)  # fmt: skip
            async_copy4(
                s + ls + fx.Int64(kc * 128),
                slot + n * 2048 + i * 128 + lane * 4 if dst is None else dst[1][i],
                CM_NT,
            )
            continue
        for t in range(2):
            base = (srow // 16 + t) * TILE_BYTES + l16 * 16
            for hf in range(2):
                async_copy16(w + fx.Int64(base + (4 * kc + 2 * hf + h) * 256), slot + (4 * i + 2 * t + hf) * 512 + lane * 16, CM_NT)  # fmt: skip
        async_copy4(s + fx.Int64((srow // 32) * SR_SCALE_BYTES + kc * 128 + lane * 4), slot + n * 2048 + i * 128 + lane * 4, CM_NT)  # fmt: skip


def ring_read(c, n, slot):
    """This lane's A operands and scale words of a ring slot holding ``n`` super-rows' chunk."""
    lane = c["lane"]
    out = []
    for i in range(n):
        ts = []
        for t in range(2):
            lo = lds_load16(slot + (4 * i + 2 * t) * 512 + lane * 16)
            hi = lds_load16(slot + (4 * i + 2 * t + 1) * 512 + lane * 16)
            ts.append(cat([lo, hi]))
        out.append((ts[0], ts[1], lds_load4(slot + n * 2048 + i * 128 + lane * 4)))
    return out


def ring_depth(n):
    """Chunk slots a wave's ring holds for items of ``n`` super-rows."""
    return min(RING_W_BYTES // (n * SR_SLOT_BYTES), K_CHUNKS)


def ring_prologue(c, srcs):
    """Issue the first ``ring_depth`` chunks of an item into this wave's ring (slots 0 ..)."""
    if K3_RAW and K3_PROBE_TILES == 4:
        return ring_prologue_raw(c, srcs)
    n = len(srcs)
    srcs = u_srcs(srcs)
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    for kc in range_constexpr(ring_depth(n)):
        ring_issue(c, srcs, kc, ring0 + kc * n * SR_SLOT_BYTES)


# SGLANG_AMD_MONO_K3_RAW=1 (default): the item form's ring in a lockstep layout, its copies as raw instructions. A
# wave's stream is bound by its instruction rate, and a ug chunk was 52 instructions for 4 WMMAs: 10 address
# rebuilds for its 10 refill copies (the copy instruction adds its one offset field to the LDS and to the global
# address, so the compiler subtracts the offset from an LDS address it had just built) and 8 no-ops (a VALU write
# to a WMMA's operand register right behind it). Here tile tau = 2 i + t of the item keeps its own run of the
# ring, a chunk 1 KB as in memory: chunk k's copy of tile tau is LDS[L + O] <- memory[G(tau) + O] with O = (tau
# depth + k) 1024 + 512 hf, L the lap's one base register (chunks depth lap ..: ring0 + 16 lane - 1024 depth lap,
# renewed once a lap) and G(tau) the tile's pinned base (the tile's own bytes - 1024 depth tau). The scale words
# likewise (128 B a chunk, behind the weights). A chunk is then its loads, its WMMAs and its copies: 31
# instructions (ug), 19 (dn).
K3_RAW = os.environ.get("SGLANG_AMD_MONO_K3_RAW", "1") == "1"
RAW_W = K3W_RING_UG * 4096  # the weights' bytes of a wave's ring (2 n tiles x depth chunks x 1 KB)
RAW_S = K3W_RING_UG * 256  # then the scales' (n depth 128 B)
assert RAW_W + RAW_S <= RING_W_BYTES


def raw_order(depth: int, n_chunks: int) -> list:
    """The order an item's first ``depth`` chunks are issued in. An item's tail issues the next item's chunk j into
    the slot its chunk k frees, j = k % depth, so where ``depth`` does not divide ``n_chunks`` the next item's first
    lap goes out rotated (from n_chunks % depth); the prologue issues in the same order."""
    r0 = n_chunks % depth
    return [(r0 + i) % depth for i in range(depth)]


def raw_waits(depth: int, n_chunks: int, has_next: bool) -> list:
    """Chunk kc's copies landed once at most ``raw_waits[kc]`` chunks' copies are in flight (they complete in
    issue order): the chunks issued after it before its wait (``raw_order``'s first lap, then a refill each
    chunk read: chunk kc + depth, or the next item's chunk kc % depth)."""
    seq, out = list(raw_order(depth, n_chunks)), []
    for kc in range(n_chunks):
        out.append(len(seq) - seq.index(kc) - 1)
        if kc + depth < n_chunks:
            seq.append(kc + depth)
        elif has_next:
            seq.append(("next", kc % depth))
    return out


def raw_bases(c, srcs, kc_lo=0):
    """An item's pinned global bases in the lockstep layout: (G[tile 2 i + t], Gs[super-row i]) for this lane."""
    lane = c["lane"]
    n = len(srcs)
    depth = ring_depth(n)
    assert 2 * n * depth * 1024 == RAW_W and n * depth * 128 == RAW_S, (n, depth)
    lw = fx.Int64(fx.Uint32((lane % 16) * 16 + (lane // 16) * 256))
    ls = fx.Int64(fx.Uint32(lane * 4))
    w_koff = fx.Int64(kc_lo * 1024)
    s_koff = fx.Int64(kc_lo * 128)
    G, Gs = [], []
    for i, (w, s, srow) in enumerate(srcs):
        wb = w + fx.Int64((srow // 16) * TILE_BYTES) + w_koff + lw
        for t in range(2):
            G.append(pin64(wb + fx.Int64(t * TILE_BYTES - (2 * i + t) * depth * 1024)))
        Gs.append(
            pin64(
                s
                + fx.Int64((srow // 32) * SR_SCALE_BYTES)
                + s_koff
                + ls
                + fx.Int64(-i * depth * 128)
            )
        )
    return G, Gs


def raw_issue(bases, lw_reg, ls_reg, kc, n, depth):
    """Chunk ``kc``'s copies of an item (``raw_bases``) into the lap whose base registers are ``lw_reg`` (weights)
    and ``ls_reg`` (scales): five a super-row, ``ring_issue``'s. Then ``wait_xcnt``: the compiler does not know
    these copies read their operand registers, and may move or reuse one behind them (without the waits a server
    run stopped in a wait that never completed, at 1 row)."""
    G, Gs = bases
    for i in range(n):
        for t in range(2):
            tau = 2 * i + t
            for hf in range(2):
                async_copy16_at(
                    lw_reg, G[tau], (tau * depth + kc) * 1024 + hf * 512, nt=True
                )
        async_copy4_at(ls_reg, Gs[i], (i * depth + kc) * 128, nt=True)
    wait_xcnt()


def ring_prologue_raw(c, srcs, kc_lo=0, n_chunks: int = K_CHUNKS, first: int = 0, cnt: int = -1):
    """``ring_prologue`` in the lockstep layout (optional chunk start ``kc_lo`` for K-split; ``n_chunks``: the
    items' chunks, which set the first lap's order, ``raw_order``). ``first`` / ``cnt``: only the prologue's chunks
    ``raw_order[first : first + cnt]`` (``K3_UGPRE`` / ``K3_DNPRE`` issue the prologue in two parts around a wait: the
    same copies into the same slots in the same order)."""
    lane = c["lane"]
    n = len(srcs)
    depth = ring_depth(n)
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    bases = raw_bases(c, srcs, kc_lo=kc_lo)
    l0w, l0s = fresh(ring0 + lane * 16), fresh(ring0 + RAW_W + lane * 4)
    order = raw_order(depth, n_chunks)
    for kc in order[first : len(order) if cnt < 0 else first + cnt]:
        raw_issue(bases, l0w, l0s, kc, n, depth)
    wait_xcnt()


def pre_split(pre: int, srcs, n_chunks: int):
    """The prologue chunks issued before a wait (``K3_UGPRE`` / ``K3_DNPRE`` = ``pre``; 0: all of them)."""
    depth = ring_depth(len(srcs))
    return depth if pre <= 0 else min(pre, depth, n_chunks)


def stream_rows_raw(
    c,
    srcs,
    xcol,
    col,
    issued=False,
    nxt=None,
    mark=None,
    kc_lo=0,
    n_chunks: int = K_CHUNKS,
):
    """``stream_rows_ring`` in the lockstep layout (``K3_RAW``): the same products in the same order,
    optionally restricted to ``n_chunks`` chunks starting at ``kc_lo`` for intra-CTA K-split."""
    lane = c["lane"]
    n = len(srcs)
    depth = ring_depth(n)
    assert depth <= n_chunks, (n_chunks, depth)
    waits = raw_waits(depth, n_chunks, nxt is not None)
    per = 5 * n  # async copies a chunk
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    if not issued:
        ring_prologue_raw(c, srcs, kc_lo=kc_lo, n_chunks=n_chunks)
    bases = raw_bases(c, srcs, kc_lo=kc_lo)
    nbases = raw_bases(c, nxt, kc_lo=kc_lo) if nxt is not None else None
    l0w, l0s = fresh(ring0 + lane * 16), fresh(ring0 + RAW_W + lane * 4)
    lr, sr = l0w, l0s  # the lap being read
    lf, sf = (
        pin_add(l0w, -depth * 1024),
        pin_add(l0s, -depth * 128),
    )  # the lap being refilled
    xb0 = fresh(lds_addr(xcol) + (col * XQP + kc_lo * 32 + (lane // 16) * 4) * 4)
    xs0 = fresh(lds_addr(xcol) + (XS_BASE + col * XSW + kc_lo) * 4)
    rocdl.sched_barrier(0)
    accs = [[fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(2)] for _ in srcs]
    sinks = [fx.Int32(0) for _ in srcs]  # (K3_NOMATH)
    for kc in range_constexpr(n_chunks):
        if kc and kc % depth == 0:
            # a new lap, before the chunk's loads (ten copies behind the last WMMAs)
            wait_xcnt()
            lr, sr = lf, sf
            if kc + depth < n_chunks:
                lf = pin_add(l0w, -(kc // depth + 1) * depth * 1024)
                sf = pin_add(l0s, -(kc // depth + 1) * depth * 128)
            else:
                lf, sf = l0w, l0s  # the last lap refills the next item's first
        wait_lds_dma(waits[kc] * per)  # this chunk's copies landed (in issue order)
        if mark is not None and kc == n_chunks // 2:
            wstamp(c, mark)  # (trace builds, the per-wave CTAs) half the item streamed
        if const_expr(K3_NOMATH):
            xs = lds_load4(xs0 + kc * 4)
            for i in range_constexpr(n):
                sinks[i] = sinks[i] ^ fx.Int32(lds_load4(sr + (i * depth + kc) * 128)) ^ fx.Int32(xs)
        else:
            cur = []
            for i in range(n):
                ts = []
                for t in range(2):
                    o = ((2 * i + t) * depth + kc) * 1024
                    ts.append(cat([lds_load16(lr + o), lds_load16(lr + (o + 512))]))
                cur.append((ts[0], ts[1], lds_load4(sr + (i * depth + kc) * 128)))
            xb = cat([lds_load16(xb0 + (kc * 32 + 8 * j) * 4) for j in range(4)])
            xs = lds_load4(xs0 + kc * 4)
            for i in range_constexpr(n):
                a0, a1, sa = cur[i]
                accs[i][0] = wmma_s(a0, xb, accs[i][0], sa, xs, 0)
                accs[i][1] = wmma_s(a1, xb, accs[i][1], sa, xs, 1)
        if kc + depth < n_chunks:
            rocdl.s_wait_dscnt(
                0
            )  # the slot's reads are done before the refill overwrites it
            rocdl.sched_barrier(0)
            raw_issue(bases, lf, sf, kc + depth, n, depth)
        elif nxt is not None:
            # the next item's chunk kc % depth into the slot this one frees (its first lap's base)
            rocdl.s_wait_dscnt(0)
            rocdl.sched_barrier(0)
            raw_issue(nbases, l0w, l0s, kc % depth, n, depth)
    wait_xcnt()  # (the copies' operand registers are free from here)
    if const_expr(K3_NOMATH):
        for i in range_constexpr(n):
            v = accs[i][0]
            accs[i][0] = fx.Vector.from_elements([v[0] + sinks[i].bitcast(fx.Float32)] + [v[k] for k in range(1, ACC)], fx.Float32)  # fmt: skip
    return accs


def stream_rows_ring(
    c, srcs, xcol, col, issued=False, nxt=None, mark=None, probe_one=False
):
    """``stream_rows`` through this wave's async LDS ring: as many chunk slots as the ring holds
    in flight, each slot refilled (chunk + depth) right after its WMMAs read it. ``issued``: the
    first slots were issued already (``ring_prologue`` or the previous item's tail); ``nxt``: the
    next item's super-rows, whose first chunks take the slots this item's last chunks free (an
    item's chunk count is a multiple of the depth, so its chunk j sits in slot j % depth)."""
    if K3_RAW and K3_PROBE_TILES == 4:
        return stream_rows_raw(c, srcs, xcol, col, issued, nxt, mark)
    n = len(srcs)
    srcs, nxt = u_srcs(srcs), u_srcs(nxt)  # (uniform bases, once an item)
    sb = n * SR_SLOT_BYTES
    depth = ring_depth(n)
    assert K_CHUNKS % depth == 0, (K_CHUNKS, depth)
    per = 5 * n  # async copies a chunk
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    accs = [[fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(2)] for _ in srcs]
    if not issued:
        ring_prologue(c, srcs)
    dst = [ring_dst(c, n, sn) for sn in range(depth)] if K3_GVS else [None] * depth
    for kc in range_constexpr(K_CHUNKS):
        issued = kc + depth if nxt is not None else min(kc + depth, K_CHUNKS)
        wait_lds_dma(
            (issued - kc - 1) * per
        )  # this chunk's copies landed (in issue order)
        slot = ring0 + (kc % depth) * sb
        if mark is not None and kc == K_CHUNKS // 2:
            wstamp(c, mark)  # (trace builds, the per-wave CTAs) half the item streamed
        cur = ring_read(c, n, slot)
        xb, xs = xq_b_at(c, xcol, col, kc)
        for i in range_constexpr(n):
            a0, a1, sa = cur[i]
            accs[i][0] = wmma_s(a0, xb, accs[i][0], sa, xs, 0)
            if not probe_one:
                accs[i][1] = wmma_s(a1, xb, accs[i][1], sa, xs, 1)
        if kc + depth < K_CHUNKS:
            rocdl.s_wait_dscnt(
                0
            )  # the slot's reads are done before the refill overwrites it
            rocdl.sched_barrier(0)
            ring_issue(c, srcs, kc + depth, slot, dst[kc % depth])
        elif nxt is not None:
            rocdl.s_wait_dscnt(0)
            rocdl.sched_barrier(0)
            ring_issue(c, nxt, kc + depth - K_CHUNKS, slot, dst[kc % depth])
    return accs


def stream_any(c, srcs, xcol, col, depth):
    """The wave's full-K product of the super-rows ``srcs`` [(w, s, srow)], by the build's mode."""
    if const_expr(K3_WAVE == 2):
        return stream_rows_ring(c, srcs, xcol, col)
    return stream_rows(
        c, [(rsrc(w), rsrc(s), sr) for (w, s, sr) in srcs], xcol, col, depth
    )


@flyc.jit
def ug_item_w(c, q, n_tiles):
    """ug item ``q`` (tile q / UG_T, mid block q % UG_T: interleaved w13 rows 64 blk ..) on this
    wave over the full K, then its MX FP8 mid block a column (``put_mid_block``'s numerics:
    silu(g) u in fp32, the block's E8M0 RoundUp scale, E4M3 codes). Lane (column N = lane % 16,
    half h) holds rows M = 8 h .. 8 h + 7 of each tile: mids 16 sr + 8 t + 4 h + j (j < 4)."""
    lane, mid, put = c["lane"], c["mid"], c["put"]
    blk = q % UG_T
    e, col0, n = tile_info(c, q // UG_T, n_tiles)
    w, s = w_addrs(c, e, False)
    col = lane_token(c, e, col0, n)
    accs = stream_any(
        c, [(w, s, blk * 64), (w, s, blk * 64 + 32)], c["xcol"], col, K3W_DEPTH_UG
    )
    acts = []
    for sr in range_constexpr(2):
        for t in range_constexpr(2):
            a = accs[sr][t]
            acts.append(
                [
                    silu_mul(fx.Float32(a[2 * j]), fx.Float32(a[2 * j + 1]))
                    for j in range(4)
                ]
            )
    am = abs(acts[0][0])
    for v in acts:
        for x in v:
            am = fx.max(am, abs(x))
    am = butterfly(am, (16,), fx.max)
    e8, inv = mx8_scale(am)
    N, h = lane % 16, lane // 16
    if N < n:
        base = (pick_at(c, e, col0 + N) * UG_T + blk) * MID_W
        for k in range_constexpr(4):  # (sr, t) = (k // 2, k % 2): word 4 sr + 2 t + h
            v = acts[k]
            word = fp8_byte(v[0] * inv) | (fp8_byte(v[1] * inv) << 8) | (fp8_byte(v[2] * inv) << 16) | (fp8_byte(v[3] * inv) << 24)  # fmt: skip
            for r in range_constexpr(K3_PUBX):  # (a repeat: the same words past the step's picks, unread)
                put(mid, base + r * PUBX_MID + (2 * k + h), word)
        if h == 0:
            for r in range_constexpr(K3_PUBX):
                put(mid, base + r * PUBX_MID + 8, e8)


@flyc.jit
def stage_ug_w(c, n_tiles):
    """This CTA's contiguous range of the ug items, item q0 + w + WAVES i on wave w; the step's
    MX FP8 x staged once (``xq_pre``)."""
    bid, wave = c["bid"], c["wave"]
    TU = n_tiles * UG_T
    q0, n_items = item_range(k3_slot(bid), TU)
    if const_expr(not c.get("xq_staged", False)):
        stage_xq_all(c, xq_all_loads(c))
    for i in range_constexpr(K3W_ITEMS):
        q = q0 + wave + WAVES * i
        if q < q0 + n_items:
            ug_item_w(c, q, n_tiles)


@flyc.jit
def dn_item_w(c, q, n_tiles, xcol):
    """dn item ``q`` (tile q / DN_T, w2 rows 32 (q % DN_T) ..) on this wave over the full K
    against the tile's mids staged in ``xcol``; its y rows (bf16) to ``k3_y`` and each column's
    sum of squares of v = bf16(bf16(y) pen_w) over the 32 rows to ``k3_ss``. Lane (column N,
    half h) holds rows 16 t + 8 h + k of the item."""
    lane, put, put_bf = c["lane"], c["put"], c["put_bf"]
    blk = q % DN_T
    e, col0, n = tile_info(c, q // DN_T, n_tiles)
    w, s = w_addrs(c, e, True)
    N, h = lane % 16, lane // 16
    col = fx.min(N, n - 1)
    accs = stream_any(c, [(w, s, blk * 32)], xcol, col, K3W_DEPTH_DN)[0]
    ss = fx.Float32(0.0)
    for t in range_constexpr(2):
        a = accs[t]
        for j in range_constexpr(4):
            pw = bf2_f32(fx.ptr_load(c["pw"] + (blk * 16 + 8 * t + 4 * h + j)))
            v0 = bf16_round(bf16_round(fx.Float32(a[2 * j])) * pw[0])
            v1 = bf16_round(bf16_round(fx.Float32(a[2 * j + 1])) * pw[1])
            ss = ss + (v0 * v0 + v1 * v1)
    ss = butterfly(ss, (16,))
    if N < n:
        p = pick_at(c, e, col0 + N)
        for t in range_constexpr(2):
            a = accs[t]
            for g in range_constexpr(
                2
            ):  # 128-bit stores (a 256-bit buffer store does not select on gfx1250)
                put_bf(c["y"], p * MOE_HIDDEN + blk * 32 + 16 * t + 8 * h + 4 * g, [fx.Float32(a[4 * g + k]) for k in range(4)])  # fmt: skip
        if h == 0:
            put(c["ss"], p * DN_T + blk, ss)


@flyc.jit
def stage_dn_w(c, n_tiles):
    """This CTA's contiguous range of the dn items (reversed CTA order, as ``stage_dn``), item
    q0 + w + WAVES i on wave w. The range spans at most two column tiles: the first's mids
    staged in ``xcol``, the second's in ``red`` (free while the experts run)."""
    bid, wave = c["bid"], c["wave"]
    if const_expr(K3_WAVE == 2):
        # BLOCKS // n_tiles CTAs a tile, the tile's items strided over them: one staged tile a CTA
        cpt = fx.max(fx.Int32(BLOCKS) // fx.max(n_tiles, fx.Int32(1)), fx.Int32(1))
        ti, sub_ = k3_slot(bid) // cpt, k3_slot(bid) % cpt
        lds_barrier()  # every wave is done with the staged x
        if ti < n_tiles:
            e, col0, n = tile_info(c, ti, n_tiles)
            stage_mid_q(c, e, col0, n)
            for i in range_constexpr(K3W_ITEMS):
                blk = sub_ + cpt * (wave + WAVES * i)
                if blk < DN_T:
                    dn_item_w(c, ti * DN_T + blk, n_tiles, c["xcol"])
        return
    TD = n_tiles * DN_T
    q0, n_items = item_range(BLOCKS - 1 - k3_slot(bid), TD)
    lds_barrier()  # every wave is done with the staged x
    ta = fx.max(q0, fx.Int32(0)) // DN_T
    tb = fx.max(q0 + n_items - 1, fx.Int32(0)) // DN_T
    cb = dict(c)
    cb["xcol"] = c["red"]
    if (
        n_items > 0
    ):  # (a CTA without items polls no tile: an empty plan's mids were never written)
        ea, ca, na = tile_info(c, ta, n_tiles)
        stage_mid_q(c, ea, ca, na)
        if tb != ta:
            eb, cbb, nb = tile_info(c, tb, n_tiles)
            stage_mid_q(cb, eb, cbb, nb)
    for i in range_constexpr(K3W_ITEMS):
        q = q0 + wave + WAVES * i
        if q < q0 + n_items:
            if q // DN_T == ta:
                dn_item_w(c, q, n_tiles, c["xcol"])
            else:
                dn_item_w(c, q, n_tiles, c["red"])


def ug_srcs(c, q, n_tiles):
    """ug item ``q``'s (expert, first column, columns, block, super-rows [(w, s, srow)])."""
    blk = q % UG_T
    e, col0, n = tile_info(c, q // UG_T, n_tiles)
    w, s = w_addrs(c, e, False)
    return e, col0, n, blk, [(w, s, blk * 64), (w, s, blk * 64 + 32)]


def dn_srcs(c, ti, blk, n_tiles):
    """dn item (tile ``ti``, block ``blk``)'s (expert, first column, columns, super-rows)."""
    e, col0, n = tile_info(c, ti, n_tiles)
    w, s = w_addrs(c, e, True)
    return e, col0, n, [(w, s, blk * 32)]


@flyc.jit
def ug_epilogue(c, accs, e, col0, n, blk, q=None):
    """An ug item's MX FP8 mid block a column from its accumulators (``ug_item_w``'s epilogue). ``q`` (L1FFN): the
    item's index, whose mids also go to the CTA's ``l1m`` (``l1m_at``)."""
    lane, mid, put = c["lane"], c["mid"], c["put"]
    assert K3_PUBX == 1 or c["S"] <= 8, "K3_PUBX's repeats sit past 8 rows' picks"
    l1 = L1FFN and q is not None
    if const_expr(l1):
        l1w, l1s = l1m_at(c, q, blk)
        l1go = c["l1_go"]  # (a step past L1_TILES tiles: the join form, no l1m)
    acts = []
    for sr in range_constexpr(2):
        for t in range_constexpr(2):
            a = accs[2 * sr + t]
            acts.append(
                [
                    silu_mul(fx.Float32(a[2 * j]), fx.Float32(a[2 * j + 1]))
                    for j in range(4)
                ]
            )
    am = abs(acts[0][0])
    for v in acts:
        for x in v:
            am = fx.max(am, abs(x))
    am = butterfly(am, (16,), fx.max)
    e8, inv = mx8_scale(am)
    N, h = lane % 16, lane // 16
    if N < n:
        base = (pick_at(c, e, col0 + N) * UG_T + blk) * MID_W
        for k in range_constexpr(4):  # (sr, t) = (k // 2, k % 2): word 4 sr + 2 t + h
            v = acts[k]
            word = fp8_byte(v[0] * inv) | (fp8_byte(v[1] * inv) << 8) | (fp8_byte(v[2] * inv) << 16) | (fp8_byte(v[3] * inv) << 24)  # fmt: skip
            for r in range_constexpr(K3_PUBX):  # (a repeat: the same words past the step's picks, unread)
                put(mid, base + r * PUBX_MID + (2 * k + h), word)
            if const_expr(l1):
                # (the block's 8 words at 8 (blk % 4) of its chunk slot's column: ``stage_mid_q``'s staging order)
                if l1go:
                    fx.ptr_store(fx.Int32(word).bitcast(fx.Float32), c["l1m"] + (l1w + N * 32 + 2 * k + h))
        if h == 0:
            for r in range_constexpr(K3_PUBX):
                put(mid, base + r * PUBX_MID + 8, e8)
            if const_expr(l1):
                if l1go:
                    lds_atomic_or(c["l1m"] + (l1s + N), fx.Int32(e8) << (8 * (blk % 4)))


def tile_ss(c, a, blk, t):
    """A dn tile's (rows 32 blk + 16 t ..) sum of squares of v = bf16(bf16(y) pen_w) a column: this lane's eight
    rows, then the column's two lanes."""
    h = c["lane"] // 16
    ss = fx.Float32(0.0)
    for j in range(4):
        pw = bf2_f32(fx.ptr_load(c["pw"] + (blk * 16 + 8 * t + 4 * h + j)))
        v0 = bf16_round(bf16_round(fx.Float32(a[2 * j])) * pw[0])
        v1 = bf16_round(bf16_round(fx.Float32(a[2 * j + 1])) * pw[1])
        ss = ss + (v0 * v0 + v1 * v1)
    return butterfly(ss, (16,))


@flyc.jit
def dn_epilogue(c, accs, e, col0, n, blk):
    """A dn item's y rows and its columns' sums of squares (``dn_item_w``'s epilogue)."""
    # (no Mailbox method locals and no ``c.get`` inside the traced branch below: it carries the locals it sees
    # assigned or called a method of as IR values)
    lane = c["lane"]
    yd = c.get("yd", False)
    ydbm = yd and K3_YDBM
    fit = c["yd_fit"] if ydbm else None  # (K3_YDBM) this CTA's items staged, pushed past them (``yd_push_bm``)
    N, h = lane % 16, lane // 16
    # (a tile's sum of squares, then the two tiles': the tile form's order, ``stage_dn_q``)
    ss = tile_ss(c, accs[0], blk, 0) + tile_ss(c, accs[1], blk, 1)
    if N < n:
        p = pick_at(c, e, col0 + N)
        if const_expr(yd and not ydbm):
            yd_push(c, p, blk, accs, ss)
        if const_expr(ydbm):
            if fit:
                yd_stage(c, blk, accs, ss)
            else:
                yd_push(c, p, blk, accs, ss)
        if const_expr(not yd):
            for t in range_constexpr(2):
                a = accs[t]
                for g in range_constexpr(2):  # 128-bit stores
                    for r in range_constexpr(K3_PUBX):  # (a repeat: the same words past the step's picks, unread)
                        c["put_bf"](c["y"], (p + r * PUBX_PICKS) * MOE_HIDDEN + blk * 32 + 16 * t + 8 * h + 4 * g, [fx.Float32(a[4 * g + k]) for k in range(4)])  # fmt: skip
            if h == 0:
                for r in range_constexpr(K3_PUBX):
                    c["put"](c["ss"], (p + r * PUBX_PICKS) * DN_T + blk, ss)


@flyc.jit
def yd_push(c, p, blk, accs, ss):
    """``K3_YD``: this lane's y rows of pick ``p`` (dn block ``blk``: 8 values, one 16 B store) to every rank's
    ``yd_s`` and the column's sum of squares (a tagged pair) to every rank's ``ssd`` (the layer's half), the peers
    first, a rank at a time (the wave-uniform destination keeps the store's resource in SGPRs)."""
    # (no Mailbox / Addr locals: a traced branch carries the function's locals as IR values)
    h = c["lane"] // 16
    pp = yd_pick(c, p)
    for d in range_constexpr(1, c["W"] + 1):
        dest = uniform((c["rank"] + d) % c["W"])
        for t in range_constexpr(2):
            c["mb"].put_sent_bf(preg(rank_base([r.value for r in c["peer_yd_s"]], dest), 0, "yd_s"), (pp * MOE_HIDDEN + blk * 32 + 16 * t + 8 * h) // 2, [fx.Float32(accs[t][k]) for k in range(8)])  # fmt: skip
        if h == 0:
            c["mb"].put(preg(rank_base([r.value for r in c["peer_ssd"]], dest), 0, "ssd"), pp * DN_T + blk, ss)  # fmt: skip


@flyc.jit
def yd_stage(c, blk, accs, ss):
    """``K3_YDBM``: this lane's y words of its pick (dn block ``blk``, the CTA's item ``(blk - yd_b0) / yd_step``: 16 B a 16-row
    half) and the column's sum of squares into the CTA's staging (``ystg``: [pick][item][64 B], then [pick][item])."""
    lane = c["lane"]
    N, h = lane % 16, lane // 16
    nd = c["yd_nd"]
    j = (blk - c["yd_b0"]) // c["yd_step"]  # the CTA's item
    at = (N * nd + j) * 16  # the (pick, item)'s 16 words
    for t in range_constexpr(2):
        words = [bf16_pair(fx.Float32(accs[t][2 * k]), fx.Float32(accs[t][2 * k + 1])).bitcast(fx.Int32) for k in range(4)]  # fmt: skip
        fx.ptr_store(fx.Vector.from_elements(words, fx.Int32), c["ystg"] + (at + 8 * t + 4 * h))
    if h == 0:
        fx.ptr_store(ss.bitcast(fx.Int32), c["ystg"] + (YDBM_STG_BYTES // 4 + N * nd + j))


@flyc.jit
def yd_push_unit(c, e, col0, u, nq):
    """``K3_YDBM``: push instruction ``u`` of the CTA's staging: pick ``u // nq``'s 512 B piece ``u % nq`` of its span
    (this lane's 16 B) and the piece's items' sums of squares (lanes 0 .. 7, tagged pairs) to every rank's ``yd_s`` /
    ``ssd`` (the layer's half), the peers first, a rank at a time (the destination's resource in SGPRs)."""
    # (no Mailbox / Addr locals: a traced branch carries the function's locals as IR values)
    lane = c["lane"]
    b0, step, nd = c["yd_b0"], c["yd_step"], c["yd_nd"]
    cc, q = u // nq, u % nq
    boff = q * 512 + lane * 16  # in the (pick, items) staging: item boff / 64, byte boff % 64 of its block
    live = boff < nd * 64
    pp = yd_pick(c, pick_at(c, e, col0 + cc))
    v = fx.Vector(fx.ptr_load(c["ystg"] + (cc * nd * 16 + fx.min(boff, nd * 64 - 16) // 4), result_type=_v(4, fx.Int32)))
    si = q * 8 + lane
    sl = (lane < 8) & (si < nd)
    sv = fx.ptr_load(c["ystg"] + (YDBM_STG_BYTES // 4 + cc * nd + fx.min(si, nd - 1))).bitcast(fx.Float32)
    for d in range_constexpr(1, c["W"] + 1):
        dest = uniform((c["rank"] + d) % c["W"])
        if live:
            c["mb"].put_sent_words(preg(rank_base([r.value for r in c["peer_yd_s"]], dest), 0, "yd_s"), pp * (MOE_HIDDEN // 2) + (b0 + step * (boff // 64)) * 16 + (boff % 64) // 4, [v[k] for k in range(4)])  # fmt: skip
        if sl:
            c["mb"].put(preg(rank_base([r.value for r in c["peer_ssd"]], dest), 0, "ssd"), pp * DN_T + b0 + step * si, sv)  # fmt: skip


@flyc.jit
def yd_push_bm(c, e, col0, n):
    """``K3_YDBM``: the CTA's staged rows to every rank, instruction ``wave + WAVES i`` a wave (``yd_push_unit``)."""
    nd = c["yd_nd"]
    nq = (nd * 64 + 511) // 512
    nu = n * nq
    if const_expr(K3_YDIW):
        # (K3_YDIW) on a fin CTA only waves YDIW_W0.. push (the fin's active waves stay free of remote stores, so
        # their release before the fin flag waits for no peer's ack); elsewhere every wave
        fin = c["yd_is_fin"]
        w0 = fin.select(fx.Int32(YDIW_W0), fx.Int32(0))
        nw = fin.select(fx.Int32(WAVES - YDIW_W0), fx.Int32(WAVES))
        slot = c["wave"] - w0
        for i in range_constexpr(cdiv(YDBM_UMAX * WAVES, WAVES - YDIW_W0)):
            u = slot + nw * i
            if (slot >= 0) & (u < nu):
                yd_push_unit(c, e, col0, u, nq)
    else:
        for i in range_constexpr(YDBM_UMAX):
            u = c["wave"] + WAVES * i
            if u < nu:
                yd_push_unit(c, e, col0, u, nq)



# ``SGLANG_AMD_MONO_PF_EXP=1`` (ring build, merged launch): K3 waits for the routing alone, builds the plan,
# issues each wave's first ug item's ring prologue and prefetches its ug items' next chunks into GL2, and only
# then waits for the expert input. The routing lands right after the router pass; the expert input waits for
# the pooled rows' all-gather, later, while HBM idles. PF_EXP_CH: chunks an item past the ring's at
# most; PF_EXP_MB: a rank's prefetch budget (the items' chunk count shrinks to keep within it, so the lines
# stay cached until the ug reads them).
PF_EXP = os.environ.get("SGLANG_AMD_MONO_PF_EXP", "0") == "1"
PF_EXP_CH = min(int(os.environ.get("SGLANG_AMD_MONO_PF_EXP_CH", "8")), K_CHUNKS - 4)
PF_EXP_MB = int(os.environ.get("SGLANG_AMD_MONO_PF_EXP_MB", "48"))
# ``SGLANG_AMD_MONO_K3_PFX`` (merged launch, PLAN_IDX, default 0; any TP: nothing in it reads the TP size): K3 plans
# from the tagged picks alone (wave 0 polls them, no route flag), issues the ug ring prologue, and only then waits for
# the expert input (and K2's stream flags), right before the x staging: the plan and the first weights go out while
# the input's all-gather is still on its way. Bitwise: the same plan, items, K splits and x, only the issue order
# moves (PF_EXP took the kp1 path at every item count, another K split). The ug is ``stage_ug_r``, the item form
# (``stage_ug_a`` takes it too from 3 rows on, the tile form only at 1 and 2). 1: every wave issues its prologue,
# thread 0 .. polls, every wave stages x (``xq_all_loads``). 2: wave 0 holds its own prologue back, polls with no
# copies of its own in flight, copies x into LDS alone (async), then issues its prologue (gfx950's poll-wave rule; a
# CU's loads still queue behind the other waves' copies).
K3_PFX = int(os.environ.get("SGLANG_AMD_MONO_K3_PFX", "0"))
# SGLANG_AMD_MONO_K3_FIN_GAP / K3_BND_GAP (any TP size; default 0 = the launch's PEER_GAP): the s_sleep between the re-polls
# of the fin tasks' sentinel words (the ranks' partials, 32 CTAs, each thread its own words) / the bnd tasks' (every
# rank's unpooled rows, 8 CTAs): few pollers on distinct lines, so a shorter sleep than the 256-CTA sites' (the
# fork's per-site sleeps, plan #6). The Mailbox takes the max of a site's gap and its own, so these sites get their
# own Mailbox (the launch's tag).
K3_FIN_GAP = int(os.environ.get("SGLANG_AMD_MONO_K3_FIN_GAP", "0"))
K3_BND_GAP = int(os.environ.get("SGLANG_AMD_MONO_K3_BND_GAP", "0"))
# SGLANG_AMD_MONO_K3_FFL_GAP (any TP size; default 0 = the launch's DEV_GAP): the s_sleep between the unpool CTAs' re-polls of
# the fin flags (S x parts flags, a thread each, device scope; the CTA's rows staging waits on it). K3_BND_GAP also
# sets the tagged bnd poll's sleeps (UNP_FULL's own rows, device scope; SENT without bit 2: the peers' pushes).
K3_FFL_GAP = int(os.environ.get("SGLANG_AMD_MONO_K3_FFL_GAP", "0"))
# SGLANG_AMD_MONO_K3_FCHUNK (any TP size; default 0): an unpool CTA stages the fin result a (token, AR part) piece at a time as
# each piece's fin flag lands (wave w: pieces w PPW ..), instead of every wave waiting for all S x parts flags and
# then the whole 64 KB (at 8 rows; ~0.9 us on the CU's ~72 GB/s path) going out at once: the staging overlaps the
# last fin tasks' (fin done p50 -> max ~0.6 us). The same rows in the same LDS places (bitwise).
K3_FCHUNK = os.environ.get("SGLANG_AMD_MONO_K3_FCHUNK", "0") == "1"  # (12-24: any TP size, opt-in; TP8 KT local)
# SGLANG_AMD_MONO_K3_DRF (TP4 with K3_YD; default 0, lane JOIN): every fin task once a die, so an unpool CTA polls its
# own die's fin flags and stages its own die's ``k3_fbuf`` copy (a fan-in from the other die costs ~1 us loaded on
# gfx1250, whatever its width). Fin task j = t AP + part runs on die d's j-th block of CTAs fin0 .. fin0 + 2 S AP
# (``drf_role``), which writes copy d of ``k3_fflag`` / ``k3_fbuf``. Both copies read the same ``yd_s`` words: a
# word has two readers and neither re-arms it at the read. The die-0 copy re-arms them once the die-1 copy's flag is
# up (``stage_fin_rearm``): after its unpool, or right after its fin under K3_UP3 (no unpool there), inside the
# launch, so every launch leaves ``yd_s`` armed. BND_FIN: the die-1 copies of tasks 0 .. S - 1 take the bnd tasks
# (the die-0 copies' re-arm never delays one). The same products and sums a copy: bitwise. Rows S % 8 == 0.
K3_DRF = K3_YD and os.environ.get("SGLANG_AMD_MONO_K3_DRF", "1" if TP == 4 else "0") == "1"
assert not (K3_DRF and (K3_FCHUNK or PF_UNP or K3_FINV or K3_UROT or K3_UP3G or K3_FSYM or K3_FREP != 1)), (
    "K3_DRF: the plain fin result staging"
)
FFLAG_COPY_BYTES = MAX_TOKENS * AR_PARTS_MAX * PAIR_BYTES  # (K3_DRF) a die's ``k3_fflag`` copy
FBUF_COPY_BYTES = FBUF_REP_W * 4  # (K3_DRF) a die's ``k3_fbuf`` copy


def drf_on(tokens: int, yd: bool = True) -> bool:
    """(K3_DRF) the fin tasks run once a die at ``tokens`` rows (aligned groups of 8 fin CTAs, room for them) on a
    build with the YD fin form (``yd``: ``build_k3.yd_build`` of its K3 key; another fin form keeps one copy)."""
    return K3_DRF and yd and tokens % 8 == 0 and tokens + 2 * tokens * ar_parts(tokens) <= BLOCKS


L3_F0 = 16  # (K3_L3) the fin CTAs' first block: past K2's xn / route CTAs (0 .. 2 S at 8 rows)


def l3_on(b) -> bool:
    """(K3_L3) the moved fin window applies to this K3 key: DRF at 8 rows, the window inside CTAs 16 .. 127."""
    return K3_L3 and b.get("drf", False) and b["fin0"] == 8 and L3_F0 + (b["unp0"] - b["fin0"]) <= BLOCKS // 2


def fin_window(c):
    """The fin CTAs' first block: ``fin0``, or (K3_L3) ``L3_F0``."""
    b = c["bases"]
    return L3_F0 if l3_on(b) else b["fin0"]


def drf_role(c):
    """(K3_DRF) this CTA's fin role: (a fin CTA, its task j, its die d). An aligned group of 8 fin CTAs holds 4 blocks
    of each die (``die.xcd_of``, the plain dispatch); die d's blocks of group g take tasks 4 g .. 4 g + 3."""
    b, bid = c["bases"], c["bid"]
    x = xcd_of(bid, c["drf_rot"])
    f0 = fin_window(c)
    nf = b["unp0"] - b["fin0"]
    return (bid >= f0) & (bid < f0 + nf), ((bid - f0) >> 3) * 4 + (x & 3), x >> 2


def l3_bnd_role(c):
    """(K3_L3) this CTA's bnd task, on today's CTAs: (a bnd CTA, its token) = the die-1 block of today's fin task
    t < S (window ``fin0`` .. : groups 0 .. S / 4 - 1)."""
    b, bid, S = c["bases"], c["bid"], c["S"]
    x = xcd_of(bid, c["drf_rot"])
    j = ((bid - b["fin0"]) >> 3) * 4 + (x & 3)
    return (bid >= b["fin0"]) & (bid < b["fin0"] + 2 * S) & ((x >> 2) == 1), j


def drf_die(c):
    """(K3_DRF) this CTA's die (its copy of the fin flags and result)."""
    return xcd_of(c["bid"], c["drf_rot"]) >> 2
# SGLANG_AMD_MONO_K3_BNDJ (K1_XDAF; default 0): the bnd task's stores, lane-contiguous. A thread holds 16 contiguous
# columns, so its 16 B stores sit 64 B (fp32) / 32 B (bf16 words) apart and a wave's store touches 16 / 8 lines; each
# wave writes its own 256 x words (1024 B of the stream) to wave-private LDS (``xcol``, no barrier: one wave's LDS ops
# run in order) and stores them back 16 B a lane, contiguous: 4 lines a store. Bits: 1 the x pairs and attn_out;
# 2 the fp32 stream (``store_res``) too. The same words in the same places (bitwise).
K3_BNDJ = int(os.environ.get("SGLANG_AMD_MONO_K3_BNDJ", "0"))
assert K3_BNDJ in range(4), K3_BNDJ
BNDJ_WAVE_FLOATS = 256 + BND_ELEMS * WAVE  # a wave's LDS: its x words, then its stream columns


def site_mb(c, gap: int, dev: bool = False):
    """The launch's Mailbox, or (``gap`` > 0) one with peer re-poll sleep ``gap`` (same tag and device gap; ``dev``:
    the device gap ``gap`` too)."""
    mb = c["mb"]
    return mb if gap <= 0 else Mailbox(mb.tag, peer_gap=gap, dev_gap=gap if dev else mb.dev_gap)


def site_c(c, gap: int):
    """``c`` with its ``poll`` from ``site_mb(c, gap, dev=True)`` (``poll_flags``' sites); ``c`` itself at gap 0."""
    return c if gap <= 0 else {**c, "poll": site_mb(c, gap, dev=True).poll}
assert K3_PFX in (0, 1, 2), K3_PFX
PFX_WAVE = 0  # K3_PFX 2's polling wave (``plan_picks_poll``'s and ``poll_flags``' first threads)
# SGLANG_AMD_MONO_K3_MASKF (TP4; K3_PFX 2, the raw ring ug, <= 8 rows; buddy: MASKF 2 with K3_PLANREG only, whose
# owner map the prologue computes from the staged picks and hands to ``stage_plan``; default 0): every wave but PFX_WAVE
# issues the ring prologue ``stage_ug_r`` takes first (its first round's item, K part and chunks) from the step's
# active local experts, ahead of the picks' poll and the plan's barriers; ``stage_ug_r`` then skips it. At <= 8 rows
# an expert is one column tile, so tile t is the t-th active local expert (the plan's ``tile_of``). 1: the OR of the
# tokens' mask words (post_attn K2_MASKW: pairs MASKF_PAIR0 + 2 t, + 1 of the picks' mailbox, put before the picks),
# PFX_WAVE's poll, published through ``misc``; 2: the OR of the tagged picks after their poll (no K2 change; the
# prologue still leaves before the plan). A wave whose first item by the plan differs from the mask's (a wrong mask)
# drains its copies and issues the plan's (``maskf_fix``). Bitwise: the same items, K splits and x.
K3_MASKF = int(os.environ.get("SGLANG_AMD_MONO_K3_MASKF", "0")) if TP == 4 else 0
assert K3_MASKF in (0, 1, 2), K3_MASKF
assert K3_MASKF != 1 or os.environ.get("SGLANG_AMD_MONO_MUSE_K2_MASKW", "0") == "1", (
    "K3_MASKF=1 polls the mask words SGLANG_AMD_MONO_MUSE_K2_MASKW=1 puts"
)
MASKF_PAIR0 = 2 * MAX_TOKENS * TOP_K  # (post_attn.MASKW0) token 0's mask pairs in ``k2_idx``, past picks and scores
MASKF_MISC = 8 * TOP_K  # (MASKF 1) the published OR's two ``misc`` words, past the staged picks of <= 8 rows


@flyc.jit
def xq_dma_wave(c):
    """``K3_PFX`` 2: every token's MX FP8 blocks (``xq_all_loads``'s) into ``stage_xq_all``'s LDS layout as async
    copies of this wave alone (a token: 8 x 512 B of code words, then its 128 B of scale words on lanes 0 .. 7);
    the caller waits ``wait_lds_dma(0)`` and the barrier."""
    S, lane, xcol = c["S"], c["lane"], c["xcol"]
    xq = c["args"]["xinq"]
    if const_expr(K2_XND):
        xq = xq + fx.Int64(xnd_word0(c) * 4)  # (K2_XND) this die's copy
    cm = 0 if c.get("entry_plain") else CM_DEV
    W_TOK = XQW + XSW
    assert (XQW * 4) % 512 == 0 and XSW * 4 <= 512 and (XQP * 4) % 16 == 0 and (XS_BASE * 4) % 16 == 0
    for t in range_constexpr(S):
        for j in range_constexpr(XQW * 4 // 512):
            lds_dma_16(xq + fx.Int64(t * W_TOK * 4 + j * 512), xcol + (t * XQP + j * 128), lane * 16, cm)
        if lane < XSW * 4 // 16:
            lds_dma_16(xq + fx.Int64(t * W_TOK * 4 + XQW * 4), xcol + (XS_BASE + t * XSW), lane * 16, cm)


@flyc.jit
def xins_stage(c):
    """(K2_XINS) Every token's MX FP8 blocks from this CTA's die's rows of this layer's parity of the xin sentinel words
    (``c["xins"]``): every thread polls its 16 B units (S x XINS_W / 4 of them over the CTA; a unit never straddles the
    codes / scales boundary), then writes them where ``stage_xq_all`` / ``xq_dma_wave`` put them (codes at xcol[t XQP
    ..], scales at xcol[XS_BASE + t XSW ..]). Not re-armed here: every K3 CTA of the die reads every word; the next K1
    of this parity re-arms it (``layer.k1_xins_task_rearm``). The caller's barrier closes it. A thread past the last
    unit takes the last unit (clamped) and stores the same words to the same place as its owner: no traced if."""
    S, tid, xcol = c["S"], c["tid"], c["xcol"]
    assert XINS_W == XQW + XSW and XQW % 4 == 0 and XSW % 4 == 0, (XINS_W, XQW, XSW)
    U = XINS_W // 4  # 16 B units a token
    n = S * U
    base = c["xins"][1] + cta_die() * (MAX_TOKENS * XINS_W)
    us = [fx.min(tid + THREADS * i, fx.Int32(n - 1)) for i in range(cdiv(n, THREADS))]
    got = c["poll"].__self__.poll_sent_words(
        [(c["xins"][0], base + (u // U) * XINS_W + (u % U) * 4, 4) for u in us], rearm=False
    )
    for i in range_constexpr(len(us)):
        t, o = us[i] // U, (us[i] % U) * 4
        at = (o < XQW).select(t * XQP + o, XS_BASE + t * XSW + (o - XQW))
        fx.ptr_store(fx.Vector.from_elements(got[i], fx.Int32).bitcast(fx.Float32), xcol + at)


@flyc.jit
def pfx_stage_x(c):
    """``K3_PFX``: wait for the expert input (``c["pfx_wait"]``'s flags, threads 0 ..), then stage x
    (``stage_xq_all``'s layout, one barrier). (K2_XINS) the input from its sentinel words, every thread
    (``xins_stage``); the flags left in ``pfx_wait`` are the stream columns' only."""
    if const_expr(c.get("xins") is not None):
        assert K3_PFX == 2, "K2_XINS: the PFX 2 staging"
        if const_expr(len(c["pfx_wait"]) > 0):
            poll_flags(c, c["pfx_wait"], sync=False)
            acquire_loads()
        xins_stage(c)
        lds_barrier()
    elif const_expr(K3_PFX == 2):
        poll_flags(c, c["pfx_wait"], sync=False)  # (<= 32 flags: wave 0 alone)
        acquire_loads()
        if c["wave"] == PFX_WAVE:
            xq_dma_wave(c)
            wait_lds_dma(0)
        lds_barrier()
    else:
        poll_flags(c, c["pfx_wait"])
        stage_xq_all(c, xq_all_loads(c))
    stamp(c, 18)  # the expert input arrived and staged (K3_PFX)


def maskf_on(c, pfx: bool) -> bool:
    """(``K3_MASKF``) this K3 build issues its first ug prologue from the mask (the forms ``stage_ug_r`` takes)."""
    return bool(
        K3_MASKF
        and pfx
        and K3_PFX == 2
        and K3_RAW
        and K3_PROBE_TILES == 4
        and c["S"] <= 8
        and (not c.get("buddy", False) or (K3_MASKF == 2 and K3_PLANREG))
        and not c.get("bf16_exp", False)
        and LOCAL_EXPERTS == 2 * WAVE
    )


def maskf_bud_expert(am_l, base_l, t, lane, home):
    """(``K3_MASKF`` 2, buddy, ``K3_PLANREG``) slot ``t``'s local expert under ``plan_buddy_map_reg``'s (am, base)
    (uniform): the owned expert of global rank t; its home's ``e_in``, or LOCAL_EXPERTS + ``e_in`` for a copy of
    rank r - 1's (``plan_buddy_map_reg``'s ``cnt_of[BUD_RAW ..]`` word); 0 past the last slot."""
    HR = LOCAL_EXPERTS // WAVE
    res = fx.Int32(0)
    for i in range(len(am_l)):
        bit = ((am_l[i] >> fx.Int64(lane)) & fx.Int64(1)) != fx.Int64(0)
        hm = ballot(bit & (lanes_before(am_l[i], lane) == (t - base_l[i])))
        found = hm != fx.Int64(0)
        lt = fx.min(uniform(popcount((hm & (fx.Int64(0) - hm)) - fx.Int64(1))), fx.Int32(WAVE - 1))
        e_in = fx.Int32((i % HR) * WAVE) + lt
        res = found.select((home == (i // HR)).select(e_in, e_in + LOCAL_EXPERTS), res)
    return uniform(res)


def maskf_kp(S: int, n_items):
    """(``K3_MASKF``) the K split of ``stage_ug_r``'s first round at ``n_items`` (4, 2, or 1: the kp1 form), as its
    branches pick it."""
    one, two, four = fx.Int32(1), fx.Int32(2), fx.Int32(4)
    if const_expr(K3_BAL and 3 <= S <= 16):
        kp = (n_items <= WAVES // 4).select(four, (n_items <= WAVES // 2).select(two, one))
    elif const_expr(3 <= S <= 8):
        kp = (n_items <= WAVES // 2).select(two, one)
    else:
        return one
    if const_expr(S <= 4):
        kp = ((kp == one) & (n_items <= WAVES // 2 + WAVES // 4)).select(two, kp)
    return kp


def maskf_expert(lo, hi, t, lane):
    """(``K3_MASKF``) the local expert of active-expert rank ``t`` (uniform): the t-th set bit of hi:lo; 0 past the
    last (the plan's empty tile 0)."""
    one = fx.Int32(1)
    blo = ((lo >> lane) & one) != fx.Int32(0)
    bhi = ((hi >> lane) & one) != fx.Int32(0)
    hit_lo = blo & (lanes_before(ballot(blo), lane) == t)
    hit_hi = bhi & ((popcount(lo) + lanes_before(ballot(bhi), lane)) == t)
    cand = hit_lo.select(lane, hit_hi.select(lane + WAVE, fx.Int32(0)))
    hm = ballot(hit_lo | hit_hi)
    first = uniform(popcount((hm & (fx.Int64(0) - hm)) - fx.Int64(1)))
    return uniform((hm != fx.Int64(0)).select(read_lane_i32(cand, fx.min(first, fx.Int32(WAVE - 1))), fx.Int32(0)))


@flyc.jit
def maskf_prologue(c):
    """``K3_MASKF``: the step's active local experts (MASKF 1: PFX_WAVE polls the tokens' mask words, then one
    barrier; 2: every wave reads the picks ``plan_picks_poll`` staged, after its barrier), this CTA's ug range from
    them (``item_range`` over a tile an active expert), and every wave but PFX_WAVE issues ``stage_ug_r``'s first
    prologue; ``c["maskf"]`` = (K split, expert, block, live) for ``maskf_fix``."""
    S, lane, wave, bid = c["S"], c["lane"], c["wave"], c["bid"]
    if const_expr(K3_MASKF == 1):
        if wave == PFX_WAVE:
            got = c["poll"]([(c["plan_idx"], MASKF_PAIR0 + 2 * fx.min(lane, S - 1), 2)], batch=1)
            lo = butterfly(fx.Int32(got[0][0]), WAVE_OFFSETS, bor)
            hi = butterfly(fx.Int32(got[0][1]), WAVE_OFFSETS, bor)
            if lane == 0:
                fx.ptr_store(lo.bitcast(fx.Float32), c["misc"] + MASKF_MISC)
                fx.ptr_store(hi.bitcast(fx.Float32), c["misc"] + (MASKF_MISC + 1))
        lds_barrier()
        lo = uniform(fx.ptr_load(c["misc"] + MASKF_MISC).bitcast(fx.Int32))
        hi = uniform(fx.ptr_load(c["misc"] + (MASKF_MISC + 1)).bitcast(fx.Int32))
    elif const_expr(c.get("buddy", False)):
        # (buddy, K3_PLANREG) the owner map from the staged picks, kept for ``stage_plan``: the tiles are the owned
        # slots 0 .. n - 1 in slot order (one an expert at S <= 8)
        PICKS = S * TOP_K
        local_start = c["args"]["local_start"]
        p_ids = [fx.ptr_load(c["misc"] + (rr * WAVE + lane)).bitcast(fx.Int32) for rr in range(cdiv(PICKS, WAVE))]
        bud_am, bud_base = plan_buddy_map_reg(c, p_ids, PICKS, local_start)
        c["bud_plan"] = (bud_am, bud_base)
    else:
        PICKS = S * TOP_K
        local_start = c["args"]["local_start"]
        lo, hi = fx.Int32(0), fx.Int32(0)
        for rr in range_constexpr(cdiv(PICKS, WAVE)):
            p = rr * WAVE + lane
            le = fx.ptr_load(c["misc"] + p).bitcast(fx.Int32) - local_start
            ok = (p < PICKS) & (le >= 0) & (le < LOCAL_EXPERTS)
            bit = fx.Int32(1) << (le & 31)
            lo = lo | (ok & (le < WAVE)).select(bit, fx.Int32(0))
            hi = hi | (ok & (le >= WAVE)).select(bit, fx.Int32(0))
        lo = uniform(butterfly(lo, WAVE_OFFSETS, bor))
        hi = uniform(butterfly(hi, WAVE_OFFSETS, bor))
    bud = K3_MASKF == 2 and c.get("buddy", False)
    if const_expr(bud):
        n_tiles = bud_base[-1] + uniform(popcount(bud_am[-1]))  # (the owned slots)
    else:
        n_tiles = popcount(lo) + popcount(hi)
    TU = n_tiles * UG_T
    q0, n_items = item_range((k3_slot(bid) + K3_UGROT) % BLOCKS if K3_UGROT else k3_slot(bid), TU)
    last = fx.max(TU - 1, fx.Int32(0))
    kp = uniform(maskf_kp(S, n_items))
    ws = wave_slot(c)
    sh = (kp == 4).select(fx.Int32(2), (kp == 2).select(fx.Int32(1), fx.Int32(0)))
    grp, part = ws >> sh, ws & (kp - 1)
    q = fx.max(fx.min(q0 + grp, last), fx.Int32(0))
    live = (kp == 1) | ((n_tiles > 0) & (grp < n_items))
    blk = q % UG_T
    if const_expr(bud):
        e = q // UG_T  # (the plan's tile t is slot t: ``tile_info``'s expert under buddy)
        home = c["args"]["local_start"] // LOCAL_EXPERTS
        w, s = w_addrs(c, maskf_bud_expert(bud_am, bud_base, e, lane, home), False, resolved=True)
    else:
        e = maskf_expert(lo, hi, q // UG_T, lane)
        w, s = w_addrs(c, e, False)
    srcs = [(w, s, blk * 64), (w, s, blk * 64 + 32)]
    if wave != PFX_WAVE:
        if (kp == 4) & live:
            ring_prologue_raw(c, srcs, kc_lo=part * (K_CHUNKS // 4), n_chunks=K_CHUNKS // 4)
        if (kp == 2) & live:
            ring_prologue_raw(c, srcs, kc_lo=part * (K_CHUNKS // 2), n_chunks=K_CHUNKS // 2)
        if kp == 1:
            ring_prologue_raw(c, srcs)
    c["maskf"] = (kp, e, blk, live.select(fx.Int32(1), fx.Int32(0)))


@flyc.jit
def maskf_fix(c, kp_val: int, e, blk, live, srcs, kc_lo, n_chunks: int):
    """(``K3_MASKF``, a wave but PFX_WAVE, at ``stage_ug_r``'s first prologue) the plan's first item (K split
    ``kp_val``, expert ``e``, block ``blk``, ``live``) against the mask's: equal, nothing (its prologue is out); else
    this wave's copies drain and the plan's prologue goes out."""
    mkp, me, mblk, mlive = c["maskf"]
    li = live.select(fx.Int32(1), fx.Int32(0))
    bad = (mkp != kp_val) | (mlive != li) | ((li != 0) & ((me != e) | (mblk != blk)))
    if bad:
        wait_lds_dma(0)
        if live:
            ring_prologue_raw(c, srcs, kc_lo=kc_lo, n_chunks=n_chunks)


@flyc.jit
def stage_ug_pre(c, n_tiles):
    """``PF_EXP``: this wave's first ug item's ring prologue (``stage_ug_r`` then skips its own) and GL2
    prefetches of chunks depth .. depth + f of each of its ug items, f = min(PF_EXP_CH, the budget over the
    rank's items). An ug item is 4 consecutive 16-row tiles of the expert's w13 (its two super-rows), a
    chunk 1 KB of each tile, and a 128 B scale line of each super-row."""
    bid, wave, lane = c["bid"], c["wave"], c["lane"]
    TU = n_tiles * UG_T
    q0, n_items = item_range(k3_slot(bid), TU)
    end = q0 + n_items
    last = fx.max(TU - 1, fx.Int32(0))
    qs = [q0 + wave_slot(c) + WAVES * i for i in range(K3W_ITEMS)]
    ring_prologue(c, ug_srcs(c, fx.min(qs[0], last), n_tiles)[4])
    depth = ring_depth(2)
    f = fx.Int32(PF_EXP_MB << 20) // fx.max(TU * (2 * SR_SLOT_BYTES), fx.Int32(1))
    f = fx.min(f, fx.Int32(PF_EXP_CH))
    # a lane's line offsets, fixed over the run (the item's bases in SGPRs, the chunks in the offset field):
    # the 4 tiles x 2 KB of a chunk pair as two instructions, and a super-row's scale line of chunk depth + lane
    woffs = [
        ((h * WAVE + lane) // 16) * TILE_BYTES + ((h * WAVE + lane) % 16) * 128
        for h in range(2)
    ]
    soff = (
        fx.min(lane, fx.max(f - 1, fx.Int32(0))) * 128
    )  # (lanes past f repeat the last)
    for i in range_constexpr(K3W_ITEMS):
        if (qs[i] < end) & (f > 0):
            srcs = ug_srcs(c, qs[i], n_tiles)[4]
            w, s, srow0 = srcs[0]
            for _, s_, srow in srcs:
                l2_prefetch_gvs(
                    uniform64(
                        s_ + fx.Int64((srow // 32) * SR_SCALE_BYTES + depth * 128)
                    ),
                    soff,
                )
            wb = uniform64(w + fx.Int64((srow0 // 16) * TILE_BYTES + depth * 1024))
            for g in range_constexpr(0, PF_EXP_CH, 2):
                if g < f:
                    for off in woffs:
                        l2_prefetch_gvs(wb, off, g * 1024)


@flyc.jit
def _mxfp4_tile_k_reduce(c, acc, kp_val: int, ws):
    """Reduce one FP32 WMMA accumulator across ``kp_val`` (2 or 4) consecutive ``wave_slot``
    waves using ``K3Lds.red`` (4096 floats, zero extra LDS, single barrier). Every wave in
    the CTA must call this unconditionally; ``ws % kp_val == 0`` receives the sum."""
    lane, red = c["lane"], c["red"]
    V8F = fx.Vector.make_type(ACC, fx.Float32)
    grp = ws // kp_val
    kp = ws % kp_val
    if const_expr(kp_val == 2):
        if kp == 1:
            fx.ptr_store(acc, red + (grp * WAVE + lane) * ACC)
        lds_barrier()
        if kp == 0:
            acc = acc + fx.Vector(
                fx.ptr_load(red + (grp * WAVE + lane) * ACC, result_type=V8F)
            )
    else:
        assert kp_val == 4
        if kp > 0:
            fx.ptr_store(acc, red + ((grp * 3 + (kp - 1)) * WAVE + lane) * ACC)
        lds_barrier()
        if kp == 0:
            for s in range_constexpr(3):
                acc = acc + fx.Vector(
                    fx.ptr_load(
                        red + ((grp * 3 + s) * WAVE + lane) * ACC, result_type=V8F
                    )
                )
    return acc


@flyc.jit
def _mxfp4_pair_k_reduce(c, acc0, acc1, kp_val: int, ws):
    """Reduce two FP32 WMMA accumulators across ``kp_val`` (2 or 4) consecutive ``wave_slot``
    waves using ``K3Lds.red`` (4096 floats, zero extra LDS)."""
    lane, red = c["lane"], c["red"]
    V8F = fx.Vector.make_type(ACC, fx.Float32)
    grp = ws // kp_val
    kp = ws % kp_val
    if const_expr(kp_val == 2):
        if kp == 1:
            fx.ptr_store(acc0, red + (grp * 2 * WAVE + lane) * ACC)
            fx.ptr_store(acc1, red + ((grp * 2 + 1) * WAVE + lane) * ACC)
        lds_barrier()
        if kp == 0:
            acc0 = acc0 + fx.Vector(
                fx.ptr_load(red + (grp * 2 * WAVE + lane) * ACC, result_type=V8F)
            )
            acc1 = acc1 + fx.Vector(
                fx.ptr_load(red + ((grp * 2 + 1) * WAVE + lane) * ACC, result_type=V8F)
            )
    else:
        assert kp_val == 4
        acc0 = _mxfp4_tile_k_reduce(c, acc0, 4, ws)
        lds_barrier()
        acc1 = _mxfp4_tile_k_reduce(c, acc1, 4, ws)
    return acc0, acc1


@flyc.jit
def _mxfp4_quad_k_reduce(c, a0, a1, a2, a3, kp_val: int, ws):
    """Reduce four FP32 WMMA accumulators (one ug item) across ``kp_val`` (2 or 4)
    consecutive ``wave_slot`` waves using ``K3Lds.red`` (zero extra LDS)."""
    a0, a1 = _mxfp4_pair_k_reduce(c, a0, a1, kp_val, ws)
    lds_barrier()
    a2, a3 = _mxfp4_pair_k_reduce(c, a2, a3, kp_val, ws)
    return a0, a1, a2, a3


@flyc.jit
def stage_ug_r(c, n_tiles, issued=False):
    """The ring build's ug: this CTA's contiguous range, item q0 + w + WAVES i on wave w; the
    first item's weights stream while the x is staged, each item's tail streams the next one's
    first chunks (items past the range read clamped, valid rows: no result, drained at the end).
    ``issued``: ``stage_ug_pre`` issued the first item's prologue. At 3 <= S <= 8 with small
    ``n_items <= 12``, splits K across 2/4 waves per item so all 16 waves/CTA stream."""
    S, bid, wave = c["S"], c["bid"], c["wave"]
    xq_staged = c.get("xq_staged", False)
    pfx = c.get("pfx_wait") is not None  # (K3_PFX: the expert input's wait is the x staging's)
    mf = c.get("maskf") is not None  # (K3_MASKF: every wave but PFX_WAVE issued its first prologue from the mask)
    assert not mf or (pfx and K3_PFX == 2 and not xq_staged and not issued), "K3_MASKF: the K3_PFX 2 form"
    TU = n_tiles * UG_T
    q0, n_items = item_range((k3_slot(bid) + K3_UGROT) % BLOCKS if K3_UGROT else k3_slot(bid), TU)
    end = q0 + n_items
    last = fx.max(TU - 1, fx.Int32(0))
    l1 = l1_on(S)
    if const_expr(l1):
        assert not K3_UGROT, "L1FFN: the dn K-slice is the CTA's own ug range"
        c["l1_q0"] = q0
        c["l1_go"] = n_tiles <= L1_TILES
        # the CTA's l1m zeroed (a chunk's blocks the CTA does not own read 0): before the K-split rounds' barriers,
        # so before any item's epilogue (at <= L1_TILES tiles a CTA has <= 4 items: the KP 4 round)
        for i in range_constexpr(cdiv(L1M_WORDS, THREADS)):
            wi = c["tid"] + THREADS * i
            if wi < L1M_WORDS:
                fx.ptr_store(fx.Float32(0.0), c["l1m"] + wi)

    def _run_kp1(tail_kp: bool = False):
        if const_expr(tail_kp):
            n_full = n_items // WAVES
            rem = n_items - n_full * WAVES
            split_tail = (rem > 0) & (rem <= WAVES // 2)
            kp1_end = split_tail.select(q0 + n_full * WAVES, end)
        else:
            kp1_end = end
        qs = [q0 + wave_slot(c) + WAVES * i for i in range(K3W_ITEMS)]
        xl = xq_all_loads(c) if (K3_XFIRST and not xq_staged and not pfx) else None
        hold = pfx and K3_PFX == 2 and not xq_staged and not issued  # (PFX_WAVE's prologue after the x)

        def _pro():
            ring_prologue(
                c,
                ug_srcs(c, fx.min(qs[0], last), n_tiles)[4][
                    : 1 if K3_PROBE_TILES < 4 else 2
                ],
            )

        if const_expr(not issued):
            if const_expr(hold and mf):
                if c["wave"] != PFX_WAVE:
                    q_pro = fx.min(qs[0], last)
                    e_pro, _, _, blk_pro, srcs_pro = ug_srcs(c, q_pro, n_tiles)
                    maskf_fix(c, 1, e_pro, blk_pro, fx.Int32(1) == fx.Int32(1), srcs_pro, 0, K_CHUNKS)
            elif const_expr(hold):
                if c["wave"] != PFX_WAVE:
                    _pro()
            else:
                _pro()
        if const_expr(not xq_staged):
            if const_expr(pfx):
                pfx_stage_x(c)
            else:
                stage_xq_all(c, xl if xl is not None else xq_all_loads(c))
        if const_expr(hold):
            if c["wave"] == PFX_WAVE:
                _pro()
        for i in range_constexpr(K3W_ITEMS):
            if qs[i] < kp1_end:
                e, col0, n, blk, srcs = ug_srcs(c, qs[i], n_tiles)
                nxt = (
                    ug_srcs(c, fx.min(qs[i + 1], last), n_tiles)[4]
                    if i + 1 < K3W_ITEMS
                    else None
                )
                if i == 0:
                    wstamp(c, 0)
                if const_expr(K3_PROBE_TILES < 4):
                    pa = stream_rows_ring(c, srcs[:1], c["xcol"], lane_token(c, e, col0, n), issued=True, nxt=None if nxt is None else nxt[:1], mark=1 if i == 0 else None, probe_one=K3_PROBE_TILES == 1)  # fmt: skip
                    accs = [pa[0], pa[0]]
                else:
                    accs = stream_rows_ring(
                        c,
                        srcs,
                        c["xcol"],
                        lane_token(c, e, col0, n),
                        issued=True,
                        nxt=nxt,
                        mark=1 if i == 0 else None,
                    )
                if i == 0:
                    wstamp(c, 2)
                ug_epilogue(
                    c, [accs[0][0], accs[0][1], accs[1][0], accs[1][1]], e, col0, n, blk,
                    **({"q": qs[i]} if l1 else {}),
                )
                if i == 0:
                    wstamp(c, 3)
        if const_expr(tail_kp):
            if split_tail:
                wait_lds_dma(0)
                lds_barrier()
                _run_ugr_round(n_full * WAVES, 2, stage_x=False)

    def _run_ugr_round(q_off, kp_val: int, stage_x: bool = False):
        ws = wave_slot(c)
        grp, kp = ws // kp_val, ws % kp_val
        n_chunks = K_CHUNKS // kp_val
        kc_lo = kp * n_chunks
        qi = q_off + grp
        q = fx.max(fx.min(q0 + qi, last), fx.Int32(0))
        live = (n_tiles > 0) & (qi < n_items)
        e, col0, n, blk, srcs = ug_srcs(c, q, n_tiles)
        xl = xq_all_loads(c) if (K3_XFIRST and stage_x and not xq_staged and not pfx) else None
        hold = pfx and K3_PFX == 2 and stage_x and not xq_staged  # (PFX_WAVE's prologue after the x)
        # (K3_UGPRE: the rest after the x; under MASKF the non-PFX waves' prologue is out already, mask-first)
        ug_pre = pre_split(K3_UGPRE if (hold and not mf) else 0, srcs, n_chunks)
        if const_expr(hold and mf):
            if c["wave"] != PFX_WAVE:
                maskf_fix(c, kp_val, e, blk, live, srcs, kc_lo, n_chunks)
        elif const_expr(hold):
            if live & (c["wave"] != PFX_WAVE):
                ring_prologue_raw(c, srcs, kc_lo=kc_lo, n_chunks=n_chunks, cnt=ug_pre)
        else:
            if live:
                ring_prologue_raw(c, srcs, kc_lo=kc_lo, n_chunks=n_chunks)
        if const_expr(stage_x and not xq_staged):
            if const_expr(pfx):
                pfx_stage_x(c)
            else:
                stage_xq_all(c, xl if xl is not None else xq_all_loads(c))
        if const_expr(hold):
            if live & (c["wave"] == PFX_WAVE):
                ring_prologue_raw(c, srcs, kc_lo=kc_lo, n_chunks=n_chunks)
            if const_expr(ug_pre < ring_depth(len(srcs))):
                if live & (c["wave"] != PFX_WAVE):
                    ring_prologue_raw(c, srcs, kc_lo=kc_lo, n_chunks=n_chunks, first=ug_pre)
        a0 = fx.Vector.filled(ACC, 0.0, fx.Float32)
        a1 = fx.Vector.filled(ACC, 0.0, fx.Float32)
        a2 = fx.Vector.filled(ACC, 0.0, fx.Float32)
        a3 = fx.Vector.filled(ACC, 0.0, fx.Float32)
        if live:
            accs = stream_rows_raw(
                c,
                srcs,
                c["xcol"],
                lane_token(c, e, col0, n),
                issued=True,
                kc_lo=kc_lo,
                n_chunks=n_chunks,
            )
            a0, a1, a2, a3 = accs[0][0], accs[0][1], accs[1][0], accs[1][1]
        a0, a1, a2, a3 = _mxfp4_quad_k_reduce(c, a0, a1, a2, a3, kp_val, ws)
        if live & (kp == 0):
            ug_epilogue(c, [a0, a1, a2, a3], e, col0, n, blk, **({"q": q} if l1 else {}))

    if const_expr(K3_BAL and 3 <= S <= 16 and K3_RAW and not issued and K3_PROBE_TILES == 4):
        if n_items <= WAVES // 4:
            _run_ugr_round(0, 4, stage_x=True)
        elif n_items <= WAVES // 2:
            _run_ugr_round(0, 2, stage_x=True)
        elif const_expr(S <= 4):
            if n_items <= WAVES // 2 + WAVES // 4:
                _run_ugr_round(0, 2, stage_x=True)
                lds_barrier()
                _run_ugr_round(WAVES // 2, 4, stage_x=False)
            else:
                _run_kp1(tail_kp=True)
        else:
            _run_kp1(tail_kp=True)
    elif const_expr(3 <= S <= 8 and K3_RAW and not issued and K3_PROBE_TILES == 4):
        if n_items <= WAVES // 2:
            _run_ugr_round(0, 2, stage_x=True)
        elif const_expr(S <= 4):
            if n_items <= WAVES // 2 + WAVES // 4:
                _run_ugr_round(0, 2, stage_x=True)
                lds_barrier()
                _run_ugr_round(WAVES // 2, 4, stage_x=False)
            else:
                _run_kp1(tail_kp=True)
        else:
            _run_kp1(tail_kp=True)
    else:
        _run_kp1()
    wait_lds_dma(0)  # a dead item's prefetched chunks land before the ring is reused


# SGLANG_AMD_MONO_K3_UGQ=1 (default, ring build): a ug item's four 16-row tiles go to four waves. A wave's stream is
# bound by its async copies (a wave issues only so many a microsecond, fewer when every wave of the CU streams): an
# item on one wave is 320 copies however idle the CU's other waves are (with few experts a rank most are). A tile
# is 64 weight copies and 8 for its super-row's scale words (all 32 chunks at once). A CTA works its
# items four a round, item m of the round on the waves of slots 4 m .. 4 m + 3 (``wave_slot``); the block's E8M0
# scale needs the max over the four tiles' mids, exchanged through LDS at the round's barrier. The accumulators,
# the mids and their codes are the item form's, bit for bit.
K3_UGQ = os.environ.get("SGLANG_AMD_MONO_K3_UGQ", "1") == "1"
# a CTA takes the tile form while its items fit this many (rounds of four), else the item form: a tile's stream
# costs more instructions an item (the x operand's loads a tile, the rounds' barriers), which loses once most of the
# CU's waves stream anyway: the tile form wins at 1 and 2 rows, is even at 4 and loses from 8 rows on.
# Default (-1): up to 12 items a CTA at 1 and 2 rows, the item form alone above.
UGQ_MAX = int(os.environ.get("SGLANG_AMD_MONO_K3_UGQ_MAX", "-1"))
assert UGQ_MAX % 4 == 0 or UGQ_MAX == -1


def ugq_max(tokens: int) -> int:
    """Items a CTA up to which it takes the tile form at ``tokens`` rows."""
    return UGQ_MAX if UGQ_MAX >= 0 else (12 if tokens <= 2 else 0)


UQ_DEPTH = 4  # weight chunks of its tile a wave holds (1 KB each: the lo / hi halves)
UQ_SC = (
    UQ_DEPTH * 1024
)  # then the super-row's scale words of every chunk (K_CHUNKS x 128 B)
assert K3W_RING_UG < 2 or (  # (K3W_RING_UG=1: an A/B of the ring's depth at 8 rows, no tile form)
    UQ_SC + K_CHUNKS * 128 <= RING_W_BYTES
    and K_CHUNKS % UQ_DEPTH == 0
    and (K_CHUNKS * 128) % 512 == 0
)


def ugq_rounds(tokens: int) -> int:
    """Rounds of four ug items a CTA in the tile form at most at ``tokens`` rows."""
    experts = min(LOCAL_EXPERTS, tokens * TOP_K)
    return min(cdiv(cdiv(experts * UG_T, BLOCKS), 4), ugq_max(tokens) // 4)


def tile_addr(w, srow, t):
    """The 16-row tile ``t`` of super-row ``srow``'s weight base (wave-uniform with ``K3_GVS``)."""
    b = w + fx.Int64((srow // 16 + t) * TILE_BYTES)
    return uniform64(b) if K3_GVS else b


def tile_issue(c, wt, kc, slot):
    """Async copies of chunk ``kc`` of the tile at ``wt`` (``tile_addr``) into the 1 KB ring slot at LDS byte
    address ``slot``: ``ring_issue``'s lo and hi halves of that tile."""
    lane = c["lane"]
    lw = fx.Int64(fx.Uint32((lane % 16) * 16 + (lane // 16) * 256))
    for hf in range(2):
        async_copy16(
            wt + lw + fx.Int64((4 * kc + 2 * hf) * 256),
            slot + hf * 512 + lane * 16,
            CM_NT,
        )


def tile_prologue(c, w, s, srow, t, kc_lo=0, n_chunks: int = K_CHUNKS):
    """A tile's stream begins: its super-row's scale words of ``n_chunks`` chunks starting at
    ``kc_lo`` (at UQ_SC of the wave's ring), then its first UQ_DEPTH chunks."""
    lane = c["lane"]
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    sbase = s + fx.Int64((srow // 32) * SR_SCALE_BYTES) + fx.Int64(kc_lo * 128)
    if K3_GVS:
        sbase = uniform64(sbase)
    ll = fx.Int64(fx.Uint32(lane * 16))
    for j in range(n_chunks * 128 // 512):
        async_copy16(
            sbase + ll + fx.Int64(j * 512),
            ring0 + UQ_SC + j * 512 + lane * 16,
            CM_NT,
        )
    wt = tile_addr(w, srow, t) + fx.Int64(kc_lo * 1024)
    if K3_GVS:
        wt = uniform64(wt)
    for kc in range(UQ_DEPTH):
        tile_issue(c, wt, kc, ring0 + kc * 1024)


def stream_tile(c, w, srow, t, xcol, col, kc_lo=0, n_chunks: int = K_CHUNKS):
    """The product of one 16-row tile (``tile_prologue`` issued its first chunks) over
    ``n_chunks`` chunks starting at ``kc_lo`` with LDS column ``col`` of ``xcol``."""
    lane = c["lane"]
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    wt = tile_addr(w, srow, t) + fx.Int64(kc_lo * 1024)
    if K3_GVS:
        wt = uniform64(wt)
    ga = pin64(wt + fx.Int64(fx.Uint32((lane % 16) * 16 + (lane // 16) * 256)))
    lap0 = fresh(ring0 + lane * 16)
    lb = lap0  # the lap's base: chunk k of lap i (chunks UQ_DEPTH i ..) is at lap0 - UQ_DEPTH 1024 i + 1024 k
    ln = pin_add(lap0, -UQ_DEPTH * 1024)
    sbase = fresh(ring0 + UQ_SC + ((lane + 16 * t) % WAVE) * 4)
    xbase = fresh(lds_addr(xcol) + (col * XQP + kc_lo * 32 + (lane // 16) * 4) * 4)
    xsbase = fresh(lds_addr(xcol) + (XS_BASE + col * XSW + kc_lo) * 4)
    rocdl.sched_barrier(0)
    acc = fx.Vector.filled(ACC, 0.0, fx.Float32)
    for kc in range_constexpr(n_chunks):
        issued = min(kc + UQ_DEPTH, n_chunks)
        if kc and kc % UQ_DEPTH == 0:
            # the next lap's base, before this chunk's loads (not behind a WMMA)
            wait_xcnt()
            lb = ln
            ln = pin_add(lap0, -(kc // UQ_DEPTH + 1) * (UQ_DEPTH * 1024))
        wait_lds_dma(
            (issued - kc - 1) * 2
        )  # this chunk's copies (and the scales') landed (in issue order)
        a = cat([lds_load16(lb + kc * 1024), lds_load16(lb + (kc * 1024 + 512))])
        sa = lds_load4(sbase + kc * 128)
        xb = cat([lds_load16(xbase + (kc * 32 + 8 * j) * 4) for j in range(4)])
        xs = lds_load4(xsbase + kc * 4)
        acc = wmma_s(a, xb, acc, sa, xs, 0)
        if kc + UQ_DEPTH < n_chunks:
            rocdl.s_wait_dscnt(
                0
            )  # the slot's reads are done before the refill overwrites it
            rocdl.sched_barrier(0)
            kn = kc + UQ_DEPTH
            for hf in range(2):
                async_copy16_at(ln, ga, kn * 1024 + hf * 512, nt=True)
            wait_xcnt()  # (as ``raw_issue``)
    return acc


def ugq_item(c, r, n_tiles):
    """The wave's tile of round ``r``: (live, expert, first column, columns, block, w, s, super-row, tile of the
    super-row, tile of the item, the item's slot in the round); the item clamped to a valid one past the range."""
    TU = n_tiles * UG_T
    q0, n_items = item_range(k3_slot(c["bid"]), TU)
    ws = wave_slot(c)
    m, tt = ws // 4, ws % 4
    qi = 4 * r + m
    q = fx.max(fx.min(q0 + qi, TU - 1), fx.Int32(0))
    e, col0, n, blk, srcs = ug_srcs(c, q, n_tiles)
    w, s, srow0 = srcs[0]
    return qi < n_items, e, col0, n, blk, w, s, srow0 + 32 * (tt // 2), tt % 2, tt, m


@flyc.jit
def ugq_round(c, r, n_tiles, rounds):
    """Round ``r`` of the tile form's ug on this CTA (a CTA with an item in it): the wave's tile streamed, its
    four mids a lane kept in ``red`` and its columns' max in ``misc`` (a parity a round); after the barrier the
    block's max over the item's four tiles, the E8M0 scale and the tile's codes (``ug_epilogue``'s numerics)."""
    lane, wave, mid, put = c["lane"], c["wave"], c["mid"], c["put"]
    red, misc = c["red"], c["misc"]
    live, e, col0, n, blk, w, s, srow, t, tt, m = ugq_item(c, r, n_tiles)
    nxt = (
        ugq_item(c, r + 1, n_tiles) if r + 1 < rounds else None
    )  # (a wave live next round is live in this one)
    N, h = lane % 16, lane // 16
    par = (r % 2) * (WAVES * TILE_COLS)
    V4 = _v(4)
    if live:
        a = stream_tile(c, w, srow, t, c["xcol"], lane_token(c, e, col0, n))
        acts = [
            silu_mul(fx.Float32(a[2 * j]), fx.Float32(a[2 * j + 1])) for j in range(4)
        ]
        am = abs(acts[0])
        for x in acts[1:]:
            am = fx.max(am, abs(x))
        am = butterfly(am, (16,), fx.max)
        fx.ptr_store(
            fx.Vector.from_elements(acts, fx.Float32), red + (wave * WAVE + lane) * 4
        )
        if h == 0:
            fx.ptr_store(am, misc + (par + (m * 4 + tt) * TILE_COLS + N))
        if const_expr(nxt is not None):
            if nxt[0]:
                tile_prologue(
                    c, nxt[5], nxt[6], nxt[7], nxt[8]
                )  # the next round's tile streams over the barrier
    lds_barrier()
    if live:
        amx = fx.ptr_load(misc + (par + (m * 4) * TILE_COLS + N))
        for k in range_constexpr(1, 4):
            amx = fx.max(amx, fx.ptr_load(misc + (par + (m * 4 + k) * TILE_COLS + N)))
        e8, inv = mx8_scale(amx)
        v = fx.Vector(fx.ptr_load(red + (wave * WAVE + lane) * 4, result_type=V4))
        if N < n:
            base = (pick_at(c, e, col0 + N) * UG_T + blk) * MID_W
            word = fp8_byte(fx.Float32(v[0]) * inv) | (fp8_byte(fx.Float32(v[1]) * inv) << 8) | (fp8_byte(fx.Float32(v[2]) * inv) << 16) | (fp8_byte(fx.Float32(v[3]) * inv) << 24)  # fmt: skip
            put(mid, base + (2 * tt + h), word)
            if (tt == 0) & (h == 0):
                put(mid, base + 8, e8)


@flyc.jit
def stage_ug_a(c, n_tiles):
    """The ring build's ug by the CTA's item count: the tile form up to UGQ_MAX items, else the item form."""
    _, n_items = item_range(k3_slot(c["bid"]), n_tiles * UG_T)
    if n_items <= ugq_max(c["S"]):
        stage_ug_q(c, n_tiles)
    else:
        stage_ug_r(c, n_tiles)


@flyc.jit
def stage_ug_q(c, n_tiles):
    """The tile form's ug (``K3_UGQ``): this CTA's contiguous range of items, four a round.
    At ``S <= 2``, splits K across 4 waves/tile (n_items <= 1) or 2 waves/tile (n_items == 2,
    and the 1-2 item tail round when n_items in 5..6) so all 16 waves/CTA stream."""
    S, lane, mid, put, misc = c["S"], c["lane"], c["mid"], c["put"], c["misc"]
    TU = n_tiles * UG_T
    q0, n_items = item_range(k3_slot(c["bid"]), TU)
    rounds = ugq_rounds(S)
    ws = wave_slot(c)
    N, h = lane % 16, lane // 16

    def _ugq_kp(item_off, kp_val: int, stage_x: bool):
        n_chunks = K_CHUNKS // kp_val
        tile_idx = ws // kp_val
        kp = ws % kp_val
        m, tt = tile_idx // 4, tile_idx % 4
        kc_lo = kp * n_chunks
        qi = item_off + m
        live = (n_tiles > 0) & (qi < n_items)
        q = fx.max(fx.min(q0 + qi, TU - 1), fx.Int32(0))
        e, col0, n, blk, srcs = ug_srcs(c, q, n_tiles)
        w, s, srow0 = srcs[0]
        srow = srow0 + 32 * (tt // 2)
        t = tt % 2
        if live:
            tile_prologue(c, w, s, srow, t, kc_lo=kc_lo, n_chunks=n_chunks)
        if const_expr(stage_x and not c.get("xq_staged", False)):
            stage_xq_all(c, xq_all_loads(c))
        a = fx.Vector.filled(ACC, 0.0, fx.Float32)
        if live:
            a = stream_tile(
                c,
                w,
                srow,
                t,
                c["xcol"],
                lane_token(c, e, col0, n),
                kc_lo=kc_lo,
                n_chunks=n_chunks,
            )
        a = _mxfp4_tile_k_reduce(c, a, kp_val, ws)
        act0 = fx.Float32(0.0)
        act1 = fx.Float32(0.0)
        act2 = fx.Float32(0.0)
        act3 = fx.Float32(0.0)
        if live & (kp == 0):
            act0 = silu_mul(fx.Float32(a[0]), fx.Float32(a[1]))
            act1 = silu_mul(fx.Float32(a[2]), fx.Float32(a[3]))
            act2 = silu_mul(fx.Float32(a[4]), fx.Float32(a[5]))
            act3 = silu_mul(fx.Float32(a[6]), fx.Float32(a[7]))
            am = fx.max(fx.max(abs(act0), abs(act1)), fx.max(abs(act2), abs(act3)))
            am = butterfly(am, (16,), fx.max)
            if h == 0:
                fx.ptr_store(am, misc + ((m * 4 + tt) * TILE_COLS + N))
        lds_barrier()
        if live & (kp == 0):
            amx = fx.ptr_load(misc + ((m * 4) * TILE_COLS + N))
            for k in range_constexpr(1, 4):
                amx = fx.max(amx, fx.ptr_load(misc + ((m * 4 + k) * TILE_COLS + N)))
            e8, inv = mx8_scale(amx)
            if N < n:
                base = (pick_at(c, e, col0 + N) * UG_T + blk) * MID_W
                word = (
                    fp8_byte(act0 * inv)
                    | (fp8_byte(act1 * inv) << 8)
                    | (fp8_byte(act2 * inv) << 16)
                    | (fp8_byte(act3 * inv) << 24)
                )
                put(mid, base + (2 * tt + h), word)
                if (tt == 0) & (h == 0):
                    put(mid, base + 8, e8)

    def _run_default():
        first = ugq_item(c, 0, n_tiles)
        if first[0]:
            tile_prologue(
                c, first[5], first[6], first[7], first[8]
            )  # streams while the x is staged
        if const_expr(not c.get("xq_staged", False)):
            stage_xq_all(c, xq_all_loads(c))
        for r in range_constexpr(rounds):
            if 4 * r < n_items:
                ugq_round(c, r, n_tiles, rounds)

    def _ugq_r0_tail():
        first = ugq_item(c, 0, n_tiles)
        if first[0]:
            tile_prologue(c, first[5], first[6], first[7], first[8])
        if const_expr(not c.get("xq_staged", False)):
            stage_xq_all(c, xq_all_loads(c))
        ugq_round(c, 0, n_tiles, 1)
        if n_items > 4:
            lds_barrier()
            _ugq_kp(fx.Int32(4), 2, stage_x=False)

    if const_expr(S <= 2):
        if n_items <= 1:
            _ugq_kp(fx.Int32(0), 4, stage_x=True)
        elif n_items <= 2:
            _ugq_kp(fx.Int32(0), 2, stage_x=True)
        elif n_items <= 6:
            _ugq_r0_tail()
        else:
            _run_default()
    else:
        _run_default()


# ``SGLANG_AMD_MONO_PF_DN=1`` (ring build): a dn wave prefetches chunks depth .. depth + PF_DN_CH of its items
# into GL2 with its ring prologue, before it waits for the tile's mids (the ug items of the tile, other CTAs'):
# that wait and the ug tails it overlaps leave HBM time spare.
PF_DN = os.environ.get("SGLANG_AMD_MONO_PF_DN", "0") == "1"
PF_DN_CH = min(int(os.environ.get("SGLANG_AMD_MONO_PF_DN_CH", "12")), K_CHUNKS - 8)


def dn_prefetch(c, srcs):
    """GL2 prefetches of chunks depth .. depth + PF_DN_CH of a dn item (one super-row: two 16-row tiles of
    w2, a chunk 1 KB of each, and the super-row's 128 B scale line a chunk), four chunks an instruction pair."""
    lane = c["lane"]
    w, s, srow = srcs[0]
    depth = ring_depth(1)
    l2_prefetch_gvs(
        uniform64(s + fx.Int64((srow // 32) * SR_SCALE_BYTES + depth * 128)),
        fx.min(lane, fx.Int32(PF_DN_CH - 1)) * 128,
    )
    # chunks depth + g, + 1 of both tiles: 2 x 2 KB = 32 lines (a lane: tile l / 16, line l % 16), the base in
    # SGPRs and the lane's offset fixed, the chunk pair in the offset field
    wb = uniform64(w + fx.Int64((srow // 16) * TILE_BYTES + depth * 1024))
    off = (lane // 16) * TILE_BYTES + (lane % 16) * 128
    for g in range(0, PF_DN_CH, 2):
        l2_prefetch_gvs(wb, off, g * 1024)


@flyc.jit
def stage_dn_r(c, n_tiles):
    """The ring build's dn: zero-idle single-tile assignment across all BLOCKS CTAs
    (``dn_tile_slot``), the tile's items strided over its ``my_cpt`` CTAs (one staged
    tile a CTA); the first item's weights stream while the mids are polled and staged,
    each item's tail streams the next one's first chunks. At 3 <= S <= 8 with ``n_dn <= 12``,
    uses dynamic intra-CTA K-split (KP=2 for <=8, KP=2 + KP=4 for 9..12) to keep all
    16 waves/CTA streaming."""
    S, bid = c["S"], c["bid"]
    ti, sub_, my_cpt = dn_tile_slot(k3_slot(bid), n_tiles)
    tic = fx.min(ti, fx.max(n_tiles - 1, fx.Int32(0)))
    ydbm = K3_YDBM and c.get("yd", False)
    if const_expr(ydbm):
        # (K3_YDBM) the CTA's items: blocks b0 + step j, j < n_dnm; staged (pushed past them) where the tile fits
        b0, step, n_dnm = ydbm_map(S, sub_, my_cpt)
        n_t = tile_info(c, tic, n_tiles)[2]
        c["yd_b0"], c["yd_step"], c["yd_nd"] = b0, step, n_dnm
        c["yd_fit"] = (ti < n_tiles) & (n_t * n_dnm * 64 <= fx.Int32(YDBM_STG_BYTES))
        if const_expr(K3_YDIW):
            # (K3_YDIW) this CTA takes a fin task after its dn (``run_k3``'s is_fin)
            fin0 = fin_window(c)  # (K3_L3: this layer's window)
            nfin = c["bases"]["unp0"] - c["bases"]["fin0"] if c["bases"].get("drf", False) else S * c["ar_parts"]  # (K3_DRF: 2 S AP)
            c["yd_is_fin"] = (bid >= fin0) & (bid < fin0 + nfin)
    else:
        b0, step, n_dnm = sub_, my_cpt, None
    if const_expr(ffnj_q_on(S, 4)):
        assert tile_cols(S) < TILE_COLS, "FFNJ 2: the counters sit in a column the x / mids staging never writes"
        if c["tid"] < 4:
            fx.ptr_store(fx.Float32(0.0), c["xcol"] + (FFNJ_CNT + c["tid"]))  # (the K quarters' counters, before the barrier)
    lds_barrier()  # every wave is done with the staged x (and its ring)

    def _run_kp1():
        blks = [b0 + step * (wave_slot(c) + WAVES * i) for i in range(K3W_ITEMS)]

        def ok_at(i):
            # (K3_YDBM: an index past the CTA's items is the next CTA's block; built at the use: knob-off IR order)
            return ((blks[i] < DN_T) & ((wave_slot(c) + WAVES * i) < n_dnm)) if ydbm else (blks[i] < DN_T)
        if const_expr(K3_MIDFIRST == 1):
            if ti < n_tiles:
                stage_mid_q(c, *tile_info(c, ti, n_tiles))
        # (K3_DNPRE: the raw prologue's first chunks before the mids poll, the rest right after it; a CTA past the
        # tiles streams nothing, so its rest is not issued)
        kp1_pre = K3_DNPRE and K3_RAW and K3_PROBE_TILES == 4 and K3_MIDFIRST != 1 and not PF_DN
        dpre = pre_split(K3_DNPRE if kp1_pre else 0, [None], K_CHUNKS)
        if const_expr(kp1_pre):
            ring_prologue_raw(c, dn_srcs(c, tic, fx.min(blks[0], fx.Int32(DN_T - 1)), n_tiles)[3], cnt=dpre)
        else:
            ring_prologue(
                c, dn_srcs(c, tic, fx.min(blks[0], fx.Int32(DN_T - 1)), n_tiles)[3]
            )
        if const_expr(PF_DN):
            for i in range_constexpr(K3W_ITEMS):
                if (ti < n_tiles) & (blks[i] < DN_T):
                    dn_prefetch(c, dn_srcs(c, ti, blks[i], n_tiles)[3])
        if ti < n_tiles:
            e, col0, n = tile_info(c, ti, n_tiles)
            if const_expr(K3_MIDFIRST != 1):
                stage_mid_q(c, e, col0, n)
            stamp(c, 12)  # the tile's mids arrived (trace builds)
            if const_expr(kp1_pre and dpre < ring_depth(1)):
                ring_prologue_raw(c, dn_srcs(c, tic, fx.min(blks[0], fx.Int32(DN_T - 1)), n_tiles)[3], first=dpre)
            col = fx.min(c["lane"] % 16, n - 1)
            for i in range_constexpr(K3W_ITEMS):
                if ok_at(i):
                    _, _, _, srcs = dn_srcs(c, ti, blks[i], n_tiles)
                    nxt = (
                        dn_srcs(
                            c, ti, fx.min(blks[i + 1], fx.Int32(DN_T - 1)), n_tiles
                        )[3]
                        if i + 1 < K3W_ITEMS
                        else None
                    )
                    accs = stream_rows_ring(
                        c, srcs, c["xcol"], col, issued=True, nxt=nxt
                    )[0]
                    dn_epilogue(c, [accs[0], accs[1]], e, col0, n, blks[i])

    def _run_dnr_round(item_off: int, kp_val: int, stage_mid: bool):
        ws = wave_slot(c)
        grp, kp = ws // kp_val, ws % kp_val
        n_chunks = K_CHUNKS // kp_val
        kc_lo = kp * n_chunks
        blk = b0 + step * (item_off + grp)
        blkc = fx.min(blk, fx.Int32(DN_T - 1))
        def ok_blk():
            # (K3_YDBM: past the CTA's items is the next CTA's block; built at each use: knob-off IR order)
            return ((blk < DN_T) & ((item_off + grp) < n_dnm)) if ydbm else (blk < DN_T)

        live = (ti < n_tiles) & ok_blk()
        mid_first = K3_MIDFIRST == 1 and stage_mid
        # (MIDFIRST 2 / FFNJ 1: the poll's first round, the prologue, then the poll's wait; all inside the tile's
        # branch, as the prologue only runs there. FFNJ 1 keeps the DNJ masked poll.)
        poll_fits = 5 * cdiv(tile_cols(S) * UG_T, THREADS) <= POLL_MAX
        midk = bool(FFNJ & 1) and stage_mid and not mid_first and poll_fits
        mid_issue = (K3_MIDFIRST == 2 and stage_mid and poll_fits) or midk
        # (FFNJ 2: each wave stages its K quarter's blocks and this round's waves wait only for their K range's)
        ffq = stage_mid and not mid_first and ffnj_q_on(S, kp_val)
        dn_pre = pre_split(K3_DNPRE if (stage_mid and not (mid_first or mid_issue)) else 0, [None], n_chunks)  # (1 super-row)
        dn_rest = dn_pre < ring_depth(1)  # (K3_DNPRE: the prologue's rest after the mids)
        mk_pre = pre_split(K3_DNPRE if (FFNJ_DNPRE and midk) else 0, [None], n_chunks)  # (FFNJ_DNPRE: FFNJ 1's split)
        mk_rest = mk_pre < ring_depth(1)
        if const_expr(not (mid_first or mid_issue)):
            if live:
                ring_prologue_raw(c, dn_srcs(c, tic, blkc, n_tiles)[3], kc_lo=kc_lo, n_chunks=n_chunks, cnt=dn_pre)
        if ti < n_tiles:
            e, col0, n = tile_info(c, ti, n_tiles)
            if const_expr(mid_issue and mk_rest):
                # (FFNJ_DNPRE) the poll's first round, mk_pre prologue chunks, the wait, then the prologue's rest
                first = stage_mid_q(c, e, col0, n, issue_only=True, qmap=ffq)
                if live:
                    ring_prologue_raw(c, dn_srcs(c, tic, blkc, n_tiles)[3], kc_lo=kc_lo, n_chunks=n_chunks, cnt=mk_pre)
                stage_mid_q(c, e, col0, n, first=first, qmap=ffq)
                stamp(c, 12)  # the tile's mids arrived (trace builds)
                if live:
                    ring_prologue_raw(c, dn_srcs(c, tic, blkc, n_tiles)[3], kc_lo=kc_lo, n_chunks=n_chunks, first=mk_pre)
            elif const_expr(mid_issue):
                first = stage_mid_q(c, e, col0, n, issue_only=True, qmap=ffq)
                if live:
                    ring_prologue_raw(c, dn_srcs(c, tic, blkc, n_tiles)[3], kc_lo=kc_lo, n_chunks=n_chunks)
                stage_mid_q(c, e, col0, n, first=first, qmap=ffq)
                stamp(c, 12)  # the tile's mids arrived (trace builds)
            elif const_expr(stage_mid):
                stage_mid_q(c, e, col0, n, qmap=ffq)
                stamp(c, 12)  # the tile's mids arrived (trace builds)
                if const_expr(dn_rest):
                    if live:
                        ring_prologue_raw(c, dn_srcs(c, tic, blkc, n_tiles)[3], kc_lo=kc_lo, n_chunks=n_chunks, first=dn_pre)
            if const_expr(ffq):
                # the K quarters this wave's chunks read: [kc_lo, kc_lo + n_chunks) = quarters kp 4 / kp_val ..
                qn = 4 // kp_val
                ffnj_wait(c, [kp * qn + i for i in range(qn)])
            if const_expr(mid_first):
                if live:
                    ring_prologue_raw(c, dn_srcs(c, tic, blkc, n_tiles)[3], kc_lo=kc_lo, n_chunks=n_chunks)
            col = fx.min(c["lane"] % 16, n - 1)
            acc0 = fx.Vector.filled(ACC, 0.0, fx.Float32)
            acc1 = fx.Vector.filled(ACC, 0.0, fx.Float32)
            if ok_blk():
                _, _, _, srcs = dn_srcs(c, ti, blk, n_tiles)
                accs = stream_rows_raw(
                    c, srcs, c["xcol"], col, issued=True, kc_lo=kc_lo, n_chunks=n_chunks
                )[0]
                acc0, acc1 = accs[0], accs[1]
            acc0, acc1 = _mxfp4_pair_k_reduce(c, acc0, acc1, kp_val, ws)
            if (kp == 0) & ok_blk():
                dn_epilogue(c, [acc0, acc1], e, col0, n, blk)

    if const_expr(K3_BAL and 3 <= S <= 16 and K3_RAW and not PF_DN):
        n_dn = (fx.Int32(DN_T - 1) - sub_) // my_cpt + 1
        if n_dn <= WAVES // 4:
            _run_dnr_round(0, 4, stage_mid=True)
        elif n_dn <= WAVES // 2:
            _run_dnr_round(0, 2, stage_mid=True)
        elif const_expr(S <= 4):
            if n_dn <= WAVES // 2 + WAVES // 4:
                _run_dnr_round(0, 2, stage_mid=True)
                lds_barrier()
                _run_dnr_round(WAVES // 2, 4, stage_mid=False)
            else:
                _run_kp1()
        else:
            _run_kp1()
    elif const_expr(3 <= S <= 8 and K3_RAW and not PF_DN):
        n_dn = (fx.Int32(DN_T - 1) - sub_) // my_cpt + 1
        if n_dn <= WAVES // 2:
            _run_dnr_round(0, 2, stage_mid=True)
        elif const_expr(S <= 4):
            if n_dn <= WAVES // 2 + WAVES // 4:
                _run_dnr_round(0, 2, stage_mid=True)
                lds_barrier()
                _run_dnr_round(WAVES // 2, 4, stage_mid=False)
            else:
                _run_kp1()
        else:
            _run_kp1()
    else:
        _run_kp1()
    if const_expr(ydbm):
        lds_barrier()  # (K3_YDBM) every item's staged words in
        if c["yd_fit"]:
            e_t, col0_t, n_t2 = tile_info(c, tic, n_tiles)
            yd_push_bm(c, e_t, col0_t, n_t2)
    wait_lds_dma(0)


# SGLANG_AMD_MONO_K3_DNQ=1 (default, ring build): a dn item's two 16-row tiles go to two waves (as ``K3_UGQ``) while
# the CTA's items fit DNQ_MAX (two tiles a wave pair: one round). A tile's y rows are its own; the item's sum of
# squares is the two tiles', exchanged through LDS at one barrier (``tile_ss``'s order: the item form's bits).
K3_DNQ = os.environ.get("SGLANG_AMD_MONO_K3_DNQ", "1") == "1"
# (Default (-1): up to 8 items a CTA at 1 and 2 rows, the item form alone above: no gain measured there.)
DNQ_MAX = int(os.environ.get("SGLANG_AMD_MONO_K3_DNQ_MAX", "-1"))
assert -1 <= DNQ_MAX <= WAVES // 2


def dnq_max(tokens: int) -> int:
    """Items a CTA up to which it takes the dn tile form at ``tokens`` rows."""
    return DNQ_MAX if DNQ_MAX >= 0 else (8 if tokens <= 2 else 0)


@flyc.jit
def stage_dn_q(c, n_tiles):
    """The tile form's dn: the CTA's items (``dn_tile_slot``), item k's tile t on the
    wave of slot 2 k + t; one round. At S == 1, splits K across 4 waves/tile (n_dn <= 2)
    or 2 waves/tile (n_dn <= 4) so all 16 waves/CTA stream concurrently."""
    S, bid, lane = c["S"], c["bid"], c["lane"]
    put, put_bf, misc = c["put"], c["put_bf"], c["misc"]
    ti, sub_, my_cpt = dn_tile_slot(k3_slot(bid), n_tiles)
    tic = fx.min(ti, fx.max(n_tiles - 1, fx.Int32(0)))
    ws = wave_slot(c)
    N, h = lane % 16, lane // 16
    lds_barrier()  # every wave is done with the staged x (and its ring)

    def _run_kp1():
        k, t = ws // 2, ws % 2
        blk = sub_ + my_cpt * k
        live = (ti < n_tiles) & (blk < DN_T)
        blkc = fx.min(blk, fx.Int32(DN_T - 1))
        e, col0, n, srcs = dn_srcs(c, tic, blkc, n_tiles)
        w, s, srow = srcs[0]
        if live:
            tile_prologue(
                c, w, s, srow, t
            )  # streams while the mids are polled and staged
        if ti < n_tiles:
            stage_mid_q(c, e, col0, n)
            if live:
                a = stream_tile(c, w, srow, t, c["xcol"], fx.min(lane % 16, n - 1))
                sq = tile_ss(c, a, blkc, t)
                if h == 0:
                    fx.ptr_store(sq, misc + ((k * 2 + t) * TILE_COLS + N))
                if N < n:
                    p = pick_at(c, e, col0 + N)
                    for g in range_constexpr(2):  # 128-bit stores
                        put_bf(c["y"], p * MOE_HIDDEN + blkc * 32 + 16 * t + 8 * h + 4 * g, [fx.Float32(a[4 * g + q]) for q in range(4)])  # fmt: skip
            lds_barrier()
            if live & (t == 0) & (h == 0) & (N < n):
                ss = fx.ptr_load(misc + ((k * 2) * TILE_COLS + N)) + fx.ptr_load(
                    misc + ((k * 2 + 1) * TILE_COLS + N)
                )
                put(c["ss"], pick_at(c, e, col0 + N) * DN_T + blkc, ss)

    def _run_kp(kp_val: int, item_off: int = 0, stage_mid: bool = True):
        n_chunks = K_CHUNKS // kp_val
        tile_idx = ws // kp_val
        kp = ws % kp_val
        k, t = tile_idx // 2, tile_idx % 2
        kc_lo = kp * n_chunks
        blk = sub_ + my_cpt * (item_off + k)
        live = (ti < n_tiles) & (blk < DN_T)
        blkc = fx.min(blk, fx.Int32(DN_T - 1))
        e, col0, n, srcs = dn_srcs(c, tic, blkc, n_tiles)
        w, s, srow = srcs[0]
        if live:
            tile_prologue(c, w, s, srow, t, kc_lo=kc_lo, n_chunks=n_chunks)
        if ti < n_tiles:
            if const_expr(stage_mid):
                stage_mid_q(c, e, col0, n)
            a = fx.Vector.filled(ACC, 0.0, fx.Float32)
            if live:
                a = stream_tile(
                    c,
                    w,
                    srow,
                    t,
                    c["xcol"],
                    fx.min(lane % 16, n - 1),
                    kc_lo=kc_lo,
                    n_chunks=n_chunks,
                )
            a = _mxfp4_tile_k_reduce(c, a, kp_val, ws)
            if live & (kp == 0):
                sq = tile_ss(c, a, blkc, t)
                if h == 0:
                    fx.ptr_store(sq, misc + ((k * 2 + t) * TILE_COLS + N))
                if N < n:
                    p = pick_at(c, e, col0 + N)
                    for g in range_constexpr(2):  # 128-bit stores
                        put_bf(c["y"], p * MOE_HIDDEN + blkc * 32 + 16 * t + 8 * h + 4 * g, [fx.Float32(a[4 * g + q]) for q in range(4)])  # fmt: skip
            lds_barrier()
            if live & (kp == 0) & (t == 0) & (h == 0) & (N < n):
                ss = fx.ptr_load(misc + ((k * 2) * TILE_COLS + N)) + fx.ptr_load(
                    misc + ((k * 2 + 1) * TILE_COLS + N)
                )
                put(c["ss"], pick_at(c, e, col0 + N) * DN_T + blkc, ss)

    if const_expr(S <= 2):
        n_dn = (fx.Int32(DN_T - 1) - sub_) // my_cpt + 1
        if n_dn <= 2:
            _run_kp(4)
        elif n_dn <= 4:
            _run_kp(2)
        else:
            _run_kp1()
    else:
        _run_kp1()


@flyc.jit
def stage_dn_a(c, n_tiles):
    """The ring build's dn by the CTA's item count: the tile form up to DNQ_MAX items, else the item form."""
    bid = c["bid"]
    _, sub_, my_cpt = dn_tile_slot(k3_slot(bid), n_tiles)
    n_dn = (
        fx.Int32(DN_T - 1) - sub_
    ) // my_cpt + 1  # the CTA's items: blocks sub_, sub_ + my_cpt, .. below DN_T
    if n_dn <= dnq_max(c["S"]):
        stage_dn_q(c, n_tiles)
    else:
        stage_dn_r(c, n_tiles)


def dn_tile_slot(bid, n_tiles):
    """Zero-idle single-tile dn assignment over all ``BLOCKS`` CTAs: the first
    ``rem = BLOCKS % n_tiles`` tiles get ``cpt + 1`` CTAs and the rest get ``cpt``,
    so every CTA works strictly one tile (zero double ``stage_mid_q``, zero idle CTAs)."""
    nt_pos = fx.max(n_tiles, fx.Int32(1))
    cpt = fx.Int32(BLOCKS) // nt_pos
    rem = fx.Int32(BLOCKS) - cpt * nt_pos
    split = rem * (cpt + 1)
    in_hi = bid < split
    cpt_safe = fx.max(cpt, fx.Int32(1))
    ti = in_hi.select(bid // (cpt + 1), rem + (bid - split) // cpt_safe)
    sub_ = in_hi.select(bid % (cpt + 1), (bid - split) % cpt_safe)
    my_cpt = in_hi.select(cpt + 1, cpt_safe)
    return ti, sub_, my_cpt


# ---------------------------------------------------------------- L1FFN: the join-free experts (numerics class)
L1_RED_U = 48  # a reducing thread's partial loads in flight (its producers, a round; P <= 48 from 6 tiles up)
S2_BYTES = MOE_HIDDEN * W_SCALE_COLS  # an expert's W2 scale bytes


def l1_on(S: int) -> bool:
    """(L1FFN) whether this build's K3 takes the join-free form when a step has <= ``L1_TILES`` tiles: the ring
    build's ug in its K-split rounds (3 <= S <= 8: no tile form, no PF_EXP prologue; a round's K-reduce barrier
    orders the zeroed ``l1m`` before every item's epilogue)."""
    return L1FFN and K3_WAVE == 2 and 3 <= S and tile_cols(S) <= L1_COLS and ugq_max(S) == 0 and not PF_EXP and not K3_YDBM


def l1m_at(c, q, blk):
    """(L1FFN) ug item ``q`` (block ``blk`` of its tile) in the CTA's ``l1m``: (the code word of its 8 words in column
    0, the scale word of column 0) of its segment (0: the first tile of the CTA's ug range, 1: the next one) and chunk
    slot (its chunk's place among the segment's, from the segment's first block)."""
    q0 = c["l1_q0"]
    j = q // UG_T - q0 // UG_T
    bl = (j == 0).select(q0 % UG_T, fx.Int32(0))
    sl = j * 2 + (blk // 4 - bl // 4)
    return sl * (L1_COLS * 32) + (blk % 4) * 8, L1M_CODE_WORDS + sl * L1_COLS


def l1_slot_of(q, total):
    """(L1FFN) the CTA slot whose ``item_range`` of ``total`` items holds item ``q``."""
    m, r = total // BLOCKS, total % BLOCKS
    split = (BLOCKS - r) * m
    return (q < split).select(q // fx.max(m, fx.Int32(1)), (BLOCKS - r) + (q - split) // (m + 1))


@flyc.jit
def stage_l1_dn(c, n_tiles):
    """(L1FFN) this CTA's dn K-slice. A segment = the blocks [bl, bh) of one tile in the CTA's ug range (<= 4 blocks,
    two 128-K chunk slots of ``l1m`` from block 4 (bl / 4)); super-row w + WAVES i on wave w: W2's 32 rows over the
    two chunks, the blocks the CTA does not own read as 0 (out-of-range loads, no traffic; their ``l1m`` codes are 0
    too), K ascending -> the fp32 partial rows of the segment's columns to ``k3_l1p`` [segment][super-row]; then,
    every wave's stores done, the segments' flags (tagged words)."""
    bid, lane, wave, tid = c["bid"], c["lane"], c["wave"], c["tid"]
    l16, h, N = lane % 16, lane // 16, lane % 16
    slot = k3_slot(bid)
    q0, n_items = item_range(slot, n_tiles * UG_T)
    b0, ti0 = q0 % UG_T, q0 // UG_T
    lds_barrier()  # every ug epilogue's l1m words and scale bytes in
    rp = rsrc(c["l1p"].value)
    segs, lives = [], []
    for j in range_constexpr(2):
        if const_expr(j == 0):
            live = n_items > 0
            ti, bl, bh, seg = ti0, b0, fx.min(b0 + n_items, fx.Int32(UG_T)), slot
        else:
            live = (n_items > 0) & (b0 + n_items > UG_T)
            ti, bl, bh, seg = ti0 + 1, fx.Int32(0), b0 + n_items - UG_T, fx.Int32(BLOCKS) + ti0
        segs.append(seg)
        lives.append(live)
        e, col0, n = tile_info(c, ti, n_tiles)
        w, s = w_addrs(c, e, True)
        r_w, r_s = rsrc(w, W2_BYTES), rsrc(s, S2_BYTES)
        kcb = bl // 4
        col = fx.min(l16, n - 1)
        xbs = []
        for cs in range_constexpr(2):
            wb = ((j * 2 + cs) * L1_COLS + col) * 32 + h * 4
            xb = cat([fx.ptr_load(c["l1m"] + (wb + 8 * jj), result_type=_v(4)) for jj in range(4)]).bitcast(fx.Int32)
            xs = fx.ptr_load(c["l1m"] + (L1M_CODE_WORDS + (j * 2 + cs) * L1_COLS + col)).bitcast(fx.Int32)
            xbs.append((xb, xs))

        def loads(i):
            # super-row wave + WAVES i: per chunk slot, the two tiles' A words (own blocks only) and the scale word
            sr = wave + WAVES * i
            out = []
            for cs in range_constexpr(2):
                kc = kcb + cs
                ok = live & (kc < K_CHUNKS)
                sc = fx.Int32(bo.buffer_load(r_s, ok.select((sr * SR_SCALE_BYTES + kc * 128 + lane * 4) // 4, fx.Int32(S2_BYTES // 4)), vec_width=1, dtype=T.i32))  # fmt: skip
                ts = []
                for t in range_constexpr(2):
                    base = (sr * 2 + t) * TILE_BYTES + l16 * 16
                    blo, bhi = 4 * kc + h, 4 * kc + 2 + h
                    olo = (ok & (blo >= bl) & (blo < bh)).select((base + blo * 256) // 4, fx.Int32(W2_BYTES // 4))
                    ohi = (ok & (bhi >= bl) & (bhi < bh)).select((base + bhi * 256) // 4, fx.Int32(W2_BYTES // 4))
                    ts.append(cat([ld4(r_w, olo), ld4(r_w, ohi)]))
                out.append((ts[0], ts[1], sc))
            return out

        n_sr = DN_T // WAVES
        fifo = [loads(i) for i in range(min(2, n_sr))]
        rocdl.sched_barrier(0)
        for i in range_constexpr(n_sr):
            cur = fifo.pop(0)
            if i + 2 < n_sr:
                fifo.append(loads(i + 2))
                rocdl.sched_barrier(0)
            acc0 = fx.Vector.filled(ACC, 0.0, fx.Float32)
            acc1 = fx.Vector.filled(ACC, 0.0, fx.Float32)
            for cs in range_constexpr(2):
                a0, a1, sa = cur[cs]
                xb, xs = xbs[cs]
                acc0 = wmma_s(a0, xb, acc0, sa, xs, 0)
                acc1 = wmma_s(a1, xb, acc1, sa, xs, 1)
            sr = wave + WAVES * i
            if live & (N < n):
                for t in range_constexpr(2):
                    a = acc0 if t == 0 else acc1
                    pf = ((seg * DN_T + sr) * 4 + t * 2 + h) * (L1_COLS * 8) + N * 8
                    for g in range_constexpr(2):
                        bo.buffer_store(fx.Vector.from_elements([fx.Float32(a[4 * g + k]) for k in range(4)], fx.Float32), rp, pf + 4 * g, cache_modifier=CM_DEV)  # fmt: skip
    release_stores()
    lds_barrier()  # every wave's partial stores done
    for j in range_constexpr(2):
        if (tid == j) & lives[j]:
            c["put"](c["l1f"], segs[j], fx.Int32(1))


@flyc.jit
def l1_poll_flags(c, live, P, s_lo, seg0):
    """(L1FFN, one wave) until every producer segment of the tile has its flag: lane l polls producers l + WAVE i."""
    lane = c["lane"]
    tag = c["mb"].tag
    rf = rsrc(c["l1f"].value, L1_SEGS * PAIR_BYTES)
    ps = [lane + WAVE * i for i in range(cdiv(BLOCKS // 2 + 1, WAVE))]
    acts = [live & (p < P) for p in ps]
    offs = [a.select((p == 0).select(seg0, s_lo + p) * 2, fx.Int32(L1_SEGS * 2)) for a, p in zip(acts, ps)]

    def load_all():
        return fx.Vector.from_elements([fx.Vector(bo.buffer_load(rf, o, vec_width=2, dtype=T.i32, cache_modifier=CM_DEV))[1] for o in offs], fx.Int32)  # fmt: skip

    def pending(v):
        bad = acts[0] & (v[0] != tag)
        for i in range_constexpr(1, len(acts)):
            bad = bad | (acts[i] & (v[i] != tag))
        return bad

    _spin(load_all, pending)


@flyc.jit
def stage_l1_red(c, n_tiles):
    """(L1FFN) the dn items of ``dn_tile_slot``: item k (block sub_ + my_cpt k, k < 4) on waves 4 k .. 4 k + 3. Wave 0
    polls the flags of the tile's producer segments (slots s_lo .. s_hi; s_lo's is its second segment when its range
    starts in the tile before); thread (row r, column N, N + 4) of an item sums the producers' partials of its
    element in K order (producer slots ascending), ``L1_RED_U`` loads a round; the sums go through ``red`` into the
    WMMA accumulator layout and wave 4 k finishes item k as ``dn_epilogue`` (y rows and sums of squares)."""
    bid, lane, wave, tid = c["bid"], c["lane"], c["wave"], c["tid"]
    ti, sub_, my_cpt = dn_tile_slot(k3_slot(bid), n_tiles)
    live = ti < n_tiles
    e, col0, n = tile_info(c, ti, n_tiles)
    TU = n_tiles * UG_T
    s_lo = l1_slot_of(ti * UG_T, TU)
    s_hi = l1_slot_of(ti * UG_T + (UG_T - 1), TU)
    P = s_hi - s_lo + 1
    f_lo, _ = item_range(s_lo, TU)
    seg0 = (f_lo < ti * UG_T).select(fx.Int32(BLOCKS) + ti - 1, s_lo)
    if wave == 0:
        l1_poll_flags(c, live, P, s_lo, seg0)
    lds_barrier()  # the producers' partials are in (their flags seen)
    rp = rsrc(c["l1p"].value, L1P_BYTES)
    k = wave // 4
    u = (wave % 4) * WAVE + lane
    r, nb = u % 32, u // 32
    t, hh, r8 = r // 16, (r % 16) // 8, r % 8
    blk = sub_ + my_cpt * k
    okk = live & (blk < DN_T)
    blkc = fx.min(blk, fx.Int32(DN_T - 1))
    n_rounds = live.select((P + (L1_RED_U - 1)) // L1_RED_U, fx.Int32(0))
    for pas in range_constexpr(2):
        nn = nb + 4 * pas
        oke = okk & (nn < n)
        eoff = (t * 2 + hh) * (L1_COLS * 8) + nn * 8 + r8
        acc = fx.Float32(0.0)
        rr = fx.Int32(0)
        while rr < n_rounds:
            vals = []
            for i in range_constexpr(L1_RED_U):
                p = rr * L1_RED_U + i
                segp = (p == 0).select(seg0, s_lo + p)
                off = (oke & (p < P)).select((segp * DN_T + blkc) * L1_SR_FLOATS + eoff, fx.Int32(L1P_BYTES // 4))
                vals.append(fx.Float32(bo.buffer_load(rp, off, vec_width=1, dtype=T.f32, cache_modifier=CM_DEV)))
            for i in range_constexpr(L1_RED_U):
                acc = acc + vals[i]
            rr = rr + 1
        if oke:
            fx.ptr_store(acc, c["red"] + (((k * 2 + t) * WAVE + nn + 16 * hh) * ACC + r8))
    lds_barrier()  # the items' sums in ``red``
    if (wave % 4 == 0) & okk:
        V8F = fx.Vector.make_type(ACC, fx.Float32)
        acc0 = fx.Vector(fx.ptr_load(c["red"] + (((k * 2) * WAVE + lane) * ACC), result_type=V8F))
        acc1 = fx.Vector(fx.ptr_load(c["red"] + (((k * 2 + 1) * WAVE + lane) * ACC), result_type=V8F))
        dn_epilogue(c, [acc0, acc1], e, col0, n, blkc)


# ---------------------------------------------------------------- bf16 experts in place (layers 0 / 61)
BF_SLICE = 128  # bytes per K=64 bf16 chunk per row (8 x 16 B = 1 cache line)
BF_K_CHUNKS = MOE_HIDDEN // 64  # 64 chunks of 64 bf16 (two K=32 wmma_bf16 steps each)
BF_TILE_BYTES = 16 * BF_SLICE  # 2048 B per 16-row tile
BF_DEPTH = 2  # 2 chunks x 2 tiles x 2048 B = 8192 B <= RING_W_BYTES (8704 B)
UG_T_BF = INTER // 16  # 256 ug items per column tile (16 gate + 16 up rows each)
assert K3W_RING_UG < 2 or (BF_DEPTH * 2 * BF_TILE_BYTES <= RING_W_BYTES and BF_K_CHUNKS % BF_DEPTH == 0)


def bf16_pair_copy(c, b0, b1, pitch: int, kc, slot):
    """Async copy K=64 chunk ``kc`` of two 16-row bf16 tiles (``b0``, ``b1``) into ``slot``
    with XOR-8 bank swizzle (4 x async_copy16 per tile, 8 total, 100% cache-line coalesced).
    Use ``CM_NT`` only at ``S == 1`` where each expert is single-token (no L2 reuse across
    columns or steps); for ``S > 1``, default caching avoids L2 thrashing/regression."""
    lane = c["lane"]
    ch = lane % 8
    r0 = lane // 8
    cm = CM_NT if c["S"] == 1 else 0
    for ti, base in enumerate((b0, b1)):
        for i in range_constexpr(4):
            r = 4 * i + r0
            async_copy16(
                base + fx.Int64(r * pitch + kc * BF_SLICE + ch * 16),
                slot + ti * BF_TILE_BYTES + r * BF_SLICE + ((ch ^ (r % 8)) * 16),
                cm,
            )


def bf16_pair_prologue(c, a0, a1, pitch: int, kc0=0):
    """Issue the first BF_DEPTH chunks (starting at ``kc0``) of a 2-tile bf16 pair into this wave's ring."""
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    b0, b1 = uniform64(a0), uniform64(a1)
    for kc in range_constexpr(BF_DEPTH):
        bf16_pair_copy(
            c,
            b0,
            b1,
            pitch,
            fx.Int32(kc0) + fx.Int32(kc),
            ring0 + kc * (2 * BF_TILE_BYTES),
        )


def bf16_pair_frag(c, slot, ti: int, s: int):
    """WMMA A operand for tile ``ti`` (0 / 1), K-step ``s`` (0 / 1) from bank-swizzled ``slot``."""
    lane = c["lane"]
    m, h = lane % 16, lane // 16
    c0 = 4 * s + 2 * h
    base = slot + ti * BF_TILE_BYTES + m * BF_SLICE
    a = lds_load16(base + ((c0 ^ (m % 8)) * 16))
    b = lds_load16(base + (((c0 + 1) ^ (m % 8)) * 16))
    return cat([a, b]).bitcast(fx.BFloat16)


@flyc.jit
def stream_bf16_pair(
    c,
    a0,
    a1,
    pitch: int,
    xcol,
    col,
    issued=False,
    nxt=None,
    has_nxt=None,
    kc_lo=0,
    n_chunks=BF_K_CHUNKS,
):
    """Product of two 16-row bf16 tiles (``a0``, ``a1``) over K chunks ``[kc_lo, kc_lo + n_chunks)``
    with LDS column ``col`` in ``xcol`` (pitch ``UNP_PITCH`` floats) through this wave's async LDS ring."""
    h = c["lane"] // 16
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    sb = 2 * BF_TILE_BYTES
    per = 8
    b0, b1 = uniform64(a0), uniform64(a1)
    if const_expr(not issued):
        bf16_pair_prologue(c, b0, b1, pitch, kc_lo)
    nb0, nb1 = (
        (uniform64(nxt[0]), uniform64(nxt[1]))
        if const_expr(nxt is not None)
        else (None, None)
    )
    acc0 = fx.Vector.filled(ACC, 0.0, fx.Float32)
    acc1 = fx.Vector.filled(ACC, 0.0, fx.Float32)
    for blk_k in range(0, n_chunks - BF_DEPTH, BF_DEPTH):
        for sn in range_constexpr(BF_DEPTH):
            kc = fx.Int32(kc_lo) + blk_k + sn
            slot = ring0 + sn * sb
            wait_lds_dma((BF_DEPTH - 1) * per)
            for s in range_constexpr(2):
                k0 = kc * 64 + s * 32 + 16 * h
                at = xcol + (col * UNP_PITCH + k0 // 2)
                bv = cat(
                    [
                        fx.ptr_load(at, result_type=_v(4)),
                        fx.ptr_load(at + 4, result_type=_v(4)),
                    ]
                ).bitcast(fx.BFloat16)
                acc0 = wmma_bf16(bf16_pair_frag(c, slot, 0, s), bv, acc0)
                acc1 = wmma_bf16(bf16_pair_frag(c, slot, 1, s), bv, acc1)
            rocdl.s_wait_dscnt(0)
            rocdl.sched_barrier(0)
            bf16_pair_copy(c, b0, b1, pitch, kc + BF_DEPTH, slot)

    def _tail(a0_in, a1_in, do_nxt: bool):
        r0, r1 = a0_in, a1_in
        for sn in range_constexpr(BF_DEPTH):
            kc = fx.Int32(kc_lo) + (n_chunks - BF_DEPTH + sn)
            slot = ring0 + sn * sb
            rem = (BF_DEPTH - 1) if do_nxt else (BF_DEPTH - 1 - sn)
            wait_lds_dma(rem * per)
            for s in range_constexpr(2):
                k0 = kc * 64 + s * 32 + 16 * h
                at = xcol + (col * UNP_PITCH + k0 // 2)
                bv = cat(
                    [
                        fx.ptr_load(at, result_type=_v(4)),
                        fx.ptr_load(at + 4, result_type=_v(4)),
                    ]
                ).bitcast(fx.BFloat16)
                r0 = wmma_bf16(bf16_pair_frag(c, slot, 0, s), bv, r0)
                r1 = wmma_bf16(bf16_pair_frag(c, slot, 1, s), bv, r1)
            if const_expr(do_nxt):
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)
                bf16_pair_copy(c, nb0, nb1, pitch, fx.Int32(kc_lo) + fx.Int32(sn), slot)
        return r0, r1

    if const_expr(nxt is not None and has_nxt is not None):
        if has_nxt:
            acc0, acc1 = _tail(acc0, acc1, True)
        else:
            acc0, acc1 = _tail(acc0, acc1, False)
    else:
        acc0, acc1 = _tail(acc0, acc1, nxt is not None)
    return acc0, acc1


@flyc.jit
def stage_x_bf16(c):
    """Stage all S <= 16 bf16 expert input rows ``xin`` into ``xcol`` (pitch ``UNP_PITCH``)."""
    S, tid, wave, xcol = c["S"], c["tid"], c["wave"], c["xcol"]
    xin = c["args"]["xin"]
    for i in range_constexpr(S):
        lds_dma_16(
            xin + fx.Int64(i * (MOE_HIDDEN * 2)),
            xcol + (i * UNP_PITCH + wave * WAVE * 4),
            tid * 16,
            CM_DEV,
        )
    wait_lds_dma(0)
    lds_barrier()


def ug_bf16_addrs(c, q, n_tiles):
    """BF16 ug item ``q``'s (e, col0, n, blk16, gate_addr, up_addr)."""
    blk16 = q % UG_T_BF
    e, col0, n = tile_info(c, q // UG_T_BF, n_tiles)
    w, ei = bf16_w_base(c, e, False)
    base = w + fx.Int64(ei) * (2 * INTER * MOE_HIDDEN * 2)
    ag = base + fx.Int64(blk16 * 16 * (MOE_HIDDEN * 2))
    au = base + fx.Int64((INTER + blk16 * 16) * (MOE_HIDDEN * 2))
    return e, col0, n, blk16, ag, au


def dn_bf16_addrs(c, ti, blk, n_tiles):
    """BF16 dn item (tile ``ti``, 32-row block ``blk``)'s (e, col0, n, addr0, addr1)."""
    e, col0, n = tile_info(c, ti, n_tiles)
    w, ei = bf16_w_base(c, e, True)
    base = w + fx.Int64(ei) * (MOE_HIDDEN * INTER * 2)
    a0 = base + fx.Int64(blk * 32 * (INTER * 2))
    a1 = a0 + fx.Int64(16 * (INTER * 2))
    return e, col0, n, a0, a1


@flyc.jit
def _bf16_k_reduce(c, acc0, acc1, kp_val: int):
    """Reduce two FP32 WMMA accumulators across ``kp_val`` (2 or 4) consecutive waves
    in the same CTA using ``K3Lds.red`` (4096 floats, zero extra LDS). Every wave in
    the CTA must call this unconditionally; wave ``wave % kp_val == 0`` receives the sum."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    V8F = fx.Vector.make_type(ACC, fx.Float32)
    grp = wave // kp_val
    kp = wave % kp_val
    if const_expr(kp_val == 2):
        if kp == 1:
            fx.ptr_store(acc0, red + (grp * 2 * WAVE * ACC + lane * ACC))
            fx.ptr_store(acc1, red + ((grp * 2 + 1) * WAVE * ACC + lane * ACC))
        lds_barrier()
        if kp == 0:
            acc0 = acc0 + fx.Vector(
                fx.ptr_load(red + (grp * 2 * WAVE * ACC + lane * ACC), result_type=V8F)
            )
            acc1 = acc1 + fx.Vector(
                fx.ptr_load(
                    red + ((grp * 2 + 1) * WAVE * ACC + lane * ACC), result_type=V8F
                )
            )
    else:
        assert kp_val == 4
        if kp > 0:
            fx.ptr_store(acc0, red + ((grp * 3 + (kp - 1)) * WAVE * ACC + lane * ACC))
        lds_barrier()
        if kp == 0:
            for s in range_constexpr(3):
                acc0 = acc0 + fx.Vector(
                    fx.ptr_load(
                        red + ((grp * 3 + s) * WAVE * ACC + lane * ACC), result_type=V8F
                    )
                )
        lds_barrier()
        if kp > 0:
            fx.ptr_store(acc1, red + ((grp * 3 + (kp - 1)) * WAVE * ACC + lane * ACC))
        lds_barrier()
        if kp == 0:
            for s in range_constexpr(3):
                acc1 = acc1 + fx.Vector(
                    fx.ptr_load(
                        red + ((grp * 3 + s) * WAVE * ACC + lane * ACC), result_type=V8F
                    )
                )
    return acc0, acc1


@flyc.jit
def stage_ug_bf16(c, n_tiles):
    """BF16-expert ug stage (layers 0 / 61, S <= 16): contiguous item range across ``BLOCKS`` CTAs,
    dynamic intra-CTA K-split for both small counts (<=4: KP=4, <=8: KP=2, 9..12: KP=2+4)
    and sparse tail rounds after full 16-item KP=1 rounds (tail 1..4: KP=4, 5..8: KP=2)
    so all 16 waves/CTA stay busy across skewed L0/L61 expert distributions."""
    S, bid, lane, wave = c["S"], c["bid"], c["lane"], c["wave"]
    N, h = lane % 16, lane // 16
    put_bf = c["put_bf"]
    TU = n_tiles * UG_T_BF
    q0, n_items = item_range(k3_slot(bid), TU)
    end = q0 + n_items
    last = fx.max(TU - 1, fx.Int32(0))

    def _run_kp(item_off, kp_val: int, stage_x: bool):
        k_chunks = BF_K_CHUNKS // kp_val
        grp = wave // kp_val
        kp = wave % kp_val
        kc_lo = kp * k_chunks
        q = q0 + item_off + grp
        if q < end:
            _, _, _, _, ag0, au0 = ug_bf16_addrs(c, q, n_tiles)
            bf16_pair_prologue(c, ag0, au0, MOE_HIDDEN * 2, kc_lo)
        if const_expr(stage_x):
            stage_x_bf16(c)
        acc_g = fx.Vector.filled(ACC, 0.0, fx.Float32)
        acc_u = fx.Vector.filled(ACC, 0.0, fx.Float32)
        if q < end:
            e, col0, n, blk16, ag, au = ug_bf16_addrs(c, q, n_tiles)
            acc_g, acc_u = stream_bf16_pair(
                c,
                ag,
                au,
                MOE_HIDDEN * 2,
                c["xcol"],
                lane_token(c, e, col0, n),
                issued=True,
                kc_lo=kc_lo,
                n_chunks=k_chunks,
            )
        acc_g, acc_u = _bf16_k_reduce(c, acc_g, acc_u, kp_val)
        if (kp == 0) & (q < end):
            e, col0, n, blk16, _, _ = ug_bf16_addrs(c, q, n_tiles)
            mids = [
                silu_mul(fx.Float32(acc_g[k]), fx.Float32(acc_u[k])) for k in range(8)
            ]
            if N < n:
                p = pick_at(c, e, col0 + N)
                for g in range_constexpr(2):
                    put_bf(
                        c["mid"],
                        p * INTER + blk16 * 16 + 8 * h + 4 * g,
                        mids[4 * g : 4 * g + 4],
                    )

    def _run_ug_kp1_with_tail():
        max_items = cdiv(cdiv(min(LOCAL_EXPERTS, S * TOP_K) * UG_T_BF, BLOCKS), WAVES)
        n_full = n_items // WAVES
        rem = n_items - n_full * WAVES
        split_tail = (rem > 0) & (rem <= WAVES // 2)
        kp1_end = split_tail.select(q0 + n_full * WAVES, end)
        qs = [q0 + wave_slot(c) + WAVES * i for i in range(max_items)]
        if qs[0] < kp1_end:
            _, _, _, _, ag0, au0 = ug_bf16_addrs(c, qs[0], n_tiles)
            bf16_pair_prologue(c, ag0, au0, MOE_HIDDEN * 2)
        stage_x_bf16(c)
        for i in range_constexpr(max_items):
            if qs[i] < kp1_end:
                e, col0, n, blk16, ag, au = ug_bf16_addrs(c, qs[i], n_tiles)
                if const_expr(i + 1 < max_items):
                    _, _, _, _, nag, nau = ug_bf16_addrs(
                        c, fx.min(qs[i + 1], last), n_tiles
                    )
                    nxt = (nag, nau)
                    has_nxt = qs[i + 1] < kp1_end
                else:
                    nxt = None
                    has_nxt = None
                acc_g, acc_u = stream_bf16_pair(
                    c,
                    ag,
                    au,
                    MOE_HIDDEN * 2,
                    c["xcol"],
                    lane_token(c, e, col0, n),
                    issued=True,
                    nxt=nxt,
                    has_nxt=has_nxt,
                )
                mids = [
                    silu_mul(fx.Float32(acc_g[k]), fx.Float32(acc_u[k]))
                    for k in range(8)
                ]
                if N < n:
                    p = pick_at(c, e, col0 + N)
                    for g in range_constexpr(2):
                        put_bf(
                            c["mid"],
                            p * INTER + blk16 * 16 + 8 * h + 4 * g,
                            mids[4 * g : 4 * g + 4],
                        )
        if split_tail:
            wait_lds_dma(0)
            lds_barrier()
            if rem <= WAVES // 4:
                _run_kp(n_full * WAVES, 4, stage_x=False)
            else:
                _run_kp(n_full * WAVES, 2, stage_x=False)

    if n_items <= WAVES // 4:
        _run_kp(fx.Int32(0), 4, stage_x=True)
    elif n_items <= WAVES // 2:
        _run_kp(fx.Int32(0), 2, stage_x=True)
    elif n_items <= WAVES // 2 + WAVES // 4:
        _run_kp(fx.Int32(0), 2, stage_x=True)
        lds_barrier()
        _run_kp(fx.Int32(WAVES // 2), 4, stage_x=False)
    else:
        _run_ug_kp1_with_tail()
    wait_lds_dma(0)


@flyc.jit
def stage_mid_bf16(c, e, col0, n):
    """Poll expert tile (e, col0, n)'s bf16 mids from ``k3_mid`` into ``xcol`` (pitch ``UNP_PITCH``)."""
    S, tid, xcol, poll, mid = c["S"], c["tid"], c["xcol"], c["poll"], c["mid"]
    TC = tile_cols(S)
    for c0 in range_constexpr(0, TC, 4):
        m = min(4, TC - c0)
        specs = [
            (
                mid,
                pick_at(c, e, col0 + fx.min(fx.Int32(c0 + dc), n - 1)) * (INTER // 2)
                + tid * 4
                + 2 * j,
                2,
            )
            for dc in range(m)
            for j in range(2)
        ]
        got = poll(specs, batch=2 * m)
        for dc in range_constexpr(m):
            if fx.Int32(c0 + dc) < n:
                ws = [
                    got[2 * dc][0],
                    got[2 * dc][1],
                    got[2 * dc + 1][0],
                    got[2 * dc + 1][1],
                ]
                fx.ptr_store(
                    fx.Vector.from_elements(ws, fx.Int32).bitcast(fx.Float32),
                    xcol + ((c0 + dc) * UNP_PITCH + tid * 4),
                )
    lds_barrier()


@flyc.jit
def stage_dn_bf16(c, n_tiles):
    """BF16-expert zero-idle single-tile dn stage (layers 0 / 61, S <= 16) with dynamic
    intra-CTA K-split for small counts (<=4: KP=4, <=8: KP=2, 9..12: KP=2+4) and sparse
    tail rounds after full 16-item KP=1 rounds (tail 1..4: KP=4, 5..8: KP=2)."""
    S, bid, wave = c["S"], c["bid"], c["wave"]
    ti, sub_, my_cpt = dn_tile_slot(k3_slot(bid), n_tiles)
    tic = fx.min(ti, fx.max(n_tiles - 1, fx.Int32(0)))
    n_dn = (fx.Int32(DN_T - 1) - sub_) // my_cpt + 1
    lds_barrier()  # every wave is done with xcol and its ring

    def _run_dn_kp(item_off, kp_val: int, stage_mid: bool):
        k_chunks = BF_K_CHUNKS // kp_val
        grp = wave // kp_val
        kp = wave % kp_val
        kc_lo = kp * k_chunks
        blk = sub_ + my_cpt * (item_off + grp)
        if (ti < n_tiles) & (blk < DN_T):
            _, _, _, a0, a1 = dn_bf16_addrs(c, tic, blk, n_tiles)
            bf16_pair_prologue(c, a0, a1, INTER * 2, kc_lo)
        if ti < n_tiles:
            e, col0, n = tile_info(c, ti, n_tiles)
            if const_expr(stage_mid):
                stage_mid_bf16(c, e, col0, n)
            col = fx.min(c["lane"] % 16, n - 1)
            acc0 = fx.Vector.filled(ACC, 0.0, fx.Float32)
            acc1 = fx.Vector.filled(ACC, 0.0, fx.Float32)
            if blk < DN_T:
                _, _, _, a0, a1 = dn_bf16_addrs(c, ti, blk, n_tiles)
                acc0, acc1 = stream_bf16_pair(
                    c,
                    a0,
                    a1,
                    INTER * 2,
                    c["xcol"],
                    col,
                    issued=True,
                    kc_lo=kc_lo,
                    n_chunks=k_chunks,
                )
            acc0, acc1 = _bf16_k_reduce(c, acc0, acc1, kp_val)
            if (kp == 0) & (blk < DN_T):
                dn_epilogue(c, [acc0, acc1], e, col0, n, blk)

    def _run_dn_kp1_with_tail():
        max_tiles = min(LOCAL_EXPERTS, S * TOP_K)
        dn_max_items = cdiv(cdiv(DN_T, max(1, BLOCKS // max_tiles)), WAVES)
        n_full = n_dn // WAVES
        rem = n_dn - n_full * WAVES
        split_tail = (rem > 0) & (rem <= WAVES // 2)
        kp1_n = split_tail.select(n_full * WAVES, n_dn)
        blks = [sub_ + my_cpt * (wave_slot(c) + WAVES * i) for i in range(dn_max_items)]
        idxs = [wave_slot(c) + WAVES * i for i in range(dn_max_items)]
        if (ti < n_tiles) & (idxs[0] < kp1_n) & (blks[0] < DN_T):
            _, _, _, a0, a1 = dn_bf16_addrs(c, tic, blks[0], n_tiles)
            bf16_pair_prologue(c, a0, a1, INTER * 2)
        if ti < n_tiles:
            e, col0, n = tile_info(c, ti, n_tiles)
            stage_mid_bf16(c, e, col0, n)
            col = fx.min(c["lane"] % 16, n - 1)
            for i in range_constexpr(dn_max_items):
                if (idxs[i] < kp1_n) & (blks[i] < DN_T):
                    _, _, _, a0, a1 = dn_bf16_addrs(c, ti, blks[i], n_tiles)
                    if const_expr(i + 1 < dn_max_items):
                        _, _, _, na0, na1 = dn_bf16_addrs(
                            c, ti, fx.min(blks[i + 1], fx.Int32(DN_T - 1)), n_tiles
                        )
                        nxt = (na0, na1)
                        has_nxt = (idxs[i + 1] < kp1_n) & (blks[i + 1] < DN_T)
                    else:
                        nxt = None
                        has_nxt = None
                    acc0, acc1 = stream_bf16_pair(
                        c,
                        a0,
                        a1,
                        INTER * 2,
                        c["xcol"],
                        col,
                        issued=True,
                        nxt=nxt,
                        has_nxt=has_nxt,
                    )
                    dn_epilogue(c, [acc0, acc1], e, col0, n, blks[i])
        if split_tail:
            wait_lds_dma(0)
            lds_barrier()
            if rem <= WAVES // 4:
                _run_dn_kp(n_full * WAVES, 4, stage_mid=False)
            else:
                _run_dn_kp(n_full * WAVES, 2, stage_mid=False)

    if n_dn <= WAVES // 4:
        _run_dn_kp(fx.Int32(0), 4, stage_mid=True)
    elif n_dn <= WAVES // 2:
        _run_dn_kp(fx.Int32(0), 2, stage_mid=True)
    elif n_dn <= WAVES // 2 + WAVES // 4:
        _run_dn_kp(fx.Int32(0), 2, stage_mid=True)
        lds_barrier()
        _run_dn_kp(fx.Int32(WAVES // 2), 4, stage_mid=False)
    else:
        _run_dn_kp1_with_tail()
    wait_lds_dma(0)


@flyc.jit
def fin_push_first(c, t, col, vals, act, owner, rs):
    """The fin task's first push form: an active thread stores its columns to the ranks in turn (itself too);
    ``rs``: to the columns' owner only (the reduce-scatter half)."""
    W, rank, put_bf = c["W"], c["rank"], c["put_bf"]
    if act:
        if const_expr(rs):
            ob = c["peer_ffn"][0].value
            for pe in range_constexpr(1, W):
                ob = (owner == pe).select(c["peer_ffn"][pe].value, ob)
            put_bf(preg(ob, 0, "ffn"), (rank * MAX_TOKENS + t) * MOE_HIDDEN + col, vals)
        elif const_expr(K3_SENT & 1):
            for pe in range_constexpr(W):
                c["mb"].put_sent_bf(c["peer_ffn_s"][pe], ((rank * MAX_TOKENS + t) * MOE_HIDDEN + col) // 2, vals)  # fmt: skip
        else:
            for pe in range_constexpr(W):
                put_bf(
                    c["peer_ffn"][pe], (rank * MAX_TOKENS + t) * MOE_HIDDEN + col, vals
                )


def trace_release(c):
    """``release_stores`` in trace builds with SGLANG_AMD_MONO_TRACE_WAITS=1 only (a stamp after it times the wave's
    stores' completion). By default a trace build does not wait (device.TRACE_WAITS): the wait held the 128 unpool
    CTAs ~3.9 us after their pushes, so a traced K1 (whose last GEMV partials come from those CTAs) ran late."""
    if const_expr(c.get("trace_on", False) and TRACE_WAITS):
        release_stores()


@flyc.jit
def stamp_from(c, idx: int, tid0: int):
    """``stamp`` written by thread ``tid0`` instead of thread 0 (trace builds)."""
    if const_expr(not c.get("trace_on", False)):
        return
    layer = c.get("layer")
    if const_expr(layer is None):
        base = c["bid"] * TRACE_SLOTS
    else:
        base = (layer % TRACE_LAYERS) * (BLOCKS * TRACE_SLOTS) + c["bid"] * TRACE_SLOTS
    if c["tid"] == tid0:
        now = clock()
        addr = c["trace"].value + fx.Int64((base + idx) * 8)
        ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr)).result
        llvm.StoreOp(as_ir_value(now), ptr, alignment=8)


@flyc.jit
def fin_push_all(c, t, part, vals, act, NV: int, AR_COLS: int):
    """The fin task's partial (``vals``: this thread's NV columns, when ``act``) to every rank's ``ffn`` region
    from every wave (``device.PUSH_SET`` "fin"): staged in LDS (``xcol``: free between the dn items and the
    unpool), then threads TPD p .. TPD (p + 1) store to rank p, four columns (16 B) a lane. The polls that
    follow wait behind AR_COLS / 4 / TPD stores a wave, not W."""
    W, xcol = c["W"], c["xcol"]
    # the ring build's waves end their dn items one by one, each reading the tile's mids staged in ``xcol``:
    # every wave is past them before the values go there
    lds_barrier()
    if act:
        for e in range_constexpr(NV):
            fx.ptr_store(vals[e], xcol + (NV * c["tid"] + e))
    lds_barrier()
    dest, td, TPD = wave_rank(c, W)
    if const_expr(K3_SENT & 1):
        # sentinel words: eight columns (four words, 16 B) a store
        region = preg(rank_base([r.value for r in c["peer_ffn_s"]], dest), 0, "ffn_s")
        n_items = AR_COLS // 8
        for qq in range_constexpr(cdiv(n_items, TPD)):
            kk = td + qq * TPD
            if kk < n_items:
                fv = cat([fx.ptr_load(xcol + 8 * kk, result_type=_v(4)), fx.ptr_load(xcol + 8 * kk + 4, result_type=_v(4))])  # fmt: skip
                c["mb"].put_sent_bf(region, ((c["rank"] * MAX_TOKENS + t) * MOE_HIDDEN + part * AR_COLS) // 2 + 4 * kk, [fx.Float32(fv[e]) for e in range(8)])  # fmt: skip
    else:
        region = preg(rank_base([r.value for r in c["peer_ffn"]], dest), 0, "ffn")
        n_items = AR_COLS // 4
        for qq in range_constexpr(cdiv(n_items, TPD)):
            kk = td + qq * TPD
            if kk < n_items:
                fv = fx.ptr_load(xcol + 4 * kk, result_type=_v(4))
                c["put_bf"](region, (c["rank"] * MAX_TOKENS + t) * MOE_HIDDEN + part * AR_COLS + 4 * kk, [fx.Float32(fv[e]) for e in range(4)])  # fmt: skip
    # (trace builds) thread 0 (rank 0's pusher): its stores issued (23), then performed (24)
    stamp(c, 23)
    trace_release(c)
    stamp(c, 24)
    lds_barrier()  # ``xcol`` is the unpool's next (a fin CTA of a whole-row unpool build)


@flyc.jit
def fin_push_idle(c, t, part, vals, act, NV: int, AR_COLS: int):
    """The fin task's partial (``vals``: an active thread's NV columns) to every rank's ``ffn`` region from
    idle waves of the CTA (``FIN_IDLE``): staged in LDS (``xcol``, as ``fin_push_all``), then the wave after the
    active ones stores every item (four columns, 16 B a lane and store) to rank 0, the next wave to rank 1, ..
    (itself too). The active waves issue no cross-GPU store, so their polls of the ranks' partials wait behind
    none; a pushing wave stores to one rank (stores to several ranks in turn leave a wave slowly)."""
    W, xcol, tid, lane, wave = c["W"], c["xcol"], c["tid"], c["lane"], c["wave"]
    n_act = AR_COLS // NV
    WA = n_act // WAVE  # the active waves; the W after them push
    assert NV == 4 and n_act % WAVE == 0 and WA + W <= WAVES, (NV, AR_COLS, W)
    lds_barrier()  # (every wave is past the dn items' reads of ``xcol``)
    if act:
        for e in range_constexpr(NV):
            fx.ptr_store(vals[e], xcol + (NV * tid + e))
    lds_barrier()
    if (wave >= WA) & (wave < WA + W):
        dest = uniform(fx.min(wave - WA, W - 1))
        if const_expr(K3_SENT & 1):
            # sentinel words: eight columns (four words, 16 B) a store, half the stores
            assert WA % 2 == 0, WA
            fvs = [
                cat([fx.ptr_load(xcol + 8 * (lane + WAVE * q), result_type=_v(4)), fx.ptr_load(xcol + 8 * (lane + WAVE * q) + 4, result_type=_v(4))])  # fmt: skip
                for q in range(WA // 2)
            ]
            region = preg(rank_base([r.value for r in c["peer_ffn_s"]], dest), 0, "ffn_s")
            for q in range_constexpr(WA // 2):
                c["mb"].put_sent_bf(region, ((c["rank"] * MAX_TOKENS + t) * MOE_HIDDEN + part * AR_COLS) // 2 + 4 * (lane + WAVE * q), [fx.Float32(fvs[q][e]) for e in range(8)])  # fmt: skip
        else:
            fvs = [
                fx.ptr_load(xcol + 4 * (lane + WAVE * q), result_type=_v(4))
                for q in range(WA)
            ]
            region = preg(rank_base([r.value for r in c["peer_ffn"]], dest), 0, "ffn")
            for q in range_constexpr(WA):
                c["put_bf"](region, (c["rank"] * MAX_TOKENS + t) * MOE_HIDDEN + part * AR_COLS + 4 * (lane + WAVE * q), [fx.Float32(fvs[q][e]) for e in range(4)])  # fmt: skip
        # (trace builds) lane 0 of the first pushing wave: its stores issued (23), then performed (24)
        stamp_from(c, 23, WA * WAVE)
        trace_release(c)
        stamp_from(c, 24, WA * WAVE)


def fin_held(c, t):
    """Token t's eight picks as local experts, or -1 (another rank's): the table ``stage_plan`` left behind
    ``cnt_of``'s counts, from the picks it built the items of."""
    return [
        fx.ptr_load(c["cnt_of"] + (LOCAL_EXPERTS + t * TOP_K + sl))
        for sl in range(TOP_K)
    ]


def fin_score_specs(c, t):
    """Token t's eight scores as poll specs: K2's tagged ones (``k2_idx``, behind the picks: this launch's or not
    there yet, two pairs a load) when the plan took the tagged picks; none for a standalone K3, whose plain scores
    the host wrote."""
    if c.get("plan_idx") is None:
        return []
    return [
        (c["plan_idx"], MAX_PICKS + t * TOP_K + 2 * j, 2) for j in range(TOP_K // 2)
    ]


@flyc.jit
def stage_fin(c, t, part):
    """fin task (token t, part): the part's columns of the token's slots (two or
    four elements a thread), the finalize (v = bf16(y pen_w), each slot's sum of
    squares over its whole row summed from the dn items' publishes in ``k3_ss``,
    score / rms weighted sum in slot order), pushed as bf16 pairs to every rank's ``ffn``
    region, then the same columns of every rank's partial summed in rank order ->
    ``k3_fbuf`` (plain bf16) and the (token, part) flag. A token none of whose
    picks this rank holds pushes zeros and polls nothing."""
    W, tid, lane, wave, red = c["W"], c["tid"], c["lane"], c["wave"], c["red"]
    put, put_bf, poll = c["put"], c["put_bf"], c["poll"]
    y_mb, ss_mb, fbuf, own_ffn = c["y"], c["ss"], c["fbuf"], c["own_ffn"]
    pfb = pfb_on(c["S"], c["bases"], c.get("fp8_unpool", False))  # (read before the dynamic ifs)
    fbufp = c["fbufp"] if pfb else None
    a = c["args"]
    rank = c["rank"]
    AP = c["ar_parts"]
    AR_COLS = MOE_HIDDEN // AP
    PPT = fin_ppt(AP)  # column pairs a thread
    NV = 2 * PPT
    WA = AR_COLS // (NV * WAVE)
    act = NV * tid < AR_COLS
    col = part * AR_COLS + NV * fx.min(
        tid, AR_COLS // NV - 1
    )  # an idle thread loads the last columns
    # The token's slots this rank holds come from the plan (``fin_held``), which took K2's tagged picks ahead of the
    # routing's plain stores and its flag. A rank none of the step's picks reached has no expert item and runs
    # this task at once: a plain read of the picks here could still return the previous layer's, a slot it then
    # waits for and no item writes.
    es = fin_held(c, t)
    # the scores ride with the poll of the dn items' rows below (a rank without a pick needs none)
    sc_specs = fin_score_specs(c, t)
    sc_plain = []
    if const_expr(len(sc_specs) == 0):
        sc_plain = [
            fx.Float32(bo.buffer_load(rsrc(a["scores"]), t * TOP_K + sl, vec_width=1, dtype=T.f32, cache_modifier=0 if c.get("entry_plain") else CM_DEV))
            for sl in range(TOP_K)
        ]  # fmt: skip
    # the first slot this rank holds (a slot it does not hold polls that one's row)
    fb = fx.Int32(-1)
    for sl in range_constexpr(TOP_K):
        fb = ((fb < 0) & (es[sl] >= 0)).select(fx.Int32(sl), fb)
    a0 = fx.Float32(0.0)
    a1 = fx.Float32(0.0)
    a2 = fx.Float32(0.0)
    a3 = fx.Float32(0.0)
    # the slot this wave sums the squares of (a slot this rank does not hold, or a
    # wave past TOP_K: a held one's, taken as 0)
    psl = fx.Int32(fb)
    held_w = fx.Int32(0) == fx.Int32(1)
    for s_ in range_constexpr(TOP_K):
        hit = (wave == s_) & (es[s_] >= 0)
        psl = hit.select(fx.Int32(s_), psl)
        held_w = held_w | hit
    SSL = DN_T // WAVE  # ss publishes a lane
    if fb >= 0:
        if const_expr(c["S"] <= 2):
            # S <= 2 (bs1/bs2): 2-phase wave-uniform poll. Only the 1-3 held_w waves poll
            # ss_mb (2 specs) while dn writes; then only WA active waves poll y_mb + sc_specs.
            if held_w:
                got_ss = poll(
                    [
                        (ss_mb, (t * TOP_K + psl) * DN_T + SSL * lane + 2 * k, 2)
                        for k in range(SSL // 2)
                    ],
                    batch=SSL // 2,
                )
                tot = fx.Float32(0.0)
                for k in range_constexpr(SSL // 2):
                    for h in range_constexpr(2):
                        tot = tot + got_ss[k][h].bitcast(fx.Float32)
                tot = butterfly(tot, WAVE_OFFSETS)
                if lane == 0:
                    rinv = fx.Float32(1.0) / fmath.sqrt(
                        tot / float(MOE_HIDDEN) + POST_EPS
                    )
                    fx.ptr_store(rinv, red + (TOP_K * WAVES + wave))
            else:
                if (wave < TOP_K) & (lane == 0):
                    fx.ptr_store(fx.Float32(0.0), red + (TOP_K * WAVES + wave))
            lds_barrier()
            if wave < WA:
                if const_expr(PPT == 1):
                    pw_words = [fx.Int32(fx.ptr_load(c["pw"] + col // 2))]
                else:
                    pwv = fx.Vector(
                        fx.ptr_load(c["pw"] + col // 2, result_type=_v(PPT, fx.Int32))
                    )
                    pw_words = [pwv[q] for q in range(PPT)]
                pw = [bf2_f32(w)[h] for w in pw_words for h in range(2)]
                got = poll(
                    [
                        (
                            y_mb,
                            (t * TOP_K + (es[sl] >= 0).select(fx.Int32(sl), fb))
                            * (MOE_HIDDEN // 2)
                            + col // 2,
                            PPT,
                        )
                        for sl in range(TOP_K)
                    ]
                    + sc_specs,
                    batch=TOP_K + len(sc_specs),
                )
                stamp(
                    c, 15
                )  # the token's y rows and their sums of squares arrived (fin CTAs)
                if const_expr(len(sc_specs) == 0):
                    wsc = sc_plain
                else:
                    wsc = [
                        fx.Int32(got[TOP_K + sl // 2][sl % 2]).bitcast(fx.Float32)
                        for sl in range(TOP_K)
                    ]
                for sl in range_constexpr(TOP_K):
                    held = es[sl] >= 0
                    sc = wsc[sl] * fx.ptr_load(red + (TOP_K * WAVES + sl))
                    lo0, hi0 = bf2_f32(got[sl][0])
                    a0 = a0 + sc * held.select(bf16_round(lo0 * pw[0]), fx.Float32(0.0))
                    a1 = a1 + sc * held.select(bf16_round(hi0 * pw[1]), fx.Float32(0.0))
                    if const_expr(NV == 4):
                        lo1, hi1 = bf2_f32(got[sl][1])
                        a2 = a2 + sc * held.select(
                            bf16_round(lo1 * pw[2]), fx.Float32(0.0)
                        )
                        a3 = a3 + sc * held.select(
                            bf16_round(hi1 * pw[3]), fx.Float32(0.0)
                        )
        elif const_expr(WA < TOP_K):
            # 2 < S <= 4 (WA == 4 < TOP_K): 1-phase wave-guarded poll so waves 0..WA-1
            # fetch y_mb + ss_mb + sc_specs in one round trip, waves WA..TOP_K-1 poll
            # only ss_mb if held_w, and idle waves >= TOP_K issue zero GL2 polls.
            v_y = fx.Vector.filled(TOP_K * PPT, 0, fx.Int32)
            v_sc = fx.Vector.filled(TOP_K, 0.0, fx.Float32)
            if wave < WA:
                got = poll(
                    [
                        (
                            y_mb,
                            (t * TOP_K + (es[sl] >= 0).select(fx.Int32(sl), fb))
                            * (MOE_HIDDEN // 2)
                            + col // 2,
                            PPT,
                        )
                        for sl in range(TOP_K)
                    ]
                    + [
                        (ss_mb, (t * TOP_K + psl) * DN_T + SSL * lane + 2 * k, 2)
                        for k in range(SSL // 2)
                    ]
                    + sc_specs,
                    batch=TOP_K + SSL // 2 + len(sc_specs),
                )
                stamp(
                    c, 15
                )  # the token's y rows and their sums of squares arrived (fin CTAs)
                v_y = fx.Vector.from_elements(
                    [fx.Int32(got[sl][q]) for sl in range(TOP_K) for q in range(PPT)],
                    fx.Int32,
                )
                if const_expr(len(sc_specs) == 0):
                    v_sc = fx.Vector.from_elements(sc_plain, fx.Float32)
                else:
                    v_sc = fx.Vector.from_elements(
                        [
                            fx.Int32(got[TOP_K + SSL // 2 + sl // 2][sl % 2]).bitcast(
                                fx.Float32
                            )
                            for sl in range(TOP_K)
                        ],
                        fx.Float32,
                    )
                tot = fx.Float32(0.0)
                for k in range_constexpr(SSL // 2):
                    for h in range_constexpr(2):
                        tot = tot + got[TOP_K + k][h].bitcast(fx.Float32)
                tot = held_w.select(tot, fx.Float32(0.0))
                tot = butterfly(tot, WAVE_OFFSETS)
                if lane == 0:
                    rinv = fx.Float32(1.0) / fmath.sqrt(
                        tot / float(MOE_HIDDEN) + POST_EPS
                    )
                    fx.ptr_store(rinv, red + (TOP_K * WAVES + wave))
            elif wave < TOP_K:
                if held_w:
                    got_ss = poll(
                        [
                            (ss_mb, (t * TOP_K + psl) * DN_T + SSL * lane + 2 * k, 2)
                            for k in range(SSL // 2)
                        ],
                        batch=SSL // 2,
                    )
                    tot = fx.Float32(0.0)
                    for k in range_constexpr(SSL // 2):
                        for h in range_constexpr(2):
                            tot = tot + got_ss[k][h].bitcast(fx.Float32)
                    tot = butterfly(tot, WAVE_OFFSETS)
                    if lane == 0:
                        rinv = fx.Float32(1.0) / fmath.sqrt(
                            tot / float(MOE_HIDDEN) + POST_EPS
                        )
                        fx.ptr_store(rinv, red + (TOP_K * WAVES + wave))
                else:
                    if lane == 0:
                        fx.ptr_store(fx.Float32(0.0), red + (TOP_K * WAVES + wave))
            lds_barrier()
            if wave < WA:
                if const_expr(PPT == 1):
                    pw_words = [fx.Int32(fx.ptr_load(c["pw"] + col // 2))]
                else:
                    pwv = fx.Vector(
                        fx.ptr_load(c["pw"] + col // 2, result_type=_v(PPT, fx.Int32))
                    )
                    pw_words = [pwv[q] for q in range(PPT)]
                pw = [bf2_f32(w)[h] for w in pw_words for h in range(2)]
                for sl in range_constexpr(TOP_K):
                    held = es[sl] >= 0
                    sc = fx.Float32(v_sc[sl]) * fx.ptr_load(red + (TOP_K * WAVES + sl))
                    lo0, hi0 = bf2_f32(fx.Int32(v_y[sl * PPT]))
                    a0 = a0 + sc * held.select(bf16_round(lo0 * pw[0]), fx.Float32(0.0))
                    a1 = a1 + sc * held.select(bf16_round(hi0 * pw[1]), fx.Float32(0.0))
                    if const_expr(NV == 4):
                        lo1, hi1 = bf2_f32(fx.Int32(v_y[sl * PPT + 1]))
                        a2 = a2 + sc * held.select(
                            bf16_round(lo1 * pw[2]), fx.Float32(0.0)
                        )
                        a3 = a3 + sc * held.select(
                            bf16_round(hi1 * pw[3]), fx.Float32(0.0)
                        )
        elif const_expr(K3_FINQ and WA == TOP_K):
            # S >= 8, K3_FINQ: the S >= 8 form below with the poll on the WA active waves only (the idle waves wait
            # at the barrier); the values cross it in vectors and are scaled after it (the same products)
            if const_expr(PPT == 1):
                pw_words = [fx.Int32(fx.ptr_load(c["pw"] + col // 2))]
            else:
                pwv = fx.Vector(
                    fx.ptr_load(c["pw"] + col // 2, result_type=_v(PPT, fx.Int32))
                )
                pw_words = [pwv[q] for q in range(PPT)]
            pw = [bf2_f32(w)[h] for w in pw_words for h in range(2)]
            v_y = fx.Vector.filled(TOP_K * PPT, 0, fx.Int32)
            v_sc = fx.Vector.filled(TOP_K, 0.0, fx.Float32)
            if wave < WA:
                got = poll(
                    [
                        (
                            y_mb,
                            (t * TOP_K + (es[sl] >= 0).select(fx.Int32(sl), fb))
                            * (MOE_HIDDEN // 2)
                            + col // 2,
                            PPT,
                        )
                        for sl in range(TOP_K)
                    ]
                    + [
                        (ss_mb, (t * TOP_K + psl) * DN_T + SSL * lane + 2 * k, 2)
                        for k in range(SSL // 2)
                    ]
                    + sc_specs,
                    batch=TOP_K + SSL // 2 + len(sc_specs),
                )
                stamp(c, 15)  # the token's y rows and their sums of squares arrived (fin CTAs)
                wstamp(c, 1)  # (trace builds, the per-wave CTAs) this wave's poll returned (over the ug mark 1)
                v_y = fx.Vector.from_elements(
                    [fx.Int32(got[sl][q]) for sl in range(TOP_K) for q in range(PPT)],
                    fx.Int32,
                )
                if const_expr(len(sc_specs) == 0):
                    v_sc = fx.Vector.from_elements(sc_plain, fx.Float32)
                else:
                    v_sc = fx.Vector.from_elements(
                        [
                            fx.Int32(got[TOP_K + SSL // 2 + sl // 2][sl % 2]).bitcast(
                                fx.Float32
                            )
                            for sl in range(TOP_K)
                        ],
                        fx.Float32,
                    )
                tot = fx.Float32(0.0)
                for k in range_constexpr(SSL // 2):
                    for h in range_constexpr(2):
                        tot = tot + got[TOP_K + k][h].bitcast(fx.Float32)
                tot = held_w.select(tot, fx.Float32(0.0))
                tot = butterfly(tot, WAVE_OFFSETS)
                if lane == 0:
                    rinv = fx.Float32(1.0) / fmath.sqrt(
                        tot / float(MOE_HIDDEN) + POST_EPS
                    )
                    fx.ptr_store(rinv, red + (TOP_K * WAVES + wave))
            lds_barrier()
            stamp(c, 27)  # (trace builds) every wave's poll returned (fin CTAs)
            if wave < WA:
                for sl in range_constexpr(TOP_K):
                    held = es[sl] >= 0
                    sc = fx.Float32(v_sc[sl]) * fx.ptr_load(red + (TOP_K * WAVES + sl))
                    for q in range_constexpr(PPT):
                        lo, hi = bf2_f32(fx.Int32(v_y[sl * PPT + q]))
                        x0 = held.select(bf16_round(lo * pw[2 * q]), fx.Float32(0.0))
                        x1 = held.select(bf16_round(hi * pw[2 * q + 1]), fx.Float32(0.0))
                        if const_expr(q == 0):
                            a0 = a0 + sc * x0
                            a1 = a1 + sc * x1
                        else:
                            a2 = a2 + sc * x0
                            a3 = a3 + sc * x1
        else:
            # S >= 8 (WA >= TOP_K): un-branched 1-phase poll with pre-barrier bf16_round
            # (overlaps pen_w scaling with rinv reduction and barrier).
            if const_expr(PPT == 1):
                pw_words = [fx.Int32(fx.ptr_load(c["pw"] + col // 2))]
            else:
                pwv = fx.Vector(
                    fx.ptr_load(c["pw"] + col // 2, result_type=_v(PPT, fx.Int32))
                )
                pw_words = [pwv[q] for q in range(PPT)]
            pw = [bf2_f32(w)[h] for w in pw_words for h in range(2)]
            got = poll(
                [
                    (
                        y_mb,
                        (t * TOP_K + (es[sl] >= 0).select(fx.Int32(sl), fb))
                        * (MOE_HIDDEN // 2)
                        + col // 2,
                        PPT,
                    )
                    for sl in range(TOP_K)
                ]
                + [
                    (ss_mb, (t * TOP_K + psl) * DN_T + SSL * lane + 2 * k, 2)
                    for k in range(SSL // 2)
                ]
                + sc_specs,
                batch=TOP_K + SSL // 2 + len(sc_specs),
            )
            stamp(
                c, 15
            )  # the token's y rows and their sums of squares arrived (fin CTAs)
            wstamp(c, 1)  # (trace builds, the per-wave CTAs) this wave's poll returned (over the ug mark 1)
            if const_expr(len(sc_specs) == 0):
                wsc = sc_plain
            else:
                wsc = [
                    fx.Int32(got[TOP_K + SSL // 2 + sl // 2][sl % 2]).bitcast(
                        fx.Float32
                    )
                    for sl in range(TOP_K)
                ]
            vs = []
            for sl in range_constexpr(TOP_K):
                held = es[sl] >= 0
                v = []
                for q in range_constexpr(PPT):
                    lo, hi = bf2_f32(got[sl][q])
                    v.append(held.select(bf16_round(lo * pw[2 * q]), fx.Float32(0.0)))
                    v.append(
                        held.select(bf16_round(hi * pw[2 * q + 1]), fx.Float32(0.0))
                    )
                vs.append(v)
            tot = fx.Float32(0.0)
            for k in range_constexpr(SSL // 2):
                for h in range_constexpr(2):
                    tot = tot + got[TOP_K + k][h].bitcast(fx.Float32)
            tot = held_w.select(tot, fx.Float32(0.0))
            tot = butterfly(tot, WAVE_OFFSETS)
            if lane == 0:
                rinv = fx.Float32(1.0) / fmath.sqrt(tot / float(MOE_HIDDEN) + POST_EPS)
                fx.ptr_store(rinv, red + (TOP_K * WAVES + wave))
            lds_barrier()
            stamp(c, 27)  # (trace builds) every wave's poll returned (fin CTAs)
            for sl in range_constexpr(TOP_K):
                sc = wsc[sl] * fx.ptr_load(red + (TOP_K * WAVES + sl))
                a0 = a0 + sc * vs[sl][0]
                a1 = a1 + sc * vs[sl][1]
                if const_expr(NV == 4):
                    a2 = a2 + sc * vs[sl][2]
                    a3 = a3 + sc * vs[sl][3]
    if const_expr(K3_UP3G):
        if tid == 0:
            ip = t * AP + part
            if (ip >= 0) & (ip < MAX_TOKENS * AR_PARTS_MAX):
                put(c["pflag"], ip, fx.Int32(1))
            else:
                up3g_rec(c, 3, c["pflag"].value + fx.Int64(ip) * 8, fx.Int32(-1))
    elif const_expr(PF_UNP or K3_UP3):
        if tid == 0:
            put(
                c["pflag"], t * AP + part, fx.Int32(1)
            )  # this token's y rows are in (a timing hint, no data)
    vals = [a0, a1] if NV == 2 else [a0, a1, a2, a3]
    rs = RSAG and W > 1
    owner = col // (
        MOE_HIDDEN // W
    )  # the rank owning these columns (whole waves share one; used with rs)
    mine = owner == rank
    idle = (
        FIN_IDLE
        and W > 1
        and not rs
        and NV == 4
        and (AR_COLS // NV) // WAVE + W <= WAVES
    )
    for r in range_constexpr(K3_PUBXP):  # (a repeat: the same words as tokens past the step's, unread)
        if const_expr(idle):
            fin_push_idle(c, t + r * c["S"], part, vals, act, NV, AR_COLS)
        elif const_expr("fin" in PUSH_SET and W > 1 and not rs):
            fin_push_all(c, t + r * c["S"], part, vals, act, NV, AR_COLS)
        else:
            fin_push_first(c, t + r * c["S"], col, vals, act, owner, rs)
    stamp(c, 16)  # this rank's partial pushed (fin CTAs)
    fin_late = K3_FIN_LATE and not rs
    if const_expr(fin_late):
        fsp = [(c["own_ffn_s"], ((src * MAX_TOKENS + t) * MOE_HIDDEN + col) // 2, PPT) for src in range(W)]
    if act:
        # the ranks' partials of the same columns, summed in rank order, one rounding
        words = []
        if const_expr(rs):
            for q in range_constexpr(PPT):

                def pair_at(src, q=q):
                    return ((src * MAX_TOKENS + t) * MOE_HIDDEN + col) // 2 + q

                # the owner sums the partials; every other rank polls the owner's result (W copies of one spec)
                fq = (t * MOE_HIDDEN + col) // 2 + q
                reg = preg(mine.select(own_ffn.value, c["own_fred"].value), 0, "ffn")
                ws = poll([(reg, mine.select(pair_at(src), fq), 1) for src in range(W)])
                lo, hi = bf2_f32(ws[0][0])
                f0, f1 = lo, hi
                for src in range_constexpr(1, W):
                    l2, h2 = bf2_f32(ws[src][0])
                    lo = lo + l2
                    hi = hi + h2
                lo = mine.select(lo, f0)
                hi = mine.select(hi, f1)
                words.append(bf16_pair(lo, hi).bitcast(fx.Int32))
        else:
            # poll all PPT pairs per peer in one round-trip (16 B CM_SYS load when PPT == 2)
            if const_expr(K3_SENT & 1 and fin_late):
                # (K3_FIN_LATE) re-armed after the fin flag, with a release of their own
                ws = site_mb(c, K3_FIN_GAP).poll_sent_words(fsp, rearm=False)
            elif const_expr(K3_SENT & 1):
                # (re-armed here; the release before the fin flag below orders the re-arms ahead of it)
                ws = site_mb(c, K3_FIN_GAP).poll_sent_words([(c["own_ffn_s"], ((src * MAX_TOKENS + t) * MOE_HIDDEN + col) // 2, PPT) for src in range(W)])  # fmt: skip
            else:
                ws = poll(
                    [
                        (own_ffn, ((src * MAX_TOKENS + t) * MOE_HIDDEN + col) // 2, PPT)
                        for src in range(W)
                    ],
                    batch=W,
                )
            for q in range_constexpr(PPT):
                lo, hi = bf2_f32(ws[0][q])
                for src in range_constexpr(1, W):
                    l2, h2 = bf2_f32(ws[src][q])
                    lo = lo + l2
                    hi = hi + h2
                words.append(bf16_pair(lo, hi).bitcast(fx.Int32))
        if const_expr(rs):
            if mine:
                # the reduced pairs to every rank's ``fred`` (the all-gather half)
                for pe in range_constexpr(W):
                    c["put_words"](
                        c["peer_fred"][pe], (t * MOE_HIDDEN + col) // 2, words
                    )
        r_f = rsrc(c["fbs"].value if K3_FSYM else fbuf.value)
        cm_f = CM_SYS if K3_FSYM else CM_DEV
        for rep in range_constexpr(K3_FREP):
            if const_expr(PPT == 1):
                bo.buffer_store(
                    words[0], r_f, rep * FBUF_REP_W + (t * MOE_HIDDEN + col) // 2, cache_modifier=cm_f
                )
            else:
                bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), r_f, rep * FBUF_REP_W + (t * MOE_HIDDEN + col) // 2, cache_modifier=cm_f)  # fmt: skip
        if const_expr(pfb):
            # (PFB) the same words in PIPE's copy order, [K slice][quarter][token][64]
            kw, kk = col // (MOE_HIDDEN // WAVES), col % (MOE_HIDDEN // WAVES)
            pix = ((kw * 4 + kk // 64) * 8 + t) * 64 + kk % 64
            r_p = rsrc(fbufp.value)
            if const_expr(PPT == 1):
                bo.buffer_store(words[0], r_p, pix // 2, cache_modifier=cm_f)
            else:
                bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), r_p, pix // 2, cache_modifier=cm_f)  # fmt: skip
    stamp(c, 17)  # every rank's partials arrived and summed (fin CTAs)
    if const_expr(idle):
        # only the active waves stored the result; a pushing wave does not wait for its cross-GPU stores here
        if wave < (AR_COLS // NV) // WAVE:
            release_stores()
    else:
        release_stores()
    lds_barrier()
    if tid == 0:
        put(c["fflag"], t * AP + part, fx.Int32(1))
    if const_expr(fin_late):
        # (K3_FIN_LATE) the sentinel words' re-arms (SYS scope) behind the flag, not ahead of the fbuf stores in the
        # release above; their own release orders them ahead of every rank's next push (this CTA's next stage waits
        # for nothing in this layer's chain meanwhile)
        if act:
            c["mb"].rearm_sent_words(fsp)
        release_stores()


@flyc.jit
def stage_fin_yd(c, t, part, dd=None):
    """``K3_YD``'s fin task (token t, part) at 8 rows (``WA == TOP_K``: wave w < TOP_K takes slot w's sum of squares).
    The active waves poll the token's eight y rows (this part's columns) from this rank's ``yd_s`` (sentinel words
    every rank's dn pushed; one reader a word, re-armed) and their slot's sums of squares from ``ssd`` (tagged pairs:
    every part's wave of the slot reads them), wave TOP_K the
    token's scores and picks (K2's tagged words) into ``red``. Past the barrier each active thread rebuilds every
    rank's partial: ``stage_fin``'s slot-order terms (v = bf16(y pen_w), score x rinv) of the slots that rank's
    experts took (owner = expert // LOCAL_EXPERTS), zero for the others; each rounded to bf16 (the partial's push),
    then summed in rank order with one rounding: the all-reduce's ``k3_fbuf`` words, without a partial exchange.
    ``dd`` (K3_DRF): this copy's die: copy dd of the flags and the result; the y words are not re-armed here
    (``stage_fin_rearm``), and only the die-0 copy raises the token's y-rows hint."""
    W, tid, lane, wave, red = c["W"], c["tid"], c["lane"], c["wave"], c["red"]
    drf = dd is not None
    AP = c["ar_parts"]
    AR_COLS = MOE_HIDDEN // AP
    PPT = fin_ppt(AP)  # column pairs a thread
    NV = 2 * PPT
    WA = AR_COLS // (NV * WAVE)
    assert WA == TOP_K and WA < WAVES, (WA, c["S"])
    tagged = c.get("plan_idx") is not None  # (a merged launch: K2's tagged picks / scores; else the host's plain ones)
    plain = c.get("entry_plain")
    act = wave < WA
    col = part * AR_COLS + NV * fx.min(tid, AR_COLS // NV - 1)
    pp0 = yd_pick(c, t * TOP_K)  # the token's first pick in this layer's half
    SSL = DN_T // WAVE  # ss publishes a lane
    if const_expr(PPT == 1):
        pw_words = [fx.Int32(fx.ptr_load(c["pw"] + col // 2))]
    else:
        pwv = fx.Vector(fx.ptr_load(c["pw"] + col // 2, result_type=_v(PPT, fx.Int32)))
        pw_words = [pwv[q] for q in range(PPT)]
    pw = [bf2_f32(w)[h] for w in pw_words for h in range(2)]
    v_y = fx.Vector.filled(TOP_K * PPT, 0, fx.Int32)
    if act:
        # (the slot's sums of squares: tagged pairs every fin part reads, their loads issued first; no Mailbox or
        # spec locals in this traced branch)
        first = site_mb(c, K3_FIN_GAP).poll_issue(yd_ss_specs(c, pp0 + wave, lane))
        got = site_mb(c, K3_FIN_GAP).poll_sent_words(
            [(c["own_yd_s"], (pp0 + sl) * (MOE_HIDDEN // 2) + col // 2, PPT) for sl in range(TOP_K)], rearm=not drf
        )
        gss = site_mb(c, K3_FIN_GAP).poll_wait(yd_ss_specs(c, pp0 + wave, lane), first)
        stamp(c, 15)  # the token's y rows and their sums of squares arrived (fin CTAs)
        v_y = fx.Vector.from_elements([fx.Int32(got[sl][q]) for sl in range(TOP_K) for q in range(PPT)], fx.Int32)
        tot = fx.Float32(0.0)
        for k in range_constexpr(SSL // 2):
            for h in range_constexpr(2):
                tot = tot + fx.Int32(gss[k][h]).bitcast(fx.Float32)
        tot = butterfly(tot, WAVE_OFFSETS)
        if lane == 0:
            rinv = fx.Float32(1.0) / fmath.sqrt(tot / float(MOE_HIDDEN) + POST_EPS)
            fx.ptr_store(rinv, red + (TOP_K * WAVES + wave))
    elif wave == WA:
        if const_expr(tagged):
            g = c["poll"](
                fin_score_specs(c, t) + [(c["plan_idx"], t * TOP_K + 2 * j, 2) for j in range(TOP_K // 2)],
                batch=TOP_K,
            )
            scw = [fx.Int32(g[sl // 2][sl % 2]) for sl in range(TOP_K)]
            ids = [fx.Int32(g[TOP_K // 2 + sl // 2][sl % 2]) for sl in range(TOP_K)]
        else:
            cm = 0 if plain else CM_DEV
            scw = [fx.Int32(bo.buffer_load(rsrc(c["args"]["scores"]), t * TOP_K + sl, vec_width=1, dtype=T.i32, cache_modifier=cm)) for sl in range(TOP_K)]  # fmt: skip
            ids = [fx.Int32(bo.buffer_load(rsrc(c["args"]["ids"]), t * TOP_K + sl, vec_width=1, dtype=T.i32, cache_modifier=cm)) for sl in range(TOP_K)]  # fmt: skip
        if lane == 0:
            for sl in range_constexpr(TOP_K):
                fx.ptr_store(scw[sl].bitcast(fx.Float32), red + (FINM_SC + sl))
                fx.ptr_store((ids[sl] // LOCAL_EXPERTS).bitcast(fx.Float32), red + (FINM_SC + TOP_K + sl))
    lds_barrier()
    stamp(c, 27)  # (trace builds) every wave's poll returned (fin CTAs)
    if const_expr(K3_UP3G):
        if tid == 0:
            ip = t * AP + part
            if (ip >= 0) & (ip < MAX_TOKENS * AR_PARTS_MAX):
                c["put"](c["pflag"], ip, fx.Int32(1))
            else:
                up3g_rec(c, 3, c["pflag"].value + fx.Int64(ip) * 8, fx.Int32(-1))
    elif const_expr(drf and K3_UP3):
        if (tid == 0) & (dd == 0):
            c["put"](c["pflag"], t * AP + part, fx.Int32(1))  # this token's y rows are in (a timing hint, no data)
    elif const_expr(PF_UNP or K3_UP3):
        if tid == 0:
            c["put"](c["pflag"], t * AP + part, fx.Int32(1))  # this token's y rows are in (a timing hint, no data)
    if act:
        xs, scs, owns = [], [], []
        for sl in range_constexpr(TOP_K):
            scs.append(fx.ptr_load(red + (FINM_SC + sl)) * fx.ptr_load(red + (TOP_K * WAVES + sl)))
            owns.append(fx.ptr_load(red + (FINM_SC + TOP_K + sl)).bitcast(fx.Int32))
            v = []
            for q in range_constexpr(PPT):
                lo, hi = bf2_f32(fx.Int32(v_y[sl * PPT + q]))
                v.append(bf16_round(lo * pw[2 * q]))
                v.append(bf16_round(hi * pw[2 * q + 1]))
            xs.append(v)
        parts = []
        for src in range_constexpr(W):
            acc = [fx.Float32(0.0) for _ in range(NV)]
            for sl in range_constexpr(TOP_K):
                mine = owns[sl] == fx.Int32(src)
                for e in range_constexpr(NV):
                    acc[e] = acc[e] + scs[sl] * mine.select(xs[sl][e], fx.Float32(0.0))
            parts.append([bf16_round(v) for v in acc])
        stamp(c, 16)  # (trace builds) every rank's partial rebuilt (fin CTAs)
        words = []
        for q in range_constexpr(PPT):
            lo, hi = parts[0][2 * q], parts[0][2 * q + 1]
            for src in range_constexpr(1, W):
                lo = lo + parts[src][2 * q]
                hi = hi + parts[src][2 * q + 1]
            words.append(bf16_pair(lo, hi).bitcast(fx.Int32))
        r_f = rsrc(c["fbuf"].value + fx.Int64(dd) * FBUF_COPY_BYTES) if drf else rsrc(c["fbuf"].value)
        if const_expr(PPT == 1):
            bo.buffer_store(words[0], r_f, (t * MOE_HIDDEN + col) // 2, cache_modifier=CM_DEV)
        else:
            bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), r_f, (t * MOE_HIDDEN + col) // 2, cache_modifier=CM_DEV)  # fmt: skip
    stamp(c, 17)  # the token's ffn row summed (fin CTAs)
    if const_expr(K3_YDIW):
        # (K3_YDIW) only the active waves stored fbuf words and re-armed y words; the others pushed y to the peers
        # (``yd_push_bm``) and do not wait for those stores' acks here
        if act:
            release_stores()  # (the fbuf words, and the re-arms ahead of every rank's push to the half two layers on)
    else:
        release_stores()  # (the fbuf words, and the re-arms ahead of every rank's push to the half two layers on)
    lds_barrier()
    if tid == 0:
        c["put"](shift(c["fflag"], fx.Int64(dd) * FFLAG_COPY_BYTES) if drf else c["fflag"], t * AP + part, fx.Int32(1))


@flyc.jit
def stage_fin_rearm(c, t, part):
    """(K3_DRF) the die-0 copy of fin task (t, part): once the die-1 copy's flag is up (that copy read the same y words
    before its release), SENT back into the y words this task's active threads read (``stage_fin_yd``'s specs). The
    launch's end publishes them, ahead of any rank's next push to this half (two layers on)."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    AP = c["ar_parts"]
    AR_COLS = MOE_HIDDEN // AP
    PPT = fin_ppt(AP)
    NV = 2 * PPT
    WA = AR_COLS // (NV * WAVE)
    col = part * AR_COLS + NV * fx.min(tid, AR_COLS // NV - 1)
    pp0 = yd_pick(c, t * TOP_K)
    if wave == 0:
        c["poll"]([(shift(c["fflag"], FFLAG_COPY_BYTES), t * AP + part, 1)])
    lds_barrier()
    if wave < WA:
        c["mb"].rearm_sent_words([(c["own_yd_s"], (pp0 + sl) * (MOE_HIDDEN // 2) + col // 2, PPT) for sl in range(TOP_K)])


# ---------------------------------------------------------------- 4. unpool
@flyc.jit
def unp_push_first(c, live_k, t0, gtask, nt: int, sc=None, red=None, toff: int = 0):
    """An unpool job's rows (``red`` slot 0), the first push form: thread (token, row pair) stores its pair to
    the ranks in turn (``UNP_FULL``: to this rank's own ``unpl``). ``sc`` (fp8_unpool): the pair's fp32 row scales
    (i32 words, ``unp_w_loads8``), each row's fp32 sum over the waves times its scale before the bf16 rounding.
    (FUSE) ``red``: the tiles' LDS (default ``c["red"]``); ``toff``: the first pushing thread."""
    W, put_bf = c["W"], c["put_bf"]
    tid = c["tid"] - toff if toff else c["tid"]
    if const_expr(red is None):
        red = c["red"]
    if const_expr(toff):
        go = live_k & (tid >= 0) & (tid < (UNP_ROWS // 2) * nt)
    else:
        go = live_k & (tid < (UNP_ROWS // 2) * nt)
    if go:
        tk = tid // (UNP_ROWS // 2)
        rr = (tid % (UNP_ROWS // 2)) * 2
        v0, v1 = acc_pair(red, 0, rr, tk)
        if const_expr(sc is not None):
            scv = fx.Vector(sc)
            v0 = v0 * fx.Int32(scv[0]).bitcast(fx.Float32)
            v1 = v1 * fx.Int32(scv[1]).bitcast(fx.Float32)
        if const_expr(K3_UP3G):
            ix = (t0 + tk) * HIDDEN + gtask * UNP_ROWS + rr
            if (ix >= 0) & (ix + 2 <= MAX_TOKENS * HIDDEN):
                put_bf(c["unpl"], ix, [v0, v1])
            else:
                up3g_rec(c, 2, c["unpl"].value + fx.Int64(ix) * 4, gtask)
        elif const_expr(UNP_FULL):
            put_bf(
                c["unpl"], (t0 + tk) * HIDDEN + gtask * UNP_ROWS + rr, [v0, v1]
            )  # this rank's own rows
        elif const_expr(K3_SENT & 2):
            for pe in range_constexpr(W):
                c["mb"].put_sent_bf(c["peer_unp_s"][pe], ((t0 + tk) * HIDDEN + gtask * UNP_ROWS + rr) // 2, [v0, v1])  # fmt: skip
        else:
            for pe in range_constexpr(W):
                put_bf(
                    c["peer_unp"][pe],
                    (t0 + tk) * HIDDEN + gtask * UNP_ROWS + rr,
                    [v0, v1],
                )


@flyc.jit
def unp_push_leaf(c, live_k, t0, gtask, nt: int, fw):
    """(``K3_LEAF``) ``unp_push_first``'s ``UNP_FULL`` form, and the thread's pp pair: bf16(u fw) of the two rows
    it stored (u = the bf16 pair ``put_bf`` stores; ``fw``: its pfw pair, ``leaf_fw``), for ``leaf_publish``."""
    tid, red, put_bf = c["tid"], c["red"], c["put_bf"]
    pw = fx.Int32(0)
    if live_k & (tid < (UNP_ROWS // 2) * nt):
        tk = tid // (UNP_ROWS // 2)
        rr = (tid % (UNP_ROWS // 2)) * 2
        v0, v1 = acc_pair(red, 0, rr, tk)
        put_bf(c["unpl"], (t0 + tk) * HIDDEN + gtask * UNP_ROWS + rr, [v0, v1])  # this rank's own rows
        u0, u1 = bf2_f32(bf16_pair(v0, v1).bitcast(fx.Int32))
        f0, f1 = bf2_f32(fw)
        pw = bf16_pair(bf16_round(u0 * f0), bf16_round(u1 * f1)).bitcast(fx.Int32)  # stage_bnd's first rounding
    return pw


def leaf_fw(c, gtask):
    """(``K3_LEAF``) this thread's pfw pair for job ``gtask``: rows 16 gtask + 2 (tid % 8), + 1 (one word; a job
    past the row tiles reads the last tile's, unused)."""
    g = fx.max(fx.min(gtask, fx.Int32(UNP_TASKS - 1)), fx.Int32(0))
    word = g * (UNP_ROWS // 2) + c["tid"] % (UNP_ROWS // 2)
    return fx.Int32(bo.buffer_load(rsrc(c["args"]["pfw"]), word, vec_width=1, dtype=T.i32))


@flyc.jit
def leaf_publish(c, lives, t0, gtasks, nt: int, pws):
    """(``K3_LEAF``) the jobs' leaf pairs (a job a ``pws`` entry): the 8 threads of token tk (lanes 8 m .. 8 m + 7,
    rows 2 j, 2 j + 1 each, ``unp_push_leaf``) hand the first of them their pp pairs (ds_bpermute, no LDS), which
    folds pp_k pp_k in row order, a separate multiply and add (as ``stage_bnd``), and stores the (tile, token) pair.
    The jobs' folds interleave (independent chains), so two jobs cost about one chain's latency."""
    tid, lane = c["tid"], c["lane"]
    G = UNP_ROWS // 2
    J = len(pws)
    TR = K3_LEAF == 3 and c.get("trace_on", False)  # (outside the dynamic ifs: a method call there makes c an scf.if state)
    if tid < G * nt:
        g0 = lane - lane % G
        wss = [[pw] + [lane_gather(pw, g0 + j) for j in range(1, G)] for pw in pws]
        pps = []
        for ws in wss:
            pp = []
            for w in ws:
                lo, hi = bf2_f32(w)
                pp += [lo, hi]
            pps.append(pp)
        ssps = [pp[0] * pp[0] for pp in pps]
        for k in range_constexpr(1, UNP_ROWS):
            ssps = [ssps[i] + pps[i][k] * pps[i][k] for i in range(J)]
        if const_expr(K3_LEAF >= 2):
            # (K3_LEAF >= 2) stage_bnd's xor-16 level: lane l's tile + lane l + 16's (``xred``'s swap: low + high)
            assert J == 2, J
            if lives[0] & lives[1] & (lane % G == 0):
                c["put"](c["leaf"], leaf_slot(c) * MAX_TOKENS + t0 + tid // G, ssps[0] + ssps[1])
            if const_expr(TR):
                # (trace builds) the combiner CTA's own puts issued: tokens 0 .. 3 (thread 0), 4 .. 7 (thread 32)
                sl = leaf_slot(c)
                if ((sl % LEAF_SIB) == 0) & ((tid == 0) | (tid == WAVE)):
                    leaf_ts(c, sl // LEAF_SIB, 3 + 6 * (tid // WAVE), leaf_cycles())
        else:
            for i in range_constexpr(J):
                if lives[i] & (lane % G == 0):
                    c["put"](c["leaf"], gtasks[i] * MAX_TOKENS + t0 + tid // G, ssps[i])


def leaf_cycles(km: bool = False):
    """(trace builds) this CU's shader cycle counter (``km``: after the realtime message returned)."""
    asm = ("s_wait_kmcnt 0x0\n\t" if km else "") + "s_get_shader_cycles_u64 $0"
    return fx.Int64(llvm.inline_asm(ir.IntegerType.get_signless(64), [], asm, "=s", has_side_effects=True))


def leaf_ts(c, w, k, v):
    """(trace builds) int64 stamp k of wave group w in ``k3_leaft`` (this layer's row)."""
    layer = c.get("layer")
    li = 0 if layer is None else layer % TRACE_LAYERS
    addr = c["leaft"].value + fx.Int64(((li * LEAF_GROUPS + w) * LEAF_TS + k) * 8)
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr)).result
    llvm.StoreOp(as_ir_value(fx.Int64(v)), ptr, alignment=8)


@flyc.jit
def leaf_combine(c, t0, nt: int):
    """(``K3_LEAF`` = 3) a wave group's combiner (its slot l = 0, wave ``LEAF_CW``): lane l + 16 h polls slot
    16 w + l's pairs of tokens tb .. tb + TH - 1 (half h's), takes stage_bnd's remaining butterfly levels (xor 8 / 4 /
    2 / 1, within the 16 lanes: lane l holds stage_bnd lane l's value) and stores the wave sums from lane 0 of the
    half."""
    lane, wave = c["lane"], c["wave"]
    sl = leaf_slot(c)
    TH = cdiv(nt, 2)
    TR = c.get("trace_on", False)  # (outside the dynamic if: a method call there makes c an scf.if state)
    if ((sl % LEAF_SIB) == 0) & (wave == LEAF_CW):
        w = sl // LEAF_SIB
        tb = fx.min((lane // LEAF_SIB) * TH, fx.Int32(nt - TH))  # (odd nt: the halves overlap, same bits)
        at = (w * LEAF_SIB + lane % LEAF_SIB) * MAX_TOKENS + t0 + tb
        if const_expr(TR):
            # (trace builds) cycle stamps (this CU's counter; a realtime / cycle pair at each end maps it to 100 MHz):
            # 0 poll start, 1 every pair seen, 2 the wave sums' puts issued, 3 / 9 this CTA's own leaf puts
            rt_a = clock()
            cy_a = leaf_cycles(km=True)
        specs = [(c["leaf"], at + j, min(2, TH - j)) for j in range(0, TH, 2)]
        got = site_mb(c, LEAF_GAP, dev=True).poll_masked(specs, gap=LEAF_GAP)
        if const_expr(TR):
            cy_1 = leaf_cycles()
        sums = [butterfly(fx.Int32(v).bitcast(fx.Float32), WAVE_OFFSETS[1:]) for g in got for v in g]
        if lane % LEAF_SIB == 0:
            at_w = w * MAX_TOKENS + t0 + tb
            for j in range_constexpr(0, TH, 2):  # (2 pairs a store: 16 B)
                c["mb"].put_words(c["leafw"], at_w + j, [v.bitcast(fx.Int32) for v in sums[j : j + 2]])
        if const_expr(TR):
            cy_2 = leaf_cycles()
            rt_b = clock()
            cy_b = leaf_cycles(km=True)
            if lane == 0:  # (unrolled: no loop variables in the scf.if body)
                leaf_ts(c, w, 0, cy_a)
                leaf_ts(c, w, 1, cy_1)
                leaf_ts(c, w, 2, cy_2)
                leaf_ts(c, w, 4, rt_a)
                leaf_ts(c, w, 5, cy_a)
                leaf_ts(c, w, 6, rt_b)
                leaf_ts(c, w, 7, cy_b)
                leaf_ts(c, w, 8, c["bid"])


@flyc.jit
def unp_push_all(c, live_k, t0, gtask, nt: int):
    """An unpool job's rows (``red`` slot 0) to every rank's ``unp`` region from every wave (``device.PUSH_SET``
    "unp"): threads TPD p .. TPD (p + 1) store to rank p, the k-th of them rows 4 (k % 4) .. + 4 of token k / 4
    (16 B): one store a wave at 8 or 16 rows a pass."""
    W, red = c["W"], c["red"]
    dest, td, TPD = wave_rank(c, W)
    if const_expr(K3_SENT & 2):
        # sentinel words: rows 8 (k % 2) .. + 8 of token k / 2, four words (16 B) a store
        region = preg(rank_base([r.value for r in c["peer_unp_s"]], dest), 0, "unp_s")
        QT = UNP_ROWS // 8
        n_items = QT * nt
        for qq in range_constexpr(cdiv(n_items, TPD)):
            kk = td + qq * TPD
            if live_k & (kk < n_items):
                tk = kk // QT
                rr = (kk % QT) * 8
                vs = []
                for d in range_constexpr(4):
                    vs += list(acc_pair(red, 0, rr + 2 * d, tk))
                c["mb"].put_sent_bf(region, ((t0 + tk) * HIDDEN + gtask * UNP_ROWS + rr) // 2, vs)  # fmt: skip
    else:
        region = preg(rank_base([r.value for r in c["peer_unp"]], dest), 0, "unp")
        QT = UNP_ROWS // 4
        n_items = QT * nt
        for qq in range_constexpr(cdiv(n_items, TPD)):
            kk = td + qq * TPD
            if live_k & (kk < n_items):
                tk = kk // QT
                rr = (kk % QT) * 4
                v0, v1 = acc_pair(red, 0, rr, tk)
                v2, v3 = acc_pair(red, 0, rr + 2, tk)
                c["put_bf"](
                    region, (t0 + tk) * HIDDEN + gtask * UNP_ROWS + rr, [v0, v1, v2, v3]
                )


def fchunk_stage(c, fbuf):
    """``K3_FCHUNK``: this wave's (token, AR part) pieces of the fin result into ``xcol`` (row t at ``UNP_PITCH``
    t, as the whole staging places it), each once its fin flag is in; no wait for the copies, no barrier (the
    caller's ``wait_lds_dma`` and barrier close it). One pass (t0 0). Raw copies, ``wait_xcnt_keep`` a piece
    (``up3_w_copies``')."""
    S, lane, wave, xcol = c["S"], c["lane"], c["wave"], c["xcol"]
    AP = c["ar_parts"]
    NP = S * AP
    CWB = MOE_HIDDEN // AP * 2  # a piece's bytes
    assert NP % WAVES == 0 and CWB % 512 == 0, (NP, CWB)
    PPW = NP // WAVES
    poll = site_c(c, K3_FFL_GAP)["poll"]
    for q in range_constexpr(PPW):
        pc = wave * PPW + q
        poll([(c["fflag"], pc, 1)])
        acquire_loads()
        t, part = pc // AP, pc % AP
        rk = raw_rows(
            lds_addr(xcol) + (t * UNP_PITCH * 4 + part * CWB) + lane * 16,
            fbuf + fx.Int64(t * (MOE_HIDDEN * 2) + part * CWB + lane * 16),
            CWB // 512,
            512,
            512,
            " scope:SCOPE_DEV",
        )
        wait_xcnt_keep(rk)


@flyc.jit
def unp_fused(c, first_w, second_w, fin, fbuf, pol_f, fch, finw=False, ste=None):
    """(FUSE) ``stage_unpool``'s two one-pass jobs in one pass, with the same rows, weights, WMMAs and sums."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    xcol = c["xcol"]
    b = c["bases"]
    h = lane // 16
    nt = unp_tokens(S)
    t0 = 0
    tl = fx.min(lane % 16, nt - 1)
    task0, gtask0, _ = unp_gtask(c, 0)
    task1, gtask1, _ = unp_gtask(c, 1)
    live0 = (task0 >= 0) & (task0 < b["unp_jobs"])
    live1 = (task1 >= 0) & (task1 < b["unp_jobs"])
    if const_expr(finw):
        w0 = first_w  # (FINE: in registers before the fin flags)
    else:
        late = unp_w_loads(c, fin.select(gtask0, fx.Int32(UNP_TASKS)))
        w0 = [bor(fx.Vector(x), fx.Vector(y)) for x, y in zip(first_w, late)]
    pipe = all((nt == 8, WAVE == 32, not fch, MOE_HIDDEN // WAVES == 32 * UNP_STEPS, UNP_STEPS % 2 == 0))
    pfb = pfb_on(S, b, True)
    if const_expr(pipe):
        # (PIPE) copy 2 q + g holds tokens 4 g .. 4 g + 3 of the wave's K quarter q (WMMA steps 2 q and 2 q + 1)
        xa = lds_addr(xcol)
        for r in range_constexpr(UNP_STEPS):
            tq = (r % 2) * 4 + lane // 8
            kk = wave * (MOE_HIDDEN // WAVES) + (r // 2) * 64 + (lane % 8) * 8
            if const_expr(pfb):
                # (PFB) [K slice][quarter][token][64]: 512 contiguous bytes a copy
                src = c["fbufp"].value + fx.Int64(((wave * 4 + r // 2) * 8 + (r % 2) * 4) * 128 + lane * 16)
            else:
                src = fbuf + fx.Int64(tq * (MOE_HIDDEN * 2) + kk * 2)
            async_copy16(src, xa + (tq * (UNP_PITCH * 4) + kk * 2), pol_f)
    elif const_expr(not fch):
        NRD = nt * (MOE_HIDDEN // 8) // THREADS  # rounds: a row each
        for i in range_constexpr(NRD):
            lds_dma_16(
                fbuf + fx.Int64((t0 + i) * (MOE_HIDDEN * 2)),
                xcol + (i * UNP_PITCH + wave * WAVE * 4),
                tid * 16,
                pol_f,
            )
    stamp(c, 20)  # (trace builds) the first job's row copies issued
    if const_expr(second_w is not None and finw):
        w1 = second_w
    elif const_expr(second_w is not None):
        late2 = unp_w_loads(c, fin.select(gtask1, fx.Int32(UNP_TASKS)))
        w1 = [bor(fx.Vector(x), fx.Vector(y)) for x, y in zip(second_w, late2)]
    else:
        w1 = unp_w_loads(c, gtask1)
    stamp(c, 21)  # (trace builds) the next job's weight loads issued
    if const_expr(not pipe):
        wait_lds_dma(0)
        lds_barrier()
    stamp(c, 9)  # the first job's rows landed in LDS (PIPE: copies only issued)
    acc0 = fx.Vector.filled(ACC, 0.0, fx.Float32)
    acc1 = fx.Vector.filled(ACC, 0.0, fx.Float32)
    for kc in range_constexpr(UNP_STEPS):
        if const_expr(pipe and kc % 2 == 0):
            wait_lds_dma(UNP_STEPS - 2 - kc)  # this step pair's two copies landed (they complete in issue order)
        k0 = wave * (MOE_HIDDEN // WAVES) + kc * 32 + 16 * h
        at = xcol + (tl * UNP_PITCH + k0 // 2)
        bv = cat([fx.ptr_load(at, result_type=_v(4)), fx.ptr_load(at + 4, result_type=_v(4))]).bitcast(fx.BFloat16)
        acc0 = wmma_bf16(unp_wmma_a(c, w0[kc]), bv, acc0)
        acc1 = wmma_bf16(unp_wmma_a(c, w1[kc]), bv, acc1)
    tile_store(c, 0, acc0)
    lds_barrier()  # every wave's WMMAs have read the rows: xcol takes job 1's tiles
    fx.ptr_store(acc1, xcol + red_at(0, wave, lane))
    lds_barrier()
    if const_expr(ste is not None):
        # (STE) a boundary CTA: token t's fp32 stream into xcol from STE_OFF, in the row's layout
        is_b, tb = ste
        if is_b:
            sa = lds_addr(xcol) + STE_OFF * 4
            for i in range_constexpr(BND_ELEMS // 4):
                off = wave * (WAVE * BND_ELEMS) + i * (4 * WAVE) + lane * 4
                async_copy16(fx.Int64(c["args"]["res"]) + fx.Int64((tb * HIDDEN + off) * 4), sa + off * 4, CM_DEV)
    stamp(c, 10)  # the first job's WMMAs done
    unp_push_first(c, live0, t0, gtask0, nt, w0[UNP_STEPS])
    unp_push_first(c, live1, t0, gtask1, nt, w1[UNP_STEPS], red=xcol, toff=(UNP_ROWS // 2) * nt)
    lds_barrier()
    stamp(c, 11)  # the first job's rows pushed
    trace_release(c)  # (trace builds) thread 0's pushes performed (rank 0's rows)
    stamp(c, 26)


@flyc.jit
def stage_unpool(c, first_w, second_w=None, resp_bnd=None, resp_flags=None, ste_t=None):
    """This CTA's unpool jobs (``first_w``: the first's weights, issued before the
    fin flags' wait, which streams them): the summed rows are staged in LDS by async
    copies in passes of XS_LDS_MAX tokens, each pass's 16 x tokens bf16 sums pushed
    to every rank's ``unp`` region. A further job's weights go out before the
    previous job's WMMAs."""
    S, W, tid, lane, wave = c["S"], c["W"], c["tid"], c["lane"], c["wave"]
    red, xcol, put_bf = c["red"], c["xcol"], c["put_bf"]
    b = c["bases"]
    AP, KU = c["ar_parts"], b["ku"]
    h = lane // 16
    fp8 = c.get("fp8_unpool", False)  # (read before the dynamic ifs: a method call on c in one makes c branch state)
    assert not fp8 or UNP_FULL, "fp8_unpool: UNP_FULL's own-row publish (unp_push_first)"
    fbuf = (c["fbs"] if K3_FSYM else c["fbuf"]).value
    if const_expr(K3_FREP > 1):
        fbuf = fbuf + fx.Int64(((c["bid"] // 8) % K3_FREP) * (FBUF_REP_W * 4))
    drf = b.get("drf", False)
    fflag = c["fflag"]
    if const_expr(drf):
        # (K3_DRF) this die's copy of the fin flags and the fin result
        dd = drf_die(c)
        fbuf = fbuf + fx.Int64(dd) * FBUF_COPY_BYTES
        fflag = shift(fflag, fx.Int64(dd) * FFLAG_COPY_BYTES)
    pol_f = CM_SYS if K3_FSYM else (0 if K3_FINV else CM_DEV)
    assert S % unp_tokens(S) == 0, S  # a job is one whole pass
    task0, _, _ = unp_gtask(c, 0)
    live = (task0 >= 0) & (task0 < b["unp_jobs"])
    bid = c.get("fbid", c["bid"])  # (K3_FDIE: the post-dn id)
    fin = (bid >= b["fin0"]) & (bid < b["unp0"])
    if const_expr(PF_UNP):
        # the CTAs without a fin task: the unpooler into GL2 once the rank's dn reads are over
        if live & ((bid < b["fin0"]) | (bid >= b["unp0"])):
            poll_flags(c, [(c["pflag"], S * AP)])
            unp_prefetch(
                c, (bid < b["fin0"]).select(bid, bid - S * AP), BLOCKS - S * AP
            )
        stamp(c, 12)  # the unpooler's prefetch issued (PF_UNP)
    fch = K3_FCHUNK and not UNP_FULL
    if const_expr(fch):
        assert b["unp_passes"] == 1 and K3_FREP == 1 and not (K3_FSYM or K3_FINV or K3_UROT), "K3_FCHUNK: one plain pass"
    finw = all((fp8, UNP_FULL, not K3_UP3))  # (FINE) every CTA's weights went out before its fin stage: no late loads
    if live:
        if const_expr(fch):
            fchunk_stage(c, fbuf)
        elif const_expr(resp_flags is not None):
            # (BPRE, K2's stream flagged late) a bnd CTA polls the stream's flags with the fin flags
            if resp_bnd:
                poll_flags(site_c(c, K3_FFL_GAP), [(fflag, S * AP)] + resp_flags)
            else:
                poll_flags(site_c(c, K3_FFL_GAP), [(fflag, S * AP)])
        else:
            poll_flags(site_c(c, K3_FFL_GAP), [(fflag, S * AP)])
        stamp(c, 22)  # (trace builds) the fin flags' poll returned (before the invalidate)
        if const_expr(K3_FINV):
            if wave == 0:
                inv_dev()
            lds_barrier()
    stamp(c, 8)  # the fin flags arrived (unpool CTAs)
    fuse = unp_fuse_on(b, fp8)
    if const_expr(fuse):
        if live:
            unp_fused(c, first_w, second_w, fin, fbuf, pol_f, fch, finw, None if ste_t is None else (resp_bnd, ste_t))
    else:
        if live:
            cur = first_w
            if const_expr(UNP_FULL and not finw):
                # a fin CTA issues its first job's weights now (other CTAs read the dead tile here)
                late = unp_w_loads(c, fin.select(unp_gtask(c, 0)[1], fx.Int32(UNP_TASKS)))
                cur = [bor(fx.Vector(x), fx.Vector(y)) for x, y in zip(first_w, late)]
            for k in range_constexpr(KU):
                task, gtask, job_ps = unp_gtask(c, k)
                live_k = (task >= 0) & (
                    task < b["unp_jobs"]
                )  # a dead job computes on a clamped pass, publishes nothing
                nt = unp_tokens(S)  # every served width is whole passes
                t0 = fx.min(job_ps, b["unp_passes"] - 1) * nt
                tl = fx.min(lane % 16, nt - 1)
                # the pass's rows by async copies: round i is token t0 + i, 16 B a thread (one pass: staged once)
                restage = k == 0 or b["unp_passes"] > 1
                if const_expr(restage and not fch):
                    NRD = nt * (MOE_HIDDEN // 8) // THREADS  # rounds: a row each
                    for i in range_constexpr(NRD):
                        ii = (fx.Int32(i) + (c["bid"] // 8)) % NRD if K3_UROT else i
                        lds_dma_16(
                            fbuf + fx.Int64((t0 + ii) * (MOE_HIDDEN * 2)),
                            xcol + (ii * UNP_PITCH + wave * WAVE * 4),
                            tid * 16,
                            pol_f,
                        )
                if const_expr(k == 0):
                    stamp(c, 20)  # (trace builds) the first job's row copies issued
                if const_expr(k + 1 < KU and second_w is not None and k == 0 and finw):
                    nxt = second_w  # (FINE: in registers before the fin flags)
                elif const_expr(k + 1 < KU and second_w is not None and k == 0):
                    # (WRES) a fin CTA issues the second job's weights now; the others issued them before the flags
                    late2 = unp_w_loads(c, fin.select(unp_gtask(c, 1)[1], fx.Int32(UNP_TASKS)))
                    nxt = [bor(fx.Vector(x), fx.Vector(y)) for x, y in zip(second_w, late2)]
                elif const_expr(k + 1 < KU):
                    nxt = unp_w_loads(c, unp_gtask(c, k + 1)[1])
                if const_expr(k == 0):
                    stamp(c, 21)  # (trace builds) the next job's weight loads issued
                if const_expr(restage):
                    wait_lds_dma(0)
                    lds_barrier()
                if const_expr(k == 0):
                    stamp(c, 9)  # the first job's rows landed in LDS
                acc = fx.Vector.filled(ACC, 0.0, fx.Float32)
                for kc in range_constexpr(UNP_STEPS):
                    k0 = wave * (MOE_HIDDEN // WAVES) + kc * 32 + 16 * h
                    at = xcol + (tl * UNP_PITCH + k0 // 2)
                    bv = cat(
                        [
                            fx.ptr_load(at, result_type=_v(4)),
                            fx.ptr_load(at + 4, result_type=_v(4)),
                        ]
                    )
                    acc = wmma_bf16(
                        unp_wmma_a(c, cur[kc]),
                        bv.bitcast(fx.BFloat16),
                        acc,
                    )
                tile_store(c, 0, acc)
                lds_barrier()
                if const_expr(k == 0):
                    stamp(c, 10)  # the first job's WMMAs done
                # branch = bf16(the fp32 sum over the waves, in wave order): thread (token, row pair)
                for r in range_constexpr(K3_PUBXP):  # (a repeat: the same words as tokens past the step's, unread)
                    if const_expr("unp" in PUSH_SET and W > 1 and not UNP_FULL):
                        unp_push_all(c, live_k, t0 + r * S, gtask, nt)
                    elif const_expr(fp8):
                        unp_push_first(c, live_k, t0 + r * S, gtask, nt, cur[UNP_STEPS])  # (the row pair's scales)
                    else:
                        unp_push_first(c, live_k, t0 + r * S, gtask, nt)
                lds_barrier()
                if const_expr(k == 0):
                    stamp(c, 11)  # the first job's rows pushed
                    trace_release(c)  # (trace builds) thread 0's pushes performed (rank 0's rows)
                    stamp(c, 26)
                if const_expr(k + 1 < KU):
                    cur = nxt


NT_MOD = " th:TH_LOAD_NT"  # ``copy16_raw``'s modifier for ``CM_NT``
# gfx1250 global_load_async_to_lds_*: the global address takes the instruction offset's 24 bits (signed), the LDS
# address only its low 16 bits, zero-extended (llvm-project #239216 / #239217). An offset past 0xFFFF reads the right
# bytes and writes them 64 KB (a multiple) below the LDS address it names, with no fault (the UP3 rows / weights
# copies at 8192 i, i >= 8: up15g's wrong 8-row outputs). Every raw copy's offset stays in [0, RAW_OFF_MAX].
RAW_OFF_MAX = 0xFFFF
RAW_WIN = RAW_OFF_MAX + 1  # a raw copy's global base: g0 + RAW_WIN w, its offset the rest (< RAW_WIN)


def copy16_raw(lds_reg, g64, off: int, mod: str):
    """``async_copy16_at`` with any cache modifier ``mod`` (" th:TH_LOAD_NT", " scope:SCOPE_DEV"): LDS[``lds_reg`` +
    ``off``] <- memory[``g64`` + ``off``], the operand registers as given (``off`` <= RAW_OFF_MAX: the LDS side
    takes its low 16 bits only)."""
    assert 0 <= off <= RAW_OFF_MAX, off
    llvm.inline_asm(
        None,
        [as_ir_value(fx.Int32(lds_reg)), as_ir_value(fx.Int64(g64))],
        f"global_load_async_to_lds_b128 $0, $1, off offset:{off}{mod}",
        "v,v",
        has_side_effects=True,
    )


def wait_xcnt_keep(vals):
    """``wait_xcnt`` that also reads ``vals`` (raw copies' operand lane values, i32 / i64), so their registers are not
    reused before it. The compiler neither waits XCNT for async-to-LDS copies (intrinsic or raw) nor keeps their
    operand registers: it rewrites them right behind the copies, and a copy replayed before its address is taken
    (CWSR / XNACK) reads the new value (a global address pair rewritten behind 8 copies in flight: up13a's UP3
    memory access fault)."""
    llvm.inline_asm(
        None, [as_ir_value(v) for v in vals], "s_wait_xcnt 0x0", ",".join(["v"] * len(vals)), has_side_effects=True
    )


def up3g_rec(c, site: int, addr, gtask):
    """``K3_UP3G``: this lane's out-of-range record in its CTA's slot of ``site``."""
    base = c["up3g"].value + fx.Int64((c["bid"] * 16 + site * 4) * 8)
    for k, v in enumerate((fx.Int64(1), fx.Int64(addr), fx.Int64(gtask), fx.Int64(c["layer"]))):
        ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(base + fx.Int64(k * 8))).result
        llvm.StoreOp(as_ir_value(v), ptr, alignment=8)


@flyc.jit
def up3g_copy(c, site: int, lds_reg, g64, off: int, lo, hi, gtask):
    """``K3_UP3G``: ``copy16_raw`` (site 0: NT, 1: device scope) if [g64 + off, + 16) lies in [lo, hi), else the record."""
    a = g64 + fx.Int64(off)
    ok = (a >= lo) & (a + fx.Int64(16) <= hi)
    if ok:
        copy16_raw(lds_reg, g64, off, NT_MOD if site == 0 else " scope:SCOPE_DEV")
    else:
        up3g_rec(c, site, a, gtask)


def raw_plan(n: int, lds_step: int, g_step: int) -> list:
    """``raw_rows``' copies (host side, also its check): copy i -> (w, off, d): global base ``g0`` + RAW_WIN w,
    instruction offset ``off`` (0 <= off <= RAW_OFF_MAX), LDS register ``lds0`` + d, so that the copy reads
    ``g0`` + ``g_step`` i and writes ``lds0`` + ``lds_step`` i (d = ``lds_step`` i - off: the LDS register sits off
    < 64 KB below the copy's target, as the compiler's own offset folding places it)."""
    assert n >= 1 and g_step >= 0 and lds_step >= 0, (n, lds_step, g_step)
    out = []
    for i in range(n):
        w, off = divmod(i * g_step, RAW_WIN)
        d = i * lds_step - off
        assert 0 <= off <= RAW_OFF_MAX and w * RAW_WIN + off == i * g_step and d + off == i * lds_step, (i, w, off, d)
        out.append((w, off, d))
    return out


def raw_rows(lds0, g0, n: int, lds_step: int, g_step: int, mod: str, guard=None):
    """``n`` async copies of 16 B a lane, copy i from ``g0`` + ``g_step`` i to ``lds0`` + ``lds_step`` i, as raw
    copies (``raw_plan``): one pinned global base a 64 KB window of the offsets (the instruction's offset field
    reaches the LDS address with its low 16 bits only) and a pinned LDS register a copy whose LDS step differs from
    its offset's; returns the registers for ``wait_xcnt_keep``."""
    plan = raw_plan(n, lds_step, g_step)
    gw = {0: pin64(g0)}  # (copy 0's window; pinned before the LDS register, as 67f37ec's single base was)
    l0 = fresh(lds0)
    keep = [gw[0], l0]
    for i in range_constexpr(n):
        w, off, d = plan[i]
        if const_expr(w not in gw):
            gw[w] = pin64(g0 if w == 0 else g0 + fx.Int64(w * RAW_WIN))
            keep.append(gw[w])
        li = l0
        if const_expr(d != 0):
            li = pin_add(l0, d)
            keep.append(li)
        if guard is None:
            copy16_raw(li, gw[w], off, mod)
        else:
            up3g_copy(guard[0], guard[1], li, gw[w], off, guard[2], guard[3], guard[4])
    return keep


def k3_raw_cover(tokens: int) -> None:
    """Host side, at every width's build (``build_k3``): each raw async-copy site of the width (``raw_plan``, the
    same parameters ``raw_rows`` gets) keeps its instruction offsets in [0, RAW_OFF_MAX], writes inside its LDS
    region (UP3's job-2 weights: the wave's ring slice; the rows, UP3's and FCHUNK's: ``xcol``) and reads inside its
    global buffer (a live unpooler tile; ``k3_fbuf``). A site past either is refused here, not run."""
    sites = []  # (name, n, lds_step, g_step, LDS base max, LDS region bytes, global base max, global bytes)
    xcol_b = 4 * k3_lds_floats(tokens=tokens)["xcol"]
    if K3_UP3:
        wb = (UNP_TASKS - 1) * UNP_ROWS * MOE_HIDDEN * 2 + (WAVES - 1) * (MOE_HIDDEN // WAVES * 2) + (WAVE - 1) * 16
        sites.append(("UP3 job-2 weights", UNP_ROWS, UP3_PITCH, MOE_HIDDEN * 2, (WAVE - 1) * 16, RING_W_BYTES,
                      wb, HIDDEN * MOE_HIDDEN * 2))  # fmt: skip
        nrd = unp_tokens(tokens) * (MOE_HIDDEN // 8) // THREADS
        sites.append(("UP3 rows", nrd, UNP_PITCH * 4, MOE_HIDDEN * 2, (THREADS - 1) * 16, xcol_b, (THREADS - 1) * 16,
                      MAX_TOKENS * MOE_HIDDEN * 2))  # fmt: skip
    if K3_FCHUNK:
        ap = ar_parts(tokens)
        cwb = MOE_HIDDEN // ap * 2
        last = (tokens - 1) * UNP_PITCH * 4 + (ap - 1) * cwb + (WAVE - 1) * 16
        sites.append(("FCHUNK piece", cwb // 512, 512, 512, last, xcol_b,
                      (tokens - 1) * MOE_HIDDEN * 2 + (ap - 1) * cwb + (WAVE - 1) * 16, MAX_TOKENS * MOE_HIDDEN * 2))  # fmt: skip
    for name, n, ls, gs, lmax, lreg, gmax, greg in sites:
        plan = raw_plan(n, ls, gs)  # (asserts every offset in [0, RAW_OFF_MAX])
        assert lmax + (n - 1) * ls + 16 <= lreg, (f"K3 {tokens} rows: {name} writes LDS past its {lreg} B region", n, ls)
        assert gmax + (n - 1) * gs + 16 <= greg, (f"K3 {tokens} rows: {name} reads past its {greg} B buffer", n, gs)
        assert all(0 <= off <= RAW_OFF_MAX for _, off, _ in plan), (name, plan)


def up3_w_copies(c, gtask):
    """``K3_UP3``: unpooler row tile ``gtask``'s wave slice (16 rows x MOE_HIDDEN / WAVES bf16) into this wave's ring
    by async copies, a row an instruction (512 B: whole lines), row r at ``UP3_PITCH`` r. A live tile only (the
    copies take global addresses: no bounds check). Raw copies and ``wait_xcnt_keep`` (in flight until the rows'
    ``wait_lds_dma``)."""
    assert K3_WAVE == 2 and UNP_ROWS * UP3_PITCH <= RING_W_BYTES, (K3_WAVE, UNP_ROWS * UP3_PITCH, RING_W_BYTES)
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    lane = c["lane"]
    base = fx.Int64(c["args"]["w_unpool"]) + fx.Int64(gtask * UNP_ROWS) * (MOE_HIDDEN * 2) + fx.Int64(
        c["wave"] * (MOE_HIDDEN // WAVES * 2) + lane * 16
    )
    wu = fx.Int64(c["args"]["w_unpool"])
    gd = (c, 0, wu, wu + fx.Int64(HIDDEN * MOE_HIDDEN * 2), gtask) if K3_UP3G else None
    wait_xcnt_keep(raw_rows(ring0 + lane * 16, base, UNP_ROWS, UP3_PITCH, MOE_HIDDEN * 2, NT_MOD, guard=gd))


def up3_w_copies_rows(c, gtask, r0: int, n: int):
    """(``K3_FDR``) ``up3_w_copies``' rows ``r0`` .. ``r0 + n - 1`` only: the same copies into the same LDS rows."""
    assert K3_WAVE == 2 and 0 <= r0 and n > 0 and r0 + n <= UNP_ROWS, (K3_WAVE, r0, n)
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    lane = c["lane"]
    base = fx.Int64(c["args"]["w_unpool"]) + fx.Int64(gtask * UNP_ROWS + r0) * (MOE_HIDDEN * 2) + fx.Int64(
        c["wave"] * (MOE_HIDDEN // WAVES * 2) + lane * 16
    )
    wu = fx.Int64(c["args"]["w_unpool"])
    gd = (c, 0, wu, wu + fx.Int64(HIDDEN * MOE_HIDDEN * 2), gtask) if K3_UP3G else None
    wait_xcnt_keep(raw_rows(ring0 + lane * 16 + r0 * UP3_PITCH, base, n, UP3_PITCH, MOE_HIDDEN * 2, NT_MOD, guard=gd))


def up3_w_lds(c, kcs=None):
    """``up3_w_copies``' tile as ``unp_w_loads``' operands (row l16, this wave's K slice, 16 values a step;
    ``kcs``: those steps only)."""
    ring0 = lds_addr(c["ring"]) + c["wave"] * RING_W_BYTES
    lane = c["lane"]
    at = ring0 + (lane % 16) * UP3_PITCH + (lane // 16) * 32
    kcs = range(UNP_STEPS) if kcs is None else kcs
    return [cat([lds_load16(at + kc * 64), lds_load16(at + (kc * 64 + 16))]) for kc in kcs]


def up3j2_probe_loads(c, nv: int, salt: int):
    """(``K3_UP3J2_PROBE*``, ISA probe builds only) ``nv`` VGPRs a lane of unpooler words in flight."""
    r_u = rsrc(c["args"]["w_unpool"], HIDDEN * MOE_HIDDEN * 2)
    return [ld4(r_u, c["tid"] * 4 + 2048 * (i + 64 * salt), CM_NT) for i in range(nv // 4)]


@flyc.jit
def up3j2_probe_sink(c, pr):
    """(``K3_UP3J2_PROBE*``) every probe word consumed here: a store no real data selects."""
    acc = fx.Int32(0)
    for v in pr:
        for q in range_constexpr(4):
            acc = acc ^ fx.Int32(fx.Vector(v)[q])
    if acc == fx.Int32(0x5EED1234):
        bo.buffer_store(acc, rsrc(c["args"]["w_unpool"], HIDDEN * MOE_HIDDEN * 2), c["tid"])


@flyc.jit
def stage_unpool3(c, w0, issued=False):
    """``K3_UP3``: a CTA without a fin task's unpool jobs (``w0``: job 0's weights, in flight). Jobs 1 / 2's weights
    go out once the rank's dn reads are over (``k3_pflag``), all before the fin flags' wait; then the rows'
    staging (one pass) and the jobs' WMMAs, each job's rows to this rank's own ``unpl``. ``K3_UP3J2``: every CTA's
    2 jobs, job 1's weights in the ring (``issued``: its copies already out)."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    xcol = c["xcol"]
    b = c["bases"]
    AP, KU = c["ar_parts"], b["ku"]
    h = lane // 16
    fbuf = c["fbuf"].value
    fflag = c["fflag"]
    if const_expr(b.get("drf", False)):
        # (K3_DRF) this die's copy of the fin flags and the fin result
        dd = drf_die(c)
        fbuf = fbuf + fx.Int64(dd) * FBUF_COPY_BYTES
        fflag = shift(fflag, fx.Int64(dd) * FFLAG_COPY_BYTES)
    nt = unp_tokens(S)
    assert b["unp_passes"] == 1 and 1 <= KU <= (2 if K3_UP3J2 else 3), (b["unp_passes"], KU)
    jobs = [unp_gtask(c, k) for k in range(KU)]
    lives = [(j >= 0) & (j < b["unp_jobs"]) for j, _, _ in jobs]
    if const_expr(K3_LEAF):
        fws = [leaf_fw(c, jobs[k][1]) for k in range(KU)]  # (behind the job's weights: in by the WMMAs' end)
    if const_expr(not K3_UP3E):
        poll_flags(c, [(c["pflag"], S * AP)])
    stamp(c, 12)  # the rank's dn reads are over (every fin task's y rows in; K3_UP3E: this CTA's dn items done)
    ws = [w0]
    if const_expr(KU > 1 and K3_UP3J2):
        if const_expr(not issued):
            up3_w_copies(c, jobs[1][1])  # (live: k3_bases)
    elif const_expr(KU > 1):
        ws.append(unp_w_loads(c, jobs[1][1]))
    if const_expr(KU > 2):
        if lives[2]:
            up3_w_copies(c, jobs[2][1])
    stamp(c, 20)  # (trace builds) every job's weights issued
    if const_expr(K3_FCHUNK):
        fchunk_stage(c, fbuf)
        stamp(c, 8)  # the fin flags arrived (thread 0's pieces)
    else:
        if const_expr(K3_PH7):
            # (K3_PH7) this wave's fin part only (its K slice's columns): lane t < S polls token t's flag
            AP_W = WAVES // AP  # waves a fin part's columns
            assert WAVES % AP == 0 and nt == S, (AP, nt, S)
            ph7_poll = site_c(c, K3_FFL_GAP)["poll"]
            if lane < S:
                ph7_poll([(fflag, lane * AP + wave // AP_W, 1)])
            acquire_loads()
        else:
            poll_flags(site_c(c, K3_FFL_GAP), [(fflag, S * AP)])
        stamp(c, 8)  # the fin flags arrived (unpool CTAs; K3_PH7: wave 0's part)
        NRD = nt * (MOE_HIDDEN // 8) // THREADS  # rounds: a row each (raw: ``up3_w_copies``')
        rk = raw_rows(
            lds_addr(xcol) + (wave * WAVE * 4) * 4 + lane * 16,
            fbuf + fx.Int64(tid * 16),
            NRD,
            UNP_PITCH * 4,
            MOE_HIDDEN * 2,
            " scope:SCOPE_DEV",
            guard=(c, 1, fbuf, fbuf + fx.Int64(K3_FREP * MAX_TOKENS * MOE_HIDDEN * 2), fx.Int32(-1)) if K3_UP3G else None,
        )
        wait_xcnt_keep(rk)
    wait_lds_dma(0)  # (the rows' and job 2's weight copies)
    if const_expr(not K3_PH7 or K3_FCHUNK):
        lds_barrier()  # (K3_PH7: a wave's WMMAs read only the rows its own copies wrote)
    stamp(c, 9)  # the rows landed in LDS
    tl = fx.min(lane % 16, nt - 1)
    if const_expr(K3_UP3J2F):
        # (K3_UP3J2F) both jobs in one K loop: a step's fin rows (B) loaded once, job 1's A a step from the ring;
        # each job's accumulator takes its steps in the same order as the job-by-job loop
        assert KU == 2 and len(ws) == 1, (KU, len(ws))
        accs = [fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(2)]
        for kc in range_constexpr(UNP_STEPS):
            k0 = wave * (MOE_HIDDEN // WAVES) + kc * 32 + 16 * h
            at = xcol + (tl * UNP_PITCH + k0 // 2)
            bv = cat([fx.ptr_load(at, result_type=_v(4)), fx.ptr_load(at + 4, result_type=_v(4))])
            a1 = up3_w_lds(c, [kc])[0]
            accs[0] = wmma_bf16(fx.Vector(ws[0][kc]).bitcast(fx.BFloat16), bv.bitcast(fx.BFloat16), accs[0])
            accs[1] = wmma_bf16(fx.Vector(a1).bitcast(fx.BFloat16), bv.bitcast(fx.BFloat16), accs[1])
        stamp(c, 10)  # both jobs' WMMAs done
        pws = []
        for k in range_constexpr(2):
            tile_store(c, 0, accs[k])
            lds_barrier()
            if const_expr(K3_LEAF):
                pws.append(unp_push_leaf(c, lives[k], fx.Int32(0), jobs[k][1], nt, fws[k]))
            else:
                unp_push_first(c, lives[k], fx.Int32(0), jobs[k][1], nt)
            lds_barrier()
            if const_expr(k == 0):
                stamp(c, 11)  # the first job's rows stored
        if const_expr(K3_LEAF):
            # (both jobs' leaves after both jobs' rows, their folds interleaved: the second job's rows wait behind no fold)
            leaf_publish(c, lives, fx.Int32(0), [jobs[k][1] for k in range(2)], nt, pws)
        if const_expr(K3_LEAF == 3):
            leaf_combine(c, fx.Int32(0), nt)
    pws = []  # (K3_LEAF >= 2, job by job: the jobs' pp pairs, folded after the last job's rows)
    for k in range_constexpr(0 if K3_UP3J2F else KU):
        _, gtask, _ = jobs[k]
        cur = ws[k] if k < len(ws) else up3_w_lds(c)  # (the ring holds one job: UP3's job 2, UP3J2's job 1)
        acc = fx.Vector.filled(ACC, 0.0, fx.Float32)
        for kc in range_constexpr(UNP_STEPS):
            k0 = wave * (MOE_HIDDEN // WAVES) + kc * 32 + 16 * h
            at = xcol + (tl * UNP_PITCH + k0 // 2)
            bv = cat([fx.ptr_load(at, result_type=_v(4)), fx.ptr_load(at + 4, result_type=_v(4))])
            acc = wmma_bf16(fx.Vector(cur[kc]).bitcast(fx.BFloat16), bv.bitcast(fx.BFloat16), acc)
        tile_store(c, 0, acc)
        lds_barrier()
        if const_expr(k == 0):
            stamp(c, 10)  # the first job's WMMAs done
        if const_expr(K3_LEAF >= 2):
            pws.append(unp_push_leaf(c, lives[k], fx.Int32(0), gtask, nt, fws[k]))
        elif const_expr(K3_LEAF):
            pw = unp_push_leaf(c, lives[k], fx.Int32(0), gtask, nt, fws[k])
            leaf_publish(c, [lives[k]], fx.Int32(0), [gtask], nt, [pw])
        else:
            unp_push_first(c, lives[k], fx.Int32(0), gtask, nt)
        lds_barrier()
        if const_expr(k == 0):
            stamp(c, 11)  # the first job's rows stored
    if const_expr(K3_LEAF >= 2 and not K3_UP3J2F):
        leaf_publish(c, lives, fx.Int32(0), [jobs[k][1] for k in range(KU)], nt, pws)
        if const_expr(K3_LEAF == 3):
            leaf_combine(c, fx.Int32(0), nt)
    stamp(c, 21)  # (trace builds) every job's rows stored


# ---------------------------------------------------------------- 5. the boundary
@flyc.jit
def bnd_pre(c, t, live=None):
    """Boundary task t's own loads (this thread's columns of pfw, alpha, beta, the fp32 stream and npw). Where ``live``
    is not set, the offsets fall past the buffers: no traffic, zeros."""
    a = c["args"]
    e0 = c["tid"] * BND_ELEMS

    def at(i):
        return i if live is None else live.select(fx.Int32(i), fx.Int32(MASK_OOB // 4))

    def rs(x):
        return rsrc(x) if live is None else rsrc(x, MASK_OOB)

    fw_w = [ld4(rs(a["pfw"]), at(e0 // 2 + 4 * i)) for i in range(2)]
    al = [fx.Vector(bo.buffer_load(rs(a["alpha"]), at(e0 + 4 * i), vec_width=4, dtype=T.f32)) for i in range(4)]  # fmt: skip
    be = [fx.Vector(bo.buffer_load(rs(a["beta"]), at(e0 + 4 * i), vec_width=4, dtype=T.f32)) for i in range(4)]  # fmt: skip
    st = [fx.Vector(bo.buffer_load(rs(a["res"]), at(t * HIDDEN + e0 + 4 * i), vec_width=4, dtype=T.f32, cache_modifier=CM_DEV)) for i in range(4)]  # fmt: skip
    nw_w = [ld4(rs(a["npw"]), at(e0 // 2 + 4 * i)) for i in range(2)]
    return fw_w, al, be, st, nw_w


def bnd_pre_nost(c, live):
    """``bnd_pre`` without the fp32 stream, which ``stage_bnd`` loads after its flags (``bnd_st``)."""
    a = c["args"]
    e0 = c["tid"] * BND_ELEMS

    def at(i):
        return live.select(fx.Int32(i), fx.Int32(MASK_OOB // 4))

    def rs(x):
        return rsrc(x, MASK_OOB)

    fw_w = [ld4(rs(a["pfw"]), at(e0 // 2 + 4 * i)) for i in range(2)]
    al = [fx.Vector(bo.buffer_load(rs(a["alpha"]), at(e0 + 4 * i), vec_width=4, dtype=T.f32)) for i in range(4)]  # fmt: skip
    be = [fx.Vector(bo.buffer_load(rs(a["beta"]), at(e0 + 4 * i), vec_width=4, dtype=T.f32)) for i in range(4)]  # fmt: skip
    nw_w = [ld4(rs(a["npw"]), at(e0 // 2 + 4 * i)) for i in range(2)]
    return fw_w, al, be, None, nw_w


def bnd_st(c, t):
    """bnd task t's fp32 stream columns (``bnd_pre``'s ``st``: device scope)."""
    a = c["args"]
    e0 = c["tid"] * BND_ELEMS
    return [fx.Vector(bo.buffer_load(rsrc(a["res"]), t * HIDDEN + e0 + 4 * i, vec_width=4, dtype=T.f32, cache_modifier=CM_DEV)) for i in range(4)]  # fmt: skip


@flyc.jit
def stage_bnd(c, t, x_flag=None, x_put=None, prim=None, pre=None, st_lds=False):
    """(``prim``, layout.BND2: the task's usual CTA, else its second copy on the other die; both store only their own
    die's sentinel x copy, the usual one alone attn_out / res / aux.)
    bnd task t: the token's whole unpooled row (16 elements a thread, from every
    rank's pushes) through the post norm with input scale (eps 1e-8), the gated
    residual (the fp32 stream in place) and the next layer's pre-attention norm
    (eps 1e-5) -> ``attn_out``. On the last layer the stream is rounded to bf16
    before that norm (the model's final-norm input dtype): ``c["last"]`` compiles the
    rule in, else the launch's ``last`` argument selects it. ``x_flag`` (with
    ``x_put``, the next layer's mailbox): the next layer's K1 runs later in this
    launch; the token's flag."""
    tid, poll = c["tid"], c["poll"]
    bnd2 = BND2 and prim is not None  # (layout.BND2: from run_k3's BND2 branch, a merged launch's next-K1 bnd)
    own_unp = (
        c["unpl"] if UNP_FULL else c["own_unp"]
    )  # UNP_FULL: this rank's own whole rows (device scope)
    a = c["args"]
    e0 = tid * BND_ELEMS
    stamp(c, 40)  # (trace builds) the bnd task starts
    if const_expr(pre is None):
        fw_w, al, be, st, nw_w = bnd_pre(c, t)
    else:
        fw_w, al, be, st, nw_w = pre  # (BPRE: issued ahead of the fin flags' wait)
        if const_expr(st is None and st_lds):
            # (STE) the stream, copied into xcol by the fused unpool
            wait_lds_dma(0)
            sl = c["xcol"] + (STE_OFF + e0)
            st = [fx.Vector(fx.ptr_load(sl + 4 * i, result_type=_v(4))) for i in range(4)]
        elif const_expr(st is None):
            st = bnd_st(c, t)  # (the stream's flags were polled with the fin flags)
    stamp(c, 41)  # (trace builds) the bnd's own loads issued (its poll next)
    # (K3_BND_LATE: the re-arms after x's stores, before the task's last release; the K1_XDAF form only)
    late = K3_BND_LATE and K1_XDAF > 0 and x_flag is not None
    if const_expr(K3_SENT & 2 and late):
        sp = [(c["own_unp_s"], (t * HIDDEN + e0) // 2 + 4 * j, 4) for j in range(2)]
        got = site_mb(c, K3_BND_GAP).poll_sent_words(sp, rearm=False)
        stamp(c, 13)  # every rank's unpooled rows arrived (thread 0's columns)
        u = [bf2_f32(got[j][q])[h] for j in range(2) for q in range(4) for h in range(2)]
    elif const_expr(K3_SENT & 2):
        # (re-armed here: the x flag's release or the launch's end orders the re-arms ahead of the next pushes)
        got = site_mb(c, K3_BND_GAP).poll_sent_words([(c["own_unp_s"], (t * HIDDEN + e0) // 2 + 4 * j, 4) for j in range(2)])  # fmt: skip
        stamp(c, 13)  # every rank's unpooled rows arrived (thread 0's columns)
        u = [bf2_f32(got[j][q])[h] for j in range(2) for q in range(4) for h in range(2)]
    else:
        if const_expr(K3_BND_GAP > 0):
            poll = site_mb(c, K3_BND_GAP, dev=True).poll
        got = poll([(own_unp, (t * HIDDEN + e0) // 2 + 2 * j, 2) for j in range(4)])
        stamp(c, 13)  # every rank's unpooled rows arrived (thread 0's columns)
        u = [bf2_f32(got[j][q])[h] for j in range(4) for q in range(2) for h in range(2)]
    fw = [
        bf2_f32(fx.Int32(fw_w[k // 8][(k % 8) // 2]))[k % 2] for k in range(BND_ELEMS)
    ]
    pp = [bf16_round(u[k] * fw[k]) for k in range(BND_ELEMS)]
    ssp = pp[0] * pp[0]
    for k in range_constexpr(1, BND_ELEMS):
        ssp = ssp + pp[k] * pp[k]
    rstd = hw_rsq(block_sum(c, ssp, 0) / float(HIDDEN) + POST_EPS)
    stamp(c, 14)  # the post norm's sum
    nb = [bf16_round(pp[k] * rstd) for k in range(BND_ELEMS)]
    new = [
        fx.Float32(al[k // 4][k % 4]) * fx.Float32(st[k // 4][k % 4]) + fx.Float32(be[k // 4][k % 4]) * nb[k]
        for k in range(BND_ELEMS)
    ]  # fmt: skip
    # K1_XDAF: x as the next K1's tagged pairs, first; the stream after them (as BND_DRES)
    xdaf = K1_XDAF > 0 and x_flag is not None
    assert not (xdaf and c["defer_k1"]), "K1_XDAF and the deferred K1 norms"
    dres = (BND_DRES or xdaf) and x_flag is not None
    if const_expr(not dres):
        store_res(a, t, e0, new)
    if const_expr(c["last"]):
        pre = [bf16_round(v) for v in new]
    else:
        is_last = a["last"] != 0
        pre = [is_last.select(bf16_round(v), v) for v in new]
    ss2 = pre[0] * pre[0]
    for k in range_constexpr(1, BND_ELEMS):
        ss2 = ss2 + pre[k] * pre[k]
    rstd2 = hw_rsq(block_sum(c, ss2, 1) / float(HIDDEN) + RMS_EPS)
    if const_expr(c["defer_k1"]):
        if c["tid"] < 2:
            c["put"](c["nscal"], 2 * t + c["tid"], (c["tid"] == 0).select(rstd, rstd2))
    nw = [
        bf2_f32(fx.Int32(nw_w[k // 8][(k % 8) // 2]))[k % 2] for k in range(BND_ELEMS)
    ]
    stamp(c, 29)  # (trace builds) the pre-attention norm's sum
    if const_expr(xdaf):
        xw = [
            [bf16_pair(pre[k] * rstd2 * nw[k], pre[k + 1] * rstd2 * nw[k + 1]).bitcast(fx.Int32) for k in range(8 * i, 8 * i + 8, 2)]  # fmt: skip
            for i in range(2)
        ]
        # pair p of ``k1_xmb`` = x's word p (attn_out's), two pairs a 16 B store; no release: K1 polls the words
        xmb = Addr("k1_xmb", x_flag.space, x_flag.value + fx.Int64(K1_XMB_DELTA))
        if const_expr(K1_XSN):
            # (NEXTL_XS) x as plain words into the sentinel region: copy (parity of the next layer, die d) for each die
            xsn = Addr("k1_xsn_s", x_flag.space, x_flag.value + fx.Int64(K1_XSN_DELTA))
            xs_base = ((c["layer"] + 1) & 1) * (2 * K1_XSN_WORDS)
        if const_expr(K3_BNDJ & 1):
            # (K3_BNDJ 1) the wave's 256 x words through its LDS, then stored 16 B a lane, contiguous
            wl, w0 = bndj_wave(c, t)
            lane = c["lane"]
            for i in range_constexpr(2):
                fx.ptr_store(fx.Vector.from_elements([w.bitcast(fx.Float32) for w in xw[i]], fx.Float32), wl + (lane * 8 + 4 * i))  # fmt: skip
            rocdl.s_wait_dscnt(0)
            if const_expr(K1_XSN and bnd2):
                # (layout.BND2) this CTA's die's copy only (``pre_attn.x_poll_sent``'s die: XCD (block + c) & 7)
                my_die = cta_die()
                for r in range_constexpr(2):
                    v = fx.Vector(fx.ptr_load(wl + (r * 128 + lane * 4), result_type=_v(4)))
                    x_put.__self__.put_sent_words(xsn, xs_base + my_die * K1_XSN_WORDS + w0 + r * 128 + lane * 4, [v[q] for q in range(4)])  # fmt: skip
            elif const_expr(K1_XSN):
                # (NEXTL_XS) 16 B (4 words) a lane a store, both die copies, before attn_out (as the pairs)
                for r in range_constexpr(2):
                    v = fx.Vector(fx.ptr_load(wl + (r * 128 + lane * 4), result_type=_v(4)))
                    for d in range_constexpr(2):
                        x_put.__self__.put_sent_words(xsn, xs_base + d * K1_XSN_WORDS + w0 + r * 128 + lane * 4, [v[q] for q in range(4)])  # fmt: skip
            else:
                for r in range_constexpr(4):
                    v = fx.Vector(fx.ptr_load(wl + (r * 64 + lane * 2), result_type=_v(2)))
                    for rep in range_constexpr(K1_XREP):
                        x_put.__self__.put_words(xmb, rep * K1_XMB_PAIRS + w0 + r * 64 + lane * 2, [v[q].bitcast(fx.Int32) for q in range(2)])  # fmt: skip
            if const_expr(bnd2):
                b2_put, b2_flag0 = c["put"], c["bnd2f"]  # (hoisted: plain locals in the traced branches)
                if prim:
                    for r in range_constexpr(2):
                        vo = fx.Vector(fx.ptr_load(wl + (r * 128 + lane * 4), result_type=_v(4)))
                        bo.buffer_store(vo.bitcast(fx.Int32), rsrc(a["attn_out"]), w0 + r * 128 + lane * 4, cache_modifier=CM_DEV)  # fmt: skip
                else:
                    # (layout.BND2, the second copy) every thread's ``res`` loads were consumed by the x words it stored:
                    # past the barrier, flag the token so its usual CTA may overwrite the stream
                    lds_barrier()
                    if tid == 0:
                        b2_put(b2_flag0, t * FLAG_STRIDE, fx.Int32(1))
            else:
                for r in range_constexpr(2):
                    v = fx.Vector(fx.ptr_load(wl + (r * 128 + lane * 4), result_type=_v(4)))
                    bo.buffer_store(v.bitcast(fx.Int32), rsrc(a["attn_out"]), w0 + r * 128 + lane * 4, cache_modifier=CM_DEV)  # fmt: skip
        else:
            for i in range_constexpr(2):
                if const_expr(K1_XSN):
                    for d in range_constexpr(2):  # (NEXTL_XS) the 4 words, both die copies
                        x_put.__self__.put_sent_words(xsn, xs_base + d * K1_XSN_WORDS + (t * HIDDEN + e0) // 2 + 4 * i, xw[i])  # fmt: skip
                else:
                    for h in range_constexpr(2):
                        for rep in range_constexpr(K1_XREP):  # (K1_XREP copies: ``pre_attn.x_poll``)
                            x_put.__self__.put_words(xmb, rep * K1_XMB_PAIRS + (t * HIDDEN + e0) // 2 + 4 * i + 2 * h, xw[i][2 * h : 2 * h + 2])  # fmt: skip
            for i in range_constexpr(2):
                bo.buffer_store(fx.Vector.from_elements(xw[i], fx.Int32), rsrc(a["attn_out"]), (t * HIDDEN + e0) // 2 + 4 * i, cache_modifier=CM_DEV)  # fmt: skip
    else:
        for i in range_constexpr(2):
            words = [
                bf16_pair(pre[k] * rstd2 * nw[k], pre[k + 1] * rstd2 * nw[k + 1]).bitcast(
                    fx.Int32
                )
                for k in range(8 * i, 8 * i + 8, 2)
            ]
            bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), rsrc(a["attn_out"]), (t * HIDDEN + e0) // 2 + 4 * i, cache_modifier=CM_DEV)  # fmt: skip
    stamp(c, 30)  # (trace builds) x's stores issued
    if const_expr(xdaf):
        # (K1 reads the pairs, not attn_out, and no x flag: the stream's next reader is a later launch or, in a
        # layer loop, behind this CTA's next release, as BND_DRES's)
        if const_expr(late):
            c["mb"].rearm_sent_words(sp)
        if const_expr(bnd2):
            # (layout.BND2) the usual CTA alone: the stream and its release (the second copy stored sentinel words only),
            # once the second copy has read the old stream (its flag). (No method call on ``c`` inside the traced if: the
            # rewriter would carry ``c`` as branch state.)
            b2_rel = not (K3_BND_NOREL and c.get("ends_launch", False))
            b2_flag = c["bnd2f"]
            if prim:
                poll_flags(c, [(b2_flag, t * FLAG_STRIDE, 1)])
                if const_expr(K3_BNDJ & 2):
                    store_res_co(c, a, t, new)
                else:
                    store_res(a, t, e0, new)
                if const_expr(b2_rel):
                    release_stores()
        else:
            if const_expr(K3_BNDJ & 2):
                store_res_co(c, a, t, new)
            else:
                store_res(a, t, e0, new)
            if const_expr(not (K3_BND_NOREL and c.get("ends_launch", False) and not late)):
                release_stores()
        stamp(c, 31)  # (trace builds) the stores acknowledged
    elif const_expr(x_flag is not None):
        release_stores()
        stamp(c, 31)  # (trace builds) the stores acknowledged
        lds_barrier()
        if tid == 0:
            x_put(x_flag, t * FLAG_STRIDE, fx.Int32(1))
        # the stream behind the flag (gfx950's stage_bnd_64 alike): the release above waits for attn_out only, so
        # the next layer's K1 starts sooner. The stream's next reader is the next layer's K2 boundary (a later
        # launch, or later in a layer loop's): this CTA waits for these stores before its next task, whatever
        # flag that task raises (the boundary CTAs take no K1 GEMV work: nothing waits on them meanwhile)
        if const_expr(dres):
            store_res(a, t, e0, new)
            release_stores()
    if const_expr(c.get("aux_ld", 0) and bnd2):
        if prim & (a["aux"] != 0):  # (layout.BND2) the usual CTA alone
            store_aux(a["aux"], t, e0, new, c["aux_ld"])
    elif const_expr(c.get("aux_ld", 0)):
        # (the layer's aux slot; 0: it captures nothing)
        if a["aux"] != 0:
            store_aux(a["aux"], t, e0, new, c["aux_ld"])


def store_aux(aux, t, e0, new, aux_ld: int):
    """bnd (``LayerBuild.aux_ld``): the token's updated stream rounded to bf16 (this thread's BND_ELEMS columns) to
    the DFlash aux slot at ``aux`` (row t at t * aux_ld bf16 elements): the bits of ``aux[:, slot].copy_(stream)``
    after the launch (the same fp32 values, the same round-to-nearest-even) for every finite value; a NaN keeps its
    sign and payload here (v_cvt_pk_bf16_f32), where torch's conversion writes 0x7FC0. Behind the x flag: the aux's
    reader is the draft step, a later launch."""
    for i in range_constexpr(2):
        words = [bf16_pair(new[k], new[k + 1]).bitcast(fx.Int32) for k in range(8 * i, 8 * i + 8, 2)]
        bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), rsrc(aux), (t * aux_ld + e0) // 2 + 4 * i)  # fmt: skip


def store_res(a, t, e0, new):
    """bnd: the token's updated fp32 stream (this thread's BND_ELEMS columns) to ``res``."""
    for i in range_constexpr(4):
        bo.buffer_store(fx.Vector.from_elements(new[4 * i : 4 * i + 4], fx.Float32), rsrc(a["res"]), t * HIDDEN + e0 + 4 * i, cache_modifier=CM_DEV)  # fmt: skip


def bndj_wave(c, t):
    """(K3_BNDJ) this wave's LDS (``xcol`` + BNDJ_WAVE_FLOATS a wave: its 256 x words, then its 512 stream columns)
    and its first x word of token ``t`` (the wave's threads hold columns 512 wave .. + 512)."""
    wave = c["wave"]
    return c["xcol"] + wave * BNDJ_WAVE_FLOATS, (t * HIDDEN + wave * (WAVE * BND_ELEMS)) // 2


def store_res_co(c, a, t, new):
    """(K3_BNDJ 2) ``store_res`` through the wave's LDS: the wave's 512 columns stored 16 B a lane, contiguous."""
    wl, _ = bndj_wave(c, t)
    wl = wl + 256
    lane, wave = c["lane"], c["wave"]
    for i in range_constexpr(4):
        fx.ptr_store(fx.Vector.from_elements(new[4 * i : 4 * i + 4], fx.Float32), wl + (lane * BND_ELEMS + 4 * i))
    rocdl.s_wait_dscnt(0)
    c0 = t * HIDDEN + wave * (WAVE * BND_ELEMS)
    for r in range_constexpr(4):
        v = fx.Vector(fx.ptr_load(wl + (r * 128 + lane * 4), result_type=_v(4)))
        bo.buffer_store(v, rsrc(a["res"]), c0 + r * 128 + lane * 4, cache_modifier=CM_DEV)


# ---------------------------------------------------------------- the launch's order
@flyc.jit
def run_k3(
    c,
    route_flag=None,
    xin_flag=None,
    x_flag=None,
    x_put=None,
    res_flag=None,
    ids_mb=None,
    sc_mb=None,
):
    """K3's stages on this CTA. ``route_flag`` / ``xin_flag`` (mailbox regions):
    the routing and the expert input were written earlier in this launch, flagged a
    token each. ``x_flag`` / ``x_put``: see ``stage_bnd``. ``res_flag`` = (region,
    count): K2's boundary parts flag their stream columns. ``ids_mb``: K2's tagged picks,
    the tagged scores behind them (``PLAN_IDX``: the plan and the fin tasks poll them;
    ``sc_mb``, the gfx950 build's TP-expert hand-off, is not taken on gfx1250)."""
    S, bid = c["S"], c["bid"]
    b = c["bases"]
    AP = c["ar_parts"]
    yd_fin = c.get("yd", False)  # (K3_YD's fin form; read here: no ``c.get`` inside the traced fin branches)
    bx = c.get("bx", False)  # (layout.BX: set by ``layer.build_layer`` on a merged launch's K3 with a next K1)
    fp8u = c.get("fp8_unpool", False)  # (K3Build.fp8_unpool)
    stamp(c, 0)
    if const_expr(c.get("buddy", False)):
        # the buddy copies' addresses: this layer's row of ``k3_budtab`` (plain loads: the host wrote it)
        assert c.get("layer") is not None and c.get("budtab") is not None
        row = (c["layer"] % LAYER_SLOTS) * 4
        for j, name in enumerate(("w13b", "s13b", "w2b", "s2b")):
            c["args"][name] = load_ptr64(c["budtab"].value, row + j)
    if const_expr(K3_PLAIN and route_flag is None):
        c["entry_plain"] = True  # (the routing and the expert input come from earlier launches)
    late_res = res_flag is not None and not c["defer_k1"]
    res_flags = (
        [(res_flag[0], 0, res_flag[1], FLAG_STRIDE)]
        if res_flag is not None and not late_res
        else []
    )
    early = (
        PF_EXP
        and K3_WAVE == 2
        and route_flag is not None
        and not c.get("bf16_exp", False)
    )  # the routing's wait apart (``stage_ug_pre``)
    pfx = (
        K3_PFX > 0
        and not c.get("no_pfx", False)  # (``LayerLoopBuild.pfx`` False)
        and not early
        and K3_WAVE == 2
        and c["xq_pre"]
        and PLAN_IDX
        and ids_mb is not None
        and route_flag is not None
        and not c.get("bf16_exp", False)
        and K3_PROBE_TILES == 4
    )  # the plan and the ug prologue ahead of the expert input's wait (``pfx_stage_x``; with buddy, its owner map too)
    if const_expr(route_flag is not None):
        c["pw_loads"] = plan_pw_loads(
            c
        )  # (the plan's weight loads, ahead of the flags' wait)
        if const_expr(early):
            poll_flags(c, [(route_flag, 0, S, FLAG_STRIDE)])
        elif const_expr(pfx):
            # the tagged picks alone (wave 0); the expert input and the stream flags wait for the ug's x staging
            c["plan_idx"] = ids_mb
            mf = maskf_on(c, True)
            if const_expr(mf and K3_MASKF == 1):
                maskf_prologue(c)  # (the mask words land before the picks)
            plan_picks_poll(c)
            lds_barrier()
            if const_expr(mf and K3_MASKF == 2):
                maskf_prologue(c)
            c["picks_staged"] = True
            if const_expr(c.get("xins") is not None):
                c["pfx_wait"] = res_flags  # (K2_XINS) the input from its sentinel words (``xins_stage``)
            else:
                c["pfx_wait"] = [(xin_flag, xnd_flag0(c), S, FLAG_STRIDE)] + res_flags
            assert S + sum(f[2] for f in res_flags) <= WAVE, "K3_PFX: the input's flags on wave 0"
        elif const_expr(PLAN_IDX and ids_mb is not None):
            # the plan polls the tagged picks itself (``stage_plan``), and the fin tasks the tagged picks and
            # scores (``stage_fin``): nothing here reads the route task's plain stores, which its flag covers
            c["plan_idx"] = ids_mb
            poll_flags(c, [(xin_flag, xnd_flag0(c), S, FLAG_STRIDE)] + res_flags)
            if const_expr(K3_WAVE == 2 and c["xq_pre"]):
                # the expert input is staged while the picks are still on their way (the routing comes last)
                if const_expr(plan_ovl(S)):
                    xv = xq_all_loads(c)
                    plan_picks_poll(
                        c
                    )  # (behind the staging loads; its stores before the staging's barrier)
                    stage_xq_all(c, xv)
                    c["picks_staged"] = True
                else:
                    stage_xq_all(c, xq_all_loads(c))
                c["xq_staged"] = True
        else:
            poll_flags(
                c,
                [(route_flag, 0, S, FLAG_STRIDE), (xin_flag, xnd_flag0(c), S, FLAG_STRIDE)]
                + res_flags,
            )
    stamp(
        c, 1
    )  # the routing (PF_EXP) / routing and expert input arrived (a merged launch) / entry
    n_tiles = stage_plan(c)
    stamp(c, 2)  # the plan built
    prk = up3j2_probe_loads(c, K3_UP3J2_PROBEK, 1) if K3_UP3J2_PROBEK else None  # (ISA probe: live through K3)
    if const_expr(early):
        stage_ug_pre(c, n_tiles)
        poll_flags(c, [(xin_flag, xnd_flag0(c), S, FLAG_STRIDE)] + res_flags)
        stamp(c, 18)  # the expert input arrived (PF_EXP)
    if const_expr(c.get("bf16_exp", False)):
        assert S <= XS_LDS_MAX, f"bf16_exp supports S <= {XS_LDS_MAX}, got {S}"
        if n_tiles > 0:
            stage_ug_bf16(c, n_tiles)
        stamp(c, 3)  # this CTA's ug items done
        if n_tiles > 0:
            stage_dn_bf16(c, n_tiles)
    elif const_expr(K3_WAVE == 2):
        assert c["xq_pre"], (
            "the wave-owned expert items read the staged MX FP8 x (xq_pre)"
        )
        if const_expr(K3_UGQ and not early and not pfx and K3_PROBE_TILES == 4):
            stage_ug_a(c, n_tiles)
        else:
            stage_ug_r(c, n_tiles, issued=early)
        stamp(c, 3)  # this CTA's ug items done
        if const_expr(l1_on(S)):
            if n_tiles <= L1_TILES:
                stage_l1_dn(c, n_tiles)
                stamp(c, 12)  # (L1FFN) this CTA's partials and their flags out
                stage_l1_red(c, n_tiles)
            else:
                if const_expr(K3_DNQ):
                    stage_dn_a(c, n_tiles)
                else:
                    stage_dn_r(c, n_tiles)
        elif const_expr(K3_DNQ):
            stage_dn_a(c, n_tiles)
        else:
            stage_dn_r(c, n_tiles)
    elif const_expr(K3_WAVE == 1):
        assert c["xq_pre"], (
            "the wave-owned expert items read the staged MX FP8 x (xq_pre)"
        )
        stage_ug_w(c, n_tiles)
        stamp(c, 3)  # this CTA's ug items done
        stage_dn_w(c, n_tiles)
    else:
        dn_first = (stage_ug2 if K3_SLOTS == 2 else stage_ug)(c, n_tiles)
        stamp(c, 3)  # this CTA's ug items done
        (stage_dn2 if K3_SLOTS == 2 else stage_dn)(c, n_tiles, dn_first)
    stamp(c, 4)  # this CTA's dn items done
    drf = b.get("drf", False)
    # (BPRE) a boundary CTA's own loads go out with the unpooler's first weights
    bnd_plain = not any((bx, drf, BND2 and x_flag is not None))
    bpre_on = all((fp8u, UNP_FULL, not K3_UP3J2, not K3_UP3, bnd_plain))
    resp_on = bpre_on and late_res
    # (STE) the bnd CTAs' stream staged in xcol by the fused unpool
    ste_on = all((resp_on, unp_fuse_on(b, fp8u), k3_lds_floats()["xcol"] >= STE_OFF + BND_ELEMS * THREADS))
    if const_expr(K3_FDIE):
        # (K3_FDIE) the fin / unpool / bnd roles by die: every role test below takes the post-dn id
        assert not (drf or UNP_FULL or K3_UP3 or yd_fin), "K3_FDIE: the UNP_FULL=0 stage_fin / stage_unpool form"
        c["fbid"] = k3_fslot(bid)
        bid = c["fbid"]
    if const_expr(drf):
        # (K3_DRF) the fin task a die: this CTA's role from its die (the launch's rotation, read once)
        assert yd_fin, "K3_DRF: the YD fin form"
        c["drf_rot"] = hw_rotation()
        is_fin, fj, fdd = drf_role(c)
    else:
        is_fin = (bid >= b["fin0"]) & (bid < b["fin0"] + S * AP)
    if const_expr(K3_LEAF == 3):
        c["leaf_rot"] = c["drf_rot"] if drf else hw_rotation()  # (K3_LEAF = 3) the slots' die map

    def fin_task():
        # (the fin task's (t, part[, die]), built where the fin runs: the knob-off IR order)
        if const_expr(drf):
            return fj // AP, fj % AP, fdd
        return (bid - b["fin0"]) // AP, (bid - b["fin0"]) % AP
    if const_expr(K3_UP3J2):
        # every CTA unpools its 2 jobs; a fin CTA issues its jobs' weights after (1) or before (2) its fin task
        if const_expr(K3_UP3J2 == 2):
            if const_expr(K3_UNPW_BAR):
                lds_barrier()  # every wave's dn items streamed before any of the unpooler's loads
            w0 = unp_w_loads(c, unp_gtask(c, 0)[1])
            up3_w_copies(c, unp_gtask(c, 1)[1])
        if const_expr(K3_UP3J2 == 3):
            # the plan's busiest flag (CTA-uniform): 0 -> the weights now (as 2), 1 -> after the fin task (as 1)
            busy = uniform(fx.ptr_load(c["cnt_of"] + J3_FLAG))
            w0 = [fx.Vector.filled(8, 0, fx.Int32) for _ in range(UNP_STEPS)]  # (the branches' carried template)
            if const_expr(K3_J3S > 0):
                # (K3_J3S) far: both jobs now; near (busiest excluded): job 1's ring now, job 0 after the fin task
                near = uniform(fx.ptr_load(c["cnt_of"] + J3S_FLAG))
                if near == fx.Int32(0):
                    if const_expr(K3_UNPW_BAR):
                        lds_barrier()
                    w0 = unp_w_loads(c, unp_gtask(c, 0)[1])
                if busy == fx.Int32(0):
                    if const_expr(K3_UNPW_BAR):
                        if near != fx.Int32(0):
                            lds_barrier()  # (far ranks had theirs before job 0)
                    up3_w_copies(c, unp_gtask(c, 1)[1])
            if const_expr(K3_J3S == 0):
                if busy == fx.Int32(0):
                    if const_expr(K3_UNPW_BAR):
                        lds_barrier()
                    w0 = unp_w_loads(c, unp_gtask(c, 0)[1])
                    up3_w_copies(c, unp_gtask(c, 1)[1])
            if const_expr(K3_FDR > 0):
                # (K3_FDR) the busiest rank's fin CTAs: job 1's first K3_FDR ring rows now (CTA-uniform condition)
                if is_fin.select(busy, fx.Int32(0)) != fx.Int32(0):
                    if const_expr(K3_UNPW_BAR):
                        lds_barrier()
                    up3_w_copies_rows(c, unp_gtask(c, 1)[1], 0, K3_FDR)
            if const_expr(K3_FDJ0 > 0):
                # (K3_FDJ0) the busiest rank's fin CTAs: job 0's first K3_FDJ0 K steps now (CTA-uniform condition)
                if is_fin.select(busy, fx.Int32(0)) != fx.Int32(0):
                    if const_expr(K3_UNPW_BAR):
                        lds_barrier()
                    w0 = unp_w_loads_steps(c, unp_gtask(c, 0)[1], 0, K3_FDJ0) + w0[K3_FDJ0:]
        if is_fin:
            if const_expr(yd_fin):
                stage_fin_yd(c, *fin_task())
            if const_expr(not yd_fin):
                stage_fin(c, *fin_task())
            stamp(c, 5)  # the fin task done (fin CTAs)
        if const_expr(K3_UP3J2 == 1):
            if const_expr(K3_UNPW_BAR):
                lds_barrier()  # every wave's dn items streamed before any of the unpooler's loads
            w0 = unp_w_loads(c, unp_gtask(c, 0)[1])
        if const_expr(K3_UP3J2 == 3):
            if const_expr(K3_H2HOLD > 0):
                # (K3_H2HOLD) the busiest rank's CTAs without a fin task: the pushes' landing first
                if is_fin.select(fx.Int32(0), busy) != fx.Int32(0):
                    h2_hold()
            if const_expr(K3_J3S > 0):
                if near != fx.Int32(0):
                    if const_expr(K3_UNPW_BAR):
                        lds_barrier()
                    w0 = unp_w_loads(c, unp_gtask(c, 0)[1])
                if busy != fx.Int32(0):
                    up3_w_copies(c, unp_gtask(c, 1)[1])
            if const_expr(K3_J3S == 0):
                if busy != fx.Int32(0):
                    if const_expr(K3_UNPW_BAR):
                        lds_barrier()
                    if const_expr(K3_FDJ0 == UNP_STEPS):
                        if is_fin.select(fx.Int32(0), fx.Int32(1)) != fx.Int32(0):
                            w0 = unp_w_loads(c, unp_gtask(c, 0)[1])  # (a fin CTA's job 0 went before its fin task)
                    if const_expr(0 < K3_FDJ0 < UNP_STEPS):
                        if is_fin:
                            w0 = w0[:K3_FDJ0] + unp_w_loads_steps(c, unp_gtask(c, 0)[1], K3_FDJ0, UNP_STEPS)
                        else:
                            w0 = unp_w_loads(c, unp_gtask(c, 0)[1])
                    if const_expr(K3_FDJ0 == 0):
                        w0 = unp_w_loads(c, unp_gtask(c, 0)[1])
                    if const_expr(0 < K3_FDR < UNP_ROWS):
                        if is_fin:
                            up3_w_copies_rows(c, unp_gtask(c, 1)[1], K3_FDR, UNP_ROWS - K3_FDR)
                        else:
                            up3_w_copies(c, unp_gtask(c, 1)[1])
                    if const_expr(K3_FDR == UNP_ROWS):
                        if is_fin.select(fx.Int32(0), fx.Int32(1)) != fx.Int32(0):
                            up3_w_copies(c, unp_gtask(c, 1)[1])  # (a fin CTA's whole ring went before its fin task)
                    if const_expr(K3_FDR == 0):
                        up3_w_copies(c, unp_gtask(c, 1)[1])
        pru = up3j2_probe_loads(c, K3_UP3J2_PROBE, 2) if K3_UP3J2_PROBE else None  # (ISA probe: live through unpool)
        stage_unpool3(c, w0, issued=K3_UP3J2 >= 2)
        if const_expr(K3_UP3J2_PROBE > 0):
            up3j2_probe_sink(c, pru)
        if const_expr(K3_UP3J2_PROBEK > 0):
            up3j2_probe_sink(c, prk)
        if const_expr(drf):
            if is_fin:
                if fdd == 0:
                    stage_fin_rearm(c, fj // AP, fj % AP)  # (after the CTA's unpool: off its unpool path)
    elif const_expr(K3_UP3):
        if is_fin:
            if const_expr(yd_fin):
                stage_fin_yd(c, *fin_task())
            if const_expr(not yd_fin):
                stage_fin(c, *fin_task())
            stamp(c, 5)  # the fin task done (fin CTAs)
            if const_expr(drf):
                if fdd == 0:
                    stage_fin_rearm(c, fj // AP, fj % AP)  # (no unpool job on a fin CTA here)
        else:
            if const_expr(K3_UNPW_BAR):
                lds_barrier()  # every wave's dn items streamed before any of the unpooler's loads
            stage_unpool3(c, unp_w_loads(c, unp_gtask(c, 0)[1]))
    elif const_expr(UNP_FULL or S >= 8):
        if const_expr(K3_UNPW_BAR):
            lds_barrier()  # every wave's dn items streamed before any of the unpooler's loads (``K3_UNPW_BAR``)
            stamp(c, 25)  # (trace builds) every wave's dn items done
        first_w = unp_w_loads(c, unp_gtask(c, 0, before_fin=True)[1])
        second_w = None
        if const_expr(fp8u and b["ku"] == 2):
            second_w = unp_w_loads(c, unp_gtask(c, 1, before_fin=True)[1])  # (WRES)
        stamp(c, 28)  # (trace builds) the unpooler's first loads issued
        bpre = None
        resp_bnd, resp_flags, t_bnd_ = None, None, None
        if const_expr(bpre_on):
            # (BPRE) the plain bnd placement's task of this CTA: its own loads now (elsewhere masked)
            bnd0_ = b["bnd0"]
            is_bnd_ = (bid < S) if bnd0_ == 0 else ((bid >= bnd0_) & (bid < bnd0_ + S))
            t_bnd_ = fx.min(fx.max(bid - bnd0_, fx.Int32(0)), fx.Int32(S - 1))
            if const_expr(resp_on):
                # K2's stream is flagged late: its loads wait for its flags (polled with the fin flags on bnd CTAs)
                assert BLOCKS <= b["unp_jobs"], ("BPRE: every CTA polls the fin flags", b["unp_jobs"])
                bpre = bnd_pre_nost(c, is_bnd_)
                resp_bnd, resp_flags = is_bnd_, [(res_flag[0], 0, res_flag[1], FLAG_STRIDE)]
            else:
                bpre = bnd_pre(c, t_bnd_, live=is_bnd_)
            stamp(c, 42)  # (trace builds) BPRE: the bnd's own loads issued (every CTA: masked)
        if is_fin:
            if const_expr(yd_fin):
                stage_fin_yd(c, *fin_task())
            if const_expr(not yd_fin):
                stage_fin(c, *fin_task())
        stamp(c, 5)  # the fin task done (fin CTAs)
        if const_expr(resp_on):
            stage_unpool(c, first_w, second_w, resp_bnd, resp_flags, t_bnd_ if ste_on else None)
        else:
            stage_unpool(c, first_w, second_w)
        if const_expr(drf):
            if is_fin & (fdd == 0):
                stage_fin_rearm(c, fj // AP, fj % AP)  # (after the CTA's unpool: off its rows' path)
    else:
        if is_fin:
            if const_expr(yd_fin):
                stage_fin_yd(c, *fin_task())
            if const_expr(not yd_fin):
                stage_fin(c, *fin_task())
            stamp(c, 5)  # the fin task done (fin CTAs)
        else:
            # the unpool CTAs' first job's weights go out now, behind nothing, so the fin
            # hops stream them; fin CTAs skip unp_w_loads and do not carry first_w live
            if const_expr(K3_UNPW_BAR):
                lds_barrier()
            stage_unpool(c, unp_w_loads(c, unp_gtask(c, 0, before_fin=True)[1]))
    stamp(c, 6)  # the unpool job(s) done (unpool CTAs)
    bnd0 = b["bnd0"]
    if const_expr(bx):
        # (layout.BX) no bnd task: the next K1's CTAs read the unpooled rows themselves (``pre_attn.bx_x`` /
        # ``bx_store``), and the bnd CTAs reach K1 as its storers; the stream flags are polled there
        assert x_flag is not None and not drf and not c["defer_k1"] and bnd0 == c["S"], (bnd0, drf)
    elif const_expr(drf and bnd0 != 0 and l3_on(b)):
        # (K3_L3) bnd task i on today's CTA (the die-1 block of today's fin task i), whatever this layer's window
        is_bnd, bj = l3_bnd_role(c)
        if is_bnd:
            if const_expr(late_res):
                poll_flags(c, [(res_flag[0], 0, res_flag[1], FLAG_STRIDE)])
            stage_bnd(c, bj, x_flag, x_put)
    elif const_expr(drf and bnd0 != 0):
        # (K3_DRF, BND_FIN) bnd task i on the die-1 copy of fin task i (no die-0 copy: those re-arm)
        if is_fin & (fdd == 1) & (fj < S):
            if const_expr(late_res):
                poll_flags(c, [(res_flag[0], 0, res_flag[1], FLAG_STRIDE)])
            stage_bnd(c, fj, x_flag, x_put)
    elif const_expr(BND2 and x_flag is not None):
        # (layout.BND2) token t on its usual CTA bnd0 + t and on CTA bnd0 + 8 + ((t + 4) & 7) (XCD 4 away: the other die)
        assert S == 8 and bnd0 == 8 and K1_XDAF == 2 and K1_XSN and K3_BNDJ & 1 and not c["defer_k1"], ("BND2: 8 rows, BND_FIN, NEXTL_XS, BNDJ", S, bnd0)
        b_prim = (bid >= bnd0) & (bid < bnd0 + 8)
        b_sec = (bid >= bnd0 + 8) & (bid < bnd0 + 16)
        if b_prim | b_sec:
            if const_expr(late_res):
                poll_flags(c, [(res_flag[0], 0, res_flag[1], FLAG_STRIDE)])
            stage_bnd(c, b_prim.select(bid - bnd0, (bid - bnd0 - 8 + 4) & 7), x_flag, x_put, prim=b_prim)
    elif (bid < S) if bnd0 == 0 else ((bid >= bnd0) & (bid < bnd0 + S)):
        if const_expr(late_res and not resp_on):
            poll_flags(c, [(res_flag[0], 0, res_flag[1], FLAG_STRIDE)])
        if const_expr(bpre_on):
            stage_bnd(c, bid if bnd0 == 0 else bid - bnd0, x_flag, x_put, pre=bpre, st_lds=ste_on)
        else:
            stage_bnd(c, bid if bnd0 == 0 else bid - bnd0, x_flag, x_put)
    stamp(c, 7)  # the boundary done (end)
