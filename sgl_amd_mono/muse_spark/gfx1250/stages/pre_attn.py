# SPDX-License-Identifier: Apache-2.0
"""K1: one Muse Spark layer's attention front, the normed input through the KV
cache write, for S = ``tokens`` rows (a token each; 8 consecutive rows a request)::

    x (bf16: the layer's attention input, the previous boundary's pre-norm)
      -> q | k | v | gate GEMV on the bf16 weight (fp32 WMMA accumulate, one
         bf16 rounding, as the split-K GEMM of ``qkv_proj_qk_norm_rope_cache``)
      -> q, k: per-head RMSNorm without weight (eps 1e-5, bf16); q then scaled by
         qk_scale_factor and rounded; then interleaved RoPE in the layers that
         have one, with bf16 cos / sin and each product rounded, as the fused
         kernel of the ROCm model does
      -> q, k, v, gate out (bf16); K / V -> the layer's page-16 NHD fp8 cache
         (unit KV scale, checked at bind; the sliding layers' slots through the
         SWA pool's full-to-SWA table)

Stage 1 is the GEMV tasks: row groups of ``G_TILES`` WMMA tiles x ``K_PARTS`` K
parts, exactly one a CTA (``layout._k1_split``); a task streams its weights (held
in registers over the token tiles, one token tile at a time) and its K part of
every token's x (straight from memory), its fp32 partials go to slot ``part`` of
the ``k1_part`` mailbox (a pair a (part, token, row)). Stage 2 is a head
task a q, k or v head on CTAs ``HT0`` .. and a gate task a q head after them, each
summing a row's sixteen slots in order (one poll round) and rounding once, 32
tokens a pass on 16 lanes of 4 dims. Dependencies only point
from stage 2 to stage 1 and all CTAs are co-resident, so every wait makes
progress.
"""

import functools
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.mx import clamp_fp8
from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    CM_SYS,
    WAVE_OFFSETS,
    wait_stores,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    fp8_pack4,
    fp8_words_to_bf16_pk8,
    hw_rsq,
    rsrc,
    uniform,
    uniform64,
    wmma_bf16,
    wmma_row_sum,
    xshfl,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES
from sgl_amd_mono.common.sync import MASK_OOB, POLL_MAX, SENT, Mailbox
from sgl_amd_mono.muse_spark.gfx1250.config import (
    TP,
    G_OFF,
    HEAD_DIM,
    HIDDEN,
    K_OFF,
    K1W,
    PAGE,
    WINDOW,
    KV_K,
    LOCAL_KV_HEADS,
    LOCAL_Q_HEADS,
    MAX_TOKENS,
    POST_EPS,
    Q_K,
    QK_SCALE,
    QKVG_ROWS,
    RMS_EPS,
    V_OFF,
)
from sgl_amd_mono.muse_spark.gfx1250.device import (
    FLAG_STRIDE,
    K1_RV,
    PF_LINE,
    PIPE2,
    ROT,
    acquire_loads,
    async_copy16,
    gstore_dev,
    gstore_raw,
    hw_rotation,
    l2_prefetch_gvs,
    l2_prefetch_plain_gvs,
    KVT0,
    lds_addr,
    lds_load16,
    poll_flags,
    release_stores,
    stamp,
    wait_lds_dma,
)
QD_ROT = int(ROT) if ROT in tuple("01234567") else 0  # (QDIE) the role rotation the attention's DM placement uses
from sgl_amd_mono.muse_spark.gfx1250.layout import (
    ACC,
    ATTN_CHUNK,
    BND2,
    BX,
    BX_WAVES,
    ELEMS,
    G_ROWS,
    G_TILES,
    GATE_TASKS,
    GEMV_TASKS,
    GT0,
    HEAD_TASKS,
    HT0,
    K1_XDAF,
    K1_XMB_PAIRS,
    K1_XREP,
    K1_XSN,
    K1_PSN,
    PSN_WORDS,
    K1_XSN_WORDS,
    K1_XSP,
    K_PART,
    K_PARTS,
    K_PER_WAVE,
    K_STEP,
    K_STEPS,
    PARTS,
    QT0,
    RED_FLOATS,
    ROWS,
    SECOND_TASKS,
    TILE,
    TOKEN_LANES,
    TOKENS_PER_PASS,
    token_passes,
    token_tiles,
    kvp_word,
)
from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import lds_barrier, store_aux, store_res

KV5_PAGE = 64  # keys a page of the bf16 vectorized_5d cache (``stage_head``)
# SGLANG_AMD_MONO_K1_HPF (merged launches, K1_RES form; default 1): a K1 thread's head-task gathers (its token's
# position and cache slot, the SWA map entry, the RoPE cos / sin) are loaded at K1's entry and after the RES tiles
# land, under the x wait, instead of after the GEMV (two dependent round trips before the head task's first poll).
# 0: the loads in ``stage_head``.
K1_HPF = os.environ.get("SGLANG_AMD_MONO_K1_HPF", "1") == "1"
# SGLANG_AMD_MONO_K1_HPFN (merged launches without the K1_RES form; default 0): K1_HPF's gathers on the ring form. At
# TP8 (K1_RES off) the head tasks loaded them after the GEMV: a q / v head task ended ~3.6-4.2 us after its GEMV
# (gate tasks, no gathers: ~2), the launch's last CTAs (npes-1 trace, 12-24).
K1_HPFN = os.environ.get("SGLANG_AMD_MONO_K1_HPFN", "0") == "1"
# SGLANG_AMD_MONO_K1_HSPLIT (default 1: off): a head / gate task's fan-in over this many thread groups (8 tokens x 16
# lanes use 128 of the CTA's 512 threads): group g polls K parts g PARTS / n .., 2 PARTS / n specs a thread instead of
# 2 PARTS (32 at TP8: a round's 32 loads a thread, every pair every round), the raw values meet in LDS and group 0 sums
# them in slot order (bitwise ``half_sum``).
K1_HSPLIT = int(os.environ.get("SGLANG_AMD_MONO_K1_HSPLIT", "1"))
# SGLANG_AMD_MONO_K1_HGAP (default 2): the head / gate tasks poll the K parts' partials with masked re-polls (only the
# stale pairs) and this s_sleep between rounds (each pair has one reader); 0: ``Mailbox.poll`` at the mailbox's
# DEV_GAP, every pair every round.
K1_HGAP = int(os.environ.get("SGLANG_AMD_MONO_K1_HGAP", "2"))
# SGLANG_AMD_MONO_K1_XGAP (K1_XDAF; default 0): the s_sleep between the x pairs' masked re-polls (0: DEV_GAP)
K1_XGAP = int(os.environ.get("SGLANG_AMD_MONO_K1_XGAP", "0"))
# SGLANG_AMD_MONO_K1_XPF (K1_XDAF; default 1): the x pairs' first round with plain loads, the stale pairs re-polled at
# device scope (``Mailbox.poll_masked(plain_first)``): a K part's 31 K1 CTAs mostly reach the x poll after the
# boundary stored x, and their device-scope reads of the same lines serialize at the memory side
K1_XPF = os.environ.get("SGLANG_AMD_MONO_K1_XPF", "1") == "1"
# SGLANG_AMD_MONO_K1_HPIPE (K1_HGAP > 0; default 1): the head / gate tasks' masked partial polls keep two rounds in
# flight (``Mailbox.poll_masked_pipe``): a round goes out about every half round trip, not every round trip + sleep
K1_HPIPE = os.environ.get("SGLANG_AMD_MONO_K1_HPIPE", "1") == "1"
# SGLANG_AMD_MONO_K1_FK12 (default 0; FCAMP 754babf's fan-in, opt-in here): a head task's first fan-in round from the
# cache. A K part's partial pair is stored once (value and tag in one store), so a pair whose tag is current holds this
# launch's value at any scope: the task takes every landed partial with a plain load, and only where a pair is still
# stale falls back to the device poll (``half_sum_fast`` + the caller's fallback). The same sum order (bitwise)
K1_FK12 = os.environ.get("SGLANG_AMD_MONO_K1_FK12", "0") == "1"
# SGLANG_AMD_MONO_K1_KVR (attention lv bit 39, HC; default 0): K1's 4 k / v head tasks on the highest CTAs below the
# 16 merge CTAs that are not late (attention jobs fill from CTA 0), so no attention CTA carries a K1 head tail
K1_KVR = os.environ.get("SGLANG_AMD_MONO_K1_KVR", "0") == "1"
# SGLANG_AMD_MONO_K1_PACK (K1_RV, one token tile of at most 8 tokens; default 1): a WMMA accumulator's lanes l % 16 >= 8
# hold token columns 8..15, which at S <= 8 are clamped copies the wave-order sum never reads. Tiles 2p and 2p + 1 go
# to LDS as one packed vector: lanes l % 16 < 8 tile 2p's, lanes l % 16 >= 8 tile 2p + 1's lane l - 8 (DPP row_shr:8,
# banks 2-3): half the accumulator bytes into LDS, the same values summed in the same order.
K1_PACK = os.environ.get("SGLANG_AMD_MONO_K1_PACK", "1") == "1"
# SGLANG_AMD_MONO_K1_FPL (K1_RES + K1_XDAF; default 0: the merged layer spills with it, 256 VGPR / 25 spill / 88 priv,
# off 255 / 0): a wave reads its resident tiles' WMMA A fragments from LDS
# into VGPRs before the x poll (``res_issue`` waited for the wave's own copies; a wave reads only its own slice), not
# after x lands: the CTA's ~160 KB of fragment reads leave the x -> WMMA path. The same fragments, the same WMMAs in
# the same order (bitwise).
K1_FPL = os.environ.get("SGLANG_AMD_MONO_K1_FPL", "0") == "1"
# SGLANG_AMD_MONO_K1_DOM (merged launches, TP4 8 rows: 8 K parts, 72 tasks of 4 tiles, the boundary CTAs 8..15 late;
# default 1): the GEMV spread and the head / gate tasks by die. Block b runs on XCD u = (b + c) & 7, die u >> 2
# (``device.hw_rotation``; a rotated role's XCD is known at build: ``dom_rotation``). A die's 124 GEMV CTAs compute
# every K part of its half of the row tiles (tasks 36 d .. 36 d + 35, tiles 144 d ..) and its 36 task CTAs (b < 72)
# run those tasks, so a task's 8 partials come from its own die (in-GPU hand-off same die ~0.3 vs other die ~0.65 us
# idle, 0.6 vs 1.1 loaded: analysis/handoff_rootcause.md 5). A CTA's tile count is ``spread_tiles``' (by b / 8
# alone), so ``pf_alias`` holds; every (tile, part) is the same sum.
K1_DOM = os.environ.get("SGLANG_AMD_MONO_K1_DOM", "1") == "1"
# SGLANG_AMD_MONO_K1_RS (K1_RES; default 1): a CTA copies only its own tiles into the RES slots. The spread's slots
# past a CTA's count held row 0 (valid bytes, never read), so a 9-tile CTA streamed 10 tiles at the CU's async-copy
# rate (~72 GB/s/CU: ~0.4 us a 32 KB tile); the late-entry CTAs' RES stream gates the GEMV (``res_issue``).
K1_RS = os.environ.get("SGLANG_AMD_MONO_K1_RS", "1") == "1"
# SGLANG_AMD_MONO_K1_XV (K1_DOM's shape and K3's CTA map below; default 0): the most row tiles an early CTA holds in
# VGPRs on top of its RES slots. In a merged launch the K3 unpool CTAs (0 .. S and unp0 ..) reach K1 ~1.5 us before
# the boundary's x and need ~0.4 us a tile to land their RES slots (~72 GB/s/CU), while the fin CTAs past the boundary's
# and the CTAs past the unpool jobs arrive >= 7 us early: the early CTAs take a tile or two more, loaded straight
# into the WMMA operand registers on arrival, and the late ones fewer (``k1_plan``). 0: K1_DOM's spread.
K1_XV = int(os.environ.get("SGLANG_AMD_MONO_K1_XV", "0"))
# SGLANG_AMD_MONO_K1_XA (K1_XV's plan, K1_RS, K1_XDAF, 8 rows; default 1): a CTA with at most XA_SLOT RES tiles (the
# late unpool CTAs) copies its x pairs into its waves' slot XA_SLOT behind its tiles (async, device scope): its x poll
# then reads them from LDS first, re-polling only the stale pairs. Its RES stream lands ~3 us after K1 entry, when x is
# mostly stored, and the poll's own round trip after the landing (~0.56 us) was on the step's last x-in CTA.
K1_XA = os.environ.get("SGLANG_AMD_MONO_K1_XA", "1") == "1"
XA_SLOT = 8  # a wave's x slot: free below 9 RES tiles; not the code prefetch's alias tail (the last wave's slot 9)
# SGLANG_AMD_MONO_K1_WL (K1_RV at 8 rows; default 1): the K parts' partials go out as whole 128 B lines. A K1_RV thread
# holds 8 rows of a (tile, token) line, half of it, and its 4 stores of two tagged pairs give the line 32 B an
# instruction (4 partial-line transactions a line); with K1_WL the thread's 8 sums go to an LDS staging slot of its
# wave (past the accumulators, in the wave's own RES slots, done with) and lane l then stores chunk l % 8 of line
# l / 8 + 4 s in store s: 8 lanes a line. The same pairs, tags and addresses (analysis/store_txn_audit.md 2.1 form B).
K1_WL = os.environ.get("SGLANG_AMD_MONO_K1_WL", "1") == "1"
# SGLANG_AMD_MONO_K1_R8S (K1_WL, at most WAVES - 1 tiles; default 0; a build's c["r8s"] overrides): K1_RV's sums split
# over two lanes, a wave a tile: 2 n S threads summing 8 floats (n S / 16 waves, 32 16 B LDS loads a lane) become 4 n S
# threads summing 4 (n waves, 16 loads a lane), then K1_WL's stores from the wave's own staging slot. The same sums in
# the same order (bitwise).
K1_R8S = os.environ.get("SGLANG_AMD_MONO_K1_R8S", "0") == "1"
KV5_HEAD_BYTES = KV5_PAGE * HEAD_DIM * 2  # a (page, head) of K or of V
assert ELEMS == 4 and KV5_PAGE == 1 << 6


def gemv_k(lane, wave, kpart, kc):
    """The first k of step ``kc`` this lane streams, in K part ``kpart`` (each wave a
    contiguous K_PER_WAVE range of the part): lane half h holds k .. k + 16 of the
    step's 32, on both WMMA operands (any K relabeling shared by A and B is legal)."""
    return kpart * K_PART + wave * K_PER_WAVE + kc * K_STEP + 8 * (lane // 16)


def ld32(r, word, cm=0):
    """The 16 bf16 of a WMMA operand lane at dword ``word`` of buffer ``r``: k .. k + 8
    and k + 16 .. k + 24 (two 16 B loads; the two lane halves' loads are adjacent)."""
    a = fx.Vector(bo.buffer_load(r, word, vec_width=4, dtype=T.i32, cache_modifier=cm))
    b = fx.Vector(
        bo.buffer_load(r, word + 8, vec_width=4, dtype=T.i32, cache_modifier=cm)
    )
    return fx.Vector.from_elements(
        [a[i] for i in range(4)] + [b[i] for i in range(4)], fx.Int32
    )


def x_poll_sent(c, kpart, toks):
    """(NEXTL_XS) ``x_poll``'s words from the sentinel region ``k1_xsn_s``: this CTA's die's copy of parity
    ``layer & 1`` (K1's layer: the x's), two 4-word specs (16 B loads) a (token, step) instead of four 2-pair ones;
    every round at device scope (a plain round could read a line cached before the re-arm). Not re-armed here:
    the next launch re-arms the whole copy at its K3 entry, after every K1 CTA's reads."""
    lane, wave = c["lane"], c["wave"]
    mb = c["put"].__self__
    xsn = c["xsn_s"]
    die = ((fx.Int32(fx.block_idx.x) + hw_rotation()) & 7) >> 2  # the CTA's die (device.hw_rotation's XCD map)
    base = (c["layer"] & 1) * (2 * K1_XSN_WORDS) + die * K1_XSN_WORDS
    specs = []
    for tok in toks:
        for kc in range(K_STEPS):
            w = (tok * HIDDEN + gemv_k(lane, wave, kpart, kc)) // 2
            specs += [(xsn, base + w, 4), (xsn, base + w + 8, 4)]
    got = []
    for b0 in range(0, len(specs), POLL_MAX):
        if const_expr(K1_XSP):
            got += mb.poll_sent_words_pipe_x(specs[b0 : b0 + POLL_MAX])  # (NEXTL_XSP) two rounds in flight
        else:
            got += mb.poll_sent_words(specs[b0 : b0 + POLL_MAX], rearm=False)
    xb, e = [], 0
    for _ in toks:
        row = []
        for kc in range(K_STEPS):
            row.append(fx.Vector.from_elements(got[e] + got[e + 1], fx.Int32))
            e += 2
        xb.append(row)
    return xb


def x_poll(c, kpart, toks):
    """K1_XDAF: ``ld32``'s x words of every token tile (``toks``: this lane's token a tile) and step, polled
    as the boundary's tagged pairs (``k1_xmb``, pair p = x's word p; a spec 2 pairs, one 16 B load). Mode 1
    waits on the lane's last spec alone first (a few bytes a lane re-polled while x is far off), mode 2 polls
    every spec from the start (no second round once x lands)."""
    if const_expr(K1_XSN):
        assert c.get("xa") is None and K1_XDAF == 2, "NEXTL_XS: the K1_XDAF 2 poll, without K1_XA"
        return x_poll_sent(c, kpart, toks)
    lane, wave = c["lane"], c["wave"]
    mb = c["put"].__self__
    if const_expr(K1_XGAP > 0):
        mb = Mailbox(mb.tag, peer_gap=mb.peer_gap, dev_gap=K1_XGAP)
    # this CTA's copy (``K1_XREP``): a K part's CTAs are bid = kpart (mod K_PARTS), so the copy is (bid / K_PARTS) % R
    rep0 = ((c["bid"] // K_PARTS) % K1_XREP) * K1_XMB_PAIRS if K1_XREP > 1 else 0
    specs, spec_at = [], []
    for tok in toks:
        for kc in range(K_STEPS):
            w = rep0 + (tok * HIDDEN + gemv_k(lane, wave, kpart, kc)) // 2
            specs += [(c["xmb"], w + q, 2) for q in (0, 2, 8, 10)]
            # (K1_XA) the spec's pairs in the wave's x slot: token tok's 32 pairs of the wave's K range, 256 B
            spec_at += [tok * 256 + (kc * (K_STEP // 2) + 4 * (lane // 16) + q) * 8 for q in (0, 2, 8, 10)]
    got = [None] * len(specs)
    rest = list(range(len(specs)))
    xa = c.get("xa")  # (K1_XA) (ok, the wave's x slot): the first round from LDS where ok
    if const_expr(K1_XDAF == 1):
        assert xa is None
        got[-1] = mb.poll_masked([specs[-1]])[0]
        rest = rest[:-1]
    for b0 in range(0, len(rest), POLL_MAX):
        ids = rest[b0 : b0 + POLL_MAX]
        first = None
        if const_expr(xa is not None):
            first = xa_first(c, [specs[i] for i in ids], [spec_at[i] for i in ids], xa)
        if const_expr(PIPE2 & 2 and not K1_XPF and xa is None):
            res = mb.poll_masked_pipe([specs[i] for i in ids])  # (PIPE2 bit 2) two rounds in flight
        else:
            res = mb.poll_masked([specs[i] for i in ids], plain_first=K1_XPF, first=first)
        for i, ws in zip(ids, res):
            got[i] = ws
    xb, e = [], 0
    for _ in toks:
        row = []
        for kc in range(K_STEPS):
            row.append(fx.Vector.from_elements(got[e] + got[e + 1] + got[e + 2] + got[e + 3], fx.Int32))
            e += 4
        xb.append(row)
    return xb


def xa_first(c, specs, offs, xa):
    """(K1_XA) a masked x poll's first round: where ``ok``, each spec's two pairs from the wave's x slot (byte
    ``offs`` of it); elsewhere the plain loads of ``Mailbox.poll_masked(plain_first)`` (skipped where ``ok``: no
    traffic). The tag decides either way."""
    ok, slot = xa
    words = []
    for (a, i, n), off in zip(specs, offs):
        assert n == 2
        lw = lds_load16(slot + off)
        pw = fx.Vector(
            bo.buffer_load(rsrc(a.value, MASK_OOB), ok.select(fx.Int32(MASK_OOB // 4), fx.Int32(i) * 2), vec_width=4, dtype=T.i32)
        )  # fmt: skip
        words += [ok.select(lw[q], pw[q]) for q in range(4)]
    return fx.Vector.from_elements(words, fx.Int32)


@flyc.jit
def xa_copy(c, kpart, ok, slot):
    """(K1_XA) where ``ok``: this wave's x pairs (tokens 0 .. 8 of its K range of part ``kpart``: 8 x 256 B) into its
    x slot ``slot`` (LDS byte address), two tokens a copy, device scope (the boundary stored them in this launch)."""
    if ok:
        lane, wave = c["lane"], c["wave"]
        rep0 = ((c["bid"] // K_PARTS) % K1_XREP) * K1_XMB_PAIRS if K1_XREP > 1 else 0
        base = fx.Int64(c["xmb"].value)
        for i in range_constexpr(4):
            tok = 2 * i + lane // 16
            w = rep0 + (tok * HIDDEN + kpart * K_PART + wave * K_PER_WAVE) // 2
            async_copy16(base + fx.Int64(w * 8 + (lane % 16) * 16), slot + tok * 256 + (lane % 16) * 16, CM_DEV)


# ---------------------------------------------------------------- BX: the layer boundary in the next K1 (layout.BX)
# ``c["bx"]`` (set by ``layer.build_layer`` on a merged launch's next K1): the boundary's arguments (pfw / alpha / beta /
# npw / res / attn_out / last / aux, K3's), the stream flags (``resf``, ``resn`` of them, K2's tag: ``mb``), the
# unpooled rows (``unp``, tagged pairs under K3's tag: ``umb``), the wave sums' region (``bxs``, K1's tag: ``xmb``),
# the storers' first CTA (``st0``) and the rstd LDS (``lds``: [2][TILE] floats).
BX_ELEMS = HIDDEN // THREADS  # stage_bnd's columns a thread (ffn.BND_ELEMS)
assert BX_ELEMS == 16 and WAVE * BX_ELEMS * BX_WAVES == HIDDEN


@flyc.jit
def bx_sums_poll(c, slot: int, eps: float):
    """(BX) wave 0's lanes t and t + 16 (t < S): token t's BX_WAVES wave sums in ``k1_bxs`` slot ``slot``, lane t waves
    0 .. 7's, lane t + 16 waves 8 .. 15's (half the poll's registers). Lane t sums its 8 in wave order from wave 0's,
    lane t + 16 takes that sum (xor-16 shuffle) and adds its 8 in order: ``ffn.block_sum``'s chain. Then hw_rsq(sum /
    HIDDEN + eps) (``stage_bnd``'s rstd) from lane t + 16 into the CTA's LDS slot ``slot``, token t. The caller's barrier
    publishes it."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    bx = c["bx"]
    HW = BX_WAVES // 2
    t = lane % 16
    if (wave == 0) & (t < S):
        base = (slot * MAX_TOKENS + t) * BX_WAVES + (lane // 16) * HW
        got = bx["xmb"].poll_masked([(bx["bxs"], base + 2 * i, 2) for i in range(HW // 2)])
        v = [fx.Int32(w).bitcast(fx.Float32) for g in got for w in g]
        part = v[0]
        for p in range_constexpr(1, HW):
            part = part + v[p]
        tot = xshfl(part, 16)  # (lane t + 16: lane t's waves 0 .. 7)
        for p in range_constexpr(HW):
            tot = tot + v[p]
        if lane >= 16:
            fx.ptr_store(hw_rsq(tot / float(HIDDEN) + eps), bx["lds"] + (slot * TILE + t))


BX_STALE_SITE = 4001  # (BX=2) the error word's site of a stale unpooled pair after the first sums (not a wait site)


@flyc.jit
def bx_stale_stop(stale):
    """(BX=2) fail-stop where ``stale``: an unpooled pair this CTA read after the first sums is not this launch's (the
    storers' polls saw every one current before their sums), so the hand-off broke: the guard's error word and the peers'
    flags, or the null-page store without a guard."""
    if stale:
        g = guard.current()
        if const_expr(g is None):
            guard.stop_launch()
        else:
            g.fail(BX_STALE_SITE)


def bx_rstd(c, slot: int, eps: float, tok):
    """(BX) every thread: token ``tok``'s rstd of norm ``slot`` (0: the post norm, 1: the pre-attention norm)."""
    bx_sums_poll(c, slot, eps)
    lds_barrier()
    return fx.ptr_load(c["bx"]["lds"] + (slot * TILE + tok))


def bx_stream_flags(c):
    """(BX) K2's boundary parts' stream flags (the bnd's ``late_res`` wait), before a CTA reads ``res``."""
    bx = c["bx"]
    poll_flags({"tid": c["tid"], "poll": bx["mb"].poll}, [(bx["resf"], 0, bx["resn"], FLAG_STRIDE)])


def bx_x(c, kpart, toks, frs_fn=None):
    """(BX) a K1 GEMV CTA's x, as ``x_poll`` returns it (``ld32``'s words of every step), built here from the unpooled
    rows of the lane's own columns (k .. k + 8, k + 16 .. k + 24 a step: ``gemv_k``) and the two norms' sums
    (``bx_rstd``): stage_bnd's per-column steps on the same values, so the same bits. ``frs_fn`` (CRFIX_K1F): the A
    fragments' LDS reads, issued here once the stream update is done, under the second sums' wait (they are not held
    in registers across the rows' and the first sums' waits). Returns (x, the fragments or None)."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    bx = c["bx"]
    assert len(toks) == 1, "BX: one token tile"
    tok = toks[0]
    ks = [gemv_k(lane, wave, kpart, kc) for kc in range(K_STEPS)]
    bx_stream_flags(c)
    # the boundary's operands of the lane's columns, ahead of the rows' wait (the stream after its flags)
    offs = (0, 4, 16, 20)
    fws = [ld32(rsrc(bx["pfw"]), k // 2) for k in ks]
    als = [[fx.Vector(bo.buffer_load(rsrc(bx["alpha"]), k + o, vec_width=4, dtype=T.f32)) for o in offs] for k in ks]
    bes = [[fx.Vector(bo.buffer_load(rsrc(bx["beta"]), k + o, vec_width=4, dtype=T.f32)) for o in offs] for k in ks]
    sts = [
        [fx.Vector(bo.buffer_load(rsrc(bx["res"]), tok * HIDDEN + k + o, vec_width=4, dtype=T.f32, cache_modifier=CM_DEV)) for o in offs]  # fmt: skip
        for k in ks
    ]
    nws = [ld32(rsrc(bx["npw"]), k // 2) for k in ks]
    # the unpooled rows of the lane's columns: ``x_poll``'s specs on ``unp`` (the same [token][HIDDEN / 2] pairs)
    # (BX=4: the storers' copy in K1's scratch, the same pair layout, at device scope under K1's tag)
    form = bx.get("form", 1)
    rows, rmb = (bx["bxu"], bx["cmb"]) if form == 4 else (bx["unp"], bx["umb"])
    specs = []
    for k in ks:
        w = (tok * HIDDEN + k) // 2
        specs += [(rows, w + q, 2) for q in (0, 2, 8, 10)]

    def rows_pp():
        got = []
        for b0 in range(0, len(specs), POLL_MAX):
            got += rmb.poll_masked(specs[b0 : b0 + POLL_MAX])
        stamp(c, 11)  # (trace builds) thread 0's unpooled rows in
        pps = []
        for kc in range(K_STEPS):
            g = got[4 * kc : 4 * kc + 4]
            u = [bf2_f32(g[s][q])[h] for s in range(4) for q in range(2) for h in range(2)]
            fw = [bf2_f32(fx.Int32(fws[kc][j // 2]))[j % 2] for j in range(16)]
            pps.append([bf16_round(u[j] * fw[j]) for j in range(16)])
        return pps

    def rows_once_pp():
        # (BX=2) one round of the rows' pairs at the peer region's scope: every storer saw each of them current before
        # its first sum, which this CTA has polled, so every tag is current here; a stale one stops the launch (guard)
        tag = bx["umb"].tag
        ws = [
            fx.Vector(bo.buffer_load(rsrc(a.value), fx.Int32(i) * 2, vec_width=2 * n, dtype=T.i32, cache_modifier=CM_SYS))
            for a, i, n in specs
        ] if bx["form"] == 2 else [
            fx.Vector(bo.buffer_load(rsrc(a.value), fx.Int32(i) * 2, vec_width=2 * n, dtype=T.i32))
            for a, i, n in specs
        ]  # fmt: skip
        if const_expr(bx["form"] == 3):
            # (BX=3) the plain round first; a pair whose tag is not current (a stale cached copy) is read again at the
            # peer scope (the others' loads go past the buffer: no traffic)
            ws2 = []
            for (a, i, n), w in zip(specs, ws):
                done = (w[1] == tag) & (w[3] == tag)
                off = done.select(fx.Int32(MASK_OOB // 4), fx.Int32(i) * 2)
                ws2.append(fx.Vector(bo.buffer_load(rsrc(a.value, MASK_OOB), off, vec_width=2 * n, dtype=T.i32, cache_modifier=CM_SYS)))  # fmt: skip
            ws = [
                fx.Vector.from_elements([((w[1] == tag) & (w[3] == tag)).select(w[q], w2[q]) for q in range(4)], fx.Int32)
                for w, w2 in zip(ws, ws2)
            ]  # fmt: skip
        stale = ws[0][1] != tag
        for w in ws:
            for q in range(1, 4, 2):
                stale = stale | (w[q] != tag)
        bx_stale_stop(stale)
        stamp(c, 11)  # (trace builds) thread 0's unpooled rows in
        pps = []
        for kc in range(K_STEPS):
            g = [[ws[4 * kc + s_][0], ws[4 * kc + s_][2]] for s_ in range(4)]
            u = [bf2_f32(fx.Int32(g[s_][q]))[h] for s_ in range(4) for q in range(2) for h in range(2)]
            fw = [bf2_f32(fx.Int32(fws[kc][j // 2]))[j % 2] for j in range(16)]
            pps.append([bf16_round(u[j] * fw[j]) for j in range(16)])
        return pps

    if const_expr(bx.get("form", 1) in (2, 3)):
        # (BX=2) the first sums first, then the rows in one read round (no wave of this CTA re-polls the peer-written
        # lines while they land, and no poll loop holds the boundary's operands)
        rstd = bx_rstd(c, 0, POST_EPS, tok)
        stamp(c, 12)  # (trace builds) the post norm's rstd in
        pps = rows_once_pp()
    else:
        pps = rows_pp()
        rstd = bx_rstd(c, 0, POST_EPS, tok)
        stamp(c, 12)  # (trace builds) the post norm's rstd in
    is_last = bx["last"] != 0
    pres = []
    for kc in range(K_STEPS):
        al, be, st, pp = als[kc], bes[kc], sts[kc], pps[kc]
        nb = [bf16_round(pp[j] * rstd) for j in range(16)]
        new = [
            fx.Float32(al[j // 4][j % 4]) * fx.Float32(st[j // 4][j % 4]) + fx.Float32(be[j // 4][j % 4]) * nb[j]
            for j in range(16)
        ]  # fmt: skip
        pres.append([is_last.select(bf16_round(v), v) for v in new])
    frs = frs_fn() if frs_fn is not None else None
    rstd2 = bx_rstd(c, 1, RMS_EPS, tok)
    xb = []
    for kc in range(K_STEPS):
        pre = pres[kc]
        nw = [bf2_f32(fx.Int32(nws[kc][j // 2]))[j % 2] for j in range(16)]
        words = [bf16_pair(pre[j] * rstd2 * nw[j], pre[j + 1] * rstd2 * nw[j + 1]).bitcast(fx.Int32) for j in range(0, 16, 2)]  # fmt: skip
        xb.append(fx.Vector.from_elements(words, fx.Int32))
    return [xb], frs


@flyc.jit
def bx_guard(c):
    """(BX, storers) wait until every K1 GEMV CTA has put the partial of its first row tile's first row and token 0:
    that partial is a sum over every wave's WMMAs, whose B operands are built from every lane's loads of the old
    stream (``bx_x``), so the CTA's ``res`` reads have returned and the stream may be overwritten. One flag a thread
    (``poll_flags``' form), the CTA's spread recomputed for CTA ``tid`` as ``run_k1`` computes its own."""
    S, tid = c["S"], c["tid"]
    late = c["late"]
    b = fx.Int32(tid)
    if const_expr(c.get("crfix_domh", False) and domh_on(S, late)):
        lo, cnt, kp, _, dh = domh_spread(b, dom_rotation())
        row = domh_rows(lo, cnt, dh)[0]
    else:
        lo, cnt = spread_tiles(c, b)
        kp = b % K_PARTS
        row = spread_rows(lo, cnt, 1)[0]
    if (b < BLOCKS) & (cnt > 0):
        c["poll"]([(c["part"], (kp * MAX_TOKENS) * QKVG_ROWS + row, 1)])
    lds_barrier()
    acquire_loads()


@flyc.jit
def bx_store(c):
    """(BX) a storer CTA (one of the S bnd CTAs, ``k1_late``'s first span: no GEMV tiles): its wave w runs
    ``stage_bnd``'s thread work of token t = w % S on stage_bnd wave p = s 16 / S + w / S's columns (s = the storer's
    index; lane l: columns 512 p + 16 l .. + 16): the unpooled rows, the leaf, the wave's butterfly -> its post-norm
    wave sum (slot 0 of ``k1_bxs``), the stream update, the pre-attention leaf and butterfly (slot 1), x -> attn_out, the
    aux row; the stream itself once every GEMV CTA read the old one (``bx_guard``)."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    bx = c["bx"]
    NB = BX_WAVES // S
    s = c["bid"] - bx["st0"]
    t = wave % S
    p = s * NB + wave // S
    e0 = p * (WAVE * BX_ELEMS) + lane * BX_ELEMS
    fw_w = [fx.Vector(bo.buffer_load(rsrc(bx["pfw"]), e0 // 2 + 4 * i, vec_width=4, dtype=T.i32)) for i in range(2)]
    bx_stream_flags(c)
    got = bx["umb"].poll([(bx["unp"], (t * HIDDEN + e0) // 2 + 2 * j, 2) for j in range(4)])
    stamp(c, 11)  # (trace builds) thread 0's unpooled rows in
    if const_expr(bx.get("form", 1) == 4):
        # (BX=4) the rows as they came, into K1's scratch for the GEMV CTAs (one 16 B store a spec: two tagged pairs)
        for j in range_constexpr(4):
            bx["xmb"].put_words(bx["bxu"], (t * HIDDEN + e0) // 2 + 2 * j, [fx.Int32(got[j][0]), fx.Int32(got[j][1])])
    u = [bf2_f32(got[j][q])[h] for j in range(4) for q in range(2) for h in range(2)]
    fw = [bf2_f32(fx.Int32(fw_w[k // 8][(k % 8) // 2]))[k % 2] for k in range(BX_ELEMS)]
    pp = [bf16_round(u[k] * fw[k]) for k in range(BX_ELEMS)]
    ssp = pp[0] * pp[0]
    for k in range_constexpr(1, BX_ELEMS):
        ssp = ssp + pp[k] * pp[k]
    bx["xmb"].put_live(bx["bxs"], t * BX_WAVES + p, butterfly(ssp, WAVE_OFFSETS), lane == 0)
    stamp(c, 13)  # (trace builds) thread 0's post-norm wave sum put
    al = [fx.Vector(bo.buffer_load(rsrc(bx["alpha"]), e0 + 4 * i, vec_width=4, dtype=T.f32)) for i in range(4)]
    be = [fx.Vector(bo.buffer_load(rsrc(bx["beta"]), e0 + 4 * i, vec_width=4, dtype=T.f32)) for i in range(4)]
    st = [fx.Vector(bo.buffer_load(rsrc(bx["res"]), t * HIDDEN + e0 + 4 * i, vec_width=4, dtype=T.f32, cache_modifier=CM_DEV)) for i in range(4)]  # fmt: skip
    nw_w = [fx.Vector(bo.buffer_load(rsrc(bx["npw"]), e0 // 2 + 4 * i, vec_width=4, dtype=T.i32)) for i in range(2)]
    rstd = bx_rstd(c, 0, POST_EPS, t)
    stamp(c, 12)  # (trace builds) the post norm's rstd in
    nb = [bf16_round(pp[k] * rstd) for k in range(BX_ELEMS)]
    new = [
        fx.Float32(al[k // 4][k % 4]) * fx.Float32(st[k // 4][k % 4]) + fx.Float32(be[k // 4][k % 4]) * nb[k]
        for k in range(BX_ELEMS)
    ]  # fmt: skip
    is_last = bx["last"] != 0
    pre = [is_last.select(bf16_round(v), v) for v in new]
    ss2 = pre[0] * pre[0]
    for k in range_constexpr(1, BX_ELEMS):
        ss2 = ss2 + pre[k] * pre[k]
    bx["xmb"].put_live(bx["bxs"], (MAX_TOKENS + t) * BX_WAVES + p, butterfly(ss2, WAVE_OFFSETS), lane == 0)
    stamp(c, 14)  # (trace builds) thread 0's pre-attention wave sum put
    if const_expr(bx["aux_ld"]):
        # (the layer's aux slot; 0: it captures nothing) ``stage_bnd``'s aux row
        if bx["aux"] != 0:
            store_aux(bx["aux"], t, e0, new, bx["aux_ld"])
    rstd2 = bx_rstd(c, 1, RMS_EPS, t)
    nw = [bf2_f32(fx.Int32(nw_w[k // 8][(k % 8) // 2]))[k % 2] for k in range(BX_ELEMS)]
    for i in range_constexpr(2):
        words = [
            bf16_pair(pre[k] * rstd2 * nw[k], pre[k + 1] * rstd2 * nw[k + 1]).bitcast(fx.Int32)
            for k in range(8 * i, 8 * i + 8, 2)
        ]  # fmt: skip
        bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), rsrc(bx["attn_out"]), (t * HIDDEN + e0) // 2 + 4 * i, cache_modifier=CM_DEV)  # fmt: skip
    bx_guard(c)
    store_res({"res": bx["res"]}, t, e0, new)
    stamp(c, 15)  # (trace builds) the stream's stores issued (the head task's release orders them before k1_done)


def gemv_w_loads(c, rg, kpart, w):
    """GEMV task (``rg``, ``kpart``)'s weight loads, this lane's: row tile ``it``'s
    row l16, K_STEPS steps of 32 B, in flight. Row-major bf16, read once a layer
    (nontemporal). ``[tile][step]``. A row group past the last reads past the buffer:
    zeros, no traffic (a CTA without the task)."""
    lane, wave = c["lane"], c["wave"]
    r_w = rsrc(w, QKVG_ROWS * HIDDEN * 2)
    return [
        [
            ld32(
                r_w,
                (
                    (rg * G_ROWS + it * ROWS + lane % 16) * HIDDEN
                    + gemv_k(lane, wave, kpart, kc)
                )
                // 2,
                CM_NT,
            )
            for kc in range(K_STEPS)
        ]
        for it in range(G_TILES)
    ]


def x_loads(c, r_x, tok, kpart, cm):
    """Token ``tok``'s x at this lane's k of every step (the WMMA B operand)."""
    lane, wave = c["lane"], c["wave"]
    return [
        ld32(r_x, (tok * HIDDEN + gemv_k(lane, wave, kpart, kc)) // 2, cm)
        for kc in range(K_STEPS)
    ]


def tile_acc(w_tile, xb):
    """One row tile x token tile over this wave's K steps (fp32)."""
    acc = fx.Vector.filled(ACC, 0.0, fx.Float32)
    for kc in range_constexpr(len(xb)):
        acc = wmma_bf16(
            w_tile[kc].bitcast(fx.BFloat16), xb[kc].bitcast(fx.BFloat16), acc
        )
    return acc


def red_store(c, red, slot, acc):
    """This wave's accumulators of reduction set ``slot``."""
    fx.ptr_store(acc, red + (slot * RED_FLOATS + (c["wave"] * WAVE + c["lane"]) * ACC))


ROW_BYTES = K_PER_WAVE * 2  # a wave's bytes of a weight row (its K range)
CHUNKS = ROW_BYTES // 16  # 16 B chunks of it: 32 at 2 K parts (288 CUs), 8 at 8 (256 CUs, TP4), 4 at 16
RPI = WAVE // max(1, CHUNKS)  # rows a copy instruction: lane l copies chunk l % CHUNKS of row l / CHUNKS
TILE_BYTES = ROWS * ROW_BYTES
COPIES = ROWS // max(1, RPI)  # copy instructions a tile
# a wave's weight tiles in LDS at once (async copies a tile ahead): 2 of 8 KB at 2 K parts; narrower K ranges keep
# about as many bytes in flight (8 tiles of 2 KB at 8 K parts)
RING = 2 if CHUNKS == WAVE else 2 * RPI
WAVE_BYTES = RING * TILE_BYTES  # a wave's LDS: its ring, then its accumulators
# the ring maps a 16 B chunk a lane; past these K splits the GEMV takes the register path (``stage_gemv_regs``)
RING_OK = CHUNKS in (4, 8, 16, 32) and CHUNKS <= WAVE and COPIES * RING <= 32
# SGLANG_AMD_MONO_K1_RES (merged launches; default 0): every spread tile of a K1 GEMV CTA resident in its LDS before the
# x wait (RES_RING slots a wave). The copies go out on arrival (at most RES_INFLIGHT a wave in flight) and have landed
# before the x poll: a bulk CTA's x wait has no copies of its own behind it (contracts.md 8.3) and its WMMAs no ring
# waits or refills after x. The gating CTAs (the bnd CTAs: ``layer.stage_roles`` "k1_x") take no GEMV tiles.
K1_RES = os.environ.get("SGLANG_AMD_MONO_K1_RES", "0") == "1"
# the spread's most tiles a CTA with one late (bnd) CTA a K part, as at 8 rows: 288 row tiles over 31 CTAs (TP4,
# CHUNKS 8), 144 over 15 (TP8, CHUNKS 4): 10
RES_TILES = -(-(QKVG_ROWS // ROWS) // (BLOCKS // K_PARTS - 1))
RES_ACC_BYTES = WAVE * ACC * 4  # a wave's accumulators of a (row tile, token tile) in its slots (``stage_gemv_ring``)
# RES slots a wave: the spread's tiles, and room past their accumulators (at <= 16 rows) for the code prefetch's dead
# words (``pf_alias``: the last wave's last PF_ALIAS_BYTES). 2 KB tiles (TP4) leave it in the tiles' own slots (10);
# 1 KB tiles (TP8: the accumulators fill every slot) take one more slot, which no tile uses (11)
PF_ALIAS_BYTES = 256  # the code prefetch's dead DMA words (layer.PfLds: 32 lanes x 4 B, 256 B aligned)
RES_RING = max(RES_TILES, -(-(RES_TILES * RES_ACC_BYTES + PF_ALIAS_BYTES) // TILE_BYTES))
RES_INFLIGHT = 32  # async copies a wave keeps in flight at most (the ring's own bound above)
assert not K1_RES or (RING_OK and WAVES * RES_RING * TILE_BYTES <= 327680 and COPIES <= RES_INFLIGHT)
assert K_STEP * 2 == 64
# (FP8QKV) each (row tile, wave K range) block of the packed copy is contiguous, so a copy reads 512 bytes; the codes
# keep the block's order in the first TILE8_BYTES of the tile's slot (``ring_frag``'s FP8 read)
TILE8_BYTES = ROWS * K_PER_WAVE
TILE_COPIES = TILE8_BYTES // (WAVE * 16) if K1W == 2 else COPIES  # copy instructions a tile
assert not K1W or (RING_OK and RPI * CHUNKS == WAVE and TILE_COPIES * WAVE * 16 == (TILE8_BYTES if K1W == 2 else TILE_BYTES))


def ring_copy(c, buf, row0, k0):
    """Copy weight rows row0 .. row0 + ROWS of this wave's K range (k0 ..) into its
    LDS tile ``buf`` (byte address): a row per instruction, lane l its 16 B chunk l,
    stored at chunk l ^ (row % 16) of the row (``ring_frag`` then reads the 16 rows of
    a chunk from 16 bank groups). A narrower K range (CHUNKS < WAVE): RPI rows an
    instruction, lane l chunk l % CHUNKS of row l / CHUNKS, stored at chunk
    (l % CHUNKS) ^ (row % CHUNKS). (FP8QKV) Copy i of the packed block: lane l copies its bytes 512 i + 16 l."""
    lane = c["lane"]
    w = fx.Int64(c["args"]["w"])
    if const_expr(K1W):
        blk = w + fx.Int64((row0 * HIDDEN + k0 * ROWS) * (1 if K1W == 2 else 2))
        for i in range_constexpr(TILE_COPIES):
            at = i * WAVE * 16 + lane * 16
            if const_expr(K1W == 2):
                dst = buf + at
            else:
                j = i * RPI + lane // CHUNKS
                dst = buf + j * ROW_BYTES + ((lane % CHUNKS) ^ (j % CHUNKS)) * 16
            async_copy16(blk + fx.Int64(at), dst, CM_NT)
        return
    if const_expr(CHUNKS == WAVE):
        for j in range_constexpr(ROWS):
            g = w + fx.Int64(((row0 + j) * HIDDEN + k0) * 2) + fx.Int64(lane * 16)
            async_copy16(g, buf + j * ROW_BYTES + (lane ^ j) * 16, CM_NT)
        return
    ch = lane % CHUNKS
    for i in range_constexpr(COPIES):
        j = i * RPI + lane // CHUNKS
        g = w + fx.Int64(((row0 + j) * HIDDEN + k0) * 2) + fx.Int64(ch * 16)
        async_copy16(g, buf + j * ROW_BYTES + (ch ^ (j % CHUNKS)) * 16, CM_NT)


def ring_frag(c, buf, kc):
    """The WMMA A operand of step ``kc`` from LDS tile ``buf``: row l % 16, k 8 h .. + 8
    and 16 + 8 h .. + 8 of the step (h = l / 16), the native operand layout. (FP8QKV) The 16 codes come from the
    packed block, decoded to bf16 exactly."""
    lane = c["lane"]
    rr = lane % 16
    h = lane // 16
    if const_expr(K1W == 2):
        v = lds_load16(buf + rr * K_PER_WAVE + kc * K_STEP + h * 16)
        return fp8_words_to_bf16_pk8([v[i] for i in range(4)]).bitcast(fx.Int32)
    sw = rr if CHUNKS >= ROWS else rr % CHUNKS  # ``ring_copy``'s swizzle of row rr
    a = lds_load16(buf + rr * ROW_BYTES + (((kc * 4 + h) ^ sw) * 16))
    b = lds_load16(buf + rr * ROW_BYTES + (((kc * 4 + 2 + h) ^ sw) * 16))
    return fx.Vector.from_elements(
        [a[i] for i in range(4)] + [b[i] for i in range(4)], fx.Int32
    )


# ``SGLANG_AMD_MONO_PF_K1=1``: a merged launch's K1 CTA prefetches the rest of its spread tiles (past the RING
# whose copies go out before the x wait) into GL2 on arrival. It arrives after its K3 work, well before the
# boundary's x; the tiles otherwise stream from HBM only once x is in.
PF_K1 = os.environ.get("SGLANG_AMD_MONO_PF_K1", "0") == "1"
TILE_LINES = (
    ROWS * ROW_BYTES // PF_LINE
)  # a wave's GL2 lines of a tile: ROW_BYTES of each of its ROWS rows
assert not PF_K1 or (ROW_BYTES % PF_LINE == 0 and TILE_LINES % WAVE == 0)


@flyc.jit
def ring_prefetch(c, kpart, lo, cnt, tiles):
    """GL2 prefetches of this wave's K range of spread tiles lo + it, it in ``tiles`` below ``cnt``: what
    ``ring_copy`` reads, a line a lane, TILE_LINES / WAVE instructions a tile. The base (tile lo's first row,
    SGPRs) and a lane's line offsets stay fixed; a tile is a constant further (the offset field)."""
    lane = c["lane"]
    k0 = kpart * K_PART + c["wave"] * K_PER_WAVE
    base = uniform64(fx.Int64(c["args"]["w"]) + fx.Int64((lo * ROWS * HIDDEN + k0) * 2))
    per_row = ROW_BYTES // PF_LINE
    offs = [
        ((i * WAVE + lane) // per_row) * (HIDDEN * 2)
        + ((i * WAVE + lane) % per_row) * PF_LINE
        for i in range(TILE_LINES // WAVE)
    ]
    for it in tiles:
        if fx.Int32(it) < cnt:
            for off in offs:
                l2_prefetch_gvs(base, off, it * ROWS * HIDDEN * 2)


def ring_issue(c, kpart, row0s, tiles):
    """Issue the ring copies of tiles ``tiles`` (indices into ``row0s``, at most RING of
    them past the last one consumed): tile ``it`` into this wave's slot ``it % RING``
    (``c["ring"]``: the K1_RES ring's slots instead)."""
    ring = c.get("ring", RING)
    k0 = kpart * K_PART + c["wave"] * K_PER_WAVE
    mine = lds_addr(c["red"]) + c["wave"] * (ring * TILE_BYTES)
    for it in tiles:
        ring_copy(c, mine + (it % ring) * TILE_BYTES, row0s[it], k0)


def ring_issue_paced(c, kpart, row0s, n: int, pr: int):
    """(layout.K1PR) ``ring_issue`` of tiles 0 .. n with at most ``pr`` tiles of this wave in flight: tile it goes out
    once tile it - pr landed (async copies complete in issue order). The same copies into the same slots."""
    for it in range(n):
        if it >= pr:
            wait_lds_dma((pr - 1) * COPIES)
        ring_issue(c, kpart, row0s, [it])


def pr_paced(c, bid):
    """(layout.K1PR) whether CTA ``bid`` paces its ring: not one of the K3 unpool CTAs (``c["pr_skip"]``: spans)."""
    ok = fx.Int32(0) == fx.Int32(0)
    for a0, n in c["pr_skip"]:
        if n > 0:
            ok = ok & ((bid < a0) | (bid >= a0 + n))
    return ok


@flyc.jit
def ring_copy_if(c, buf, row0, k0, ok):
    """``ring_copy`` where ``ok`` (K1_RS: the slot holds one of the CTA's tiles)."""
    if ok:
        ring_copy(c, buf, row0, k0)


def res_issue(c, kpart, row0s, cnt=None, cmin: int = 0, tail=None):
    """K1_RES: every tile of ``row0s`` into its own slot, at most RES_INFLIGHT copies a wave in flight (a tile past
    the first RES_INFLIGHT / COPIES goes out once the oldest one landed), then wait for all of them: the CTA's x poll
    that follows has no copies behind it, and ``stage_gemv_ring`` (``c["res"]``) no ring waits. ``cnt`` (K1_RS):
    the CTA's tile count; slots ``cmin`` (every GEMV CTA's least count) and past are copied only below it (a slot
    past the count held row 0's bytes: the CU's copy stream, ~72 GB/s, paid for a tile nobody reads)."""
    if cnt is None:
        cmin = len(row0s)
    ring = c.get("ring", RING)
    k0 = kpart * K_PART + c["wave"] * K_PER_WAVE
    mine = lds_addr(c["red"]) + c["wave"] * (ring * TILE_BYTES)
    first = min(len(row0s), RES_INFLIGHT // COPIES)
    for it in range(len(row0s)):
        if it >= first:
            wait_lds_dma(RES_INFLIGHT - COPIES)
        if it < cmin:
            ring_copy(c, mine + (it % ring) * TILE_BYTES, row0s[it], k0)
        else:
            ring_copy_if(c, mine + (it % ring) * TILE_BYTES, row0s[it], k0, fx.Int32(it) < cnt)
    if tail is not None:
        # (K1_XA) the x copies behind the tiles (``tail``: 4 copies a wave at most)
        wait_lds_dma(RES_INFLIGHT - 4)
        tail()
    wait_lds_dma(0)


def ring_group(S: int, wb: int = WAVE_BYTES) -> int:
    """Row tiles a ring pass holds accumulators of at ``S`` tokens: the waves' sums of the pass fit the wave's
    LDS (its ring, ``wb`` bytes), at most 16 accumulators a lane (128 VGPRs). G_TILES of 9 (256 CUs) at 32 or 64
    tokens take two or three passes."""
    tiles = token_tiles(S)
    return max(1, min(wb // (tiles * WAVE * ACC * 4), 16 // tiles))


def ring_first(S: int, n: int) -> int:
    """Tiles whose copies go out ahead of a ring over ``n`` tiles (its first pass's)."""
    return min(RING, n, ring_group(S))


def stage_gemv_rings(c, kpart, row0s, cnt, issued: int = 0):
    """``stage_gemv_ring`` over ``row0s`` in passes of ``ring_group`` tiles (``issued``: the first pass's tiles
    already in flight); a pass reuses the LDS once every wave is done with the last one's sums."""
    m = ring_group(c["S"], c.get("ring", RING) * TILE_BYTES)
    assert not c.get("res", False) or m >= len(row0s), "K1_RES: one pass"
    for g0 in range(0, len(row0s), m):
        if const_expr(g0 > 0):
            lds_barrier()
        stage_gemv_ring(c, kpart, row0s[g0 : g0 + m], cnt - g0, issued if g0 == 0 else 0)


# (K1_GP) a reducer wave's polls of its pair's LDS count before it goes on regardless (a bound only: the count waits on
# the CTA's own 16 waves, a pair's WMMAs apart)
GP_POLLS = 1 << 14


def _gp_word(at):
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), as_ir_value(fx.Int32(at))).result


def _gp_signal(at):
    """(K1_GP) +1 to the LDS count word at byte ``at``: a release at workgroup scope for LDS only (the wave's pair
    store lands before it; the wave's global stores are not waited on)."""
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add, _gp_word(at), as_ir_value(fx.Int32(1)), llvm.AtomicOrdering.release,
        syncscope="workgroup-one-as",
    )  # fmt: skip


def _gp_count(at):
    """(K1_GP) the LDS count word at byte ``at``, an acquire at workgroup scope for LDS only (wave-uniform)."""
    v = llvm.LoadOp(
        T.i32, _gp_word(at), alignment=4, ordering=llvm.AtomicOrdering.acquire, syncscope="workgroup-one-as"
    ).result
    return uniform(fx.Int32(v))


def _gp_pack(accs, pp: int, n: int):
    """K1_PACK's vector of tiles 2 pp, 2 pp + 1 (``stage_gemv_ring``'s)."""
    v = accs[2 * pp]
    if const_expr(2 * pp + 1 < n):
        b = accs[2 * pp + 1]
        v = fx.Vector.from_elements(
            [
                fx.Int32(
                    update_dpp_i32(
                        fx.Float32(v[j]).bitcast(fx.Int32), fx.Float32(b[j]).bitcast(fx.Int32), 0x118, 0xF, 0xC, False
                    )
                ).bitcast(fx.Float32)
                for j in range(ACC)
            ],
            fx.Float32,
        )  # fmt: skip
    return v


@flyc.jit
def _gp_reduce(c, kpart, row0s, cnt, pp, wave_bytes: int, cnt_at):
    """(K1_GP) wave ``pp`` (K1_RV's threads 32 pp .. + 31: pair pp's two tiles; ``pp`` a constant, or the wave's index
    in c["gp"] 2): once the 16 waves counted pair pp stored, K1_RV's wave-order sums of its threads into its staging
    slot and K1_WL's stores of the wave's lines: the loads, order, sums and stores of ``stage_gemv_ring``'s K1_RV /
    K1_WL code at its thread ids."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    red, part = c["red"], c["part"]
    n = len(row0s)
    V4 = fx.Vector.make_type(4, fx.Float32)
    V2 = fx.Vector.make_type(2, fx.Float32)
    n_u = n * 2 * S
    acc_end = n * WAVE * ACC
    got = _gp_count(cnt_at + 4 * pp)
    polls = fx.Int32(0)
    while (got < WAVES) & (polls < GP_POLLS):
        got = _gp_count(cnt_at + 4 * pp)
        polls = uniform(polls + 1)
    u = tid
    it = u // (2 * S)
    ok = it < cnt
    if (u < n_u) & ok:
        hh = (u // S) % 2
        tk = u % S
        vs = [fx.Float32(0.0) for _ in range(ACC)]
        for w in range_constexpr(WAVES):
            at = red + (w * (wave_bytes // 4) + (it // 2) * (WAVE * ACC) + (16 * hh + tk + 8 * (it % 2)) * ACC)
            lo = fx.ptr_load(at, result_type=V4)
            hi = fx.ptr_load(at + 4, result_type=V4)
            vs = [vs[j] + fx.Float32(lo[j] if j < 4 else hi[j - 4]) for j in range(ACC)]
        stg = red + (wave * (wave_bytes // 4) + acc_end + lane * ACC)
        fx.ptr_store(fx.Vector.from_elements(vs[:4], fx.Float32), stg)
        fx.ptr_store(fx.Vector.from_elements(vs[4:], fx.Float32), stg + 4)
    base = red + (wave * (wave_bytes // 4) + acc_end)
    qc = lane % 8
    for s_ in range_constexpr(ACC // 2):
        lw = s_ * 4 + lane // 8
        itl = wave * 2 + lw // 8
        tkl = lw % 8
        v2 = fx.ptr_load(base + (((lw // 8) * 16 + (qc // 4) * 8 + tkl) * ACC + 2 * (qc % 4)), result_type=V2)
        ok_l = itl < cnt
        if ok_l:
            row0 = row0s[0]
            for j in range_constexpr(1, n):
                row0 = (itl == j).select(row0s[j], row0)
            c["put_words"](
                part,
                (kpart * MAX_TOKENS + tkl) * QKVG_ROWS + row0 + 2 * qc,
                [fx.Float32(v2[0]).bitcast(fx.Int32), fx.Float32(v2[1]).bitcast(fx.Int32)],
            )


@flyc.jit
def _gp_reduce8(c, kpart, row0s, cnt, pp: int, wave_bytes: int, cnt_at):
    """(K1_GP c["gp"] 3) waves 2 pp, 2 pp + 1 (tiles 2 pp, 2 pp + 1: K1_R8S's wave = tile): once the 16 waves counted
    pair pp stored, K1_R8S's sums (lane l: floats 4 hf .. + 3 of K1_RV's thread (hh, tk), one 16 B load a wave) into
    the wave's staging slot and its two stores of 4 lines: ``stage_gemv_ring``'s K1_R8S code (K1_PACK) at its ids."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    red, part = c["red"], c["part"]
    n = len(row0s)
    V4 = fx.Vector.make_type(4, fx.Float32)
    V2 = fx.Vector.make_type(2, fx.Float32)
    acc_end = n * WAVE * ACC
    got = _gp_count(cnt_at + 4 * pp)
    polls = fx.Int32(0)
    while (got < WAVES) & (polls < GP_POLLS):
        got = _gp_count(cnt_at + 4 * pp)
        polls = uniform(polls + 1)
    it = wave
    ok = it < cnt
    hf = lane // 16
    hh = (lane // 8) % 2
    tk = lane % 8
    if ok:
        v4s = [fx.Float32(0.0) for _ in range(4)]
        for w in range_constexpr(WAVES):
            at = red + (w * (wave_bytes // 4) + (it // 2) * (WAVE * ACC) + (16 * hh + tk + 8 * (it % 2)) * ACC)
            q4 = fx.ptr_load(at + 4 * hf, result_type=V4)
            v4s = [v4s[j] + fx.Float32(q4[j]) for j in range(4)]
        stg = red + (wave * (wave_bytes // 4) + acc_end + (lane % 16) * ACC + 4 * hf)
        fx.ptr_store(fx.Vector.from_elements(v4s, fx.Float32), stg)
    base = red + (wave * (wave_bytes // 4) + acc_end)
    qc = lane % 8
    for s_ in range_constexpr(2):
        tkl = s_ * 4 + lane // 8
        v2 = fx.ptr_load(base + (((qc // 4) * 8 + tkl) * ACC + 2 * (qc % 4)), result_type=V2)
        if ok:
            row0 = row0s[0]
            for j in range_constexpr(1, n):
                row0 = (it == j).select(row0s[j], row0)
            c["put_words"](
                part,
                (kpart * MAX_TOKENS + tkl) * QKVG_ROWS + row0 + 2 * qc,
                [fx.Float32(v2[0]).bitcast(fx.Int32), fx.Float32(v2[1]).bitcast(fx.Int32)],
            )


@flyc.jit
def _gemv_gp(c, kpart, row0s, cnt, frs, xb, wave_bytes: int):
    """(K1_GP; ``stage_gemv_ring``'s K1v2 form at one token tile of 8 tokens, c["gp"], LDS words c["gp_cnt"] .. + npair
    zeroed before the caller's x barrier) the WMMAs, the accumulator stores and K1_RV / K1_WL's reduce + puts pipelined
    by tile pair: a wave stores pair pp (K1_PACK's vector, its slot) once its WMMAs are issued and counts it in LDS
    word pp (lane 0, release); wave pp - 1 then waits for its pair's count of 16 and sums + puts it while the waves
    issue the next pairs' WMMAs (the SIMD's other waves keep its WMMA unit busy). Past the last WMMAs only pairs
    npair - 2 (wave npair - 2) and npair - 1 (wave npair - 1) are left, not 80 KB of stores, a CTA barrier and every
    pair's reduce. The same WMMAs in the same order, the same slots, sums and stores (bitwise). c["gp"] 2: the stores
    and counts pipelined alone, waves 0 .. npair - 1 reduce their pairs after their own WMMAs (one copy of the reduce
    code; no CTA barrier). c["gp"] 3: 1's pipeline with K1_R8S's reduce, two waves a pair (wave = tile): half the loads
    and puts a reducer wave, the last pairs' reduce past the WMMAs half as long."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    mode = c["gp"]
    lag = mode != 2
    n = len(row0s)
    npair = (n + 1) // 2
    cnt_at = lds_addr(c["gp_cnt"])
    wv = uniform(wave)
    accs = [fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(n)]
    for pp in range_constexpr(npair):
        for it in range_constexpr(2 * pp, min(2 * pp + 2, n)):
            for kc in range_constexpr(K_STEPS):
                accs[it] = wmma_bf16(frs[it][kc].bitcast(fx.BFloat16), xb[0][kc].bitcast(fx.BFloat16), accs[it])
        v = _gp_pack(accs, pp, n)
        if const_expr(pp == 0):
            rocdl.s_wait_dscnt(0)  # the fragments' LDS reads (tiles past frs_in) before the region's first store
        fx.ptr_store(v, red + (wave * (wave_bytes // 4) + pp * (WAVE * ACC) + lane * ACC))
        if lane == 0:
            _gp_signal(cnt_at + 4 * pp)
        if const_expr(mode == 1 and pp >= 1):
            if wv == pp - 1:
                _gp_reduce(c, kpart, row0s, cnt, pp - 1, wave_bytes, cnt_at)
        if const_expr(mode == 3 and pp >= 1):
            if (wv == 2 * pp - 2) | (wv == 2 * pp - 1):
                _gp_reduce8(c, kpart, row0s, cnt, pp - 1, wave_bytes, cnt_at)
    stamp(c, 4)  # the WMMAs issued (thread 0's wave; c["gp"] 1 / 3: past its own pair's reduce)
    if const_expr(mode == 1):
        if wv == npair - 1:
            _gp_reduce(c, kpart, row0s, cnt, npair - 1, wave_bytes, cnt_at)
    elif const_expr(mode == 3):
        if (wv == 2 * npair - 2) | (wv == 2 * npair - 1):
            _gp_reduce8(c, kpart, row0s, cnt, npair - 1, wave_bytes, cnt_at)
    else:
        if wv < npair:
            _gp_reduce(c, kpart, row0s, cnt, wv, wave_bytes, cnt_at)


def psn_par(c):
    """(CRFIX_PSN) the word offset of this K1's parity of ``k1_psn_s``: K1's layer & 1."""
    return (fx.Int32(c["layer"]) & 1) * PSN_WORDS


def psn_word(w):
    """(CRFIX_PSN) a partial's fp32 bits as a sentinel word: all ones (a NaN) becomes 0xFFFFFFFE (still NaN)."""
    w = fx.Int32(w)
    return (w == fx.Int32(SENT)).select(fx.Int32(SENT - 1), w)


def k1_put(c, part, i, words, psn=None):
    """A K part's partials ``words`` (fp32 bits) for (part, token, row) index ``i`` ..: tagged pairs at pair ``i`` of
    ``part`` (``put_words``), or (CRFIX_PSN: ``psn`` = (region, parity word offset), from ``psn_put_args`` outside any
    traced branch) sentinel words at word ``i`` of this K1's parity of ``k1_psn_s``, one device-scope store (8 / 16 B)."""
    if const_expr(psn is not None):
        reg, par = psn
        vals = [psn_word(w) for w in words]
        bo.buffer_store(
            vals[0] if len(vals) == 1 else fx.Vector.from_elements(vals, fx.Int32),
            rsrc(reg.value),
            par + i,
            cache_modifier=CM_DEV,
        )
    else:
        c["put_words"](part, i, words)


def psn_put_args(c):
    """(CRFIX_PSN) ``k1_put``'s ``psn``: (``k1_psn_s``, this K1's parity word offset), or None without the knob. Read
    outside any traced branch (no ``c.get`` in a traced if)."""
    return (c["psn_s"], psn_par(c)) if c.get("psn", False) else None


def psn_specs(c, pb):
    """(CRFIX_PSN) this thread's sentinel specs of elements ``pb`` .. ``pb + ELEMS`` (4 words a part, one 16 B load):
    under K1_HSPLIT its group's PARTS / K1_HSPLIT parts (``hsplit_poll``'s), else every part of its token
    (``half_sum``'s); [] for a thread past the step's tokens (no K1_HSPLIT)."""
    S, tid = c["S"], c["tid"]
    par = psn_par(c)
    if const_expr(hsplit_on(S)):
        NR, PPG = S * TOKEN_LANES, PARTS // K1_HSPLIT
        g, r = tid // NR, tid % NR
        tk = r // TOKEN_LANES
        return [(c["psn_s"], par + ((g * PPG + lh) * MAX_TOKENS + tk) * QKVG_ROWS + pb, 4) for lh in range(PPG)]
    tk = tid // TOKEN_LANES
    return [(c["psn_s"], par + (hf * MAX_TOKENS + tk) * QKVG_ROWS + pb, 4) for hf in range(PARTS)]


@flyc.jit
def stage_gemv_ring(c, kpart, row0s, cnt, issued: int = 0):
    """GEMV of K part ``kpart`` over the row tiles starting at ``row0s`` (traced row
    indices; a tile at or past ``cnt`` holds any valid row and writes nothing), every
    token tile at once. Each wave streams its K range (K_PER_WAVE of the part) of the
    tiles' rows into its own LDS ring with async copies (a row's bytes a copy:
    contiguous reads), a tile ahead of the WMMAs (``issued``: the first tiles' copies
    already in flight, ``ring_issue``); lane l of wave w takes row l % 16 of a tile from
    the ring and token 16 t + l % 16 of x (32 B a step straight from memory, the native
    WMMA operand layout on both). The waves' accumulators of each (row tile, token
    tile) are summed in wave order through LDS and the part's fp32 partials go to slot
    ``kpart`` of the mailbox."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    red, put, part = c["red"], c["put"], c["part"]
    a = c["args"]
    n = len(row0s)
    tiles = token_tiles(S)
    RING_, WAVE_BYTES_ = c.get("ring", RING), c.get("ring", RING) * TILE_BYTES  # (K1_RES: its slots)
    res = c.get("res", False)  # (K1_RES: every tile landed before the x poll, ``res_issue``)
    assert not c.get("psn", False) or (K1_RV and c.get("gp", 0) == 0), "CRFIX_PSN: the K1_RV put paths only"
    psn = psn_put_args(c)  # (CRFIX_PSN) hoisted: no c.get in the traced branches below
    # (K1v2) ``frs_in``: the first len(frs_in) tiles' A fragments, already in VGPRs (loaded from global); tile it past
    # them is in slot it - len(frs_in) of the wave's region (landed). ``xb_in``: the B operands, built by the caller
    # (no x poll). ``wave_bytes``: a wave's region (the accumulators and the K1_WL staging past them).
    frs_in, xb_in = c.get("frs_in"), c.get("xb_in")
    assert not K1W or (frs_in is None and xb_in is None and c.get("xv") is None and c.get("gp", 0) == 0), "K1W: the ring form"
    nv = len(frs_in) if frs_in is not None else 0
    if const_expr(frs_in is not None):
        WAVE_BYTES_ = c["wave_bytes"]
        assert res and issued == n and (n - nv) * TILE_BYTES <= WAVE_BYTES_, (n, nv, WAVE_BYTES_)
    else:
        assert not res or (issued == n and RING_ >= n), (issued, n, RING_)
    assert n * tiles * WAVE * ACC * 4 <= WAVE_BYTES_, (n, tiles)
    r_x = rsrc(a["x"])
    x_cm = c["x_cm"]
    mine = lds_addr(red) + wave * WAVE_BYTES_
    if const_expr(frs_in is None):
        ring_issue(c, kpart, row0s, range(issued, min(RING_, n)))
    toks = [fx.min(t * TILE + lane % 16, S - 1) for t in range(tiles)]
    fpl = res and K1_FPL and c.get("x_daf", False)  # (K1_FPL) the fragments before the x poll
    frs = None
    if const_expr(fpl):
        frs = [[ring_frag(c, mine + it * TILE_BYTES, kc) for kc in range(K_STEPS)] for it in range(n)]
    # (device.CRFIX_K1F) the ring form at one K step a wave, every tile's copies issued before the wait: the wave waits
    # for its own copies and reads its A fragments into VGPRs before the x poll (K1_FPL's form without the RES slots)
    k1f = (
        c.get("crfix_k1f", False)
        and not res
        and frs_in is None
        and xb_in is None
        and c.get("x_daf", False)
        and K_STEPS == 1
        and issued == n
        and n <= RING_
        and c.get("xv") is None
        and c.get("gp", 0) == 0
    )
    bx_k1f = k1f and c.get("bx") is not None  # (layout.BX) the fragments' reads under bx_x's second wait
    if const_expr(k1f and not bx_k1f):
        wait_lds_dma(0)
        fpl = True
        frs = [[ring_frag(c, mine + (it % RING_) * TILE_BYTES, kc) for kc in range(K_STEPS)] for it in range(n)]
    if const_expr(bx_k1f):
        wait_lds_dma(0)
        fpl = True
    if const_expr(frs_in is not None):
        fpl = True
        frs = [frs_in[it] if it < nv else [ring_frag(c, mine + (it - nv) * TILE_BYTES, kc) for kc in range(K_STEPS)]
               for it in range(n)]  # fmt: skip
    if const_expr(xb_in is not None):
        xb = xb_in
    elif const_expr(c.get("bx") is not None):
        # (layout.BX) x built here from the unpooled rows and the two norms' sums (K1F: its fragments read in there)
        xb, frs_b = bx_x(
            c, kpart, toks,
            (lambda: [[ring_frag(c, mine + (it % RING_) * TILE_BYTES, kc) for kc in range(K_STEPS)] for it in range(n)])
            if bx_k1f else None,
        )  # fmt: skip
        if const_expr(bx_k1f):
            frs = frs_b
        stamp(c, 6)  # (trace builds) this CTA's x built (thread 0's)
    elif const_expr(c.get("x_daf", False)):
        xb = x_poll(c, kpart, toks)
        stamp(c, 6)  # (trace builds) this CTA's x pairs arrived (thread 0's; K1_XDAF)
    else:
        xb = [
            [
                ld32(r_x, (toks[t] * HIDDEN + gemv_k(lane, wave, kpart, kc)) // 2, x_cm)
                for kc in range(K_STEPS)
            ]
            for t in range(tiles)
        ]
    xv = c.get("xv")  # (K1_XV) tiles whose weights a CTA holds in VGPRs: (fragments, row starts, count)
    accs_v = []
    if const_expr(xv is not None):
        # their WMMAs first: the fragments' registers are free before the LDS tiles' accumulators grow
        assert K1_RV and res
        for e in range_constexpr(len(xv[1])):
            acc_e = [fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(tiles)]
            for kc in range_constexpr(K_STEPS):
                f = xv[0][e][kc].bitcast(fx.BFloat16)
                for t in range_constexpr(tiles):
                    acc_e[t] = wmma_bf16(f, xb[t][kc].bitcast(fx.BFloat16), acc_e[t])
            accs_v.append(acc_e)
    if const_expr(c.get("gp", 0) > 0):
        # (K1_GP) the pair pipeline: K1v2's tiles (fragments and B operands given), K1_RV / PACK / WL at 8 tokens
        assert frs_in is not None and xb_in is not None and xv is None and tiles == 1 and 2 * S == TILE, (S, tiles)
        assert K1_RV and K1_PACK and K1_WL and not c.get("r8s", K1_R8S) and 4 * S == WAVE and (n + 1) // 2 * 2 <= WAVES
        assert (n - nv) * TILE_BYTES <= n * WAVE * ACC * 4 and (n * WAVE * ACC + WAVE * ACC) * 4 <= WAVE_BYTES_
        _gemv_gp(c, kpart, row0s, cnt, frs, xb, WAVE_BYTES_)
        if const_expr(SECOND_TASKS > 0):
            lds_barrier()  # the LDS is reused by the next task / stage
        return
    accs = [
        [fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(tiles)] for _ in range(n)
    ]
    for it in range_constexpr(n):
        if const_expr(not res and not k1f):
            wait_lds_dma((min(n, RING_ + it) - it - 1) * TILE_COPIES)
        buf = mine + (it % RING_) * TILE_BYTES
        for kc in range_constexpr(K_STEPS):
            if const_expr(fpl):
                f = frs[it][kc].bitcast(fx.BFloat16)
            else:
                f = ring_frag(c, buf, kc).bitcast(fx.BFloat16)
            for t in range_constexpr(tiles):
                accs[it][t] = wmma_bf16(f, xb[t][kc].bitcast(fx.BFloat16), accs[it][t])
        if const_expr(it + RING_ < n and frs_in is None):  # (K1v2: every tile resident, the slots hold the tail)
            rocdl.s_wait_dscnt(0)  # this tile's reads are done before its next copy
            ring_issue(c, kpart, row0s, [it + RING_])
    n_l = n  # the LDS tiles' slots (valid below ``cnt``)
    if const_expr(xv is not None):
        accs = accs + accs_v
        row0s = list(row0s) + list(xv[1])
        n = len(row0s)  # the VGPR tiles are sums n_l .. n_l + xv[2] below
        assert n * tiles * WAVE * ACC * 4 <= WAVE_BYTES_, (n, tiles)
        # (pf_alias) the last wave's sums end before the code prefetch's words in its region's tail
        assert not c.get("pf_alias", False) or n * tiles * WAVE * ACC * 4 <= WAVE_BYTES_ - PF_ALIAS_BYTES
    stamp(c, 4)  # the WMMAs issued (thread 0's wave)
    # each wave's accumulators into its own LDS (its ring, done with)
    rocdl.s_wait_dscnt(0)
    pack = K1_PACK and K1_RV and tiles == 1 and S <= TILE // 2  # (K1_PACK) two tiles' token columns 0..7 a vector
    if const_expr(pack):
        for pp in range_constexpr((n + 1) // 2):
            v = accs[2 * pp][0]
            if const_expr(2 * pp + 1 < n):
                b = accs[2 * pp + 1][0]
                v = fx.Vector.from_elements(
                    [
                        fx.Int32(
                            update_dpp_i32(
                                fx.Float32(v[j]).bitcast(fx.Int32), fx.Float32(b[j]).bitcast(fx.Int32), 0x118, 0xF, 0xC, False
                            )
                        ).bitcast(fx.Float32)
                        for j in range(ACC)
                    ],
                    fx.Float32,
                )  # fmt: skip
            fx.ptr_store(v, red + (wave * (WAVE_BYTES_ // 4) + pp * (WAVE * ACC) + lane * ACC))
    else:
        for it in range_constexpr(n):
            for t in range_constexpr(tiles):
                fx.ptr_store(
                    accs[it][t],
                    red
                    + (
                        wave * (WAVE_BYTES_ // 4)
                        + (it * tiles + t) * (WAVE * ACC)
                        + lane * ACC
                    ),
                )
    lds_barrier()
    stamp(c, 5)  # every wave's accumulators in LDS
    if const_expr(K1_RV):
        # (device.K1_RV) thread (tile it, row half hh, token tk) sums a WMMA lane's accumulator (rows 8 hh .. + 8 of
        # token tk) over the waves in wave order, two 16 B LDS loads a wave, and puts the 8 rows as four stores of two
        # tagged pairs: the values and order of the row-a-thread loop below
        V4 = fx.Vector.make_type(4, fx.Float32)
        n_u = n * 2 * S
        acc_end = n * tiles * WAVE * ACC  # a wave region's accumulator floats (the unpacked bound)
        wl = (
            K1_WL
            and 2 * S == TILE
            and n_u <= THREADS
            and (acc_end + WAVE * ACC) * 4 <= WAVE_BYTES_
            and -(-n_u // WAVE) < WAVES  # (the code prefetch's alias words: the last wave's region tail)
        )
        r8s = c.get("r8s", K1_R8S) and wl and n < WAVES and n * 4 * S <= THREADS
        if const_expr(r8s):
            # (K1_R8S) wave w = tile w: lane l sums floats 4 hf .. 4 hf + 3 (hf = l / 16) of K1_RV's thread (row half
            # hh = l / 8 % 2, token tk = l % 8) over the waves in wave order, one 16 B LDS load a wave (K1_RV's sums:
            # the same values in the same order, a sum's 8 floats on two lanes), into the staging slot of K1_RV's lane
            # 8 hh + tk; then K1_WL's stores of the wave's 8 lines (tile w x 8 tokens): two stores, 4 lines each
            if wave < n:
                it = wave
                ok = it < cnt
                if const_expr(xv is not None):
                    ok = ok | ((it >= n_l) & (it < n_l + xv[2]))
                hf = lane // 16
                hh = (lane // 8) % 2
                tk = lane % 8
                if ok:
                    slot = it * tiles + tk // TILE
                    v4s = [fx.Float32(0.0) for _ in range(4)]
                    for w in range_constexpr(WAVES):
                        if const_expr(pack):
                            at = red + (w * (WAVE_BYTES_ // 4) + (it // 2) * (WAVE * ACC) + (16 * hh + tk + 8 * (it % 2)) * ACC)  # fmt: skip
                        else:
                            at = red + (w * (WAVE_BYTES_ // 4) + slot * (WAVE * ACC) + (16 * hh + tk % TILE) * ACC)
                        q4 = fx.ptr_load(at + 4 * hf, result_type=V4)
                        v4s = [v4s[j] + fx.Float32(q4[j]) for j in range(4)]
                    stg = red + (wave * (WAVE_BYTES_ // 4) + acc_end + (lane % 16) * ACC + 4 * hf)
                    fx.ptr_store(fx.Vector.from_elements(v4s, fx.Float32), stg)
                V2 = fx.Vector.make_type(2, fx.Float32)
                base = red + (wave * (WAVE_BYTES_ // 4) + acc_end)
                qc = lane % 8
                for s_ in range_constexpr(2):
                    tkl = s_ * 4 + lane // 8
                    v2 = fx.ptr_load(base + (((qc // 4) * 8 + tkl) * ACC + 2 * (qc % 4)), result_type=V2)
                    if ok:
                        row0 = row0s[0]
                        for j in range_constexpr(1, n):
                            row0 = (it == j).select(row0s[j], row0)
                        k1_put(
                            c,
                            part,
                            (kpart * MAX_TOKENS + tkl) * QKVG_ROWS + row0 + 2 * qc,
                            [fx.Float32(v2[0]).bitcast(fx.Int32), fx.Float32(v2[1]).bitcast(fx.Int32)],
                            psn,
                        )
            if const_expr(SECOND_TASKS > 0):
                lds_barrier()  # the LDS is reused by the next task / stage
            return
        for p in range_constexpr(-(-n_u // THREADS)):
            u = tid + p * THREADS
            it = u // (2 * S)
            # (the knob-off IR order: u < n_u before it < cnt, as without K1_XV)
            if const_expr(xv is not None):
                live = (u < n_u) & ((it < cnt) | ((it >= n_l) & (it < n_l + xv[2])))
            else:
                live = (u < n_u) & (it < cnt)
            if live:
                hh = (u // S) % 2
                tk = u % S
                slot = it * tiles + tk // TILE
                vs = [fx.Float32(0.0) for _ in range(ACC)]
                for w in range_constexpr(WAVES):
                    if const_expr(pack):
                        # (K1_PACK) tile it's lane 16 hh + tk in the packed vector of tiles it - it % 2, it - it % 2 + 1
                        at = red + (w * (WAVE_BYTES_ // 4) + (it // 2) * (WAVE * ACC) + (16 * hh + tk + 8 * (it % 2)) * ACC)  # fmt: skip
                    else:
                        at = red + (w * (WAVE_BYTES_ // 4) + slot * (WAVE * ACC) + (16 * hh + tk % TILE) * ACC)
                    lo = fx.ptr_load(at, result_type=V4)
                    hi = fx.ptr_load(at + 4, result_type=V4)
                    vs = [vs[j] + fx.Float32(lo[j] if j < 4 else hi[j - 4]) for j in range(ACC)]
                if const_expr(wl):
                    # (K1_WL) this lane's 8 sums into its wave's staging slot (lane u % WAVE)
                    stg = red + (wave * (WAVE_BYTES_ // 4) + acc_end + lane * ACC)
                    fx.ptr_store(fx.Vector.from_elements(vs[:4], fx.Float32), stg)
                    fx.ptr_store(fx.Vector.from_elements(vs[4:], fx.Float32), stg + 4)
                else:
                    row0 = row0s[0]
                    for j in range_constexpr(1, n):
                        row0 = (it == j).select(row0s[j], row0)
                    at_p = (kpart * MAX_TOKENS + tk) * QKVG_ROWS + row0 + 8 * hh
                    if const_expr(psn is not None):
                        # (CRFIX_PSN) the 8 rows' sums as two 16 B sentinel-word stores
                        k1_put(c, part, at_p, [vs[q].bitcast(fx.Int32) for q in range(4)], psn)
                        k1_put(c, part, at_p + 4, [vs[4 + q].bitcast(fx.Int32) for q in range(4)], psn)
                    else:
                        for q in range_constexpr(ACC // 2):
                            c["put_words"](part, at_p + 2 * q, [vs[2 * q].bitcast(fx.Int32), vs[2 * q + 1].bitcast(fx.Int32)])  # fmt: skip
            if const_expr(wl):
                # (K1_WL) the wave's 16 lines (tiles 2 w, 2 w + 1 x 8 tokens): store s, lane l writes chunk qc = l % 8
                # (rows 2 qc, 2 qc + 1) of line lw = 4 s + l / 8, from the staging slot of the lane that summed it
                # (u % 16 = 8 hh + tk, hh = qc / 4). LDS ops of a wave run in order: the slot holds its lanes' sums.
                if wave * WAVE < n_u:
                    V2 = fx.Vector.make_type(2, fx.Float32)
                    base = red + (wave * (WAVE_BYTES_ // 4) + acc_end)
                    qc = lane % 8
                    for s_ in range_constexpr(ACC // 2):
                        lw = s_ * 4 + lane // 8
                        itl = wave * 2 + lw // 8
                        tkl = lw % 8
                        v2 = fx.ptr_load(
                            base + (((lw // 8) * 16 + (qc // 4) * 8 + tkl) * ACC + 2 * (qc % 4)), result_type=V2
                        )
                        ok_l = itl < cnt
                        if const_expr(xv is not None):
                            ok_l = ok_l | ((itl >= n_l) & (itl < n_l + xv[2]))
                        if ok_l:
                            row0 = row0s[0]
                            for j in range_constexpr(1, n):
                                row0 = (itl == j).select(row0s[j], row0)
                            k1_put(
                                c,
                                part,
                                (kpart * MAX_TOKENS + tkl) * QKVG_ROWS + row0 + 2 * qc,
                                [fx.Float32(v2[0]).bitcast(fx.Int32), fx.Float32(v2[1]).bitcast(fx.Int32)],
                                psn,
                            )
        if const_expr(SECOND_TASKS > 0):
            lds_barrier()  # the LDS is reused by the next task / stage
        return
    # the partials of the part: thread (row of the tiles, token), summed in wave order
    n_out = n * ROWS * S
    for p in range_constexpr(-(-n_out // THREADS)):
        idx = tid + p * THREADS
        r = idx % (n * ROWS)
        it = r // ROWS
        if (idx < n_out) & (it < cnt):
            tk = idx // (n * ROWS)
            rt = r % ROWS
            slot = it * tiles + tk // TILE
            v = fx.Float32(0.0)
            for w in range_constexpr(WAVES):
                v = v + fx.ptr_load(
                    red
                    + (
                        w * (WAVE_BYTES_ // 4)
                        + slot * (WAVE * ACC)
                        + (16 * (rt // 8) + tk % TILE) * ACC
                        + rt % 8
                    )
                )
            row0 = row0s[0]
            for j in range_constexpr(1, n):
                row0 = (it == j).select(row0s[j], row0)
            put(part, (kpart * MAX_TOKENS + tk) * QKVG_ROWS + row0 + rt, v)
    if const_expr(SECOND_TASKS > 0):
        lds_barrier()  # the LDS is reused by the next task / stage


@flyc.jit
def stage_gemv(c, rg, kpart, first=None):
    """GEMV task: K part ``kpart`` of row group ``rg`` (G_TILES WMMA tiles), through the
    per-wave LDS ring (``stage_gemv_ring``); with ``first`` (weights already in
    registers) or deferred norms, ``stage_gemv_regs``."""
    if const_expr(first is not None or c.get("defer", False) or not RING_OK):
        assert not K1W, "SGLANG_AMD_MONO_MUSE_FP8QKV: the ring form"
        stage_gemv_regs(c, rg, kpart, first)
        return
    stage_gemv_rings(
        c, kpart, [rg * G_ROWS + it * ROWS for it in range(G_TILES)], G_TILES
    )


def spread_rows(lo, cnt, maxt):
    """The row starts of a spread range's ``maxt`` tile slots (a slot past ``cnt``:
    row 0, valid memory that writes nothing)."""
    return [
        (fx.Int32(it) < cnt).select((lo + it) * ROWS, fx.Int32(0)) for it in range(maxt)
    ]


@flyc.jit
def stage_gemv_regs(c, rg, kpart, first=None):
    """``stage_gemv`` with the weights loaded straight into registers (``first``: a
    merged launch's, already in flight; else loaded here), a token tile at a time,
    the waves' accumulators summed in wave order through ``red``."""
    S, tid, lane = c["S"], c["tid"], c["lane"]
    red, put, part = c["red"], c["put"], c["part"]
    a = c["args"]
    tiles = token_tiles(S)
    r_x = rsrc(a["x"])
    x_cm = c["x_cm"]
    w = first if first is not None else gemv_w_loads(c, rg, kpart, a["w"])
    if const_expr(c.get("defer", False)):
        stage_gemv_deferred(c, rg, kpart, w)
        return
    for t in range_constexpr(tiles):
        tok = fx.min(t * TILE + lane % 16, S - 1)
        xb = x_loads(c, r_x, tok, kpart, x_cm)
        rocdl.sched_barrier(0)
        for it in range_constexpr(G_TILES):
            red_store(c, red, it, tile_acc(w[it], xb))
        gpu.barrier()
        nt = min(TILE, S - t * TILE)
        n_out = G_ROWS * nt
        for p in range_constexpr(-(-n_out // THREADS)):
            idx = tid + p * THREADS
            if idx < n_out:
                r = idx % G_ROWS
                tk = t * TILE + idx // G_ROWS
                v = wmma_row_sum(
                    red + (r // ROWS) * RED_FLOATS, r % ROWS, idx // G_ROWS
                )
                put(part, (kpart * MAX_TOKENS + tk) * QKVG_ROWS + rg * G_ROWS + r, v)
        gpu.barrier()  # ``red`` is reused by the next token tile / task


def spread_tiles(c, bid):
    """A merged launch's GEMV spread (``c["late"]``: [(first CTA, count)] of the CTAs
    that reach K1 late, which take no GEMV work): K part ``bid % K_PARTS``'s row tiles
    in contiguous ranges over the other CTAs of that part, in CTA order. (first tile,
    tiles) of this CTA; (0, 0) for a late CTA."""
    T = QKVG_ROWS // ROWS
    r = bid % K_PARTS
    below = fx.Int32(0)
    total = fx.Int32(0)
    late = fx.Int32(0) == fx.Int32(1)
    for a0, n in c["late"]:
        first = (
            a0 + (r - a0 % K_PARTS + K_PARTS) % K_PARTS
        )  # the group's first CTA of part r
        cnt = (first < a0 + n).select((a0 + n - 1 - first) // K_PARTS + 1, fx.Int32(0))
        d = fx.max(bid - first, fx.Int32(0))
        below = below + fx.min((d + K_PARTS - 1) // K_PARTS, cnt)
        total = total + cnt
        late = late | ((bid >= a0) & (bid < a0 + n))
    n_early = BLOCKS // K_PARTS - total
    j = bid // K_PARTS - below
    q = fx.Int32(T) // n_early
    rem = fx.Int32(T) - q * n_early
    cut = n_early - rem
    in_lo = j < cut
    lo = in_lo.select(j * q, cut * q + (j - cut) * (q + 1))
    cnt_j = in_lo.select(q, q + 1)
    return lo, late.select(fx.Int32(0), cnt_j)


def spread_max_tiles(late) -> int:
    """The most row tiles a CTA of ``spread_tiles`` takes (its static unroll)."""
    T = QKVG_ROWS // ROWS
    most = 0
    for r in range(K_PARTS):
        n_late = sum(1 for a0, n in late for b in range(a0, a0 + n) if b % K_PARTS == r)
        most = max(most, -(-T // (BLOCKS // K_PARTS - n_late)))
    return most


def spread_counts(late) -> list:
    """(build time) ``spread_tiles``'s tile count of every CTA, the same arithmetic in Python (0: a late CTA).
    Checked against ``spread_max_tiles`` and each K part's row tiles; the launch re-checks the counts it acts on
    (``layer.build_layer``'s code prefetch under K1_RES)."""
    T = QKVG_ROWS // ROWS
    out = []
    for bid in range(BLOCKS):
        r = bid % K_PARTS
        below = total = 0
        late_cta = False
        for a0, n in late:
            first = a0 + (r - a0 % K_PARTS + K_PARTS) % K_PARTS
            cnt = (a0 + n - 1 - first) // K_PARTS + 1 if first < a0 + n else 0
            below += min((max(bid - first, 0) + K_PARTS - 1) // K_PARTS, cnt)
            total += cnt
            late_cta = late_cta or a0 <= bid < a0 + n
        n_early = BLOCKS // K_PARTS - total
        j = bid // K_PARTS - below
        q = T // n_early
        cut = n_early - (T - q * n_early)
        out.append(0 if late_cta else (q if j < cut else q + 1))
    assert max(out) == spread_max_tiles(late), (max(out), spread_max_tiles(late))
    assert all(sum(out[r::K_PARTS]) == T for r in range(K_PARTS))
    return out


DOM_TASKS = (HEAD_TASKS + GATE_TASKS) // 2  # a die's tasks (K1_DOM): 36
DOM_TILES = 4 * DOM_TASKS  # a die's row tiles: 144 (task t holds tiles 4 t .. 4 t + 3)
# (K1_DOM) a die's K part p on its local XCD p // 2: class A (p odd) are the CTAs b / 8 in 1..7 and 23..31 (b / 8 == 1:
# the late boundary CTAs), class B (p even) b / 8 in 0 and 8..22; 16 CTAs a class and XCD.
DOM_A_LO, DOM_A_HI = 7, 23


def dom_shape(S: int, late) -> bool:
    """(build time) The TP4 8-row shape the die spreads (K1_DOM, K1_XV) are laid out for: 8 K parts over 256 CTAs,
    72 tasks of 4 row tiles, the boundary's CTAs 8 .. 8 + 8 w late (w >= 1), roles' XCDs known."""
    late = list(late)
    return (
        K1_DOM
        and ROT != "w"  # (roles rotated by a word the host writes: the XCD of a role is not known)
        and S == 8
        and BLOCKS == 256
        and K_PARTS == 8
        and len(late) == 1
        and late[0][0] == 8
        and late[0][1] % 8 == 0
        and 8 <= late[0][1] <= 16
        and HT0 == 0
        and 2 * DOM_TASKS == HEAD_TASKS + GATE_TASKS == 72
        and 2 * DOM_TILES == QKVG_ROWS // ROWS
        and 4 * ROWS == HEAD_DIM
    )


def dom_on(S: int, late) -> bool:
    """(build time) Whether a merged launch's K1 takes the K1_DOM spread: the TP4 8-row shape it is laid out for, with
    the same tile counts a CTA as ``spread_tiles`` (so the code prefetch's alias holds)."""
    if not (dom_shape(S, late) and list(late) == [(8, 8)]):
        return False
    cnts = [dom_count(b) for b in range(BLOCKS)]
    assert cnts == spread_counts(late), "K1_DOM: a CTA's tile count differs from spread_tiles'"
    return True


def dom_count(b: int) -> int:
    """(build time) a CTA's K1_DOM tile count (by b / 8 alone)."""
    m = b // 8
    return 0 if m == 1 else (10 if m >= DOM_A_HI else 9)


def dom_rotation():
    """(K1_DOM) r such that the CTA of ``run_k1``'s ``bid`` runs on XCD (bid + r) & 7: the launch's dispatch rotation
    c for block ids (``ROT`` "" or "x"); roles (``device.role_enter``, ROT "0".."7": role = b + c + ROT) run on XCD
    (role - ROT) & 7 whatever c is."""
    if ROT in ("", "x"):
        return hw_rotation()
    return fx.Int32((8 - int(ROT)) & 7)


def dom_spread(bid, rot):
    """(K1_DOM) this CTA's (first tile, tiles, K part, task): the die's row tiles split over the die's CTAs of each
    K part in contiguous ranges; ``task`` >= HEAD_TASKS + GATE_TASKS for a CTA without a head / gate task."""
    u = (bid + rot) & 7
    d, xl, m = u >> 2, u & 3, bid >> 3
    in_a = ((m >= 1) & (m <= DOM_A_LO)) | (m >= DOM_A_HI)
    # class B: m 0 -> 0, 8..22 -> 1..15, 9 tiles each; class A: m 2..7 -> 0..5 (9 tiles), 23..31 -> 6..14 (10 tiles)
    lo_b = (m == 0).select(fx.Int32(0), (m - DOM_A_LO) * 9)
    lo_a = (m <= DOM_A_LO).select((m - 2) * 9, 54 + (m - DOM_A_HI) * 10)
    cnt_a = (m == 1).select(fx.Int32(0), (m <= DOM_A_LO).select(fx.Int32(9), fx.Int32(10)))
    lo = d * DOM_TILES + in_a.select(lo_a, lo_b)
    cnt = in_a.select(cnt_a, fx.Int32(9))
    kpart = xl * 2 + in_a.select(fx.Int32(1), fx.Int32(0))
    task = (m <= 8).select(d * DOM_TASKS + xl * 9 + m, fx.Int32(HEAD_TASKS + GATE_TASKS))
    return lo, cnt, kpart, task


DOMH_TILES = 72  # (CRFIX_DOMH) a die's row tiles: its 18 tasks x 4
DOMH_MAXT = 11  # (CRFIX_DOMH) the most die tiles a CTA holds (the 7-CTA parts' first two CTAs)


def domh_on(S: int, late) -> bool:
    """(build time, CRFIX_DOMH) the TP8 8-row shape the die split is laid out for: 16 K parts over 256 CTAs, 36 tasks
    of 4 row tiles (16 q, 2 k, 2 v, 16 gates), the boundary's CTAs 8 .. 15 late, the ring form, roles' XCDs known."""
    return (
        ROT != "w"
        and S == 8
        and BLOCKS == 256
        and K_PARTS == 16
        and list(late) == ([(8, 16)] if BND2 else [(8, 8)])
        and HT0 == 0
        and LOCAL_Q_HEADS == 16
        and LOCAL_KV_HEADS == 2
        and HEAD_TASKS + GATE_TASKS == 36
        and 2 * DOMH_TILES == QKVG_ROWS // ROWS
        and 4 * ROWS == HEAD_DIM
        and not K1_RES
    )


def domh_spread(bid, rot):
    """(CRFIX_DOMH) this CTA's (first die tile, tiles, K part, task, die). The CTA runs on XCD u = (bid + rot) & 7,
    die d = u >> 2; with m = bid >> 3 and xl = u & 3 it takes K part 4 xl + (m & 3): a part's 8 CTAs (m = its class
    + 4 j) split its 72 die tiles 9 a CTA, and the 4 parts of class 1 lose their m = 1 CTA (the boundary's, late, no
    tiles) and split them 11, 11, 10 .. over the other 7. Task slot k = 4 m + xl < 18 of die d: q heads 8 d + k (k < 8),
    k head d (8), v head d (9), gates 8 d + k - 10; past 18 no task (HEAD_TASKS + GATE_TASKS)."""
    u = (bid + rot) & 7
    d, xl, m = u >> 2, u & 3, bid >> 3
    kpart = xl * 4 + (m & 3)
    j = m >> 2
    if BND2:  # (build time: a plain helper, not traced)
        # (layout.BND2) the class-2 parts lose their m = 2 CTA (a second bnd copy) as class 1 loses the boundary's m = 1
        short = ((m & 3) == 1) | ((m & 3) == 2)
    else:
        short = (m & 3) == 1  # the parts that lose the boundary CTA m = 1
    jl = j - 1
    lo_s = (jl < 2).select(jl * 11, 22 + (jl - 2) * 10)
    cnt_s = (jl < 2).select(fx.Int32(11), fx.Int32(10))
    lo = short.select(lo_s, j * 9)
    if BND2:
        cnt = ((m == 1) | (m == 2)).select(fx.Int32(0), short.select(cnt_s, fx.Int32(9)))
    else:
        cnt = (m == 1).select(fx.Int32(0), short.select(cnt_s, fx.Int32(9)))
    k = m * 4 + xl
    t_q = d * 8 + k
    t_g = GT0 + d * 8 + (k - 10)
    task = (k < 8).select(t_q, (k == 8).select(HT0 + LOCAL_Q_HEADS + d, (k == 9).select(HT0 + LOCAL_Q_HEADS + LOCAL_KV_HEADS + d, t_g)))
    task = (k < 18).select(task, fx.Int32(HEAD_TASKS + GATE_TASKS))
    return lo, cnt, kpart, task, d


DOMHL_CAP = {1: 12, 2: 11}  # (DOMH_LATE) the most die tiles a CTA holds
DOMHL_MIN = 6  # (DOMH_LATE) a late CTA's tiles where the part's early CTAs can hold the rest


@functools.lru_cache(maxsize=None)
def domh_late_plan(S: int, npes: int, mode: int):
    """(build time, DOMH_LATE) (first die tile, tiles) by m = b / 8: ``domh_spread``'s parts (class m & 3), each part's 72 die
    tiles in m order, the unpool CTAs' (K3's CTA map: m = 0 and unp0 / 8 ..) shares small."""
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn

    b = ffn.k3_bases(S, npes if npes in (4, TP) else TP)  # (a 4-rank test's own map; a one-GPU test: the TP-way group's)
    assert b["bnd0"] == 8 and b["unp0"] % 8 == 0 and (b["unp_jobs"] - S) % 8 == 0, b
    late = {0, *range(b["unp0"] // 8, (b["unp0"] + b["unp_jobs"] - S) // 8)}
    lo, cnt = [0] * 32, [0] * 32
    for cls in range(4):
        ms = [m for m in range(cls, 32, 4) if m != 1]
        ls, es = [m for m in ms if m in late], [m for m in ms if m not in late]
        assert ls and es, (cls, ls, es)
        n_l = max(DOMHL_MIN * len(ls), DOMH_TILES - DOMHL_CAP[mode] * len(es))
        for g, n in ((ls, n_l), (es, DOMH_TILES - n_l)):
            for i, m in enumerate(g):
                cnt[m] = n // len(g) + (i < n % len(g))
        at = 0
        for m in ms:
            lo[m] = at
            at += cnt[m]
        assert at == DOMH_TILES and max(cnt[m] for m in ms) <= DOMHL_CAP[mode], (cls, cnt)
    return tuple(lo), tuple(cnt)


def domh_ring_issue(c, kpart, row0s, n: int, cnt, cmin: int):
    """(DOMH_LATE) ``ring_issue`` of the first ``n`` tiles, the slots past the CTA's ``cnt`` not copied (nothing reads them)."""
    k0 = kpart * K_PART + c["wave"] * K_PER_WAVE
    mine = lds_addr(c["red"]) + c["wave"] * (RING * TILE_BYTES)
    for it in range(n):
        if it < cmin:
            ring_copy(c, mine + it * TILE_BYTES, row0s[it], k0)
        else:
            ring_copy_if(c, mine + it * TILE_BYTES, row0s[it], k0, fx.Int32(it) < cnt)


def domh_rows(lo, cnt, d, maxt: int = DOMH_MAXT):
    """(CRFIX_DOMH) the row starts of a CTA's ``maxt`` tile slots: die tile i = lo + it of die d is global tile 32 d + i
    (q heads 8 d ..), 64 + 4 d + i - 32 (k head d), 72 + 4 d + i - 36 (v head d), 80 + 32 d + i - 40 (gates 8 d ..);
    a slot past ``cnt``: row 0 (valid memory that writes nothing)."""
    out = []
    for it in range(maxt):
        i = lo + it
        g = (i < 32).select(d * 32 + i, (i < 36).select(64 + d * 4 + (i - 32), (i < 40).select(72 + d * 4 + (i - 36), 80 + d * 32 + (i - 40))))
        out.append((fx.Int32(it) < cnt).select(g * ROWS, fx.Int32(0)))
    return out


@functools.lru_cache(maxsize=None)
def k1_plan(S: int, late: tuple, npes: int):
    """(build time, K1_XV) The GEMV spread by die with early CTAs holding VGPR tiles, or None. Every count is a
    function of m = b / 8 alone (b's XCD class only picks the K part), so a die's (XCD, m) grid is the same for
    every rotation. Returns per m (0 .. 31): ``cls`` (the K part 2 xl + cls), ``lo`` (the first of the CTA's tiles
    within its die's DOM_TILES of that part), ``nl`` (its RES tiles: from lo) and ``nv`` (its VGPR tiles: after them),
    and ``L`` (the late CTAs' most tiles). Early: K3's fin CTAs past the boundary's and the CTAs past the unpool jobs;
    late: the unpool CTAs (0 .. S, unp0 ..). The RES counts keep ``pf_alias``: 10 only at b >= its limit."""
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn

    if not (K1_XV > 0 and K1_RV and dom_shape(S, late) and k1_res_on(S, list(late))):
        return None
    w = late[0][1] // 8
    b = ffn.k3_bases(S, npes)
    if not (b["bnd0"] == 8 and b["fin0"] == 8 and b["unp0"] % 8 == 0 and (b["unp_jobs"] - S) % 8 == 0):
        return None
    u0, u1 = b["unp0"] // 8, (b["unp0"] + b["unp_jobs"] - S) // 8
    M = BLOCKS // 8
    if not (w + 1 <= u0 <= u1 <= M):
        return None
    kind = ["bnd" if 1 <= m <= w else ("late" if m == 0 or u0 <= m < u1 else "early") for m in range(M)]
    lim = pf_alias_lim(late)
    cap = [RES_RING if 8 * m >= lim else RES_RING - 1 for m in range(M)]
    early = sorted((m for m in range(M) if kind[m] == "early"), reverse=True)  # the idle ones (high m) first
    lates = [m for m in range(M) if kind[m] == "late"]
    if not early or not lates:
        return None
    cls = [1] * M  # (the boundary's m: no tiles)
    for i, m in enumerate(early):
        cls[m] = i % 2
    for i, m in enumerate(lates):
        cls[m] = i % 2
    best = None
    for L in range(1, RES_RING):
        nl, nv, ok = [0] * M, [0] * M, True
        for k in (0, 1):
            le = [m for m in lates if cls[m] == k]
            ea = [m for m in early if cls[m] == k]
            for m in le:
                nl[m] = L
            for m in ea:
                nl[m] = cap[m]
            d = DOM_TILES - sum(nl[m] for m in le + ea)
            if d < 0:  # late CTAs at L - 1 (the latest m first)
                if -d > len(le) or L == 1:
                    ok = False
                    break
                for m in sorted(le, reverse=True)[:-d]:
                    nl[m] = L - 1
            elif d > K1_XV * len(ea):
                ok = False
                break
            else:  # VGPR tiles round-robin over the early CTAs, the idle ones first
                for i in range(d):
                    nv[ea[i % len(ea)]] += 1
        if ok:
            best = (L, nl, nv)
            break
    if best is None:
        return None
    L, nl, nv = best
    lo = [0] * M
    for k in (0, 1):
        at = 0
        for m in range(M):
            if cls[m] == k and kind[m] != "bnd":
                lo[m] = at
                at += nl[m] + nv[m]
        assert at == DOM_TILES, (k, at)
    assert all(nl[m] <= RES_RING - 1 for m in range(M) if 8 * m < lim) and max(nv) <= K1_XV
    return {"cls": cls, "lo": lo, "nl": nl, "nv": nv, "L": L, "kind": kind}


def pf_alias_lim(late) -> int:
    """``pf_alias``'s CTA limit (the first CTA of ``spread_tiles`` holding RES_RING tiles)."""
    full = [b for b, c in enumerate(spread_counts(late)) if c >= RES_RING]
    return min(full) if full else BLOCKS


def m_table(m, vals):
    """vals[m] for a traced m (0 .. len(vals) - 1): a select chain over the distinct runs."""
    out = fx.Int32(vals[0])
    for i in range(1, len(vals)):
        if vals[i] != vals[i - 1]:
            out = (m >= i).select(fx.Int32(vals[i]), out)
    return out


def plan_spread(bid, rot, plan):
    """(K1_XV) this CTA's (first RES tile, RES tiles, first VGPR tile, VGPR tiles, K part, task) under ``plan``."""
    u = (bid + rot) & 7
    d, xl, m = u >> 2, u & 3, bid >> 3
    base = d * DOM_TILES + m_table(m, plan["lo"])
    nl = m_table(m, plan["nl"])
    kpart = xl * 2 + m_table(m, plan["cls"])
    task = (m <= 8).select(d * DOM_TASKS + xl * 9 + m, fx.Int32(HEAD_TASKS + GATE_TASKS))
    return base, nl, base + nl, m_table(m, plan["nv"]), kpart, task


def k1_res_on(S: int, late) -> bool:
    """Whether a merged launch's K1 GEMV (x flag, not deferred) takes the K1_RES form: ``run_k1``'s ``res_on``."""
    n = spread_max_tiles(late)
    return (
        K1_RES
        and n <= RES_RING
        and ring_group(S, RES_RING * TILE_BYTES) >= n
        and not (2 <= S <= 4 and n == G_TILES + 1)
    )


def pf_alias(S: int, late):
    """K1_RES + the code prefetch (``layer.build_layer``): the prefetch's dead DMA words go to the last
    PF_ALIAS_BYTES of K1's RES slots (the last wave's slot RES_RING - 1) instead of an LDS symbol of their own,
    which would put the launch past the LDS (327680 + 256). (byte offset in K1's ``red``, CTA limit): the CTAs
    below the limit hold fewer than RES_RING tiles, so slot RES_RING - 1 holds a tile past their count, whose
    sums are never read (with RES_RING > RES_TILES, TP8's 1 KB tiles, no CTA holds a tile there: every CTA is
    below the limit); the accumulators sit at each wave region's start, the head / gate tasks use no LDS, and
    K1 is the launch's last stage. Only CTAs below the limit prefetch (code line bid * WAVE + lane: the first
    limit * WAVE * 128 B of the code)."""
    n = spread_max_tiles(late)
    region = RES_RING * TILE_BYTES  # a wave's RES slots
    off = WAVES * region - PF_ALIAS_BYTES
    assert PF_ALIAS_BYTES <= TILE_BYTES and WAVES * region <= 327680
    # the last wave's accumulators (``stage_gemv_ring``: n x token tiles of WAVE x ACC floats) end before the words
    assert (WAVES - 1) * region + n * token_tiles(S) * WAVE * ACC * 4 <= off
    cnts = spread_counts(late)
    full = [b for b, c in enumerate(cnts) if c >= RES_RING]
    lim = min(full) if full else BLOCKS
    assert all(c < RES_RING for c in cnts[:lim])  # no CTA both prefetches and holds a tile in slot RES_RING - 1
    return off, lim


def spread_w_loads(c, lo, cnt, kpart, w, maxt):
    """The weights of row tiles lo .. lo + cnt of K part ``kpart``, this lane's, ``maxt``
    tiles in flight (a tile past ``cnt`` reads past the buffer: zeros, no traffic)."""
    lane, wave = c["lane"], c["wave"]
    r_w = rsrc(w, QKVG_ROWS * HIDDEN * 2)
    out = []
    for it in range(maxt):
        row = (it < cnt).select((lo + it) * ROWS + lane % 16, fx.Int32(QKVG_ROWS))
        out.append(
            [
                ld32(r_w, (row * HIDDEN + gemv_k(lane, wave, kpart, kc)) // 2, CM_NT)
                for kc in range(K_STEPS)
            ]
        )
    return out


@flyc.jit
def stage_gemv_spread(c, lo, cnt, kpart, w):
    """``stage_gemv`` on a spread range: row tiles lo .. lo + cnt of K part ``kpart``
    (weights ``w`` in flight, ``spread_w_loads``), the same WMMA, wave-order sums and
    partial slot as the task that held each tile; the reductions go G_TILES tiles a
    round through the reduction sets."""
    S, tid, lane = c["S"], c["tid"], c["lane"]
    red, put, part = c["red"], c["put"], c["part"]
    r_x = rsrc(c["args"]["x"])
    x_cm = c["x_cm"]
    maxt = len(w)
    for t in range_constexpr(token_tiles(S)):
        tok = fx.min(t * TILE + lane % 16, S - 1)
        xb = x_loads(c, r_x, tok, kpart, x_cm)
        nt = min(TILE, S - t * TILE)
        for r0 in range_constexpr(0, maxt, G_TILES):
            nr = min(G_TILES, maxt - r0)
            for i in range_constexpr(nr):
                red_store(c, red, i, tile_acc(w[r0 + i], xb))
            gpu.barrier()
            n_out = nr * ROWS * nt
            for p in range_constexpr(-(-n_out // THREADS)):
                idx = tid + p * THREADS
                rr = idx % (nr * ROWS)
                if (idx < n_out) & (r0 + rr // ROWS < cnt):
                    tk = t * TILE + idx // (nr * ROWS)
                    v = wmma_row_sum(
                        red + (rr // ROWS) * RED_FLOATS, rr % ROWS, idx // (nr * ROWS)
                    )
                    put(
                        part,
                        (kpart * MAX_TOKENS + tk) * QKVG_ROWS + (lo + r0) * ROWS + rr,
                        v,
                    )
            gpu.barrier()  # ``red`` is reused by the next round / token tile


@flyc.jit
def stage_gemv_deferred(c, rg, kpart, w):
    """The GEMV task of a merged launch's K1 with the boundary's norms deferred: x =
    bf16(rstd2 npw (alpha st + beta bf16(pp rstd))), pp = bf16(u pfw), is rstd2 (c1 +
    rstd c2) with c1 = bf16(npw alpha st) (written by K2's boundary: ``x``) and c2 =
    bf16(npw beta pp) from the unpooled rows u of this part's columns (one rank's,
    polled from K3's ``unp`` under K3's tag); the c1 half's WMMAs and row sums run
    first (while u lands), then c2's; the token's two scalars (K3's boundary,
    ``nscal``) fold the halves into the partial: so the K1 waits for neither the
    boundary's x nor its flag."""
    S, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    red, put, part = c["red"], c["put"], c["part"]
    a = c["args"]
    d_poll, d_unp, d_ns = c["d_poll"], c["d_unp"], c["d_nscal"]
    tiles = token_tiles(S)
    r_x = rsrc(a["x"])
    r_fw, r_be, r_nw = rsrc(a["pfw"]), rsrc(a["beta2"]), rsrc(a["npw"])
    # this lane's per-k constants (16 values a step)
    fwv, bev, nwv = [], [], []
    for kc in range_constexpr(K_STEPS):
        k = gemv_k(lane, wave, kpart, kc)
        fwv.append(ld32(r_fw, k // 2).bitcast(fx.BFloat16).to(fx.Float32))
        bev.append(
            [
                fx.Vector(bo.buffer_load(r_be, k + 4 * h, vec_width=4, dtype=T.f32))
                for h in range(4)
            ]
        )
        nwv.append(ld32(r_nw, k // 2).bitcast(fx.BFloat16).to(fx.Float32))
    for t in range_constexpr(tiles):
        tok = fx.min(t * TILE + lane % 16, S - 1)
        nt = min(TILE, S - t * TILE)
        n_out = G_ROWS * nt
        rounds = -(-n_out // THREADS)
        # ---- c1: the first half's WMMAs and row sums
        xb = x_loads(c, r_x, tok, kpart, CM_DEV)
        for it in range_constexpr(G_TILES):
            red_store(c, red, it, tile_acc(w[it], xb))
        gpu.barrier()
        r1 = []
        for p in range_constexpr(rounds):
            idx = fx.min(tid + p * THREADS, n_out - 1)
            r1.append(
                wmma_row_sum(
                    red + ((idx % G_ROWS) // ROWS) * RED_FLOATS,
                    (idx % G_ROWS) % ROWS,
                    idx // G_ROWS,
                )
            )
        gpu.barrier()
        # ---- c2 from the unpooled rows of this lane's token and steps
        # (two pairs a spec: a poll load is at most four dwords)
        got = d_poll(
            [
                (d_unp, (tok * HIDDEN + gemv_k(lane, wave, kpart, kc)) // 2 + 2 * hf, 2)
                for kc in range(K_STEPS)
                for hf in range(4)
            ]
        )
        ub = []
        for kc in range_constexpr(K_STEPS):
            words = []
            for q in range_constexpr(8):
                lo, hi = bf2_f32(got[4 * kc + q // 2][q % 2])
                vals = []
                for h, u in ((0, lo), (1, hi)):
                    j = 2 * q + h
                    pp = bf16_round(u * fx.Float32(fwv[kc][j]))
                    vals.append(
                        fx.Float32(nwv[kc][j]) * fx.Float32(bev[kc][j // 4][j % 4]) * pp
                    )
                words.append(bf16_pair(vals[0], vals[1]).bitcast(fx.Int32))
            ub.append(fx.Vector.from_elements(words, fx.Int32))
        for it in range_constexpr(G_TILES):
            red_store(c, red, it, tile_acc(w[it], ub))
        gpu.barrier()
        # ---- the token's scalars, the fold, the partials
        for p in range_constexpr(rounds):
            idx = tid + p * THREADS
            if idx < n_out:
                r = idx % G_ROWS
                tk = t * TILE + idx // G_ROWS
                r2 = wmma_row_sum(
                    red + (r // ROWS) * RED_FLOATS, r % ROWS, idx // G_ROWS
                )
                sc = d_poll([(d_ns, 2 * tk, 2)])
                rstd, rstd2 = sc[0][0].bitcast(fx.Float32), sc[0][1].bitcast(fx.Float32)
                put(
                    part,
                    (kpart * MAX_TOKENS + tk) * QKVG_ROWS + rg * G_ROWS + r,
                    rstd2 * (r1[p] + rstd * r2),
                )
        gpu.barrier()  # ``red`` is reused by the next token tile / task


def head_math(e, cs, sn, is_q, normed, use_rope):
    """A head's 4 dims on one of its 16 lanes (dims d0 .. d0 + 3, d0 = (lane % 16) * ELEMS), from ``half_sum``'s
    sums ``e``: q and k (``normed``) the per-head RMS norm (sum of squares over the 16 lanes, butterfly 8, 4, 2, 1),
    q (``is_q``) the query scale after it, then (q and k, ``use_rope`` != 0) interleaved RoPE on dims (2i, 2i + 1) with this lane's
    cos / sin pairs ``cs`` / ``sn`` (fp32, rounded to bf16 here); v and gates: ``e`` unchanged. Returns the 4 values
    (bf16-exact fp32) that ``stage_head`` stores. The one copy of the head arithmetic: a caller outside this module
    (attention's entry, R6) gets ``stage_head``'s bits by calling it with the same inputs."""
    # the per-head norm: sum of squares over the head's 16 lanes
    ss = fx.Float32(0.0)
    for j in range_constexpr(ELEMS):
        ss = ss + e[j] * e[j]
    ss = butterfly(ss, (8, 4, 2, 1))
    rstd = hw_rsq(ss / float(HEAD_DIM) + RMS_EPS)
    n = [bf16_round(e[j] * rstd) for j in range(ELEMS)]
    # the query scale after the norm, rounded
    n = [is_q.select(bf16_round(n[j] * QK_SCALE), n[j]) for j in range(ELEMS)]
    # interleaved RoPE on (x, y) = dims (2i, 2i + 1), bf16 cos / sin, each
    # product rounded, then the sum rounded (the fused kernel's order)
    c0, c1 = bf16_round(cs[0]), bf16_round(cs[1])
    s0, s1 = bf16_round(sn[0]), bf16_round(sn[1])
    rot = [
        bf16_round(n[0] * c0) - bf16_round(n[1] * s0),
        bf16_round(n[1] * c0) + bf16_round(n[0] * s0),
        bf16_round(n[2] * c1) - bf16_round(n[3] * s1),
        bf16_round(n[3] * c1) + bf16_round(n[2] * s1),
    ]
    roped = normed & (use_rope != 0)
    return [normed.select(roped.select(bf16_round(rot[j]), n[j]), e[j]) for j in range(ELEMS)]


def qkv_scales(c, pb):
    """(FP8QKV) The fp32 scales of rows ``pb`` .. ``pb + ELEMS`` (the packed copy's tail); None otherwise."""
    if const_expr(K1W != 2):
        return None
    return fx.Vector(bo.buffer_load(rsrc(fx.Int64(c["args"]["w"]) + fx.Int64(QKVG_ROWS * HIDDEN)), pb, vec_width=4, dtype=T.f32))


def qkv_scaled(v, sc, j: int):
    """A row's fp32 sum over the K parts times its FP8 scale ``sc[j]`` (FP8QKV), or the sum itself (``sc`` None)."""
    return v if sc is None else v * fx.Float32(sc[j])


def half_sum_psn(c, pb, ps, sc=None):
    """(CRFIX_PSN) ``half_sum``'s result from the sentinel words (``psn_specs``: 4 words a part, every part of the
    thread's token), polled by ``ps`` (``poll_sent_words[_pipe]``, not re-armed: ``psn_clear``), summed in slot order."""
    got = ps(psn_specs(c, pb), rearm=False)
    out = []
    for j in range_constexpr(ELEMS):
        v = got[0][j].bitcast(fx.Float32)
        for hf in range_constexpr(1, PARTS):
            v = v + got[hf][j].bitcast(fx.Float32)
        out.append(bf16_round(qkv_scaled(v, sc, j)))
    return out[0], out[1], out[2], out[3]


def psn_head_pb(c, h):
    """(CRFIX_PSN) head task ``h``'s first element of this thread (``stage_head``'s col0 + d0)."""
    is_q = h < LOCAL_Q_HEADS
    is_k = (h >= LOCAL_Q_HEADS) & (h < LOCAL_Q_HEADS + LOCAL_KV_HEADS)
    kv_head = is_k.select(h - LOCAL_Q_HEADS, h - LOCAL_Q_HEADS - LOCAL_KV_HEADS)
    col0 = is_q.select(h * HEAD_DIM, is_k.select(K_OFF, V_OFF) + kv_head * HEAD_DIM)
    return col0 + (c["lane"] % 16) * ELEMS


def psn_clear(c, pb, mb):
    """(CRFIX_PSN) SENT back into the words this thread read (``psn_specs``), device scope, through Mailbox ``mb``
    (hoisted by the caller), then wait for those stores (a late SENT must not land after the next writer's partials:
    the kernels are not waited on)."""
    S, tid = c["S"], c["tid"]
    if const_expr(hsplit_on(S)):
        mb.rearm_sent_words(psn_specs(c, pb))
    else:
        if tid // TOKEN_LANES < S:
            mb.rearm_sent_words(psn_specs(c, pb))
    wait_stores()


def half_sum(poll, part, tk, pb, pm=None, sc=None):
    """Token ``tk``'s elements ``pb`` .. ``pb + ELEMS`` of the projection: the K
    parts' fp32 partials (``PARTS`` slots a row) from the mailbox, summed in slot
    order, bf16. ``pm``: a ``Mailbox.poll_masked`` (K1_HGAP) that re-polls only the stale pairs. ``sc``
    (``qkv_scales``): the rows' FP8 scales, each sum multiplied by its row's before the rounding."""
    specs = [
        (part, (hf * MAX_TOKENS + tk) * QKVG_ROWS + pb + 2 * p, 2)
        for hf in range(PARTS)
        for p in range(2)
    ]
    if const_expr(pm is not None):
        gq = pm(specs, limit=2 * PARTS)  # the parts' pairs in one round, the late ones re-polled
    else:
        gq = poll(specs, batch=2 * PARTS)  # the parts' pairs in one round
    out = []
    for j in range_constexpr(ELEMS):
        v = gq[j // 2][j % 2].bitcast(fx.Float32)
        for hf in range_constexpr(1, PARTS):
            v = v + gq[hf * 2 + j // 2][j % 2].bitcast(fx.Float32)
        out.append(bf16_round(qkv_scaled(v, sc, j)))
    return out[0], out[1], out[2], out[3]


def half_sum_fast(poll, part, tk, pb, sc=None):
    """(K1_FK12) ``half_sum``'s first round from the cache: a plain 4-word load a spec (its two value words at even
    offsets, its tags at odd), summed in slot order, and a running ``bad`` of any stale pair. Returns the four sums
    (valid where ``bad`` is false) and ``bad``; the caller re-polls at the space's scope where ``bad``."""
    tag = poll.__self__.tag
    r_part = rsrc(part.value)
    sums = [None] * ELEMS
    bad = None
    for hf in range_constexpr(PARTS):
        for p in range_constexpr(2):
            i = (hf * MAX_TOKENS + tk) * QKVG_ROWS + pb + 2 * p
            w = fx.Vector(bo.buffer_load(r_part, fx.Int32(i) * 2, vec_width=4, dtype=T.i32))
            v0, v1 = w[0].bitcast(fx.Float32), w[2].bitcast(fx.Float32)
            d = 2 * p  # pair p: dims 2 p, 2 p + 1 (``half_sum``'s order)
            sums[d] = v0 if hf == 0 else sums[d] + v0
            sums[d + 1] = v1 if hf == 0 else sums[d + 1] + v1
            tb = (w[1] != tag) | (w[3] != tag)
            bad = tb if bad is None else (bad | tb)
    out = [bf16_round(qkv_scaled(sums[j], sc, j)) for j in range_constexpr(ELEMS)]
    return (out[0], out[1], out[2], out[3]), bad


def hsplit_on(S: int) -> bool:
    """(build time, K1_HSPLIT) a head / gate task's fan-in over K1_HSPLIT thread groups: one pass whose groups fill
    the CTA (S tokens x TOKEN_LANES lanes x K1_HSPLIT = THREADS) and a whole number of K parts a group."""
    return K1_HSPLIT > 1 and token_passes(S) == 1 and S * TOKEN_LANES * K1_HSPLIT == THREADS and PARTS % K1_HSPLIT == 0


def hsplit_poll(c, pb):
    """(K1_HSPLIT) Every thread: group g = tid / (S TOKEN_LANES) polls K parts g PPG .. g PPG + PPG - 1 of its token's
    elements ``pb`` .. ``pb + ELEMS`` (2 PPG specs, not 2 PARTS) and leaves the raw fp32 values in LDS at
    ``red`` [part][r][ELEMS], r = tid % (S TOKEN_LANES); ``hsplit_sum`` reads them back after a barrier."""
    S, tid = c["S"], c["tid"]
    NR, PPG = S * TOKEN_LANES, PARTS // K1_HSPLIT
    g, r = tid // NR, tid % NR
    tk = r // TOKEN_LANES
    specs = [
        (c["part"], ((g * PPG + lh) * MAX_TOKENS + tk) * QKVG_ROWS + pb + 2 * p, 2)
        for lh in range(PPG)
        for p in range(2)
    ]
    if const_expr(c.get("psn", False)):
        # (CRFIX_PSN) the group's parts as sentinel words, one 16 B spec a part (not re-armed here: ``psn_clear``)
        got = c["hpoll_sent"](psn_specs(c, pb), rearm=False)
        for lh in range_constexpr(PPG):
            v = [got[lh][j].bitcast(fx.Float32) for j in range(ELEMS)]
            fx.ptr_store(fx.Vector.from_elements(v, fx.Float32), c["red"] + ((g * PPG + lh) * NR + r) * ELEMS)
        return
    pm = c.get("hpoll")  # (K1_HGAP: masked re-polls; K1_HPIPE: two rounds in flight, at most 31 specs)
    if const_expr(pm is not None):
        gq = pm(specs, limit=2 * PPG)
    else:
        gq = c["poll"](specs, batch=2 * PPG)
    for lh in range_constexpr(PPG):
        v = [gq[lh * 2 + j // 2][j % 2].bitcast(fx.Float32) for j in range(ELEMS)]
        fx.ptr_store(fx.Vector.from_elements(v, fx.Float32), c["red"] + ((g * PPG + lh) * NR + r) * ELEMS)


def hsplit_sum(c, sc=None):
    """(K1_HSPLIT, group 0) ``half_sum``'s result from the groups' LDS values: the K parts summed in slot order, bf16."""
    NR = c["S"] * TOKEN_LANES
    r = c["tid"] % NR
    V4 = fx.Vector.make_type(ELEMS, fx.Float32)
    q4 = [fx.Vector(fx.ptr_load(c["red"] + (hf * NR + r) * ELEMS, result_type=V4)) for hf in range(PARTS)]
    out = []
    for j in range_constexpr(ELEMS):
        v = q4[0][j]
        for hf in range_constexpr(1, PARTS):
            v = v + q4[hf][j]
        out.append(bf16_round(qkv_scaled(v, sc, j)))
    return out[0], out[1], out[2], out[3]


def head_gathers_a(c, tk):
    """A head task's first gathers for token ``tk``: its position and its cache slot (positions are int64 and
    slots int64 or int32: the token's low word)."""
    a = c["args"]
    pos = fx.Int32(
        bo.buffer_load(rsrc(a["positions"]), 2 * tk, vec_width=1, dtype=T.i32)
    )
    slot = fx.Int32(
        bo.buffer_load(
            rsrc(a["slots"]),
            (a["slot64"] != 0).select(2 * tk, tk),
            vec_width=1,
            dtype=T.i32,
        )
    )
    return pos, slot


@flyc.jit
def head_gathers_b(c, pos, slot, d0):
    """The gathers that depend on the first ones: the SWA map's slot (sliding layers) and this lane's two RoPE
    pairs (cos / sin of dims d0 / 2 and d0 / 2 + 1): ``stage_head``'s loads."""
    a = c["args"]
    r_cs = rsrc(a["cos_sin"])
    if (a["use_swa"] != 0) & (slot >= 0):
        slot = fx.Int32(
            bo.buffer_load(
                rsrc(a["swa_map"]),
                (a["swa64"] != 0).select(2 * slot, slot),
                vec_width=1,
                dtype=T.i32,
            )
        )
    cs = fx.Vector(
        bo.buffer_load(r_cs, pos * HEAD_DIM + d0 // 2, vec_width=2, dtype=T.f32)
    )
    sn = fx.Vector(
        bo.buffer_load(
            r_cs,
            pos * HEAD_DIM + HEAD_DIM // 2 + d0 // 2,
            vec_width=2,
            dtype=T.f32,
        )
    )
    return pos, slot, cs, sn


def head_tk_d0(c):
    """(K1_HPF) this thread's head-task token (clamped to a real row) and dims: ``stage_head``'s single pass."""
    return fx.min(c["tid"] // TOKEN_LANES, c["S"] - 1), (c["lane"] % 16) * ELEMS


@flyc.jit
def stage_head(c, h, dev_store: bool = False, qp: bool = False):
    """Head task ``h`` (q heads, then k heads, then v heads): every token's head
    from the halves' partials, token ``tid / 16`` (+ 32 a pass) on 16 lanes of
    ``ELEMS`` dims each. q and k: the per-head norm (q then the query scale) and
    RoPE; k and v: the fp8 cache write. ``dev_store``: device-scope stores for a
    persistent multi-layer loop (followed by ``release_stores`` and a ``k1_done`` flag)."""
    S, tid, lane = c["S"], c["tid"], c["lane"]
    poll, part = c["poll"], c["part"]
    a = c["args"]
    store_cm = CM_DEV if dev_store else 0
    gstore = gstore_dev if dev_store else gstore_raw
    is_q = h < LOCAL_Q_HEADS
    is_k = (h >= LOCAL_Q_HEADS) & (h < LOCAL_Q_HEADS + LOCAL_KV_HEADS)
    kv_head = is_k.select(h - LOCAL_Q_HEADS, h - LOCAL_Q_HEADS - LOCAL_KV_HEADS)
    col0 = is_q.select(h * HEAD_DIM, is_k.select(K_OFF, V_OFF) + kv_head * HEAD_DIM)
    normed = is_q | is_k
    d0 = (lane % 16) * ELEMS
    use_rope, use_swa = a["use_rope"], a["use_swa"]
    slot64, swa64 = a["slot64"], a["swa64"]
    r_cs = rsrc(a["cos_sin"])
    KV_ROWS, SWA_ROWS = (
        c["kv_rows"],
        c.get("swa_rows", 0),
    )  # head-major pools' rows (0: NHD)
    KV5 = c.get(
        "kv5d", False
    )  # bf16 caches in SGLang's vectorized_5d layout, 64-key pages (``KV5_*``)
    assert not (KV5 and (KV_ROWS or SWA_ROWS)), "the 5D cache has one layout"
    hpf = c.get("hpf")  # (K1_HPF: this thread's gathers, loaded under the x wait, ``head_gathers``)
    kvp_on = c.get("kvp_on", False)  # (NEXTL KVP, QP bit 4) the new tokens' fp8 K / V words also as tagged pairs
    kvp_reg = c.get("kvp") if kvp_on else None
    assert hpf is None or token_passes(S) == 1
    pm = c.get("hpoll")  # (K1_HGAP: masked partial polls)
    psn, ps = c.get("psn", False), c.get("hpoll_sent")  # (CRFIX_PSN: the sentinel partials and their poll)
    assert not psn or (token_passes(S) == 1 and not K1_FK12), "CRFIX_PSN: one token pass, no K1_FK12"
    hs = hsplit_on(S)
    sc = qkv_scales(c, col0 + d0)  # (FP8QKV) the rows' scales, loaded under the partials' poll
    if const_expr(hs):
        lds_barrier()  # (K1_HSPLIT) every wave's GEMV LDS reads over before the groups' values land in ``red``
        hsplit_poll(c, col0 + d0)
        lds_barrier()
    for p in range_constexpr(token_passes(S)):
        tk = tid // TOKEN_LANES + p * TOKENS_PER_PASS
        if tk < S:
            if const_expr(hpf is not None):
                pos, slot, cs, sn = hpf
            else:
                # positions are int64 and slots int64 or int32: this token's low word
                pos = fx.Int32(
                    bo.buffer_load(rsrc(a["positions"]), 2 * tk, vec_width=1, dtype=T.i32)
                )
                slot = fx.Int32(
                    bo.buffer_load(
                        rsrc(a["slots"]),
                        (slot64 != 0).select(2 * tk, tk),
                        vec_width=1,
                        dtype=T.i32,
                    )
                )
                if (use_swa != 0) & (slot >= 0):
                    slot = fx.Int32(
                        bo.buffer_load(
                            rsrc(a["swa_map"]),
                            (swa64 != 0).select(2 * slot, slot),
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                # this lane's two RoPE pairs: cos / sin of dims d0 / 2 and d0 / 2 + 1
                cs = fx.Vector(
                    bo.buffer_load(r_cs, pos * HEAD_DIM + d0 // 2, vec_width=2, dtype=T.f32)
                )
                sn = fx.Vector(
                    bo.buffer_load(
                        r_cs,
                        pos * HEAD_DIM + HEAD_DIM // 2 + d0 // 2,
                        vec_width=2,
                        dtype=T.f32,
                    )
                )
            stamp(c, 9)  # (trace builds) the head task's gathers in (K1_HPF: its entry)
            if const_expr(hs):
                e0, e1, e2, e3 = hsplit_sum(c, sc)
            elif const_expr(psn):
                e0, e1, e2, e3 = half_sum_psn(c, col0 + d0, ps, sc)
            elif const_expr(K1_FK12 and pm is None):
                (e0, e1, e2, e3), bad = half_sum_fast(poll, part, tk, col0 + d0, sc)
                if bad:  # a stale pair: the device poll's slot-order sum
                    e0, e1, e2, e3 = half_sum(poll, part, tk, col0 + d0, sc=sc)
            else:
                e0, e1, e2, e3 = half_sum(poll, part, tk, col0 + d0, pm, sc)
            stamp(c, 10)  # (trace builds) thread 0's partials polled
            out = head_math([e0, e1, e2, e3], cs, sn, is_q, normed, use_rope)
            vec = fx.Vector.from_elements(out, fx.Float32).to(fx.BFloat16)
            if is_q:
                bo.buffer_store(
                    vec,
                    rsrc(a["q_out"]),
                    tk * Q_K + h * HEAD_DIM + d0,
                    cache_modifier=store_cm,
                )
                if const_expr(qp):
                    # (NEXTL QP) the same 4 bf16 as 2 tagged pairs: an F-d consumer polls them (no flag, no Q load)
                    qw = vec.bitcast(fx.Int32)
                    c["put_words"](c["qp"], (tk * Q_K + h * HEAD_DIM + d0) // 2, [qw[0], qw[1]])
            else:
                if is_k:
                    bo.buffer_store(
                        vec,
                        rsrc(a["k_out"]),
                        tk * KV_K + kv_head * HEAD_DIM + d0,
                    )
                else:
                    bo.buffer_store(
                        vec,
                        rsrc(a["v_out"]),
                        tk * KV_K + kv_head * HEAD_DIM + d0,
                    )
                if const_expr(KV5):
                    if slot >= 0:
                        # the bf16 values as written to k_out / v_out, 16 B units: K [page][head][dim / 8][key][8]
                        # (this lane's 4 dims: 8 B), V [page][head][key / 8][dim][8] (a dim a 2 B store)
                        kp = slot & (KV5_PAGE - 1)
                        hb = (
                            fx.Int64(((slot >> 6) * LOCAL_KV_HEADS + kv_head))
                            * KV5_HEAD_BYTES
                        )
                        if is_k:
                            gstore(
                                fx.Int64(a["k_cache"])
                                + hb
                                + fx.Int64(
                                    ((d0 // 8) * KV5_PAGE + kp) * 16 + (d0 % 8) * 2
                                ),
                                vec,
                                8,
                            )
                        else:
                            for j in range_constexpr(ELEMS):
                                gstore(
                                    fx.Int64(a["v_cache"])
                                    + hb
                                    + fx.Int64(
                                        ((kp // 8) * HEAD_DIM + d0 + j) * 16
                                        + (kp % 8) * 2
                                    ),
                                    vec[j],
                                    2,
                                )
                elif const_expr(kvp_on):
                    # (NEXTL KVP) the kvpk word as a tagged pair whatever the slot, then the cache append as below
                    kvpk = fp8_pack4(
                        clamp_fp8(out[0]),
                        clamp_fp8(out[1]),
                        clamp_fp8(out[2]),
                        clamp_fp8(out[3]),
                    )
                    c["put_words"](kvp_reg, kvp_word(kv_head, is_k.select(fx.Int32(0), fx.Int32(1)), tk, d0), [kvpk])
                    if slot >= 0:
                        # NHD page-16 fp8: slot s, head hh, dim d at byte (s KV_HEADS + hh) HEAD_DIM + d;
                        # a full layer's head-major pool (``kv_rows``): byte (hh rows + s) HEAD_DIM + d
                        idx = (slot * LOCAL_KV_HEADS + kv_head) * (HEAD_DIM // 4) + d0 // 4
                        # a sliding layer's head-major SWA pool (``swa_rows``): byte (hh swa_rows + s) HEAD_DIM + d
                        idx_swa = idx
                        if const_expr(SWA_ROWS > 0):
                            idx_swa = (kv_head * SWA_ROWS + slot) * (
                                HEAD_DIM // 4
                            ) + d0 // 4
                        idx_full = idx
                        if const_expr(KV_ROWS > 0):
                            idx_full = (kv_head * KV_ROWS + slot) * (
                                HEAD_DIM // 4
                            ) + d0 // 4
                        if const_expr(KV_ROWS > 0 or SWA_ROWS > 0):
                            idx = (use_swa != 0).select(idx_swa, idx_full)
                        if is_k:
                            bo.buffer_store(
                                kvpk, rsrc(a["k_cache"]), idx, cache_modifier=store_cm
                            )
                        else:
                            bo.buffer_store(
                                kvpk, rsrc(a["v_cache"]), idx, cache_modifier=store_cm
                            )

                elif slot >= 0:
                    packed = fp8_pack4(
                        clamp_fp8(out[0]),
                        clamp_fp8(out[1]),
                        clamp_fp8(out[2]),
                        clamp_fp8(out[3]),
                    )
                    # NHD page-16 fp8: slot s, head hh, dim d at byte (s KV_HEADS + hh) HEAD_DIM + d;
                    # a full layer's head-major pool (``kv_rows``): byte (hh rows + s) HEAD_DIM + d
                    idx = (slot * LOCAL_KV_HEADS + kv_head) * (HEAD_DIM // 4) + d0 // 4
                    # a sliding layer's head-major SWA pool (``swa_rows``): byte (hh swa_rows + s) HEAD_DIM + d
                    idx_swa = idx
                    if const_expr(SWA_ROWS > 0):
                        idx_swa = (kv_head * SWA_ROWS + slot) * (
                            HEAD_DIM // 4
                        ) + d0 // 4
                    idx_full = idx
                    if const_expr(KV_ROWS > 0):
                        idx_full = (kv_head * KV_ROWS + slot) * (
                            HEAD_DIM // 4
                        ) + d0 // 4
                    if const_expr(KV_ROWS > 0 or SWA_ROWS > 0):
                        idx = (use_swa != 0).select(idx_swa, idx_full)
                    if is_k:
                        bo.buffer_store(
                            packed, rsrc(a["k_cache"]), idx, cache_modifier=store_cm
                        )
                    else:
                        bo.buffer_store(
                            packed, rsrc(a["v_cache"]), idx, cache_modifier=store_cm
                        )


@flyc.jit
def stage_gate(c, g, dev_store: bool = False):
    """Gate task ``g``: rows ``G_OFF + 64 g`` .. of every token from the halves'
    partials, rounded once, out as bf16 (the o_gate of q head ``g``)."""
    S, tid, lane = c["S"], c["tid"], c["lane"]
    poll, part = c["poll"], c["part"]
    g_out = rsrc(c["args"]["g_out"])
    store_cm = CM_DEV if dev_store else 0
    d0 = (lane % 16) * ELEMS
    pm = c.get("hpoll")  # (K1_HGAP: masked partial polls)
    psn, ps = c.get("psn", False), c.get("hpoll_sent")  # (CRFIX_PSN)
    assert not psn or token_passes(S) == 1, "CRFIX_PSN: one token pass"
    hs = hsplit_on(S)
    sc = qkv_scales(c, G_OFF + g * HEAD_DIM + d0)  # (FP8QKV) as ``stage_head``'s
    if const_expr(hs):
        lds_barrier()  # (K1_HSPLIT) as ``stage_head``'s
        hsplit_poll(c, G_OFF + g * HEAD_DIM + d0)
        lds_barrier()
    for p in range_constexpr(token_passes(S)):
        tk = tid // TOKEN_LANES + p * TOKENS_PER_PASS
        if tk < S:
            if const_expr(hs):
                e = hsplit_sum(c, sc)
            elif const_expr(psn):
                e = half_sum_psn(c, G_OFF + g * HEAD_DIM + d0, ps, sc)
            else:
                e = half_sum(poll, part, tk, G_OFF + g * HEAD_DIM + d0, pm, sc)
            stamp(c, 10)  # (trace builds) thread 0's partials polled
            vec = fx.Vector.from_elements(list(e), fx.Float32).to(fx.BFloat16)
            bo.buffer_store(
                vec, g_out, tk * Q_K + g * HEAD_DIM + d0, cache_modifier=store_cm
            )


@flyc.jit
def kv_touch(c, bid):
    """(KVT) After its GEMV, CTA ``bid`` >= KVT0 touches page ``bid - KVT0`` of the next (sliding) layer's window: the
    whole attention chunks (CHUNK / PAGE pages each) from the first row's window start, the step's request 0, pages
    wholly before ctx only (the new keys' pages are this K1's writes): page id from the (sliding) page table, then its
    K and V (PAGE keys x LOCAL_KV_HEADS heads x HEAD_DIM fp8 = 2 KB each, NHD), a PF_LINE line a lane of wave 0 (two
    instructions, the saddr form)."""
    kv = c["kvt"]
    pg_bytes = PAGE * LOCAL_KV_HEADS * HEAD_DIM
    lines = pg_bytes // PF_LINE  # 16 a page of K, 16 of V
    if (bid >= KVT0) & (c["tid"] < WAVE) & (kv["use_swa"] != 0):
        keys = fx.Int32(
            bo.buffer_load(rsrc(kv["seq_lens"]), fx.Int32(0), vec_width=1, dtype=T.i32)
        ) + kv["extra"]
        ctx = keys - kv["ql"]
        first = fx.max(ctx - WINDOW + 1, fx.Int32(0))
        p = (first // ATTN_CHUNK) * (ATTN_CHUNK // PAGE) + (fx.Int32(bid) - KVT0)
        if p < ctx // PAGE:
            pg = uniform(fx.Int32(bo.buffer_load(rsrc(kv["page_table"], kv["table_bytes"]), p, vec_width=1, dtype=T.i32)))
            off = fx.min(c["tid"] % WAVE, fx.Int32(lines - 1)) * PF_LINE  # (lanes past the page's lines repeat its last)
            l2_prefetch_plain_gvs(uniform64(fx.Int64(kv["k_cache"]) + fx.Int64(pg) * pg_bytes), off)
            l2_prefetch_plain_gvs(uniform64(fx.Int64(kv["v_cache"]) + fx.Int64(pg) * pg_bytes), off)


@flyc.jit
def run_k1(c, bid, x_flag=None, done_flag=None):
    """K1's stages on this CTA: its GEMV task, then its head or gate task. ``x_flag`` (a mailbox region): x was written earlier in this
    launch (the previous layer's boundary), flagged a token each; the first task's
    weights go out before the wait. In that launch the boundary CTAs and the active
    unpool CTAs reach K1 last (their weights would land after everyone's x): they take
    no GEMV work, which spreads over the other CTAs (``spread_tiles``)."""
    S = c["S"]
    stamp(c, 0)
    first = None
    defer = c.get("defer", False)
    kp = bid % K_PARTS  # this CTA's K part
    task = bid  # this CTA's head / gate task (HT0 .. GT0 + GATE_TASKS)
    dom = x_flag is not None and not defer and dom_on(S, c["late"])
    domh = x_flag is not None and not defer and not dom and c.get("crfix_domh", False)  # (CRFIX_DOMH)
    if const_expr(domh):
        assert domh_on(S, c["late"]), ("CRFIX_DOMH: the TP8 8-row shape only", S, c["late"])
        assert not c.get("qdie", False) and not c.get("kv_heads_only", False), "CRFIX_DOMH: not with QDIE / HC"
    domhl, dhl_maxt = (c.get("domh_late", 0) if domh else 0), DOMH_MAXT
    if const_expr(domhl):
        dhl_lo, dhl_cnt = domh_late_plan(S, c["npes"], domhl)
        dhl_maxt, dhl_min = max(dhl_cnt), min(n for n in dhl_cnt if n)
    psn_on = c.get("psn", False)  # (CRFIX_PSN) hoisted: no c.get in the traced task branches below
    psn_mb = c["put"].__self__ if psn_on else None
    bxc = c.get("bx") if x_flag is not None else None  # (layout.BX) hoisted: the storers' branch below is traced
    if const_expr(bxc is not None):
        assert not defer and not dom and not psn_on and K1_XDAF and S <= TILE and BX_WAVES % S == 0, (S, dom, psn_on)
        assert tuple(c["late"][0]) == (bxc["st0"], S), ("BX: the storers are k1_late's bnd CTAs (no GEMV tiles)", c["late"])
    pr_t = 0  # (layout.K1PR) ring tiles a wave keeps in flight (0: every tile at once)
    if const_expr(c.get("k1pr", 0) > 0 and x_flag is not None):
        pr_t = max(1, c["k1pr"] * 1024 // (WAVES * TILE_BYTES))
    # (merge) DOMH_LATE (the C1 base's die split by arrival) and layout.K1PR / layout.BND2 each reshape the late
    # CTAs' K1 shares: DOMH_LATE's plan has no K1PR pacing and gives BND2's second bnd copies (m = 2) GEMV tiles
    assert not (domhl and (pr_t or BND2)), ("DOMH_LATE: not with K1PR / BND2", domhl, pr_t, BND2)
    # (FP8QKV) only the ring reads the packed copy, and only the head / gate tasks apply its row scales
    assert not K1W or not (defer or K1_RES or PF_K1 or pr_t or bxc is not None or c.get("no_heads", False)
                           or c.get("kv_heads_only", False)), "SGLANG_AMD_MONO_MUSE_FP8QKV: the ring form"  # fmt: skip
    if const_expr(K1_HGAP > 0):
        # (K1_HGAP) the head / gate tasks' partial polls: masked re-polls at this gap (a pair has one reader)
        mb = c["put"].__self__
        hmb = Mailbox(mb.tag, peer_gap=mb.peer_gap, dev_gap=K1_HGAP)
        c["hpoll"] = hmb.poll_masked_pipe if K1_HPIPE else hmb.poll_masked
        if const_expr(c.get("psn", False)):
            # (CRFIX_PSN) the sentinel partials' poll at the same gap (two rounds in flight under K1_HPIPE)
            c["hpoll_sent"] = hmb.poll_sent_words_pipe if K1_HPIPE else hmb.poll_sent_words
    elif const_expr(c.get("psn", False)):
        c["hpoll_sent"] = c["put"].__self__.poll_sent_words
    if const_expr(x_flag is not None and defer):
        # deferred norms (the GEMV polls its unpooled rows itself): the boundary CTAs'
        # (0 .. S) tasks run on the last S CTAs, which issue both tasks' weights on arrival
        moved = bid < S
        spare = bid >= BLOCKS - S
        own = moved.select(fx.Int32(GEMV_TASKS), bid)  # past the last task: zero loads
        t2 = spare.select(bid - (BLOCKS - S), fx.Int32(GEMV_TASKS))
        first = gemv_w_loads(c, own // K_PARTS, own % K_PARTS, c["args"]["w"])
        extra = gemv_w_loads(c, t2 // K_PARTS, t2 % K_PARTS, c["args"]["w"])
        rocdl.sched_barrier(0)
    elif const_expr(x_flag is not None):
        # the CTAs that reach K1 late (``c["late"]``: the boundary's and the active unpool
        # CTAs) take no GEMV work: each K part's row tiles spread over the part's other CTAs,
        # whose weights go out on arrival (``spread_tiles``)
        plan = k1_plan(S, tuple(c["late"]), c["npes"]) if "npes" in c else None
        assert bxc is None or plan is None, "BX: not with K1_XV's plan (bx_guard recomputes the spread)"
        if const_expr(plan is not None):
            # (K1_XV) the die spread with the early CTAs' VGPR tiles; their weights go out first, into registers
            lo, cnt, lo_v, cnt_v, kp, task = plan_spread(bid, dom_rotation(), plan)
            nvm = max(plan["nv"])
            c["xv"] = (
                spread_w_loads(c, lo_v, cnt_v, kp, c["args"]["w"], nvm),
                spread_rows(lo_v, cnt_v, nvm),
                cnt_v,
            )
        elif const_expr(dom):
            # (K1_DOM) a die's tiles and tasks on the die's CTAs: the dispatch rotation is the launch's
            lo, cnt, kp, task = dom_spread(bid, dom_rotation())
        elif const_expr(domh):
            # (CRFIX_DOMH) a die's 18 tasks and their tiles x 16 K parts on the die's CTAs
            lo, cnt, kp, task, dh = domh_spread(bid, dom_rotation())
            if const_expr(domhl):
                lo, cnt = m_table(bid >> 3, dhl_lo), m_table(bid >> 3, dhl_cnt)
        else:
            lo, cnt = spread_tiles(c, bid)
            if const_expr(c.get("qdie", False) and HT0 == 0 and LOCAL_Q_HEADS == 16 and LOCAL_KV_HEADS == 2):
                # (QDIE) CTA b < 16 runs q head (die b) 8 + (rank of b on its die), die b = ((b - ROT) & 7) >> 2:
                # KV head h's q heads h 8 .. h 8 + 7 on die h, where the attention's DM places h's tasks
                qd_b = fx.Int32(bid)
                qd_x = (qd_b - QD_ROT) & 7
                task = (qd_b < LOCAL_Q_HEADS).select((qd_x >> 2) * 8 + (qd_b >> 3) * 4 + (qd_x & 3), qd_b)
        if const_expr(domh):
            rows = domh_rows(lo, cnt, dh, dhl_maxt)
        else:
            rows = spread_rows(lo, cnt, spread_max_tiles(c["late"]))
        res_on = (
            K1_RES
            and len(rows) <= RES_RING
            and ring_group(S, RES_RING * TILE_BYTES) >= len(rows)
            and not (2 <= S <= 4 and len(rows) == G_TILES + 1)
        )  # (K1_RES where the spread's tiles fit its slots in one pass: 8 and 16 rows)
        assert res_on == k1_res_on(S, c["late"]) and len(rows) == (dhl_maxt if domh else spread_max_tiles(c["late"]))
        # (the code prefetch's words in the RES slots' tail, ``pf_alias``: only with the RES form)
        assert not c.get("pf_alias", False) or res_on
        if const_expr(res_on):
            # (K1_RES) every tile in its own LDS slot, landed before the x wait (``res_issue``)
            c["ring"], c["res"] = RES_RING, True
            nf = len(rows)
            hp = K1_HPF and token_passes(S) == 1 and not c.get("no_heads", False)
            if const_expr(hp):
                # (K1_HPF) the head task's first gathers ahead of the tile copies, the dependent ones once the
                # tiles landed: all of them in under the x wait (every CTA loads them; a head CTA uses them)
                tkh, d0h = head_tk_d0(c)
                pos_h, slot_h = head_gathers_a(c, tkh)
            cmin = min(n for n in spread_counts(c["late"]) if n > 0)
            tail = None
            if const_expr(plan is not None):
                cmin = min(plan["nl"][m] for m in range(BLOCKS // 8) if plan["kind"][m] != "bnd")
                if const_expr(K1_XA and K1_RS and K1_XDAF == 2 and S == 8 and cmin <= XA_SLOT < RES_RING):
                    # (K1_XA) a CTA of at most XA_SLOT tiles: its x pairs into its waves' slot XA_SLOT (slots from
                    # cmin on are copied only below the CTA's count: K1_RS)
                    xslot = lds_addr(c["red"]) + c["wave"] * (RES_RING * TILE_BYTES) + XA_SLOT * TILE_BYTES
                    xok = cnt <= XA_SLOT
                    c["xa"] = (xok, xslot)
                    tail = lambda: xa_copy(c, kp, xok, xslot)  # noqa: E731
            if cnt > 0:
                if const_expr(K1_RS):
                    res_issue(c, kp, rows, cnt, cmin, tail=tail)
                else:
                    res_issue(c, kp, rows)
            if const_expr(hp):
                c["hpf"] = head_gathers_b(c, pos_h, slot_h, d0h)
            stamp(c, 8)  # (trace builds) this CTA's tiles landed in its LDS (K1_RES)
        else:
            hpn = K1_HPFN and token_passes(S) == 1 and not c.get("no_heads", False)
            if const_expr(hpn):
                # (K1_HPFN) K1_HPF's head-task gathers without the RES form: the first ones ahead of the tile
                # copies, the dependent ones behind them, all under the x wait
                tkh, d0h = head_tk_d0(c)
                pos_h, slot_h = head_gathers_a(c, tkh)
            # the first tiles' copies go out before the wait (a CTA without tiles issues none)
            nf = ring_first(S, len(rows))
            if const_expr(domhl):
                # (merge) DOMH_LATE issues the late CTAs' small shares itself (``domh_ring_issue``, no pacing):
                # layout.K1PR's paced ring is refused with it (above), so pr_t is 0 here
                assert nf == len(rows) <= RING, (nf, len(rows), RING)
                if cnt > 0:
                    domh_ring_issue(c, kp, rows, nf, cnt, dhl_min)
            elif cnt > 0:
                if const_expr(0 < pr_t < nf):
                    # (layout.K1PR) the K3 unpool CTAs (the least lead before x) issue every tile now; the others
                    # pace theirs, pr_t tiles a wave in flight
                    if pr_paced(c, bid):
                        ring_issue_paced(c, kp, rows, nf, pr_t)
                    else:
                        ring_issue(c, kp, rows, range(nf))
                else:
                    ring_issue(c, kp, rows, range(nf))
                if const_expr(PF_K1):
                    # the later tiles into GL2 meanwhile (a slot past ``cnt`` holds row 0: a valid line)
                    ring_prefetch(c, kp, lo, cnt, range(nf, len(rows)))
            if const_expr(hpn):
                c["hpf"] = head_gathers_b(c, pos_h, slot_h, d0h)
        if const_expr(K1_XDAF):
            # no x flag: the ring GEMV polls x's tagged pairs into its WMMA operands (``x_poll``)
            assert RING_OK and c.get("xmb") is not None
            c["x_daf"] = True
        else:
            poll_flags(c, [(x_flag, 0, S, FLAG_STRIDE)])
    stamp(c, 1)  # x arrived (a merged launch) / entry
    if const_expr(x_flag is not None and defer):
        if bid >= S:
            stage_gemv(c, bid // K_PARTS, bid % K_PARTS, first)
        if bid >= BLOCKS - S:
            t2 = bid - (BLOCKS - S)
            stage_gemv(c, t2 // K_PARTS, t2 % K_PARTS, extra)
    elif const_expr(x_flag is not None):
        if cnt > 0:
            if const_expr(2 <= S <= 4 and len(rows) == G_TILES + 1):
                if cnt == G_TILES:
                    stage_gemv_rings(
                        c, kp, rows[:G_TILES], G_TILES, ring_first(S, G_TILES)
                    )
                else:
                    stage_gemv_rings(c, kp, rows, cnt, nf)
            else:
                stage_gemv_rings(c, kp, rows, cnt, nf)
        if const_expr(bxc is not None):
            # (layout.BX) the storers (no GEMV tiles): the boundary's wave sums, attn_out, aux and the stream
            if (bid >= bxc["st0"]) & (bid < bxc["st0"] + S):
                bx_store(c)
    else:
        stage_gemv(c, bid // K_PARTS, bid % K_PARTS, first)
    if const_expr(SECOND_TASKS > 0):
        if (bid >= QT0) & (bid < QT0 + SECOND_TASKS):
            q = BLOCKS + bid - QT0  # the tasks past one a CTA, on idle CTAs
            stage_gemv(c, q // K_PARTS, q % K_PARTS)
    stamp(c, 2)  # the GEMV task(s) done
    if const_expr(c.get("kvt") is not None):
        kv_touch(c, bid)
    dev_store = done_flag is not None
    # (attention lv bit 24, a timing-only diagnostic: the next attention builds its q rows from the partials) no
    # head / gate tasks
    if const_expr(c.get("kv_heads_only", False)):
        # (attention lv bit 39, HC) the k / v head tasks only: the next launch builds q and the o_gate rows itself
        assert not dev_store, "HC: merged layers only"
        assert not psn_on, "CRFIX_PSN: not with HC"
        if const_expr(K1_KVR):
            # (K1_KVR) the k / v head j on the j-th highest CTA below the merge CTAs that is not late
            late = set(b0 + i for b0, n in c.get("late", ()) for i in range(n))  # ([(first CTA, count)])
            kvb = [b for b in range(BLOCKS - 17, -1, -1) if b not in late][: HEAD_TASKS - LOCAL_Q_HEADS]
            kv = fx.Int32(-1)
            for j_, b_ in enumerate(kvb):
                kv = (bid == b_).select(fx.Int32(j_), kv)
            if kv >= 0:
                stage_head(c, LOCAL_Q_HEADS + kv)
        else:
            if (task >= HT0 + LOCAL_Q_HEADS) & (task < HT0 + HEAD_TASKS):
                stage_head(c, task - HT0)
    elif const_expr(not c.get("no_heads", False)):
        # (``task_pre``, ATTNX_OGS) work a head / gate task CTA does before its task: called with the task index 0 ..
        # HEAD_TASKS + GATE_TASKS - 1; its stores go before the k1_done release below
        pre = c.get("task_pre")
        qp_on = c.get("qp_on", False)  # (NEXTL QP bit 1; set with done_flag only. Read here: no method call on c in a traced if)
        if (task >= HT0) & (task < HT0 + HEAD_TASKS):
            if const_expr(pre is not None):
                pre(task - HT0)
            stage_head(c, task - HT0, dev_store=dev_store, qp=qp_on)
            if const_expr(dev_store):
                release_stores()
                lds_barrier()
                if c["tid"] == 0:
                    c["put"](done_flag, (task - HT0) * FLAG_STRIDE, fx.Int32(1))
            if const_expr(psn_on):
                psn_clear(c, psn_head_pb(c, task - HT0), psn_mb)  # (CRFIX_PSN) after the outputs and k1_done
        if (task >= GT0) & (task < GT0 + GATE_TASKS):
            if const_expr(pre is not None):
                pre(HEAD_TASKS + (task - GT0))
            stage_gate(c, task - GT0, dev_store=dev_store)
            if const_expr(dev_store):
                release_stores()
                lds_barrier()
                if c["tid"] == 0:
                    c["put"](
                        done_flag, (HEAD_TASKS + (task - GT0)) * FLAG_STRIDE, fx.Int32(1)
                    )
            if const_expr(psn_on):
                psn_clear(c, G_OFF + (task - GT0) * HEAD_DIM + (c["lane"] % 16) * ELEMS, psn_mb)  # (CRFIX_PSN)
    stamp(c, 3)  # the head / gate task done (end)


def k1_lds(tokens: int):
    """K1's LDS: a reduction row set a row tile (a token tile at a time). Under K1_RES it holds both forms: the
    merged launches' RES slots and the ring of the launches without an x flag (the standalone K1, ``stage_gemv``),
    RING slots a wave. At TP8 (1 KB tiles) RES_RING 11 < RING 16: sized by RES_RING alone, the standalone K1's waves
    11 .. 15 put their ring past the LDS it was given (180224 vs 262144 B)."""

    slots = max(RES_RING, RING) if K1_RES else RING

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, max(WAVES * slots * TILE_BYTES // 4, G_TILES * RED_FLOATS), 16]
        if BX:
            bxr: fx.Array[fx.Float32, 2 * TILE, 16]  # (layout.BX) a token's two rstd (``bx_rstd``)

    return Lds
