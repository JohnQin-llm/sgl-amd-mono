# SPDX-License-Identifier: Apache-2.0
"""The DFlash2 draft layer's attention half around D-attn, as two launches on a
rank of a TP group, for S = ``tokens`` rows (a block of 8 consecutive rows a
request)::

  D-pre : res' = first ? x : bf16(res + x)         (the input norm's fused add)
          h    = RMSNorm(res') w_in                 (eps 1e-5, bf16)
          delta = h W_kp^T                           (2048: the attention conv's coefficients, both sides -> ``coef``)
          hc   = conv0(h)                            (side 0)
          qkv  = hc W_qkv^T                          (QKV_ROWS a rank: 64 / tp q heads, 8 / tp k, v heads of 128)
          q, k : per-head RMSNorm (weights, eps 1e-5) -> bf16 -> neox RoPE from the table
          q, k, v -> ``q`` bf16 [S, QKV_ROWS] (D-attn's queries and the block's own K / V);
          k, v -> the layer's fp8 cache at the rows' slots (later steps' prefix)
  D-post: d   = o W_o^T                              (this rank's partial, 8192)
          d   = sum over the ranks (bf16 pairs through the peer regions, rank order)
          attn_out = conv1(d) with side 1's coefficients (bf16 [S, 8192])

The stages, mailboxes, the K-part / column-block plan and the GEMV machinery are
D-MLP's (``draft_mlp.py``): the qkv GEMV is a K-part GEMV like the gate / up one,
the o GEMV a column-block GEMV over the whole K like the down one.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.mx import clamp_fp8
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf2_f32,
    bf16_round,
    butterfly,
    fp8_pack4,
    hw_rsq,
    lane_gather,
    peer_bases,
    rsrc,
    sload64,
    uniform,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import MASK_OOB, POLL_MAX, Mailbox, preg, sreg
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx1250.config import MAX_TOKENS
from sgl_amd_mono.muse_spark.gfx1250.device import (
    hw_rotation,
    TRACE_LAYERS,
    TRACE_SLOTS,
    poll_flags,
    release_stores,
    stamp,
    step_tag,
    wait_lds_dma,
)
from sgl_amd_mono.muse_spark.gfx1250.draft_attn import O_COPIES, o_flag_stride
from sgl_amd_mono.muse_spark.gfx1250.draft_mlp import (
    COEF_SHARD_NPES,
    DL0T,
    S1_ROW0,
    S1_ROWS,
    TPP,
    chan_lanes,
    s1_mode,
    DEV_GAP,
    PEER_GAP,
    BLOCK,
    COEF_ROWS,
    EPS,
    GROUP,
    GROUPS,
    K_PART,
    K_PARTS,
    MAXC,
    MAXG,
    RED_FLOATS,
    RGS,
    RING_BYTES,
    ROWS,
    SS_COPIES,
    TAPS,
    TP,
    TP_SIZES,
    XP,
    XPAD,
    H,
    cf1_item,
    coef_head,
    coef_prefetch,
    coef_shard,
    col_block,
    conv0_base,
    cp_on,
    cp_sum,
    gemv,
    gemv_head,
    flag_release,
    DRH_CTSP,
    DRH_PF1,
    KG,
    cts_kpart,
    gemv_prefetch,
    hand_barrier,
    idle_push_waves,
    knob_key,
    kpart_head,
    kpart_tiles,
    lds_rows_b,
    stage_coef,
    stage_coef_reduce,
    stage_coef_reduce_s1,
    stage_conv0,
    stage_norm,
    stage_norm_h,
    stage_norm_u,
    dfr_n_on,
    DFR_M5,
    dfr_m5_flag,
    eh_head_if,
    eh_lds_min,
    eh_on,
    symbol_params,
    tp_shapes,
    tp_sum_conv1,
)
from sgl_amd_mono.muse_spark.gfx1250.layout import scratch_bytes

BRIDGE = compat.install()
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

# the attention geometry (a rank of TP ``tp``: 64 q heads and 8 KV heads in all)
HEAD_DIM = 128
ALL_Q_HEADS = 64
ALL_KV_HEADS = 8


def q_heads(tp: int) -> int:
    assert tp in TP_SIZES, tp
    return ALL_Q_HEADS // tp


def kv_heads(tp: int) -> int:
    assert tp in TP_SIZES, tp
    return ALL_KV_HEADS // tp


def q_k(tp: int) -> int:
    """The q and attention-output widths a rank."""
    return q_heads(tp) * HEAD_DIM


def qkv_rows(tp: int) -> int:
    """The fused projection's rows a rank: q heads, k heads, v heads."""
    return q_k(tp) + 2 * kv_heads(tp) * HEAD_DIM


Q_HEADS = q_heads(TP)  # 8 at TP 8
Q_K = q_k(TP)  # 1024
QKV_ROWS = qkv_rows(TP)  # 1280: q heads, k, v
QKV_HEADS = Q_HEADS + 2 * kv_heads(TP)  # head-rows a token of the qkv reduce
XO = Q_K + XPAD  # the o rows' LDS pitch
DIMS = HEAD_DIM // WAVE  # dims a lane of a head-row: lane + WAVE m
assert HEAD_DIM == 2 * 64 and DIMS % 2 == 0


def attn_shapes(tp: int) -> dict:
    """The ``c`` entries of a rank's attention widths."""
    qh, kvh = q_heads(tp), kv_heads(tp)
    return {
        "QH": qh,
        "KVH": kvh,
        "Q_K": q_k(tp),
        "QKV_ROWS": qkv_rows(tp),
        "QKV_HEADS": qh + 2 * kvh,
    }


def dp_scratch_layout(tp: int = TP) -> dict:
    """D-pre's scratch regions (pairs): the K parts' sums of squares, the coefficient
    partials, the qkv partials, the trace."""
    return pair_layout(
        [
            ("dp_ss", SS_COPIES * K_PARTS * MAX_TOKENS),
            ("dp_cpart", K_PARTS * MAX_TOKENS * COEF_ROWS),
            ("dp_coef", MAX_TOKENS * COEF_ROWS),
            ("dp_apart", K_PARTS * MAX_TOKENS * qkv_rows(tp)),
            ("dp_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS),
        ],
        align=256,
    )


def do_scratch_layout() -> dict:
    """D-post's scratch regions (pairs): the trace (the o GEMV sums its K itself)."""
    return pair_layout([("do_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS)], align=256)


def do_sym_layout(npes: int) -> dict:
    """A rank's peer-symmetric regions: ``do`` [source rank][token][H / 2] bf16 pairs,
    ``dpc`` D-pre's coefficients [token][COEF_ROWS] (a launch that shards them),
    ``dao`` attn_out [token][H / 2] bf16 pairs (each column block's owner pushes it)."""
    return pair_layout(
        [
            ("do", npes * MAX_TOKENS * H // 2),
            ("dpc", MAX_TOKENS * COEF_ROWS),
            ("dao", MAX_TOKENS * H // 2),
        ],
        align=256,
    )


def do_sym_bytes(npes: int) -> int:
    return scratch_bytes(do_sym_layout(npes))


def dp_lds(tokens: int):
    S = tokens

    @fx.struct
    class Lds:
        ring: fx.Array[fx.Int32, RING_BYTES // 4, 16]
        red: fx.Array[fx.Float32, RED_FLOATS, 16]
        xa: fx.Array[fx.BFloat16, 2 * S * XP, 16]  # h, then hc (the qkv GEMV's B)
        ssl: fx.Array[fx.Float32, S * K_PARTS, 16]
        ssw: fx.Array[fx.Float32, S * 2, 16]
        nf: fx.Array[fx.Float32, S, 16]

    if DRH_CTSP:

        @fx.struct
        class LdsC:
            ring: fx.Array[fx.Int32, RING_BYTES // 4, 16]
            red: fx.Array[fx.Float32, RED_FLOATS, 16]
            xa: fx.Array[fx.BFloat16, 2 * S * XP, 16]  # h, then hc (the qkv GEMV's B); (``DRH_CTSP``) first the summed x
            ssl: fx.Array[fx.Float32, S * K_PARTS, 16]
            ssw: fx.Array[fx.Float32, S * 2, 16]
            nf: fx.Array[fx.Float32, S, 16]
            kcf1: fx.Array[fx.Float32, S * TAPS * KG, 16]  # (``DRH_CTSP``) the previous D-MLP's side-1 deltas

        return LdsC
    return Lds


def do_lds(tokens: int, tp: int = TP):
    S = tokens
    xo_pitch = q_k(tp) + XPAD
    if eh_on(S, tp):
        # (``DFR`` EH) dbuf / cf1 past D-MLP's GEMV ring: D-post's TP sum lands D-MLP's coefficient units there
        used = RING_BYTES + RED_FLOATS * 4 + S * xo_pitch * 2
        assert used % 16 == 0, used
        PAD = max(16, (eh_lds_min(S, tp) - used + 15) // 16 * 16)

        @fx.struct
        class LdsE:
            ring: fx.Array[fx.Int32, RING_BYTES // 4, 16]
            red: fx.Array[fx.Float32, RED_FLOATS, 16]
            xo: fx.Array[fx.BFloat16, S * xo_pitch, 16]
            ehpad: fx.Array[fx.Int32, PAD // 4, 16]
            dbuf: fx.Array[fx.Float32, S * MAXC, 16]
            cf1: fx.Array[fx.Float32, S * TAPS * MAXG, 16]

        return LdsE

    @fx.struct
    class Lds:
        ring: fx.Array[fx.Int32, RING_BYTES // 4, 16]
        red: fx.Array[fx.Float32, RED_FLOATS, 16]
        xo: fx.Array[
            fx.BFloat16, S * xo_pitch, 16
        ]  # the attention output rows (the o GEMV's B)
        dbuf: fx.Array[fx.Float32, S * MAXC, 16]
        cf1: fx.Array[fx.Float32, S * TAPS * MAXG, 16]

    return Lds


def _pick(pair, idx):
    """Element ``idx % 2`` of a (lo, hi) bf16 pair for a dynamic ``idx``."""
    return (idx % 2 == 0).select(pair[0], pair[1])


def _cs(r_cs, idx):
    """Element ``idx`` of the rotary table (fp32 [positions, 128]: cos then sin)."""
    return fx.Float32(bo.buffer_load(r_cs, idx, vec_width=1, dtype=T.f32))


# ---------------------------------------------------------------- D-pre stages
@flyc.jit
def stage_qkv(c, bid, pre=False):
    """The qkv GEMV task: this CTA's row tiles of W_qkv over its K part against hc;
    fp32 partials to ``apart`` [kp][token][row] (``pre``: its head issued)."""
    put, apart, rows = c["put"], c["apart"], c["QKV_ROWS"]
    kp, lo, n, mt = kpart_tiles(c, rows // ROWS, bid)

    def publish(r, tk, v):
        put(apart, (kp * MAX_TOKENS + tk) * rows + r, v)

    def rows_at(tk):
        return apart, (kp * MAX_TOKENS + tk) * rows

    gemv(
        c,
        c["args"]["w_qkv"],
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
    )


@flyc.jit
def stage_heads_w(c, bid):
    """Head-rows (token, head) QKV_HEADS S in all (q heads, k heads, v heads), CTA ``bid``'s job slot j taking job
    bid + j BLOCKS (a slot a CTA, or two: JPC); the slot's JW waves poll the K parts' qkv partials of the head-row,
    KPW parts a wave and DIMS dims a lane (one poll batch: one round trip), into ``red``; the slot's first wave
    then holds dims l + WAVE m of the head-row on lane l: the partials summed in part order, bf16 (the GEMM's
    output); q / k: the head's RMSNorm with its weight, bf16, neox RoPE (dims d, d + 64: one lane's) from the
    table at the row's position, bf16; q, k, v -> ``q`` [S, QKV_ROWS] (bf16 pairs), k / v also -> the fp8 cache
    at the row's slot (quads: the neighbours' outputs by lane gathers)."""
    S, lane, wave, poll = c["S"], c["lane"], c["wave"], c["poll"]
    QH, KVH, NH, QR = c["QH"], c["KVH"], c["QKV_HEADS"], c["QKV_ROWS"]
    apart, red = c["apart"], c["red"]
    a = c["args"]
    # (DL0T) read off ``c`` here, outside the traced branch below
    dump = c.get("dl0t_dump")
    if const_expr(dump is not None):
        dq = (c["dl0t_d"]["q"], c["dl0t_d"]["tok"], c["dl0t_d"]["vocab"])
    r_cs = rsrc(a["cos_sin"])
    r_q = rsrc(a["q"])
    xcm = c.get("xcm", 0)
    N = NH * S
    JPC = -(-N // BLOCKS)  # job slots a CTA
    JW = WAVES // JPC  # waves a slot
    KPW = K_PARTS // JW  # K parts a wave polls
    assert WAVES % JPC == 0 and K_PARTS % JW == 0 and KPW * DIMS <= POLL_MAX
    assert JPC * K_PARTS * HEAD_DIM <= RED_FLOATS
    if bid < N:  # (CTA-uniform: a live slot)
        jl, wj = wave // JW, wave % JW
        job = bid + jl * BLOCKS
        live = job < N
        # (wave-uniform: from the wave index the compiler takes it as divergent, and the
        # norm weights' and the cache's buffer descriptors chosen by it went in waterfall
        # loops, one waiting for every earlier load)
        jb = uniform(fx.min(job, N - 1))
        t, hd = jb // NH, jb % NH
        row0 = hd * HEAD_DIM
        ds = [lane + WAVE * m for m in range(DIMS)]
        if live:
            kps = [wj * KPW + k for k in range(KPW)]
            got = poll(
                [(apart, (kp * MAX_TOKENS + t) * QR + row0 + d, 1) for kp in kps for d in ds]
            )  # fmt: skip
            for k in range_constexpr(KPW):
                for m in range_constexpr(DIMS):
                    fx.ptr_store(got[k * DIMS + m][0].bitcast(fx.Float32), red + ((jl * K_PARTS + kps[k]) * HEAD_DIM + ds[m]))  # fmt: skip
        hand_barrier()
        if live & (wj == 0):
            vs = []
            for m in range_constexpr(DIMS):
                v = fx.ptr_load(red + (jl * K_PARTS * HEAD_DIM + ds[m]))
                for kp in range_constexpr(1, K_PARTS):
                    v = v + fx.ptr_load(red + ((jl * K_PARTS + kp) * HEAD_DIM + ds[m]))
                vs.append(bf16_round(v))
            if const_expr(dump is not None):
                dl0t_dump_q(dump, dq, QR, lane, t, row0, ds, vs)
            if const_expr(KVH == 1):
                is_v = hd == NH - 1
                is_k = hd == NH - 2
            else:
                is_v = hd >= QH + KVH
                is_k = (hd >= QH) & (hd < QH + KVH)
            sq = vs[0] * vs[0]
            for m in range_constexpr(1, DIMS):
                sq = sq + vs[m] * vs[m]
            tot = butterfly(sq, (1, 2, 4, 8, 16))
            inv = hw_rsq(tot / float(HEAD_DIM) + EPS)
            r_nw = rsrc(is_k.select(a["k_norm"], a["q_norm"]))
            vals = []
            for m in range_constexpr(DIMS):
                d = ds[m]
                wn = fx.Float32(_pick(bf2_f32(fx.Int32(bo.buffer_load(r_nw, d // 2, vec_width=1, dtype=T.i32))), d % 2))  # fmt: skip
                vals.append(is_v.select(vs[m], bf16_round(vs[m] * inv * wn)))
            pos = fx.Int32(bo.buffer_load(rsrc(a["positions"]), (a["pos64"] != 0).select(2 * t, t), vec_width=1, dtype=T.i32))  # fmt: skip
            HM = DIMS // 2  # the first half's dims a lane (d < 64), partners m + HM
            outs = [None] * DIMS
            for m in range_constexpr(HM):
                half = lane + WAVE * m
                cs = _cs(r_cs, pos * HEAD_DIM + half)
                sn = _cs(r_cs, pos * HEAD_DIM + 64 + half)
                x1, x2 = vals[m], vals[m + HM]
                outs[m] = is_v.select(x1, bf16_round(x1 * cs - x2 * sn))
                outs[m + HM] = is_v.select(x2, bf16_round(x2 * cs + x1 * sn))

            def nb(x, k):
                return lane_gather(
                    x.bitcast(fx.Int32), fx.min(lane + k, fx.Int32(WAVE - 1))
                ).bitcast(fx.Float32)

            nbs = [[nb(o, k) for k in range(1, 4)] for o in outs]
            if live:
                # every head-row bf16 -> ``q`` [S, QKV_ROWS]: the queries, and the block's own k / v,
                # which D-attn reads from here (SGLang's extend K / V: not the fp8 cache)
                if (lane % 2) == 0:
                    for m in range_constexpr(DIMS):
                        bo.buffer_store(fx.Vector.from_elements([outs[m], nbs[m][0]], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0], r_q, (t * QR + row0 + ds[m]) // 2, cache_modifier=xcm)  # fmt: skip
                if hd >= QH:
                    slot = fx.Int32(bo.buffer_load(rsrc(a["slots"]), (a["slot64"] != 0).select(2 * t, t), vec_width=1, dtype=T.i32))  # fmt: skip
                    if const_expr(KVH > 1):
                        # the cache [slot, KVH, HEAD_DIM]: the row of the head's KV head
                        slot = slot * KVH + is_v.select(hd - (QH + KVH), hd - QH)
                    if (lane % 4) == 0:
                        for m in range_constexpr(DIMS):
                            q4 = [outs[m]] + nbs[m]
                            packed = fp8_pack4(clamp_fp8(q4[0]), clamp_fp8(q4[1]), clamp_fp8(q4[2]), clamp_fp8(q4[3]))  # fmt: skip
                            bo.buffer_store(
                                packed,
                                rsrc(is_v.select(a["v_cache"], a["k_cache"])),
                                (slot * HEAD_DIM + ds[m]) // 4,
                                cache_modifier=xcm,
                            )


@flyc.jit
def ctsp_kpart(c, kp, ctsp):
    """(``DRH_CTSP``) K part ``kp``'s x rows from the previous D-MLP's box, as its column owners make them
    (``draft_mlp.cts_kpart`` with that D-MLP's side-1 coefficient partials and base taps), polled under the previous
    layer's tag -> ``c["xhc"]`` (bf16, pitch XP)."""
    cc = dict(c)
    cc["poll"] = ctsp["poll"]
    cpm = ctsp["cpart"]
    cts_kpart(cc, kp, ctsp["own"], ctsp["W"], ctsp["base"], lambda t, tap, g: cp_sum(cc, cpm, t, (1 * TAPS + tap) * GROUPS + g))  # fmt: skip


# DL0T: the draft's layer-0 front from a per-token table. ``wtab`` words past the layers: the step's ids, the qkv
# table (bf16 [2 vocab + 1][QKV_ROWS]), the side-1 coefficient table (fp32 [vocab + 1][S1_ROWS]), the entries'
# valid words (int32 [vocab], the first epoch an entry may be read), vocab
DL0T_WORDS = 5
_NEG0 = -0x80000000  # -0.0's bits: x + -0.0 is x for every x (+0.0 too)


def dl0t_on(S: int, tp: int, npes: int) -> bool:
    """(DL0T) Whether a draft build reads layer 0's front from the table: 8 rows at TP 8, unsharded coefficients."""
    return DL0T and S == 8 and tp == 8 and dfr_n_on(S, tp) and npes < COEF_SHARD_NPES and s1_mode(npes) == 0


def dl0t_desc(wtab, base_words: int, ep) -> dict:
    """(DL0T) This step's table entry (wave-uniform scalars): ``tok`` the bonus id, ``ok`` inside the table, ``hit``
    readable (stored by an earlier launch), ``fill`` stored by this step."""
    b = fx.Int64(wtab) + fx.Int64(base_words * 8)
    ids, qt, ct, vt, nv = (sload64(b + fx.Int64(8 * k)) for k in range(DL0T_WORDS))
    tok64 = sload64(ids)  # (the draft prep wrote the block's ids before this launch)
    ok = (tok64 >= fx.Int64(0)) & (tok64 < nv)
    tok = ok.select(fx.Int32(tok64 & fx.Int64(0x7FFFFFFF)), fx.Int32(0))
    v = uniform(bo.buffer_load(rsrc(vt), tok, vec_width=1, dtype=T.i32))
    hit = ok & (v != 0) & (v <= ep)
    fill = ok & ((v == 0) | (v > ep))  # (an id inside the table without a readable entry: this step stores it)
    return {"tok": tok, "ok": ok, "hit": hit, "fill": fill, "q": qt, "c": ct, "valid": vt, "vocab": fx.Int32(nv & fx.Int64(0x7FFFFFFF))}  # fmt: skip


def dl0t_dump_q(dump, dq, QR: int, lane, t, row0, ds, vs):
    """(DL0T) A step without an entry stores its head row's qkv values (bf16) into the table."""
    q, tok, vocab = dq
    e = (t < 2).select(tok * 2 + t, vocab * 2)
    live = dump & (t < 3) & (lane % 2 == 0)
    r = rsrc(q, MASK_OOB)
    for m in range_constexpr(DIMS):
        nbv = lane_gather(vs[m].bitcast(fx.Int32), fx.min(lane + 1, fx.Int32(WAVE - 1))).bitcast(fx.Float32)
        w = fx.Vector.from_elements([vs[m], nbv], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
        bo.buffer_store(w, r, live.select((e * QR + row0 + ds[m]) // 2, fx.Int32(MASK_OOB // 4)), cache_modifier=CM_DEV)  # fmt: skip


@flyc.jit
def dl0t_seed(c, bid, kp, tok, vocab, qt, ct):
    """(DL0T) A step with an entry seeds the partials the readers poll from the table: part 0 holds the value and
    the other parts -0.0, so every reader's arithmetic and bits are unchanged."""
    S, tid, put = c["S"], c["tid"], c["put"]
    QR, NH = c["QKV_ROWS"], c["QKV_HEADS"]
    apart, cpart, nf = c["apart"], c["cpart"], c["nf"]
    _, a_x, _, a_out = c["norm"]
    xcm, ocm = c.get("in_cm", 0), c.get("xcm", 0)  # (read here: no method call on ``c`` inside a traced branch)
    neg0 = fx.Int32(_NEG0)
    assert THREADS == 8 * (HEAD_DIM // 2) and THREADS == 4 * S * K_PARTS and BLOCKS * 4 == S1_ROWS
    if bid < S * NH:
        t, hd = bid // NH, bid % NH
        e = (t < 2).select(tok * 2 + t, vocab * 2)
        d2, kq = tid % (HEAD_DIM // 2), tid // (HEAD_DIM // 2)
        w = fx.Int32(bo.buffer_load(rsrc(qt), (e * QR + hd * HEAD_DIM) // 2 + d2, vec_width=1, dtype=T.i32))
        lohi = (w << 16, w & fx.Int32(-65536))  # (the bf16 pair widened: exact)
        for h in range_constexpr(2):
            kpi = kq + 8 * h
            for j in range_constexpr(2):
                put(apart, (kpi * MAX_TOKENS + t) * QR + hd * HEAD_DIM + 2 * d2 + j, (kpi == 0).select(lohi[j], neg0))  # fmt: skip
    r = bid * 4 + tid % 4
    t = (tid // 4) % S
    kpi = tid // (4 * S)
    e = (t == 0).select(tok, vocab)
    cv = fx.Int32(bo.buffer_load(rsrc(ct), e * S1_ROWS + r, vec_width=1, dtype=T.i32))
    put(cpart, (kpi * MAX_TOKENS + t) * COEF_ROWS + S1_ROW0 + r, (kpi == 0).select(cv, neg0))
    cl, t0 = chan_lanes(c)
    if bid < K_PARTS:
        ch = kp * K_PART + 8 * cl
        for j in range_constexpr(-(-S // TPP)):
            tj = fx.min(t0 + TPP * j, S - 1)
            xv = fx.Vector(bo.buffer_load(rsrc(a_x), (tj * H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=xcm))  # fmt: skip
            if t0 + TPP * j < S:
                bo.buffer_store(xv, rsrc(a_out), (tj * H + ch) // 2, cache_modifier=ocm)
    if tid < S:
        fx.ptr_store(fx.Float32(1.0), nf + tid)


@flyc.jit
def _dpre_front(c, bid, kp):
    """D-pre from its first stage through the qkv GEMV (``run_dpre``'s front). Returns the tokens' 1 / rms
    (``DFR`` N) or None."""
    a = c["args"]
    xflag = c.get("xflag")
    pf1 = DRH_PF1 and xflag is not None  # (``DRH_PF1``: the head after the x-in poll)
    # (``DFR`` EH) layers past the first: the previous layer's D-MLP sum issued this front's head (waves < EH_WAVES)
    eh = eh_on(c["S"], c["tp"]) and xflag is not None and c.get("ctsp") is None
    if const_expr(eh):
        eh_head_if(c, bid, c["w_kp"], a["first"] != 0)  # (the first layer: its head here, as without the knob)
    elif const_expr(not pf1):
        coef_head(c, bid, c["w_kp"])  # (in flight over the waits of the norm)
        coef_prefetch(c, bid, c["w_kp"])
    c["in_cm"] = c.get("xcm", 0)
    ctsp = c.get("ctsp")
    if const_expr(xflag is not None):
        # x / res from this launch's previous layer (its D-MLP CTAs of this K part)
        if a["first"] == 0:
            if const_expr(ctsp is not None):
                ctsp_kpart(c, kp, ctsp)  # (``DRH_CTSP``: the K part's x summed here, no out flags)
            else:
                if const_expr(DFR_M5):  # (``DFR`` bit 32 bound probe, wrong outputs: one die-local producer's flag)
                    poll_flags(c, [(xflag, dfr_m5_flag(kp, ((bid + hw_rotation()) & (BLOCKS - 1)) >> 2 & 1), 1)])
                else:
                    poll_flags(c, [(xflag, kp * RGS, RGS)])
            if const_expr(eh):
                # (``DFR`` EH) the units the previous D-MLP sum issued on waves < EH_WAVES: in (the norm's barriers
                # hand them to the other waves); nothing else of this CTA's is in flight here
                wait_lds_dma(0)
    if const_expr(pf1):
        coef_head(c, bid, c["w_kp"])  # (``DRH_PF1``: after the x-in poll, in flight over the norm's ss round)
        coef_prefetch(c, bid, c["w_kp"])
    stamp(c, 14)  # the K part's input flags in
    nfr = None
    if const_expr(dfr_n_on(c["S"], c["tp"])):
        # (``DFR`` N) the coefficient GEMV on u over the ss round, then the norm's end; D-post's conv1 reads nfr too
        rp, wv = stage_norm_u(c, kp, add_first=a["first"] != 0)
        stamp(c, 1)
        stage_coef(c, bid, True)
        nfr = stage_norm_h(c, kp, rp, wv)
        c["dfr_nf"] = nfr
    else:
        if const_expr(ctsp is not None):
            stage_norm(c, kp, add_first=a["first"] != 0, xk=c["xhc"], xk_global=a["first"] != 0)
        else:
            stage_norm(c, kp, add_first=a["first"] != 0)
        stamp(c, 1)
        stage_coef(c, bid, True)
    b0 = conv0_base(c, kp)
    stamp(c, 2)
    if const_expr(c.get("s1_peers") is not None):
        stage_coef_reduce_s1(c, bid)  # (``S1SHARD`` shard)
    elif const_expr(not cp_on(c)):
        stage_coef_reduce(c, bid)
    stamp(c, 3)
    # (over conv0's waits; not over the reduce's: its polls would queue behind the copies)
    kpart_head(c, bid, a["w_qkv"], c["QKV_ROWS"])
    stage_conv0(c, kp, b0)
    stamp(c, 4)
    stage_qkv(c, bid, True)
    stamp(c, 5)
    return nfr


@flyc.jit
def run_dpre(c):
    bid = c["bid"]
    kp = bid % K_PARTS
    stamp(c, 0)
    dl = c.get("dl0t")
    if const_expr(dl is None):
        nfr = _dpre_front(c, bid, kp)
    else:
        # (DL0T) with the bonus id's entry stored, the table seeds the partials; otherwise layer 0 runs the regular
        # front and stores this step's values into the entry
        d = dl()
        first = c["args"]["first"] != 0
        hit = d["hit"] & first
        c["dl0t_d"] = d
        c["dl0t_dump"] = d["fill"] & first
        tok, vocab, qt, ct = d["tok"], d["vocab"], d["q"], d["c"]
        c["in_cm"] = c.get("xcm", 0)
        if hit:
            dl0t_seed(c, bid, kp, tok, vocab, qt, ct)
        else:
            _dpre_front(c, bid, kp)
        hand_barrier()
        nf = c["nf"]
        nfr = [fx.Int32(uniform(fx.ptr_load(nf + k).bitcast(fx.Int32))).bitcast(fx.Float32) for k in range(c["S"])]
    stage_heads_w(c, bid)
    hflag, put = c.get("hflag"), c["put"]
    if const_expr(hflag is not None):
        # this CTA's q rows and block K / V are out: its flag, for the attention tasks
        release_stores()
        gpu.barrier()
        if c["tid"] == 0:
            put(hflag, bid, fx.Int32(1))
    stamp(c, 6)
    return nfr


# ---------------------------------------------------------------- D-post stages
def o_prefetch(c, bid, w_o, q_k: int):
    """``gemv_prefetch`` of the whole of this CTA's share of ``stage_o``."""
    g_lo, n_g = col_block(bid)
    gemv_prefetch(c, w_o, q_k, 0, q_k, g_lo, n_g, MAXG)


@flyc.jit
def stage_o(c, bid):
    """The o GEMV task: this CTA's column block of W_o rows over the whole K (Q_K)
    against the attention output (``o``, after its ``c["o_flags"]`` flags of
    ``c["o_flag"]`` if given, or the tagged pairs of ``c["o_box"]``), staged in LDS
    rows; this rank's partial rows -> ``dbuf`` [token][MAXC]."""
    S, tid, xo, dbuf, o_box = c["S"], c["tid"], c["xo"], c["dbuf"], c.get("o_box")
    o_flag = c.get("o_flag")
    Q_K = c["Q_K"]
    XO = Q_K + XPAD
    a = c["args"]
    g_lo, n_g = col_block(bid)
    gemv_head(c, a["w_o"], Q_K, 0, Q_K, g_lo, n_g, MAXG)  # (in flight over the waits)
    if const_expr(o_flag is not None):
        # this CTA's copy of the flags (``draft_attn.O_COPIES``)
        n_of = c["o_flags"]
        poll_flags(c, [(o_flag, (bid % O_COPIES) * o_flag_stride(n_of), n_of)])
    stamp(c, 4)  # the o flags in
    r_o = rsrc(a["o"])
    Q = Q_K // 8  # 16 B (eight bf16) a thread item
    N = S * Q
    for q in range_constexpr(-(-N // THREADS)):
        idx = fx.min(tid + q * THREADS, N - 1)
        t, k8 = idx // Q, idx % Q
        if const_expr(o_box is not None):
            got = c["poll"](
                [(o_box, (t * Q_K + 8 * k8) // 2 + 2 * h, 2) for h in range(2)]
            )
            v = fx.Vector.from_elements(
                [fx.Int32(w) for h in range(2) for w in got[h]], fx.Int32
            )
        else:
            v = fx.Vector(bo.buffer_load(r_o, (t * Q_K + 8 * k8) // 2, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV))  # fmt: skip
        if tid + q * THREADS < N:
            fx.ptr_store(v.bitcast(fx.BFloat16), xo + (t * XO + 8 * k8))
    hand_barrier()
    stamp(c, 3)  # o in (the GEMV after)

    def publish(r, tk, v):
        fx.ptr_store(v, dbuf + (tk * MAXC + r - g_lo * GROUP))

    gemv(c, a["w_o"], Q_K, 0, Q_K, g_lo, n_g, MAXG, lds_rows_b(c, xo, XO), publish, True)  # fmt: skip
    hand_barrier()


@flyc.jit
def stage_post(c, bid):
    """The block's rank partial summed over the ranks, conv1 with side 1's coefficients
    (D-pre's: the plain ``coef`` [S, 2048] fp32 tensor, or the ranks' pushed rows of
    ``c["coef_box"]``), attn_out (bf16); with ``c["ao_box"]`` (``RS_NPES`` ranks or
    more) a reduce-scatter and an all-gather (``draft_mlp.tp_sum_conv1``)."""
    a = c["args"]
    box = c.get("coef_box")
    emu = c.get("s1_emu_coef")  # (``S1SHARD`` EMU, perf-only: D-pre's coefficient scratch as it is; WRONG OUTPUTS)
    cpp = c.get("cp_part")  # (``FDR_CP``: D-pre's K parts' partials)
    dl = c.get("dl0t")
    if const_expr(dl is not None):
        # (DL0T) a step that fills its entry stores the side-1 coefficient rows 0 / 1 read here into the table
        dd = dl()
        fill = dd["fill"] & (c["layer"] == 0)
        rct, ctok, cvoc = rsrc(dd["c"], MASK_OOB), dd["tok"], dd["vocab"]

    def coef_cf1(idx, g_lo):
        t, tap, g = cf1_item(idx)
        at = t * COEF_ROWS + (1 * TAPS + tap) * GROUPS + g_lo + g
        if const_expr(cpp is not None):
            v = cp_sum(c, cpp, t, (1 * TAPS + tap) * GROUPS + g_lo + g, nf=c.get("dfr_nf_pre"))
            if const_expr(dl is not None):
                e = (t == 0).select(ctok, cvoc)
                at1 = (fill & (t < 2)).select(e * S1_ROWS + tap * GROUPS + g_lo + g, fx.Int32(MASK_OOB // 4))
                bo.buffer_store(v.bitcast(fx.Int32), rct, at1, cache_modifier=CM_DEV)
            return v
        if const_expr(box is not None):
            return c["poll"]([(box, at, 1)])[0][0].bitcast(fx.Float32)
        if const_expr(emu is not None):
            return fx.Float32(bo.buffer_load(rsrc(emu.value), at * 2, vec_width=1, dtype=T.f32, cache_modifier=CM_DEV))  # fmt: skip
        return fx.Float32(
            bo.buffer_load(
                rsrc(a["coef"]), at, vec_width=1, dtype=T.f32, cache_modifier=CM_DEV
            )
        )

    tp_sum_conv1(
        c,
        bid,
        a["attn_out"],
        coef_cf1,
        (c["own_do"], c["peer_do"], c.get("ao_box"), c.get("peer_ao")),
    )


@flyc.jit
def run_dpost(c, ws=None):
    """D-post's stages on this CTA's column block (``ws``: unused, the weights stream
    through the ring)."""
    bid = c["bid"]
    stamp(c, 0)
    stage_o(c, bid)
    stamp(c, 1)
    pf = c.get("pf_next")
    if const_expr(pf is not None):
        pf(c)  # (the next stage's weights in flight over the TP sum's waits)
    stage_post(c, bid)
    aflag, put = c.get("aflag"), c["put"]
    if const_expr(aflag is not None):
        # this CTA's attn_out columns are out: its flag, for D-MLP's norm
        flag_release(c, idle_push_waves(c, c.get("ao_box")))
        if c["tid"] == 0:
            put(aflag, bid, fx.Int32(1))
    stamp(c, 2)


# ---------------------------------------------------------------- the launches
class DPreBuild(msgspec.Struct, frozen=True):
    tokens: int
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    tp: int = TP


class DPostBuild(msgspec.Struct, frozen=True):
    tokens: int
    npes: int = 8
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    tp: int = TP


def _common(key, lds_members: dict, args: dict, tag, extra: dict, layer=None) -> dict:
    tid = fx.thread_idx.x
    mb = Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP)
    c = {
        "S": key.tokens, "tid": tid, "bid": fx.block_idx.x, "lane": tid % WAVE, "wave": tid // WAVE,
        "put": mb.put, "put_bf": mb.put_bf, "put_words": mb.put_words, "poll": mb.poll, "args": args,
        "trace_on": key.trace,
        "layer": layer, **tp_shapes(key.tp, key.tokens), **attn_shapes(key.tp),
    }  # fmt: skip
    c.update(lds_members)
    c.update(extra)
    return c


def dp_members(lds, S: int) -> dict:
    """D-pre's ``c`` entries of its LDS (``dp_lds``) and the D-MLP stage names."""
    return {
        "ring": lds.ring.ptr, "red": lds.red.ptr, "xh": lds.xa.ptr, "xhc": lds.xa.ptr + S * XP,
        "ssl": lds.ssl.ptr, "ssw": lds.ssw.ptr, "nf": lds.nf.ptr,
        "kcf1": lds.kcf1.ptr if DRH_CTSP else None,
    }  # fmt: skip


def dp_args(args: dict) -> dict:
    """D-MLP stage arguments of D-pre: the norm's inputs, the projection's weights."""
    return {
        "norm": (args["res"], args["x"], args["w_in"], args["res_out"]),
        "w_kp": args["w_kp"], "base": args["base"],
    }  # fmt: skip


def do_members(lds) -> dict:
    return {"ring": lds.ring.ptr, "red": lds.red.ptr, "xo": lds.xo.ptr, "dbuf": lds.dbuf.ptr, "cf1": lds.cf1.ptr, "base": None}  # fmt: skip


def build_dpre(key: DPreBuild):
    """``@flyc.jit`` launcher of D-pre for ``key.tokens`` rows (a rank of TP ``key.tp``).
    Arguments: ``x`` / ``res`` bf16 [S, H] (``first``: res is x), ``w_in`` bf16 [H],
    ``w_kp`` bf16 [2048, H], ``base`` bf16 [2, 2, H], ``w_qkv`` bf16 [QKV_ROWS, H],
    ``q_norm`` / ``k_norm`` bf16 [128], ``cos_sin`` fp32 [*, 128], ``positions`` (int32
    / int64 [S]; ``pos64``), ``slots`` (int32 / int64 [S]: the rows' cache slots;
    ``slot64``), ``k_cache`` / ``v_cache`` fp8 [slots, KV heads, 128], ``res_out`` bf16
    [S, H], ``q`` bf16 [S, QKV_ROWS] (q, k, v), ``coef`` fp32 [S, 2048], ``scratch``, ``epoch``, ``layer``."""
    S = key.tokens
    assert S % BLOCK == 0 and 1 <= S <= MAX_TOKENS
    name = kernel_symbol("muse_spark_dpre", s=S, f=key.fault_site, t=int(key.trace), **symbol_params(key))  # fmt: skip
    keyed = key_tuple(key, SOURCES) + knob_key()
    fault_site, fault_after = key.fault_site, key.fault_after
    layout = dp_scratch_layout(key.tp)
    Lds = dp_lds(S)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dpre(
        x: Int64, res: Int64, first: Int32, w_in: Int64, w_kp: Int64, base: Int64, w_qkv: Int64, q_norm: Int64, k_norm: Int64,
        cos_sin: Int64, positions: Int64, pos64: Int32, slots: Int64, slot64: Int32, k_cache: Int64, v_cache: Int64,
        res_out: Int64, q: Int64, coef: Int64, scratch: Int64, epoch: Int64, layer: Int32,
    ):  # fmt: skip
        with guard.scope(
            guard.Guard(epoch, fault_site=fault_site or None, fault_after=fault_after)
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            args = {
                "x": x, "res": res, "first": first, "w_in": w_in, "w_kp": w_kp, "base": base, "w_qkv": w_qkv,
                "q_norm": q_norm, "k_norm": k_norm, "cos_sin": cos_sin, "positions": positions, "pos64": pos64,
                "slots": slots, "slot64": slot64, "k_cache": k_cache, "v_cache": v_cache, "res_out": res_out,
                "q": q,
            }  # fmt: skip
            extra = dp_args(args)
            extra["coef_out"] = coef
            c = _common(
                key,
                dp_members(lds, S),
                args,
                step_tag(epoch, layer),
                extra,
                layer=layer,
            )
            for region, (off, _) in layout.items():
                c[region[3:]] = sreg(scratch, off, region)  # "dp_cpart" -> c["cpart"]
            coef_shard(c, 1, 0)
            run_dpre(c)

    @flyc.jit
    def launch(
        x: Int64, res: Int64, first: Int32, w_in: Int64, w_kp: Int64, base: Int64, w_qkv: Int64, q_norm: Int64, k_norm: Int64,
        cos_sin: Int64, positions: Int64, pos64: Int32, slots: Int64, slot64: Int32, k_cache: Int64, v_cache: Int64,
        res_out: Int64, q: Int64, coef: Int64, scratch: Int64, epoch: Int64, layer: Int32, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        dpre(
            x, res, first, w_in, w_kp, base, w_qkv, q_norm, k_norm, cos_sin, positions, pos64, slots, slot64, k_cache,
            v_cache, res_out, q, coef, scratch, epoch, layer,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


def build_dpost(key: DPostBuild):
    """``@flyc.jit`` launcher of D-post for ``key.tokens`` rows on a rank of a
    ``key.npes``-way TP group (a rank of TP ``key.tp``). Arguments: ``o`` bf16 [S, Q_K],
    ``w_o`` bf16 [H, Q_K], ``coef`` fp32 [S, 2048] (D-pre's), ``base`` bf16 [2, 2, H],
    ``attn_out`` bf16 [S, H], ``scratch``, ``sym``, ``peers``, ``rank``, ``epoch``, ``layer``."""
    S, npes = key.tokens, key.npes
    assert S % BLOCK == 0 and 1 <= S <= MAX_TOKENS
    name = kernel_symbol(
        "muse_spark_dpost", s=S, w=npes, f=key.fault_site, t=int(key.trace), **symbol_params(key)
    )  # fmt: skip
    keyed = key_tuple(key, SOURCES) + knob_key()
    fault_site, fault_after = key.fault_site, key.fault_after
    layout, sym_layout = do_scratch_layout(), do_sym_layout(npes)
    Lds = do_lds(S, key.tp)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dpost(
        o: Int64, w_o: Int64, coef: Int64, base: Int64, attn_out: Int64, scratch: Int64, sym: Int64, peers: Int64,
        rank: Int32, epoch: Int64, layer: Int32,
    ):  # fmt: skip
        with guard.scope(
            guard.Guard(epoch, fault_site=fault_site or None, fault_after=fault_after)
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            args = {
                "o": o,
                "w_o": w_o,
                "coef": coef,
                "base": base,
                "attn_out": attn_out,
            }
            bases = peer_bases(peers, npes)
            do_off = sym_layout["do"][0]
            extra = {
                "W": npes, "rank": rank, "own_do": preg(sym, do_off, "do"),
                "peer_do": [preg(b, do_off, "do") for b in bases],
            }  # fmt: skip
            members = do_members(lds)
            members["base"] = base
            c = _common(key, members, args, step_tag(epoch, layer), extra, layer=layer)
            for region, (off, _) in layout.items():
                c[region[3:]] = sreg(scratch, off, region)
            run_dpost(c)

    @flyc.jit
    def launch(
        o: Int64, w_o: Int64, coef: Int64, base: Int64, attn_out: Int64, scratch: Int64, sym: Int64, peers: Int64,
        rank: Int32, epoch: Int64, layer: Int32, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        dpost(
            o, w_o, coef, base, attn_out, scratch, sym, peers, rank, epoch, layer
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch
