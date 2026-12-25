# SPDX-License-Identifier: Apache-2.0
"""The first layer's attention front from a per-token table (SGLANG_AMD_MONO_L0_TABLE).

The served verify step opens with two launches before layer 0: ``spec._embed_norm`` (the embedding row of each
token, its fp32 residual stream and the bf16 RMS-normed attention input) and the standalone K1 of layer 0 (q | k |
v | gate GEMV, per-head norm, query scale, RoPE, the K / V cache write). Up to RoPE every K1 output is a function
of the token id alone: the attention input is the normed embedding row, and K1's GEMV, its split-K sum and the
per-head norm are computed per (row, token) element in an order that does not depend on the step's row count or
on the other tokens. So ``build_table`` runs the served ``_embed_norm`` and the served K1 (``use_rope`` 0, no cache
slot) once over the whole vocabulary, ``TABLE_TOKENS`` ids a launch, and keeps their outputs: Tq / Tk (normed and,
for q, scaled), Tv and Tg, bf16 [V + TABLE_TOKENS, width] each (row V .. : an id outside [0, V), whose embedding
row reads zeros).

A step then runs one launch, ``build_k1t``: each token's table rows through ``pre_attn.stage_head``'s RoPE and
stores (the same arithmetic on the same values) and its embedding row as the fp32 stream. Every output is bitwise
the two launches'.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.mx import clamp_fp8
from sgl_amd_mono.common.ops import bf16_round, bf_hi, bf_lo, fp8_pack4, rsrc, uniform, uniform64
from sgl_amd_mono.common.plan import THREADS, kernel_sources, key_tuple
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx1250.config import (
    HEAD_DIM,
    HIDDEN,
    KV_K,
    LOCAL_KV_HEADS,
    LOCAL_Q_HEADS,
    MAX_TOKENS,
    Q_K,
    TP,
)
from sgl_amd_mono.muse_spark.gfx1250.device import gstore_raw
from sgl_amd_mono.muse_spark.gfx1250.layout import (
    ELEMS,
    GATE_TASKS,
    HEAD_TASKS,
    TOKEN_LANES,
    TOKENS_PER_PASS,
    token_passes,
)
from sgl_amd_mono.muse_spark.gfx1250.stages.pre_attn import KV5_HEAD_BYTES, KV5_PAGE

BRIDGE = compat.install()
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

TABLE_TOKENS = 8  # ids a table-build K1 launch (the served verify's row count)
STREAM_EPT = HIDDEN // THREADS  # stream elements a thread of a token's stream CTA
assert STREAM_EPT % 8 == 0 and STREAM_EPT * THREADS == HIDDEN


class K1TBuild(msgspec.Struct, frozen=True):
    """A table-front build: the step's row count and the K / V cache layout (``layer.K1Build``'s fields)."""

    tokens: int
    kv_rows: int = 0  # the full layers' KV pool rows when head-major (0: NHD)
    swa_rows: int = 0  # the sliding layers' SWA pool rows when head-major (0: NHD)
    kv5d: bool = False  # bf16 KV in SGLang's vectorized_5d layout, 64-key pages (else fp8 NHD)
    tp: int = TP


def table_rows(vocab: int) -> int:
    """Rows of each table: the vocabulary, then ``TABLE_TOKENS`` rows of the zero embedding row."""
    return vocab + TABLE_TOKENS


@flyc.jit
def _token_row(a, tk):
    """Token ``tk``'s table row: its id, or ``vocab`` (the zero row) for an id outside [0, vocab)."""
    ids64 = a["ids64"]
    tid_ = fx.Int32(
        bo.buffer_load(rsrc(a["ids"]), (ids64 != 0).select(2 * tk, tk), vec_width=1, dtype=T.i32)
    )
    hi = fx.Int32(
        bo.buffer_load(rsrc(a["ids"]), (ids64 != 0).select(2 * tk + 1, tk), vec_width=1, dtype=T.i32)
    )
    # an int64 id outside int32 is out of range too (its high word neither 0 nor -1 with the sign)
    hi_ok = (ids64 == 0) | ((hi == 0) & (tid_ >= 0))
    ok = hi_ok & (tid_ >= 0) & (tid_ < a["vocab"])
    return ok, ok.select(tid_, a["vocab"])


@flyc.jit
def _head_task(c, h):
    """Head task ``h`` (q heads, then k heads, then v heads): ``pre_attn.stage_head`` with the normed (q: scaled)
    pre-RoPE values read from the table instead of summed and normed."""
    S, tid, lane = c["S"], c["tid"], c["lane"]
    a = c["args"]
    is_q = h < LOCAL_Q_HEADS
    is_k = (h >= LOCAL_Q_HEADS) & (h < LOCAL_Q_HEADS + LOCAL_KV_HEADS)
    kv_head = is_k.select(h - LOCAL_Q_HEADS, h - LOCAL_Q_HEADS - LOCAL_KV_HEADS)
    normed = is_q | is_k
    d0 = (lane % 16) * ELEMS
    use_rope, use_swa = a["use_rope"], a["use_swa"]
    slot64, swa64 = a["slot64"], a["swa64"]
    r_cs = rsrc(a["cos_sin"])
    # this task's table (CTA-uniform) and its column in a row
    t_base = uniform64(is_q.select(fx.Int64(a["tq"]), is_k.select(fx.Int64(a["tk"]), fx.Int64(a["tv"]))))
    r_t = rsrc(t_base)
    width = is_q.select(fx.Int32(Q_K), fx.Int32(KV_K))
    col = is_q.select(h * HEAD_DIM, kv_head * HEAD_DIM) + d0
    KV_ROWS, SWA_ROWS, KV5 = c["kv_rows"], c["swa_rows"], c["kv5d"]
    for p in range_constexpr(token_passes(S)):
        tk = tid // TOKEN_LANES + p * TOKENS_PER_PASS
        if tk < S:
            _, row = _token_row(a, tk)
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
            # the four bf16 of this lane (two packed words): stage_head's n (q, k) or e (v)
            wv = fx.Vector(
                bo.buffer_load(r_t, (row * width + col) // 2, vec_width=2, dtype=T.i32)
            )
            w0, w1 = fx.Int32(wv[0]), fx.Int32(wv[1])
            n = [bf_lo(w0), bf_hi(w0), bf_lo(w1), bf_hi(w1)]
            # stage_head's interleaved RoPE, unchanged
            c0, c1 = bf16_round(cs[0]), bf16_round(cs[1])
            s0, s1 = bf16_round(sn[0]), bf16_round(sn[1])
            rot = [
                bf16_round(n[0] * c0) - bf16_round(n[1] * s0),
                bf16_round(n[1] * c0) + bf16_round(n[0] * s0),
                bf16_round(n[2] * c1) - bf16_round(n[3] * s1),
                bf16_round(n[3] * c1) + bf16_round(n[2] * s1),
            ]
            roped = normed & (use_rope != 0)
            out = [roped.select(bf16_round(rot[j]), n[j]) for j in range(ELEMS)]
            vec = fx.Vector.from_elements(out, fx.Float32).to(fx.BFloat16)
            if is_q:
                bo.buffer_store(vec, rsrc(a["q_out"]), tk * Q_K + h * HEAD_DIM + d0)
            else:
                if is_k:
                    bo.buffer_store(vec, rsrc(a["k_out"]), tk * KV_K + kv_head * HEAD_DIM + d0)
                else:
                    bo.buffer_store(vec, rsrc(a["v_out"]), tk * KV_K + kv_head * HEAD_DIM + d0)
                if const_expr(KV5):
                    if slot >= 0:
                        kp = slot & (KV5_PAGE - 1)
                        hb = fx.Int64(((slot >> 6) * LOCAL_KV_HEADS + kv_head)) * KV5_HEAD_BYTES
                        if is_k:
                            gstore_raw(
                                fx.Int64(a["k_cache"]) + hb + fx.Int64(((d0 // 8) * KV5_PAGE + kp) * 16 + (d0 % 8) * 2),
                                vec,
                                8,
                            )
                        else:
                            for j in range_constexpr(ELEMS):
                                gstore_raw(
                                    fx.Int64(a["v_cache"]) + hb + fx.Int64(((kp // 8) * HEAD_DIM + d0 + j) * 16 + (kp % 8) * 2),
                                    vec[j],
                                    2,
                                )
                elif slot >= 0:
                    packed = fp8_pack4(clamp_fp8(out[0]), clamp_fp8(out[1]), clamp_fp8(out[2]), clamp_fp8(out[3]))
                    idx = (slot * LOCAL_KV_HEADS + kv_head) * (HEAD_DIM // 4) + d0 // 4
                    idx_swa = idx
                    if const_expr(SWA_ROWS > 0):
                        idx_swa = (kv_head * SWA_ROWS + slot) * (HEAD_DIM // 4) + d0 // 4
                    idx_full = idx
                    if const_expr(KV_ROWS > 0):
                        idx_full = (kv_head * KV_ROWS + slot) * (HEAD_DIM // 4) + d0 // 4
                    if const_expr(KV_ROWS > 0 or SWA_ROWS > 0):
                        idx = (use_swa != 0).select(idx_swa, idx_full)
                    if is_k:
                        bo.buffer_store(packed, rsrc(a["k_cache"]), idx)
                    else:
                        bo.buffer_store(packed, rsrc(a["v_cache"]), idx)


@flyc.jit
def _gate_task(c, g):
    """Gate task ``g``: the o_gate of q head ``g`` of every token, the table's bf16 as ``stage_gate`` stores it."""
    S, tid, lane = c["S"], c["tid"], c["lane"]
    a = c["args"]
    d0 = (lane % 16) * ELEMS
    r_t = rsrc(a["tg"])
    for p in range_constexpr(token_passes(S)):
        tk = tid // TOKEN_LANES + p * TOKENS_PER_PASS
        if tk < S:
            _, row = _token_row(a, tk)
            wv = fx.Vector(
                bo.buffer_load(r_t, (row * Q_K + g * HEAD_DIM + d0) // 2, vec_width=2, dtype=T.i32)
            )
            bo.buffer_store(wv, rsrc(a["g_out"]), (tk * Q_K + g * HEAD_DIM + d0) // 2)


@flyc.jit
def _stream_task(c, tk):
    """Token ``tk``'s fp32 stream: its embedding row (``_embed_norm``'s gather, zeros for an id out of range)."""
    tid = c["tid"]
    a = c["args"]
    ok, row = _token_row(a, tk)
    # (one token a CTA: the id is CTA-uniform) an id out of range reads row 0 and stores zeros
    okw = uniform(ok.select(fx.Int32(1), fx.Int32(0)))
    idu = uniform(ok.select(row, fx.Int32(0)))
    r_e = rsrc(uniform64(fx.Int64(a["embed"]) + fx.Int64(idu) * (HIDDEN * 2)))
    r_s = rsrc(a["stream"])
    e0 = tid * STREAM_EPT
    for q in range_constexpr(STREAM_EPT // 8):
        w = fx.Vector(bo.buffer_load(r_e, (e0 + 8 * q) // 2, vec_width=4, dtype=T.i32))
        vals = []
        for j in range_constexpr(4):
            wj = fx.Int32(w[j])
            vals.append((okw != 0).select(bf_lo(wj), fx.Float32(0.0)))
            vals.append((okw != 0).select(bf_hi(wj), fx.Float32(0.0)))
        for hlf in range_constexpr(2):
            v4 = fx.Vector.from_elements(vals[4 * hlf : 4 * hlf + 4], fx.Float32)
            bo.buffer_store(v4, r_s, tk * HIDDEN + e0 + 8 * q + 4 * hlf)


@flyc.jit
def _run_k1t(c, bid):
    """This CTA's task: head tasks 0 .. HEAD_TASKS - 1 (``pre_attn.HT0`` 0), then the gate tasks, then a CTA a
    token's stream row."""
    if bid < HEAD_TASKS:
        _head_task(c, bid)
    if (bid >= HEAD_TASKS) & (bid < HEAD_TASKS + GATE_TASKS):
        _gate_task(c, bid - HEAD_TASKS)
    if bid >= HEAD_TASKS + GATE_TASKS:
        _stream_task(c, bid - (HEAD_TASKS + GATE_TASKS))


def build_k1t(key: K1TBuild):
    """``@flyc.jit`` launcher of the table front for a step of ``key.tokens`` rows: CTAs 0 .. HEAD_TASKS - 1 the
    head tasks, then GATE_TASKS gate tasks, then a CTA a token's stream row."""
    tokens = key.tokens
    assert 1 <= tokens <= MAX_TOKENS and key.tp == TP, key
    name = kernel_symbol(
        "muse_spark_k1t",
        **({"tp": key.tp} if key.tp != 8 else {}),
        s=tokens,
        **({"hm": key.kv_rows} if key.kv_rows else {}),
        **({"hs": key.swa_rows} if key.swa_rows else {}),
        **({"kv": 5} if key.kv5d else {}),
    )
    keyed = key_tuple(key, SOURCES)
    grid = HEAD_TASKS + GATE_TASKS + tokens

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k1t(
        ids: Int64,
        tq: Int64,
        tk: Int64,
        tv: Int64,
        tg: Int64,
        embed: Int64,
        stream_out: Int64,
        cos_sin: Int64,
        positions: Int64,
        slots: Int64,
        swa_map: Int64,
        k_cache: Int64,
        v_cache: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        g_out: Int64,
        vocab: Int32,
        use_rope: Int32,
        use_swa: Int32,
        slot64: Int32,
        swa64: Int32,
        ids64: Int32,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        args = {
            "ids": ids, "tq": tq, "tk": tk, "tv": tv, "tg": tg, "embed": embed, "stream": stream_out,
            "cos_sin": cos_sin, "positions": positions, "slots": slots, "swa_map": swa_map,
            "k_cache": k_cache, "v_cache": v_cache, "q_out": q_out, "k_out": k_out, "v_out": v_out,
            "g_out": g_out, "vocab": vocab, "use_rope": use_rope, "use_swa": use_swa, "slot64": slot64,
            "swa64": swa64, "ids64": ids64,
        }  # fmt: skip
        c = {
            "S": tokens,
            "tid": tid,
            "lane": tid % WAVE,
            "args": args,
            "kv_rows": key.kv_rows,
            "swa_rows": key.swa_rows,
            "kv5d": key.kv5d,
        }
        _run_k1t(c, fx.Int32(bid))

    @flyc.jit
    def launch(
        ids: Int64,
        tq: Int64,
        tk: Int64,
        tv: Int64,
        tg: Int64,
        embed: Int64,
        stream_out: Int64,
        cos_sin: Int64,
        positions: Int64,
        slots: Int64,
        swa_map: Int64,
        k_cache: Int64,
        v_cache: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        g_out: Int64,
        vocab: Int32,
        use_rope: Int32,
        use_swa: Int32,
        slot64: Int32,
        swa64: Int32,
        ids64: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k1t(
            ids, tq, tk, tv, tg, embed, stream_out, cos_sin, positions, slots, swa_map, k_cache, v_cache,
            q_out, k_out, v_out, g_out, vocab, use_rope, use_swa, slot64, swa64, ids64,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch
