# SPDX-License-Identifier: Apache-2.0
"""D-FC on gfx1250: the DFlash2 draft's context projection ``project_target_hidden``
TP-sharded in one launch, for ``1 <= rows <= S`` (a bucket of ``FC_BUCKETS``)::

    part_r = target_hidden @ fc.weight_r^T   ([rows, 40960] @ [H / npes, 40960]^T, bf16)
    all-gather part_r across the npes ranks  ([rows, 8192], bf16)
    out    = RMSNorm(gathered, hidden_norm.weight, eps=1e-5)  ([rows, 8192], bf16)

It replaces the sharded GEMM, the group's all-gather and the gathered RMS norm
(``draft._shard_fc``'s three launches). The stages, on 256 CTAs of 16 wave32s:

- S1 (every CTA: ``KP`` K parts x ``RG`` row groups): the CTA stages its K part of
  the rows (``x``, clamped to ``rows - 1``) in LDS, then streams its row group's rows
  of the rank's weight shard over that K part through the waves' LDS rings into bf16
  WMMAs (``draft_mlp.gemv``, ``fc_ring`` units a wave in flight, the first issued
  before the wait for ``x``); its fp32 sums go to ``dfc_part`` [kp][token][row].
- S2 (every CTA): the ``KP`` CTAs of a row group split its (row pair, token) items;
  each sums the K parts' partials in K-part order, rounds the pair to bf16 and puts
  it into every rank's double-buffered ``dfc_out`` slot ``ep & 1`` at the rank's
  columns (the peers first, this rank last).
- S3 (the first ``NORM_CTAS`` CTAs, 128 columns each, a wave a token): poll the
  gathered row's columns from this rank's ``dfc_out``, put the columns' sum of
  squares (``dfc_ss``), poll every CTA's, normalize and store ``out`` for ``t < rows``.
  CTA 0 then moves ``epoch[0]`` on (``ep`` was read once at entry).

Numerics: the fp32 sums of a row differ from SGLang's GEMM in their order only; the
part is rounded to bf16 once (as SGLang's bf16 GEMM output) and the norm reads the
gathered bf16 values in fp32 (``hw_rsq``: ~1 ulp from 1 / sqrt). Every rank sums the
same bits in the same order, so every rank's ``out`` is the same.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf2_f32,
    bf16_pair,
    butterfly,
    hw_rsq,
    peer_bases,
    rsrc,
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
from sgl_amd_mono.common.sync import Mailbox, preg, sreg
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx1250.config import MAX_TOKENS
from sgl_amd_mono.muse_spark.gfx1250.device import (
    async_copy16,
    lds_addr,
    lds_load16,
    wait_lds_dma,
)
from sgl_amd_mono.muse_spark.gfx1250.draft_mlp import (
    COPIES,
    DEV_GAP,
    KC,
    PEER_GAP,
    LDS_BYTES,
    PRE,
    RED_FLOATS,
    RING,
    ROWS,
    TILE,
    UNIT_BYTES,
    XPAD,
    gemv,
    gemv_head,
    gemv_wk,
)
from sgl_amd_mono.muse_spark.gfx1250.layout import scratch_bytes

BRIDGE = compat.install()
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

H = 8192
K = 5 * H  # 40960: the five captured target layers' hidden states
EPS = 1e-5
KP = 8  # K parts across CTAs
RG = BLOCKS // KP  # 32 row groups
K_PART = K // KP  # 5120
XPC = K_PART + XPAD  # a token's LDS row pitch (bf16): 16 B aligned rows, banks spread
CHUNKS = K_PART // 8  # 16 B chunks a token's K part
NORM_CTAS = 64  # S3's CTAs: 128 columns (64 bf16 pairs, two a lane) each
NORM_COLS = H // NORM_CTAS
SLOT_ELEMS = MAX_TOKENS * H  # bf16 elements a peer slot (two slots: ``ep & 1``)
SLOT_PAIRS = SLOT_ELEMS // 2
FC_BUCKETS = (8, 16)  # the draft's widths; 32 rows of the K part do not fit in LDS
FC_RING = 3  # the GEMV's ring depth where the LDS has room (``fc_ring``: 8 rows)
MAX_FC_ROWS = FC_BUCKETS[-1]
NPES = (1, 4, 8)  # the group sizes a build takes (1: a single-GPU test)
assert KP * RG == BLOCKS and K_PART % 128 == 0 and NORM_COLS == 4 * WAVE


def fc_bucket(rows: int) -> int:
    """The smallest bucket ``S`` covering ``rows`` (``1 <= rows <= MAX_FC_ROWS``)."""
    for b in FC_BUCKETS:
        if rows <= b:
            return b
    raise ValueError(f"rows={rows} exceeds MAX_FC_ROWS={MAX_FC_ROWS}")


def _lds_bytes(tokens: int, ring: int) -> int:
    return WAVES * ring * UNIT_BYTES + RED_FLOATS * 4 + tokens * XPC * 2


def fc_ring(tokens: int) -> int:
    """The GEMV's ring depth (weight units a wave in flight): ``FC_RING`` where the LDS
    has room beside the rows' K part, else ``RING``."""
    return FC_RING if _lds_bytes(tokens, FC_RING) <= LDS_BYTES else RING


def dfc_lds_bytes(tokens: int) -> int:
    return _lds_bytes(tokens, fc_ring(tokens))


def dfc_scratch_layout(npes: int = 8) -> dict:
    """The scratch regions (tagged pairs): the K parts' partials, the S3 CTAs' sums of
    squares."""
    return pair_layout(
        [
            ("dfc_part", KP * MAX_TOKENS * (H // npes)),
            ("dfc_ss", NORM_CTAS * MAX_TOKENS),
        ],
        align=256,
    )


def dfc_sym_layout() -> dict:
    """The peer-symmetric region: ``dfc_out`` [2][MAX_TOKENS][H / 2] tagged bf16 pairs."""
    return pair_layout([("dfc_out", 2 * SLOT_PAIRS)], align=256)


def dfc_sym_bytes() -> int:
    return scratch_bytes(dfc_sym_layout())


class DFCBuild(msgspec.Struct, frozen=True):
    tokens: int  # the bucket S (``FC_BUCKETS``)
    npes: int = 8  # the TP group's ranks: each projects H / npes rows
    fault_site: int = 0
    fault_after: int = 0


def build_dfc(key: DFCBuild):
    """``@flyc.jit`` launcher of D-FC for ``1 <= rows <= key.tokens``. Arguments: ``x``
    bf16 [rows, K], ``w`` the rank's rows of ``fc.weight`` bf16 [H / npes, K]
    (contiguous), ``w_norm`` bf16 [H], ``out`` bf16 [rows, H], ``scratch``
    (``dfc_scratch_layout``), ``sym`` (this rank's peer buffer: ``dfc_sym_bytes`` then
    the guard's flags), ``peers`` (the ranks' peer bases, int64 [npes]), ``rows``,
    ``rank``, ``epoch`` (D-FC's own guard words)."""
    S, npes = key.tokens, key.npes
    assert S in FC_BUCKETS and npes in NPES
    assert dfc_lds_bytes(S) <= LDS_BYTES, (S, dfc_lds_bytes(S))
    n_local = H // npes
    tpc = n_local // RG // ROWS  # row tiles a CTA: 4 at TP 4
    assert tpc * ROWS * RG == n_local
    pairs_rg = n_local // RG // 2 * S  # a row group's (row pair, token) items
    assert pairs_rg % KP == 0
    pairs_cta = pairs_rg // KP
    ring = fc_ring(S)
    ring_words = WAVES * ring * UNIT_BYTES // 4  # (a class body reads no function local it binds)
    wk = gemv_wk(tpc, K_PART)
    assert ring <= -(-tpc // (WAVES // wk)) * (K_PART // wk // KC)  # a wave's units
    name = kernel_symbol("muse_spark_dfc", s=S, w=npes, f=key.fault_site)
    keyed = key_tuple(key, SOURCES)
    sl = dfc_scratch_layout(npes)
    sy = dfc_sym_layout()
    flags_offset = scratch_bytes(sy)
    fault_site, fault_after = key.fault_site or None, key.fault_after

    @fx.struct
    class Lds:
        ring: fx.Array[fx.Int32, ring_words, 16]  # the GEMV's weight rings
        red: fx.Array[fx.Float32, RED_FLOATS, 16]  # a K-split GEMV round's partials
        xs: fx.Array[fx.BFloat16, S * XPC, 16]  # the CTA's K part of the rows

    def launch_guard(epoch, sym, peers, rank):
        if npes > 1:
            return guard.Guard(epoch, own=sym, peers=peers, rank=rank, npes=npes, flags_offset=flags_offset, fault_site=fault_site, fault_after=fault_after)  # fmt: skip
        return guard.Guard(epoch, fault_site=fault_site, fault_after=fault_after)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dfc(
        x: Int64, w: Int64, w_norm: Int64, out: Int64, scratch: Int64, sym: Int64, peers: Int64,
        rows: Int32, rank: Int32, epoch: Int64,
    ):  # fmt: skip
        with guard.scope(launch_guard(epoch, sym, peers, rank)):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            # D-FC's step, read once (CTA 0 moves it on at the end); a plain load: an
            # earlier launch wrote it, and every CTA reads the one line (device-scope
            # loads of a hot line serialize, ~100 ns each)
            ep = uniform(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))
            mb = Mailbox(ep + 1, peer_gap=PEER_GAP, dev_gap=DEV_GAP)
            put, poll, put_bf = mb.put, mb.poll, mb.put_bf
            bid = fx.block_idx.x
            tid = fx.thread_idx.x
            lane = tid % WAVE
            wave = tid // WAVE
            part = sreg(scratch, sl["dfc_part"][0], "dfc_part")
            ss_reg = sreg(scratch, sl["dfc_ss"][0], "dfc_ss")

            # ---- S1: the row group's rows of the shard over the K part, every token
            kp = bid // RG
            rg = bid % RG
            xs = lds_addr(lds.xs.ptr)
            xg = fx.Int64(x)
            for q in range_constexpr(S * CHUNKS // THREADS):
                idx = tid + q * THREADS
                t = idx // CHUNKS
                ch = idx % CHUNKS
                src = fx.Int64(fx.min(t, rows - 1)) * K + fx.Int64(kp * K_PART + 8 * ch)
                async_copy16(xg + src * 2, xs + (t * XPC + 8 * ch) * 2)
            c = {"S": S, "tid": tid, "lane": lane, "wave": wave, "red": lds.red.ptr, "ring": lds.ring.ptr, "put_words": mb.put_words, "ring_depth": ring}  # fmt: skip
            # the weight ring's first units go out behind the x copies; async copies
            # complete in issue order, so the wait below is for the x copies only
            gemv_head(c, w, K, kp * K_PART, K_PART, rg * tpc, fx.Int32(tpc), tpc)
            wait_lds_dma(ring * COPIES if PRE else 0)
            gpu.barrier()

            def xb_of(tt, k):
                """Token 16 tt + l % 16 (to S - 1), K k + 16 (l / 16) .. + 16 of the part
                (LDS the async copies wrote: volatile loads)."""
                tok = fx.min(tt * TILE + lane % 16, S - 1)
                a = xs + (tok * XPC + k + 16 * (lane // 16)) * 2
                lo, hi = lds_load16(a), lds_load16(a + 16)
                return fx.Vector.from_elements(
                    [lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32
                ).bitcast(fx.BFloat16)

            def publish(row, tok, v):
                put(part, (kp * MAX_TOKENS + tok) * n_local + row, v)

            def rows_at(tok):
                return part, (kp * MAX_TOKENS + tok) * n_local

            gemv(
                c,
                w,
                K,
                kp * K_PART,
                K_PART,
                rg * tpc,
                fx.Int32(tpc),
                tpc,
                xb_of,
                publish,
                pre=True,
                rows_at=rows_at,
            )

            # ---- S2: the K parts' sums of a share of the row group's items -> every rank
            bases = peer_bases(peers, npes)
            out_off = sy["dfc_out"][0]
            own_out = preg(sym, out_off, "dfc_out")
            outs = [preg(b, out_off, "dfc_out") for b in bases]
            boxes = []  # the ranks in the order rank + 1, .., rank (this rank's last)
            for k_r in range_constexpr(npes):
                pe = (rank + 1 + k_r) % npes
                b = outs[npes - 1].value
                for p_i in range_constexpr(npes - 2, -1, -1):
                    b = (pe == p_i).select(outs[p_i].value, b)
                boxes.append(preg(b, 0, "dfc_out"))
            slot = ep & 1
            for p in range_constexpr(-(-pairs_cta // THREADS)):
                idx = tid + p * THREADS
                if idx < pairs_cta:
                    item = kp * pairs_cta + idx  # of the row group's
                    tok = item % S
                    row = rg * (tpc * ROWS) + 2 * (item // S)
                    got = poll([(part, (k * MAX_TOKENS + tok) * n_local + row, 2) for k in range(KP)])  # fmt: skip
                    v0 = got[0][0].bitcast(fx.Float32)
                    v1 = got[0][1].bitcast(fx.Float32)
                    for k in range_constexpr(1, KP):
                        v0 = v0 + got[k][0].bitcast(fx.Float32)
                        v1 = v1 + got[k][1].bitcast(fx.Float32)
                    at = slot * SLOT_ELEMS + tok * H + rank * n_local + row
                    for box in boxes:
                        put_bf(box, at, [v0, v1])

            # ---- S3: the gathered rows' norm, a wave a token, 128 columns a CTA
            if bid < NORM_CTAS:
                c0 = bid * NORM_COLS
                wn = [
                    bf2_f32(
                        fx.Int32(
                            bo.buffer_load(
                                rsrc(w_norm),
                                c0 // 2 + lane + WAVE * j,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        )
                    )  # fmt: skip
                    for j in range(2)
                ]
                r_out = rsrc(out)
                for p in range_constexpr(-(-S // WAVES)):
                    tk = wave + WAVES * p
                    if tk < S:
                        base = slot * SLOT_PAIRS + (tk * H + c0) // 2 + lane
                        got = poll([(own_out, base, 1), (own_out, base + WAVE, 1)])
                        xv = [bf2_f32(got[j][0]) for j in range(2)]
                        ss = xv[0][0] * xv[0][0] + xv[0][1] * xv[0][1]
                        ss = ss + xv[1][0] * xv[1][0] + xv[1][1] * xv[1][1]
                        ss = butterfly(ss, (1, 2, 4, 8, 16))
                        if lane == 0:
                            put(ss_reg, bid * MAX_TOKENS + tk, ss)
                        got_ss = poll([(ss_reg, lane * MAX_TOKENS + tk, 1), (ss_reg, (lane + WAVE) * MAX_TOKENS + tk, 1)])  # fmt: skip
                        tot = got_ss[0][0].bitcast(fx.Float32) + got_ss[1][0].bitcast(fx.Float32)  # fmt: skip
                        tot = butterfly(tot, (1, 2, 4, 8, 16))
                        rstd = hw_rsq(tot / float(H) + EPS)
                        if tk < rows:
                            for j in range_constexpr(2):
                                ow = bf16_pair(xv[j][0] * rstd * wn[j][0], xv[j][1] * rstd * wn[j][1])  # fmt: skip
                                bo.buffer_store(ow.bitcast(fx.Int32), r_out, (tk * H + c0) // 2 + lane + WAVE * j, cache_modifier=CM_DEV)  # fmt: skip
                # wave 0 of CTA 0 has polled every S3 CTA's token-0 sums, each after the
                # token's gathered columns, each after every S1 CTA's partials of it: every
                # CTA of the launch has read the epoch word
                if (bid == 0) & (tid == 0):
                    bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)

    @flyc.jit
    def launch(
        x: Int64, w: Int64, w_norm: Int64, out: Int64, scratch: Int64, sym: Int64, peers: Int64,
        rows: Int32, rank: Int32, epoch: Int64, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        dfc(x, w, w_norm, out, scratch, sym, peers, rows, rank, epoch).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
