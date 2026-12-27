# SPDX-License-Identifier: Apache-2.0
"""ATTNX rte: a sliding layer's attention at one request of 8 rows (c = 1) in VR's per-block form, run by the merged
layer's attention stage in place of ``attention.run_kattn``'s task loop and merge jobs (SGLANG_AMD_MONO_MUSE_ATTNX_RTE,
``device.ATTNX_RTE``; default 0; in LayerBuild's key and the kernel symbol as ``axr``).

What it computes: per absolute 32-key block s = f32(q . k) c, m = max(-1e30, max s), p = exp2(s - m) (P rounded to bf16
with the block's own max: VR's per-32-key-page max), l = sum p, O = bf16(p) . v; the combine M = max m, w = exp2(m - M)
where l > 0, attention = bf16(sum w O / sum w l); then md3's norm-gate bf16(x rsqrt(var + eps) sigmoid(g)) (one
rounding). The summation order is two-level: a CTA's blocks against its own row maxima M_c, then the row's eight CTAs
rescaled by exp2(M_c - max M_c) in eighth order (VR: a 64-key unit's two pages, then 33 units). Not bitwise to the task
loop (its chunked lazy rescale, 16-way fold and partition merge); judged by the fp64 judge (test/kernels
muse_fp64_judge.py, tpn 'layer judge').

Placement: 32 CTAs a KV head, CTA (row tile rt, key eighth q): the eighth's absolute 32-key blocks (<= 9) for the
tile's 16 rows, wave w block w. KV head h's CTAs are blocks of die h & 1 (die d owns KV heads d, d + 2): die.die_pos's
(die, rank counted up) from the hardware block id and the launch's dispatch rotation, member i = rank < MEMBERS / 2,
head d + 2 (i >> 5), CTA i & 31. Blocks 0 .. MEMBERS - 1 hold the members of both dies whatever the rotation (every 8
consecutive blocks hold 4 of each die). Other blocks have no attention work.

Exchange (one hand-off, die-local, fan-in 8; kas2 xch "tag", jpoll "wj"): the CTA of eighth q sends tile row v (v // 2
!= q) as a record of (value, launch tag) pairs, O[64] then (l, M_c), into the inbox of CTA (rt, v // 2), in the
attention's partial region (this path writes no partials). Every sender wave then polls one slot of its own CTA's inbox
and hands the words to the joiner waves through LDS; joiner wave v (v // 2 == q) combines its row's eight eighths in
eighth order.

Output (OG_ONCE with og_tag, the served form): the og row where o goes (``a["o"]``, device scope) and as tagged pairs
in K2's k2_og region (og dword d at pair d); each joiner CTA then raises the o flags of its rows' (row tile, row part)
units (hints with og_tag: K2 polls the pairs). K2 is unchanged.

With SGLANG_AMD_MONO_MUSE_ATTNX_OGS (``c["ogs"]``): the og words go only to ``a["o"]`` and to the layer's parity of the
sentinel region ``k1_ogs_s`` (no tagged pairs, no o flags); K2's o tasks poll them (``post_attn.stage_og_rows``).

Trace stamps (attn trace slots, crit_b2 names; the task loop's slots, not used by it on this path): 0 entry, 6 lengths
issued, 8 K / V and Q landed, 4 split done, 9 the waves' sums in LDS, 1 inbox in LDS, 19 join and og out, 2 end.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_raw
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    hw_exp2,
    hw_rsq,
    permlane_swap,
    rsrc,
    uniform,
    wmma_bf16,
)
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.common import sync as csync
from sgl_amd_mono.common.sync import _spin as sync_spin
from sgl_amd_mono.common.sync import MASK_OOB
from sgl_amd_mono.muse_spark.gfx1250.config import (
    HEAD_DIM,
    LOCAL_KV_HEADS,
    LOCAL_Q_HEADS,
    LOG2E,
    Q_K,
    RMS_EPS,
    WINDOW,
)
from sgl_amd_mono.muse_spark.gfx1250.device import (
    ATTNX_RIPF,
    ATTNX_RTE,
    FLAG_STRIDE,
    K2_OGR,
    OG_COPY_BYTES,
    OG_ONCE,
    acquire_loads,
    lds_dma_16,
    stamp,
    wait_lds_dma,
)
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_Q_PITCH as Q_PITCH
from sgl_amd_mono.muse_spark.gfx1250.layout import ATTN_RING_DEPTH as RING_DEPTH
from sgl_amd_mono.muse_spark.gfx1250.layout import GATE_TASKS, GQA, HEAD_TASKS, kvp_word
from sgl_amd_mono.muse_spark.gfx1250.die import die_pos
from sgl_amd_mono.muse_spark.gfx1250.stages import attention
from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import lds_barrier


QL = 8  # rows a request (one request)
ROWS = QL * GQA  # rows a KV head: 64
RT = ROWS // 16  # row tiles: 4
NQ = 8  # key eighths: the CTAs a row tile, a row's sources
LQ = NQ.bit_length() - 1  # log2 NQ
RPC = 16 // NQ  # tile rows a CTA joins: 2
LR = RPC.bit_length() - 1  # log2 RPC
GRP = RT * NQ  # CTAs a KV head: 32
LG = GRP.bit_length() - 1  # log2 GRP
MEMBERS = LOCAL_KV_HEADS * GRP  # member CTAs: blocks 0 .. MEMBERS - 1 (64 at TP8), MEMBERS / 2 a die
MAXB = 9  # blocks a CTA at most: a key eighth (nb <= 72 over 8 eighths)
NCW = WAVES  # compute waves: wave w takes block w
RED_N = min(NCW, MAXB)  # the waves that can hold sums (the others hold no block: their sums are zero)
KEYS = 32  # keys a block (one swa_block split)
PAGE_WORDS = 16 * HEAD_DIM // 4  # a 16-key fp8 page of one head in LDS: [dim chunk][key][16 B], 1 KB
V_SKEW = 16  # words between a block's two V pages beyond a page (attention.V_SKEW)
SLOT_WORDS = 4 * PAGE_WORDS + V_SKEW  # a block's K pages then V pages (= attention.SLOT_WORDS)
RECP = HEAD_DIM + 4  # pairs a record row: O[64], (l, M), 2 pad
NEG = -1.0e30
NO_MAX = -1.0e29

# the LDS, carved from the attention's K / V ring (``c["ring"]``, int32 words; the ring is idle on this path):
# K / V slots, Q rows (bf16), the row maxima, the wide join's inbox (WAVES slots of RECP fp32)
L_KV = 0
L_QS = L_KV + max(MAXB, WAVES) * SLOT_WORDS  # (every wave's sums go over its slot)
L_MX = L_QS + ROWS * Q_PITCH // 2
L_IN = L_MX + WAVES * 16
L_END = L_IN + WAVES * RECP
# the records: [h][rt][k (receiving quarter)][source quarter][RPC rows][RECP] (value, tag) pairs, in ``c["part"]``
REC_PAIRS = LOCAL_KV_HEADS * RT * NQ * NQ * RPC * RECP


def _layout_errors() -> list[str]:
    """The shapes the form is laid out for (TP4: 4 KV heads x 16 CTAs in blocks 0..63; TP8: 2 KV heads x 16 CTAs in
    blocks 0..31, a head a die; 16 waves of 32). Checked only when the knob asks for the path."""
    ok = {
        "TP8 (2 KV heads a rank: a head's 32 CTAs on one die, 64 member blocks)": LOCAL_KV_HEADS == 2,
        "16 waves of 32": WAVES == 16 and WAVE == 32 and THREADS == WAVES * WAVE,
        "a key quarter's blocks fit MAXB": (WINDOW + QL + 2 * KEYS - 1) // KEYS <= NQ * MAXB,
        "the sums fit a block's slot": SLOT_WORDS == 4 * 256 + 16 and 4 * WAVE * 8 + 16 <= SLOT_WORDS,
        "one block a wave": MAXB <= NCW,
        "LDS offsets 16 B aligned": L_QS % 4 == 0 and L_MX % 4 == 0 and L_IN % 4 == 0 and (Q_PITCH * 2) % 16 == 0,
        "LDS fits the K / V ring": L_END <= WAVES * RING_DEPTH * SLOT_WORDS,
    }
    return [k for k, v in ok.items() if not v]


def ax_on(c, o_flag) -> bool:
    """Whether this attention build runs the ATTNX path (trace time): the knob on a merged layer's sliding build at
    one request of 8 rows (q from the previous launch; under NEXTL F-d from the previous launch's K1, after the
    k1_done wait). Other widths, the attention-only launch (no o flags) and the full layers keep the task loop. A merged
    sliding build at 8 rows that is not the served form (OG_ONCE og_tag, fp8 NHD SWA pages, ...) or whose q comes from this
    launch (a mid cut) is refused, not served by the task loop silently."""
    if not ATTNX_RTE or c.get("KIND", "") != "sliding" or c["S"] != QL or c["QL"] != QL:
        return False
    if o_flag is None:
        return False
    # q from the previous launch, or (NEXTL F-d, ``nx_own``) from the previous launch's K1 still running: the k1_done
    # wait and device-scope q / g. A mid cut's next-layer attention (q from this launch) is not combined with rte
    nx_ = bool(c.get("nx_own", False))
    assert (c.get("q_dev", False), c.get("k1_wait") is not None) == (nx_, nx_), (
        "SGLANG_AMD_MONO_MUSE_ATTNX_RTE: q from this launch (a mid cut) is not combined with rte")
    lay = _layout_errors()
    assert not lay, f"SGLANG_AMD_MONO_MUSE_ATTNX_RTE: the form is not laid out for this setup: {lay}"
    ok = {
        "OG_ONCE": OG_ONCE,
        "og_tag": bool(c.get("OG_TAG", False)),
        # (a sliding build reads the SWA pool only: the full pool's head-major layout, ``kv_rows`` (hm), is not read
        # here, as run_kattn's SL builds ignore it; K1 writes a sliding layer's new keys by ``swa_rows``)
        "fp8 NHD SWA pages": not c.get("kv5d", False) and not c.get("swa_rows", 0),
        "not RG2": c.get("RG", 0) != 2,
        "no K2 partial merge": not c.get("PART_K2", False),
        "default ring depth": (c.get("RD", 0) or RING_DEPTH) == RING_DEPTH,
        "q from K1 (no HC / QH / HG partial reads)": c.get("k1part") is None,
        "no plan launch": not c.get("plan_in", False),
    }
    bad = [k for k, v in ok.items() if not v]
    assert not bad, f"SGLANG_AMD_MONO_MUSE_ATTNX_RTE: the path needs {bad}"
    return True


def run_attn(c, o_flag=None):
    """The merged layer's attention stage (trace time): the ATTNX path where ``ax_on`` holds, else
    ``attention.run_kattn`` exactly as before (knob off: the same IR)."""
    if ax_on(c, o_flag):
        run_ax(c, o_flag)
    else:
        attention.run_kattn(c, o_flag=o_flag)


def _put_og_sent(c, ogs, i, word):
    """(ATTNX_OGS) og word ``i`` into the sentinel region ``ogs`` = (region, parity base word) (plain Python, outside
    the traced body: the mailbox is not a traced value)."""
    c["put"].__self__.put_sent_words(ogs[0], ogs[1] + i, [word])


def _tree_max(v):
    """fx.max over a list as a balanced tree (plain Python, outside the traced body: no loop is traced)."""
    if len(v) == 1:
        return v[0]
    h = len(v) // 2
    return fx.max(_tree_max(v[:h]), _tree_max(v[h:]))


def _pair_max(v):
    """The max over the two lanes sharing a row (l16, l16 + 16)."""
    x, y = permlane_swap(16, v.bitcast(fx.Int32), v.bitcast(fx.Int32))
    return fx.max(x.bitcast(fx.Float32), y.bitcast(fx.Float32))


def _pair_sum(v):
    x, y = permlane_swap(16, v.bitcast(fx.Int32), v.bitcast(fx.Int32))
    return x.bitcast(fx.Float32) + y.bitcast(fx.Float32)


@flyc.jit
def run_ax(c, o_flag):
    """The ATTNX path on this CTA (``ax_on`` held at trace time)."""
    from sgl_amd_mono.muse_spark.gfx1250.stages.attention import fp8_words_to_bf16_pk8 as up8
    from sgl_amd_mono.muse_spark.gfx1250.stages.attention import tr8_offset, tree_max, tree_sum

    a = c["args"]
    tid = c["tid"]
    lane = tid % WAVE
    wave = uniform(tid // WAVE)
    l16 = lane % 16
    g2 = lane // 16
    tag = c["put"].__self__.tag  # the launch's mailbox tag
    put, put_words, og_reg = c["put"], c["put_words"], c["og"]
    ogs = c.get("ogs")  # (ATTNX_OGS) (sentinel region, this layer's parity base word) or None
    if const_expr(K2_OGR > 1):
        # (device.K2_OGR) the og pairs into every copy of ``k2_og``, as ``attention.run_kattn``'s (one resource, the
        # copy as the store's scalar offset); put_words takes only og pairs here
        og_mb = put_words.__self__

        def put_words(a, i, words):
            og_mb.put_words_rep(a, i, words, K2_OGR, OG_COPY_BYTES)
    MQ = c.get("MSPLIT", 1)
    OREP = c.get("OREP", 1)
    assert MQ in (1, 2, 4) and OREP in (1, 2, 4, 8, 16, 32), (MQ, OREP)
    RQ = 16 // MQ  # rows an o flag's part
    N_L2 = LOCAL_KV_HEADS * RT * MQ  # o flags K2 polls a copy
    V8B = fx.Vector.make_type(8, fx.BFloat16)
    V4I = fx.Vector.make_type(4, fx.Int32)
    V2I = fx.Vector.make_type(2, fx.Int32)
    V2F = fx.Vector.make_type(2, fx.Float32)
    ring = c["ring"]
    kv = ring + L_KV
    qs = fx.recast_iter(fx.BFloat16, ring + L_QS)
    mxl = fx.recast_iter(fx.Float32, ring + L_MX)
    inbox = fx.recast_iter(fx.Float32, ring + L_IN)
    K1W = c.get("k1_wait")  # (NEXTL F-d) this layer's k1_done wait (``ax_on``: only with nx_own), else None
    # (NEXTL QP bit 1, NEXTL's hunk, ATTNX reviews) Q from the q head tasks' tagged pairs (``c["qp"]``) and the wait on
    # only the k / v head and gate flags (``c["k1_done"]`` from LOCAL_Q_HEADS), one batch: as attention.run_kattn's
    QP = bool(c.get("qp_on", False))
    assert not QP or K1W is not None, "NEXTL QP: an F-d consumer (k1_wait) only"
    # (NEXTL KVP, QP bit 4) the step's new keys' K / V words from the tagged pairs (``c["kvp"]``): every block's copies
    # before the wait, the gate flags only, and the wave whose block holds a new key overwrites its LDS words
    # (attention.run_kattn's)
    KVP = bool(c.get("kvp_on", False))
    assert not KVP or QP, "NEXTL KVP: with QP bit 1"
    # (NEXTL QP bit 1) the wait's flags: the k / v head and gate tasks' (20), or (KVP) the gate tasks' (16)
    QP_F0 = HEAD_TASKS if KVP else LOCAL_Q_HEADS
    QP_NF = HEAD_TASKS + GATE_TASKS - QP_F0
    # (NEXTL QP bit 8) ``c["k1_probe"]``: the 36 flags' first poll round (lane i: flag i), issued after the page ids and
    # before the copies; ``K1W(words)`` checks it (attention.run_kattn's)
    K1P = c.get("k1_probe")
    assert K1P is None or (K1W is not None and not QP), "k1_probe: an F-d consumer without QP bit 1"
    Q_CM = CM_DEV if c.get("q_dev", False) else 0  # q / g from the previous launch's K1 still running: device scope

    stamp(c, 0)  # (trace) the attention's entry
    die_, rk_ = die_pos()  # (this block's die, its rank on the die counted up: hardware id + dispatch rotation)
    die = uniform(die_)
    mi = uniform(rk_)  # the member index on its die (a member below MEMBERS / 2)
    if mi < MEMBERS // 2:
        if const_expr(ATTNX_RIPF > 0):
            if wave == 0:  # (ATTNX_RIPF) the stage's code from here, in flight while the entry's loads and waits run
                csync.ipf_window(ATTNX_RIPF)
        h = uniform(die + 2 * (mi >> LG))
        jj = uniform(mi & (GRP - 1))
        q_row = tid // (HEAD_DIM // 8)
        q_d0 = (tid % (HEAD_DIM // 8)) * 8
        q_el = (q_row // GQA) * Q_K + (h * GQA + q_row % GQA) * HEAD_DIM + q_d0
        r_rec = rsrc(c["part"].value, REC_PAIRS * 8)
        r_pt = rsrc(a["page_table"], a["table_bytes"])
        k_base, v_base = fx.Int64(a["k_cache"]), fx.Int64(a["v_cache"])
        qk_scale = a["scale_bits"].bitcast(fx.Float32) * fx.Float32(LOG2E)

        # the request: ctx keys before the step's 8 rows (row t is key ctx + t); the blocks are the absolute
        # 32-key blocks from the first window's block to the last key (``attention.chunk_range``'s window)
        keys = uniform(
            fx.Int32(bo.buffer_load(rsrc(a["seq_lens"]), 0, vec_width=1, dtype=T.i32)) + a["extra"]
        )
        stamp(c, 6)  # (trace) the request length issued
        ctx = keys - QL
        lo = fx.max(ctx - (WINDOW - 1), fx.Int32(0))
        base = lo & fx.Int32(-KEYS)
        nb = (keys - base + (KEYS - 1)) >> 5
        # this CTA's row tile and key quarter; its blocks as kas2's ebal deals them (the extras on quarters 1 ..)
        rt_s = jj >> LQ
        q_s = jj & (NQ - 1)
        per = nb >> LQ
        ext = nb & (NQ - 1)
        xs = (q_s >= 1) & (q_s <= ext)
        xo = fx.min(fx.max(q_s - 1, fx.Int32(0)), ext)
        nsp = uniform(per + xs.select(fx.Int32(1), fx.Int32(0)))
        f0 = uniform(q_s * per + xo)

        # ---- entry: this CTA's blocks' K / V pages into LDS (wave w copies block w), its head's 64 q rows, the
        # joiner waves' gate words. (NEXTL F-d, k1_wait) the previous launch's K1 may still be writing this step's q,
        # g and new keys: the blocks that end before the step's first new key (ctx) are copied first, then the CTA
        # waits for the 36 k1_done flags, then the other blocks, Q and g (device scope)
        def kv_copy(pgs=None):
            # ``pgs`` (NEXTL QP bits 1 / 8): the wave's 2 page ids, loaded ahead of the first poll round
            slt_s = kv + wave * SLOT_WORDS
            k0_s = base + (f0 + wave) * KEYS
            for kt in range_constexpr(2):
                if const_expr(pgs is None):
                    pg_s = uniform(fx.Int32(bo.buffer_load(r_pt, (k0_s >> 4) + kt, vec_width=1, dtype=T.i32)))
                else:
                    pg_s = uniform(pgs[kt])
                rw0_s = fx.Int64(pg_s) * (16 * LOCAL_KV_HEADS * HEAD_DIM)
                for jd in range_constexpr(2):
                    bk_s = jd * WAVE + lane
                    vo_s = (bk_s % 16) * (LOCAL_KV_HEADS * HEAD_DIM) + h * HEAD_DIM + (bk_s // 16) * 16
                    lds_dma_16(k_base + rw0_s, slt_s + (kt * PAGE_WORDS + jd * WAVE * 4), vo_s)
                    lds_dma_16(v_base + rw0_s, slt_s + ((2 + kt) * PAGE_WORDS + kt * V_SKEW + jd * WAVE * 4), vo_s)

        if const_expr(K1W is None):
            if wave < nsp:
                kv_copy()
        else:
            old_s = base + (f0 + wave + 1) * KEYS <= ctx  # wave's block ends before the new keys
            pgs = None
            if const_expr(QP or K1P is not None):
                # (NEXTL QP bits 1 / 8) the wave's page ids (a wave past its blocks: past the table, no traffic), then
                # the wait's first poll round, then the copies: loadcnt completes in order, so a round issued before
                # the page ids would hold their wait (and the copies) back by its round trip; a round issued after
                # the copies queues behind them (gfx1250)
                k0_w = base + (f0 + wave) * KEYS
                pgs = [
                    fx.Int32(
                        bo.buffer_load(
                            r_pt, (wave < nsp).select((k0_w >> 4) + kt, fx.Int32(MASK_OOB // 4)), vec_width=1, dtype=T.i32
                        )
                    )
                    for kt in range(2)
                ]
                rocdl.sched_barrier(0)
                if const_expr(QP):
                    # this thread's Q slice (2 b128 specs of 2 pairs, a uniform base) and, lane i < 20, the k / v
                    # head or gate flag LOCAL_Q_HEADS + i (the other lanes read past the buffer)
                    qp_specs = [(c["qp"], q_el // 2, 2), (c["qp"], q_el // 2 + 2, 2)]
                    qp_first = c["poll"].__self__.poll_issue_masked(qp_specs)
                    qf_first = c["poll"].__self__.poll_issue_lane(
                        c["k1_done"], (QP_F0 + tid) * FLAG_STRIDE, tid < QP_NF
                    )
                    if const_expr(KVP):
                        # (KVP) lane l: new key ctx + l // 4, dims 16 (l % 4) .. + 15 of its K and V (2 b128 specs of
                        # 2 pairs each), where that key is in this wave's block
                        assert WAVE == 4 * QL, QL
                        kv_t, kv_g = lane // 4, lane % 4
                        kv_key = ctx + kv_t
                        kv_in = (wave < nsp) & (kv_key >= k0_w) & (kv_key < k0_w + KEYS)
                        kv_w0 = kvp_word(h, 0, kv_t, 16 * kv_g)
                        kv_w1 = kvp_word(h, 1, kv_t, 16 * kv_g)
                        kvp_specs = [(c["kvp"], kv_w0, 2), (c["kvp"], kv_w0 + 2, 2), (c["kvp"], kv_w1, 2), (c["kvp"], kv_w1 + 2, 2)]
                        kvp_first = c["poll"].__self__.poll_issue_lanes(kvp_specs, kv_in)
                else:
                    pf_first = K1P(None)
                rocdl.sched_barrier(0)
            if const_expr(KVP):
                if wave < nsp:
                    kv_copy(pgs)  # (KVP) a new key's stale words are overwritten from the pairs below
            else:
                if (wave < nsp) & old_s:
                    kv_copy(pgs)
            if const_expr(QP):
                # (NEXTL QP bit 1) the rest of the poll (re-polls only the stale specs): Q into qs, the 20 flags, then
                # the barrier and the acquire (new keys, g)
                qp_got = c["poll"].__self__.poll_wait_masked(qp_specs, qp_first)
                fx.ptr_store(
                    fx.Vector.from_elements(qp_got[0] + qp_got[1], fx.Int32).bitcast(fx.BFloat16),
                    qs + (q_row * Q_PITCH + q_d0),
                )
                if tid < QP_NF:
                    c["poll"].__self__.poll_wait_masked(
                        [(c["k1_done"], (QP_F0 + tid) * FLAG_STRIDE, 1)], qf_first
                    )
                lds_barrier()
                acquire_loads()
            elif const_expr(K1P is not None):
                K1W(pf_first)  # (NEXTL QP bit 8) the round issued before the copies; re-polls only stale flags
            else:
                K1W()  # (every thread of the CTA: the flags' poll, a barrier, the acquire)
            if const_expr(not KVP):
                if (wave < nsp) & ~old_s:
                    kv_copy(pgs)
        if const_expr(not QP):
            qv = fx.Vector(bo.buffer_load(rsrc(a["q"]), q_el // 2, vec_width=4, dtype=T.i32, cache_modifier=Q_CM))
            fx.ptr_store(qv.bitcast(fx.BFloat16), qs + (q_row * Q_PITCH + q_d0))
        # the joiner waves' gate words (wave v joins tile row v where v // 4 is this CTA's quarter; lane l dims 2 l,
        # 2 l + 1) and bf16(sigmoid(g)) of them, off the join's chain
        jrow = rt_s * 16 + wave
        g_at = ((jrow // GQA) * Q_K + (h * GQA + jrow % GQA) * HEAD_DIM + 2 * lane) // 2
        sgh0 = fx.Float32(0.0)
        sgh1 = fx.Float32(0.0)
        if (wave >> LR) == q_s:
            g_w = fx.Int32(bo.buffer_load(rsrc(a["g"]), g_at, vec_width=1, dtype=T.i32, cache_modifier=Q_CM))
            gh0, gh1 = bf2_f32(g_w)
            sgh0 = (fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(gh0 * fx.Float32(-LOG2E))))
            sgh1 = (fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(gh1 * fx.Float32(-LOG2E))))
        wait_lds_dma(0)
        if const_expr(KVP):
            # (KVP) this lane's new key's K / V words (16 B of each: the [dim chunk][key][16 B] place, as the copies
            # land them) over the copies' (possibly stale) bytes, before the barrier that hands the blocks to every wave
            if kv_in:
                kv_w = c["poll"].__self__.poll_wait_masked(kvp_specs, kvp_first)
                kv_q = kv_key - k0_w
                kv_kt, kv_off = kv_q // 16, (kv_g * 16 + kv_q % 16) * 4
                fx.ptr_store(
                    fx.Vector.from_elements(kv_w[0] + kv_w[1], fx.Int32),
                    kv + (wave * SLOT_WORDS + kv_kt * PAGE_WORDS + kv_off),
                )
                fx.ptr_store(
                    fx.Vector.from_elements(kv_w[2] + kv_w[3], fx.Int32),
                    kv + (wave * SLOT_WORDS + (2 + kv_kt) * PAGE_WORDS + kv_kt * V_SKEW + kv_off),
                )
        rocdl.s_wait_loadcnt(0)
        lds_barrier()
        stamp(c, 8)  # (trace) K / V, Q and the gate words landed

        # ---- the split: compute wave w takes blocks w and w + 16 of this CTA's quarter for tile rt_s's 16 rows:
        # their QK WMMAs, then each one's mask and softmax (P rounded with the block's own max) and its PV (the 8 V
        # loads issued together, ahead of the maxima barrier), the CTA's row maxima M_c through LDS, then
        # A = sum_b w_b o_b, wl = sum_b w_b l_b with w_b = exp2(m_b - M_c) where l_b > 0
        qpos_s = ctx + (2 * rt_s + l16 // 8)
        trw_s = tr8_offset(lane) // 4
        bl_s = [wave, wave + NCW]
        lv_s = [bl_s[0] < nsp, bl_s[1] < nsp]
        sl_s = [kv + fx.min(bl_s[i], fx.Int32(MAXB - 1)) * SLOT_WORDS for i in range(2)]
        ky_s = [base + (f0 + bl_s[i]) * KEYS for i in range(2)]
        mt_s = [fx.Float32(NEG), fx.Float32(NEG)]
        lt_s = [fx.Float32(0.0), fx.Float32(0.0)]
        CJ3 = [(j // 8) * 16 + j % 8 for j in range(16)]  # a lane's key offsets in its block, less 8 g2
        os_d = [fx.Vector(llvm.mlir_undef(T.vec(8, T.f32))) for _ in range(8)]  # block i's dims tile dt at 4 i + dt

        def q_op3(step):
            p0 = qs + ((rt_s * 16 + l16) * Q_PITCH + 32 * step + 16 * g2)
            lo_ = fx.Vector(fx.ptr_load(p0, result_type=V8B))
            hi_ = fx.Vector(fx.ptr_load(p0 + 8, result_type=V8B))
            return lo_.shuffle(hi_, list(range(16)))

        def pv_os3(i, pb_):
            # block i's P V: its 8 V operand loads issued together, then its 4 WMMAs (dims tile dt). P (pb_) comes
            # in as an argument: inside the traced ifs it is the if body's own value
            raw_ = [
                fx.Vector(rocdl_raw.ds_load_tr8_b64(
                    T.vec(2, T.i32), (sl_s[i] + ((2 + pgi) * PAGE_WORDS + pgi * V_SKEW + dt * 64) + trw_s).llvm_ptr))
                for dt in range(4) for pgi in range(2)
            ]  # fmt: skip
            return [
                wmma_bf16(pb_, up8([raw_[2 * dt][0], raw_[2 * dt][1], raw_[2 * dt + 1][0], raw_[2 * dt + 1][1]]),
                          fx.Vector.filled(8, 0.0, fx.Float32))
                for dt in range(4)
            ]  # fmt: skip

        def c_rows(w_):
            # w_ of row l16 (the same in both lane halves) into the C layout: element e of lane l is row e + 8 (l / 16)'s.
            # Row 1 (lanes 16..31) rotated by 8 (row_ror:8), then lane e of each row shared (row_share:e)
            wb_ = w_.bitcast(fx.Int32)
            x_ = fx.Int32(update_dpp_i32(wb_, wb_, 0x128, 0x2, 0xF, False))
            return [fx.Int32(update_dpp_i32(x_, x_, 0x150 + e, 0xF, 0xF, False)).bitcast(fx.Float32) for e in range(8)]

        def split(i, sts_s):
            # block i's mask, softmax and PV (its QK in sts_s)
            vl_s = [fx.Float32(sts_s[2 * i + j // 8][j % 8]) * qk_scale for j in range(16)]
            # key_of(j) = CJ3[j] + 8 g2: key <= row iff CJ3[j] <= dq; row - key < WINDOW iff CJ3[j] > dq - WINDOW. Each
            # bound's mask only on a block that can cross it (WINDOW > KEYS + QL: at most one of the two)
            dq_s = qpos_s - ky_s[i] - 8 * g2
            if ky_s[i] + (KEYS - 1) > ctx:
                for j in range_constexpr(16):
                    vl_s[j] = (dq_s >= CJ3[j]).select(vl_s[j], fx.Float32(NEG))
            if (ctx + (QL - 1) - ky_s[i]) >= WINDOW:
                dw_s = dq_s - WINDOW
                for j in range_constexpr(16):
                    vl_s[j] = (dw_s < CJ3[j]).select(vl_s[j], fx.Float32(NEG))
            m1_s = _pair_max(tree_max(vl_s))
            mg_s = (m1_s > fx.Float32(NO_MAX)).select(m1_s, fx.Float32(0.0))
            pv_s = fx.Vector.from_elements([hw_exp2(vl_s[j] - mg_s) for j in range(16)], fx.Float32)
            pb_s = pv_s.to(fx.BFloat16)
            return m1_s, _pair_sum(tree_sum(pv_s, 16)), pv_os3(i, pb_s)

        def qk(n_, qa_):
            sts_s = []
            for i in range_constexpr(n_):
                kb_s = []
                for kt in range_constexpr(2):
                    for step in range_constexpr(2):
                        w_s = fx.Vector(
                            fx.ptr_load(sl_s[i] + kt * PAGE_WORDS + ((2 * step + g2) * 256 + l16 * 16) // 4, result_type=V4I)
                        )
                        kb_s.append(up8([w_s[e] for e in range(4)]))
                for kt in range_constexpr(2):
                    st_s = fx.Vector.filled(8, 0.0, fx.Float32)
                    for step in range_constexpr(2):
                        st_s = wmma_bf16(kb_s[kt * 2 + step], qa_[step], st_s)
                    sts_s.append(st_s)
            return sts_s

        if lv_s[0]:
            qa_s = [q_op3(0), q_op3(1)]
            sts_s = qk(1, qa_s)
            m1_s, l1_s, pv3_ = split(0, sts_s)
            mt_s[0] = m1_s
            lt_s[0] = l1_s
            for dt in range_constexpr(4):
                os_d[dt] = pv3_[dt]
        mx_s = fx.max(mt_s[0], mt_s[1])
        if g2 == 0:
            fx.ptr_store(mx_s, mxl + (wave * 16 + l16))
        stamp(c, 4)  # (trace) wave 0's split done
        lds_barrier()  # the CTA's row maxima
        mc_s = fx.ptr_load(mxl + l16)
        for w_ in range_constexpr(1, RED_N):
            mc_s = fx.max(mc_s, fx.ptr_load(mxl + (w_ * 16 + l16)))
        ac_s = [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range(4)]
        lw_s = fx.Float32(0.0)

        def weigh(n_, mt_, lt_, os_, mc_):
            # A = sum_b w_b o_b, wl = sum_b w_b l_b in block order (everything as arguments: a closure would read
            # the values from before the traced ifs)
            ac_ = []
            lw_ = None
            for i in range_constexpr(n_):
                wt_s = (lt_[i] > fx.Float32(0.0)).select(hw_exp2(mt_[i] - mc_), fx.Float32(0.0))
                wrv_s = fx.Vector.from_elements(c_rows(wt_s), fx.Float32)
                for dt in range_constexpr(4):
                    if const_expr(i == 0):
                        ac_.append(os_[4 * i + dt] * wrv_s)
                    else:
                        ac_[dt] = ac_[dt] + os_[4 * i + dt] * wrv_s
                lw_ = (wt_s * lt_[i]) if i == 0 else (lw_ + wt_s * lt_[i])
            return ac_, lw_

        if lv_s[0]:
            ac1_, lw1_ = weigh(1, mt_s, lt_s, os_d, mc_s)
            for dt in range_constexpr(4):
                ac_s[dt] = ac1_[dt]
            lw_s = lw1_
        # the sums row-major with the row halves' dims tiles swapped, over the wave's first block's slot: (row r,
        # dim d) at r 64 + (d ^ 16 (r // 8)) and wl at 1024 + r (a store's two lane halves hit disjoint 16-bank
        # groups and a row's reader takes 64 consecutive words)
        g16_s = 16 * g2
        sw_s = wave * SLOT_WORDS + 512 * g2 + l16
        sb_s = [kv + (sw_s + g16_s), kv + (sw_s - g16_s)]
        for dt in range_constexpr(4):
            for e in range_constexpr(8):
                fx.ptr_store(fx.Float32(ac_s[dt][e]).bitcast(fx.Int32), sb_s[dt % 2] + (64 * e + 16 * dt))
        if g2 == 0:
            fx.ptr_store(lw_s.bitcast(fx.Int32), kv + (wave * SLOT_WORDS + 4 * WAVE * 8 + l16))
        lds_barrier()  # the waves' sums
        stamp(c, 9)  # (trace) the waves' sums in LDS
        # wave v = tile row v; lane l: dims 2 l, 2 l + 1; summed in wave order
        ad_s = wave * 64 + ((2 * lane) ^ (16 * (wave // 8)))

        def kv2(at_):
            v_ = fx.Vector(fx.ptr_load(kv + at_, result_type=V2I))
            return fx.Int32(v_[0]).bitcast(fx.Float32), fx.Int32(v_[1]).bitcast(fx.Float32)

        def kvf(at_):
            return fx.Int32(fx.ptr_load(kv + at_)).bitcast(fx.Float32)

        r0_s, r1_s = kv2(ad_s)
        ll_s = kvf(4 * WAVE * 8 + wave)
        mv_s = fx.ptr_load(mxl + wave)
        for w_ in range_constexpr(1, RED_N):
            a0_s, a1_s = kv2(w_ * SLOT_WORDS + ad_s)
            r0_s = r0_s + a0_s
            r1_s = r1_s + a1_s
            ll_s = ll_s + kvf(w_ * SLOT_WORDS + 4 * WAVE * 8 + wave)
            mv_s = fx.max(mv_s, fx.ptr_load(mxl + (w_ * 16 + wave)))
        kq_s = wave >> LR
        rr_s = wave & (RPC - 1)
        # the inbox of CTA (rt_s, k): [h][rt][k][source quarter][RPC rows][RECP] pairs
        to_s = (((h * RT + rt_s) * NQ + kq_s) * NQ + q_s) * RPC + rr_s
        if kq_s != q_s:
            # a sender wave: its row's record to the row's CTA, then one slot of this CTA's own inbox (source quarter
            # kq_s, row rr_s: slot `wave`), its O pair and its (l, M) as tagged b128s, into LDS for the joiner
            bo.buffer_store(
                fx.Vector.from_elements([r0_s.bitcast(fx.Int32), tag, r1_s.bitcast(fx.Int32), tag], fx.Int32),
                r_rec, 2 * (to_s * RECP + 2 * lane), cache_modifier=CM_DEV,
            )  # fmt: skip
            if lane == 0:
                bo.buffer_store(
                    fx.Vector.from_elements([ll_s.bitcast(fx.Int32), tag, mv_s.bitcast(fx.Int32), tag], fx.Int32),
                    r_rec, 2 * (to_s * RECP + HEAD_DIM), cache_modifier=CM_DEV,
                )  # fmt: skip
            fw_s = (((h * RT + rt_s) * NQ + q_s) * NQ + kq_s) * RPC + rr_s

            def wj_load():
                o_ = fx.Vector(bo.buffer_load(r_rec, 2 * (fw_s * RECP + 2 * lane), vec_width=4, dtype=T.i32,
                                              cache_modifier=CM_DEV))  # fmt: skip
                l_ = fx.Vector(bo.buffer_load(r_rec, 2 * (fw_s * RECP + HEAD_DIM), vec_width=4, dtype=T.i32,
                                              cache_modifier=CM_DEV))  # fmt: skip
                rocdl.sched_barrier(0)
                return fx.Vector.from_elements([fx.Int32(o_[e]) for e in range(4)] + [fx.Int32(l_[e]) for e in range(4)],
                                               fx.Int32)  # fmt: skip

            def wj_pending(v):
                return ((fx.Int32(v[1]) != tag) | (fx.Int32(v[3]) != tag) | (fx.Int32(v[5]) != tag)
                        | (fx.Int32(v[7]) != tag))  # fmt: skip

            wv_ = sync_spin(wj_load, wj_pending, gap=1)
            ib_ = inbox + wave * RECP
            fx.ptr_store(fx.Vector.from_elements([fx.Int32(wv_[0]).bitcast(fx.Float32), fx.Int32(wv_[2]).bitcast(fx.Float32)],
                                                 fx.Float32), ib_ + 2 * lane)  # fmt: skip
            if lane == 0:
                fx.ptr_store(fx.Vector.from_elements([fx.Int32(wv_[4]).bitcast(fx.Float32), fx.Int32(wv_[6]).bitcast(fx.Float32)],
                                                     fx.Float32), ib_ + HEAD_DIM)  # fmt: skip
        stamp(c, 1)  # (trace) the split and the records done (the task loop's "tasks done")
        lds_barrier()  # every inbox slot's words in LDS
        if kq_s == q_s:
            # a joiner wave: its row's NQ quarters in quarter order (quarter q_s: this wave's own sums), then the
            # norm-gate, the og row where o goes and as K2's tagged pairs
            row_s = rt_s * 16 + wave
            o0_s, o1_s, lk_s, mk_s = [], [], [], []
            for k in range_constexpr(NQ):
                sl_ = inbox + (k * RPC + rr_s) * RECP
                ov_ = fx.Vector(fx.ptr_load(sl_ + 2 * lane, result_type=V2F))
                lv_ = fx.Vector(fx.ptr_load(sl_ + HEAD_DIM, result_type=V2F))
                o0_s.append(fx.Float32(ov_[0]))
                o1_s.append(fx.Float32(ov_[1]))
                lk_s.append(fx.Float32(lv_[0]))
                mk_s.append(fx.Float32(lv_[1]))
            ow_s = [q_s == k for k in range(NQ)]
            f0s = [ow_s[k].select(r0_s, o0_s[k]) for k in range(NQ)]
            f1s = [ow_s[k].select(r1_s, o1_s[k]) for k in range(NQ)]
            fls = [ow_s[k].select(ll_s, lk_s[k]) for k in range(NQ)]
            fms = [ow_s[k].select(mv_s, mk_s[k]) for k in range(NQ)]
            mx2_s = _tree_max(fms)  # the max over the NQ sources (a balanced tree; NQ 4: rts's order)
            n0_s = fx.Float32(0.0)
            n1_s = fx.Float32(0.0)
            dn_s = fx.Float32(0.0)
            for k in range_constexpr(NQ):
                wk_ = (fls[k] > fx.Float32(0.0)).select(hw_exp2(fms[k] - mx2_s), fx.Float32(0.0))
                n0_s = n0_s + wk_ * f0s[k]
                n1_s = n1_s + wk_ * f1s[k]
                dn_s = dn_s + wk_ * fls[k]
            x0_s = bf16_round(n0_s / dn_s)  # attention = bf16(num / den)
            x1_s = bf16_round(n1_s / dn_s)
            oa_s = ((row_s // GQA) * Q_K + (h * GQA + row_s % GQA) * HEAD_DIM + 2 * lane) // 2
            # swa_block's norm-gate: the sum of squares over element bits 4..1 (lane bits 3..0), 0 (the lane's pair),
            # then 5 (lane bit 4); bf16(x rsqrt(var + eps)) x bf16(sigmoid(g))
            sq_s = butterfly(x0_s * x0_s, (8, 4, 2, 1)) + butterfly(x1_s * x1_s, (8, 4, 2, 1))
            sq_s = butterfly(sq_s, (16,))
            rs_s = hw_rsq(sq_s / float(HEAD_DIM) + RMS_EPS)
            wo_s = bf16_pair(x0_s * rs_s * sgh0, x1_s * rs_s * sgh1).bitcast(fx.Int32)  # md3's form: one rounding
            bo.buffer_store(wo_s, rsrc(a["o"]), oa_s, cache_modifier=CM_DEV)
            if const_expr(ogs is not None):
                # (ATTNX_OGS) the og word into this layer's parity of the sentinel region, nothing else: K2's o tasks
                # poll these words (no tagged pairs, no hint flags)
                _put_og_sent(c, ogs, oa_s, wo_s)
            else:
                put_words(og_reg, oa_s, [wo_s])
        if const_expr(ogs is None):
            # the o flags of this CTA's rows' (row tile, row part) unit, after every joiner wave's og pairs went out
            # (hints with og_tag: no release); the unit's other CTAs raise it too
            lds_barrier()
            f_at = ((h * RT + rt_s) * MQ + (q_s * RPC) // RQ) * FLAG_STRIDE
            if tid < OREP:
                put(o_flag, f_at + tid * (N_L2 * FLAG_STRIDE), fx.Int32(1))
        stamp(c, 19)  # (trace) the join done (the task loop's "merge job ends")
    if const_expr(ATTNX_RIPF > 0):
        if (mi >= MEMBERS // 2) & (wave == 0):
            # (ATTNX_RIPF) a CTA without attention work goes from the entry straight to its k1_done wait (F-d) and K2:
            # that code's window, from here
            csync.ipf_window(ATTNX_RIPF)
    if const_expr(K1W is not None):
        K1W_T = c.get("k1_wait_lazy") or K1W  # (NEXTL QP bit 2) a lazy poll: needed only before K2 / K3 / K1
        if mi >= MEMBERS // 2:
            K1W_T()  # (NEXTL F-d) a CTA without attention work: the k1_done wait before its K2 / K3 / K1 work
    stamp(c, 2)  # (trace) the attention's end, every CTA
