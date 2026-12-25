# SPDX-License-Identifier: Apache-2.0
"""The fabric collectives' kernels (``xfab.py``): all-reduce (one-shot, two-shot) and all-gather
over a fabric ``PeerBuffer``, every byte pushed into its reader's own memory.

Forms (the mono ``Mailbox`` ones): an all-reduce word travels as a sentinel word (``sync.sent_word``:
SENT, all ones, means "not here"; the reader re-arms it), an all-gather word as a tagged pair
(word, tag). Nothing is polled on a peer, no flag follows a payload, no acq_rel atomic, no
prefetch, no barrier across CTAs or ranks.

CTA b of a launch owns slot b of each region (``xfab.layout``) and counter b of its algorithm in
the control buffer (local memory): read once at the start, advanced by thread 0 at the end. CTA b
of every rank sees the same calls, so the counters agree without a sync, in eager and graph
replay alike. A slot has two copies, picked by the counter's parity: a peer's push into copy X
for call k + 2 needs this rank's data of call k + 1, which this CTA pushes after its reads and
re-arms of call k, and the re-arms are performed before that push: a launch end across launches, an
explicit store drain (s_wait_storecnt 0) between the steps of a looping launch (``sync``'s rule for
sentinel words: the reader's release before anything the pusher waits for).

Every wait runs under the guard (``guard.Guard``): a deadline from the first check, the peers'
error flags, and the stop of the launch on a failure.

Numerics: an all-reduce sums every rank's (coded) words in fp32 in rank order 0 .. W - 1 and
rounds once to bf16, so every rank's output has the same bits and does not depend on timing. An
all-gather copies.
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.ops import CM_DEV, CM_SYS, bf2_f32, bf16_pair, ld_i32, rsrc, sload64, uniform, wait_stores
from sgl_amd_mono.common.plan import kernel_sources, key_tuple
from sgl_amd_mono.common.sync import SENT, SENT_NAN, _spin_masked
from sgl_amd_mono.common.xfab_layout import (
    CTR_AG,
    CTR_BG,
    CTR_OS,
    CTR_TS,
    SLOT_W,
    TPB,
    layout,
)

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)
_PAST = 0x7FFFFFF0 // 4  # a word offset past every region (sync.MASK_OOB): a load reads zeros


def _code(w):
    """A word to push to a sentinel region: never SENT (SENT, a bf16 NaN pair, becomes SENT_NAN)."""
    return (w == fx.Int32(SENT)).select(fx.Int32(SENT_NAN), w)


def _ld(r, off, n, cm=0):
    """``n`` (2 or 4) words at word ``off`` of ``r``, a list of Int32 (out of bounds: zeros)."""
    v = fx.Vector(bo.buffer_load(r, off, vec_width=n, dtype=T.i32, cache_modifier=cm))
    return [v[e] for e in range(n)]


def _st(r, off, words, cm=0):
    """Words at word ``off`` of ``r``, one store (out of bounds: dropped)."""
    bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), r, off, cache_modifier=cm)


def _peer(peers, q):
    """Rank ``q``'s peer buffer base (a scalar load of the address table, formed at its use)."""
    return sload64(peers + fx.Int64(8 * q))


def _wait(r, offs, pend_of, done_of, gap=1):
    """The 4 words at each word offset of ``offs`` in this rank's region ``r`` (system-scope loads,
    ``_spin_masked``: re-polls load only the specs still pending, guarded), once no spec is pending.
    ``pend_of(k, words)`` / ``done_of(k, words)``: spec k still pending / arrived (complements). A dead
    spec's offset is past ``r`` (it reads zeros) and its tests report it arrived."""
    n = len(offs)

    def pending(v):
        bad = None
        for k in range_constexpr(n):
            b = pend_of(k, [v[4 * k + e] for e in range(4)])
            bad = b if bad is None else bad | b
        return bad

    def load(prev):
        ws, dones = [], []
        for k in range_constexpr(n):
            off = offs[k]
            if const_expr(prev is not None):
                done = done_of(k, [prev[4 * k + e] for e in range(4)])
                off = done.select(fx.Int32(_PAST), off)
                dones.append(done)
            ws.append(_ld(r, off, 4, CM_SYS))
        if const_expr(prev is not None):
            rocdl.sched_barrier(0)
        words = []
        for k in range_constexpr(n):
            for e in range_constexpr(4):
                if const_expr(prev is None):
                    words.append(ws[k][e])
                else:
                    words.append(dones[k].select(prev[4 * k + e], ws[k][e]))
        return fx.Vector.from_elements(words, fx.Int32)

    v = _spin_masked(load, pending, gap)
    return [[v[4 * k + e] for e in range(4)] for k in range(n)]


def _sent_pending(k, ws):
    s = fx.Int32(SENT)
    return (ws[0] == s) | (ws[1] == s) | (ws[2] == s) | (ws[3] == s)


def _sent_done(k, ws):
    s = fx.Int32(SENT)
    return (ws[0] != s) & (ws[1] != s) & (ws[2] != s) & (ws[3] != s)


def _sum_rank_order(words_of, W):
    """``words_of[q]`` (4 bf16 pair words a rank, q = 0 .. W - 1) summed in fp32 in rank order,
    rounded once to bf16: 4 pair words."""
    acc = None
    for q in range_constexpr(W):
        cur = [h for w in words_of[q] for h in bf2_f32(w)]
        acc = cur if acc is None else [a + b for a, b in zip(acc, cur)]
    return [bf16_pair(acc[2 * e], acc[2 * e + 1]).bitcast(fx.Int32) for e in range(4)]


def _tag_tests(lives, deads, tag):
    """``_wait``'s tests for tagged pairs [w0, tag, w1, tag]: a live spec is pending until both tags are
    ``tag``; a dead one (``deads[k]``, the complement of ``lives[k]``) never is."""

    def pend_of(k, ws):
        return lives[k] & ((ws[1] != tag) | (ws[3] != tag))

    def done_of(k, ws):
        return deads[k] | ((ws[1] == tag) & (ws[3] == tag))

    return pend_of, done_of


def _guard(ctl, own, peers, rank, W, lay, stop):
    return guard.Guard(ctl, own=own, peers=peers, rank=rank, npes=W, flags_offset=lay["flags"], stop=stop)


def _bump(ctl, word, value, tid):
    """Thread 0 (after the CTA's last read of its counter): counter := ``value``."""
    gpu.barrier()
    _bump_t0(ctl, word, value, tid)


@flyc.jit
def _bump_t0(ctl, word, value, tid):
    if tid == 0:
        bo.buffer_store(fx.Int32(value), rsrc(ctl), word)


_BUILDS: dict = {}


def build_oneshot(W: int, stop: bool):
    """All-reduce, one-shot: CTA b sums units [256 b, 256 b + 256) (16 B, 8 bf16 a thread) of every
    rank's input; grid = ceil(n16 / 256) <= ``G_OS``. Args: x, y, n16 (16 B units), peers (the
    address table), own (this rank's base), rank, ctl, grid."""
    keyed = key_tuple(locals(), SOURCES)
    key = ("os", W, stop)
    if key in _BUILDS:
        return _BUILDS[key]
    lay = layout(W)
    OFF, NB = lay["os"], lay["os_bytes"]
    DEAD = NB // 4

    @flyc.kernel(name=f"xfab_ar1_w{W}_s{int(stop)}", known_block_size=[TPB, 1, 1])
    def k(x: Int64, y: Int64, n16: Int32, peers: Int64, own: Int64, rank: Int32, ctl: Int64, grid: Int32):
        with guard.scope(_guard(ctl, own, peers, rank, W, lay, stop)):
            tid, bid = fx.thread_idx.x, fx.block_idx.x
            ctr = uniform(ld_i32(ctl, CTR_OS + bid, CM_DEV))
            copy = ctr & 1
            u = bid * TPB + tid
            live = u < n16
            nbytes = fx.Int64(n16) * 16
            mine = [_code(w) for w in _ld(rsrc(x, nbytes), u * 4, 4)]
            base = (bid * 2 + copy) * W
            at_mine = (base + rank) * SLOT_W + tid * 4
            for q in range_constexpr(W):
                to_q = (fx.Int32(q) != rank) & live
                _st(rsrc(_peer(peers, q) + fx.Int64(OFF), NB), to_q.select(at_mine, fx.Int32(DEAD)), mine, CM_SYS)
            r_own = rsrc(own + fx.Int64(OFF), NB)
            offs = [
                ((fx.Int32(q) != rank) & live).select((base + q) * SLOT_W + tid * 4, fx.Int32(DEAD))
                for q in range(W)
            ]
            got = _wait(r_own, offs, _sent_pending, _sent_done)
            words_of = [
                [(fx.Int32(q) == rank).select(mine[e], got[q][e]) for e in range(4)] for q in range(W)
            ]
            # coded as the two-shot's, so either path gives the same bits for the same inputs
            _st(rsrc(y, nbytes), u * 4, [_code(w) for w in _sum_rank_order(words_of, W)])
            for q in range_constexpr(W):
                _st(r_own, offs[q], [fx.Int32(SENT)] * 4, CM_SYS)
            _bump(ctl, CTR_OS + bid, ctr + 1, tid)

    @flyc.jit
    def launch(
        x: Int64, y: Int64, n16: Int32, peers: Int64, own: Int64, rank: Int32, ctl: Int64, grid: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        k(x, y, n16, peers, own, rank, ctl, grid).launch(grid=(grid,), block=(TPB,), stream=stream)

    _BUILDS[key] = launch
    return launch


def build_twoshot(W: int, stop: bool, mode: str = "ar"):
    """Two-shot over the ``ts`` region (sentinel words, bf16 sums), CTA b runs chunks b, b + grid, ...;
    a chunk has W shards of 256 units (16 B, 8 bf16), shard j owned by rank j.

    - "ar" (all-reduce): x, y [n16 units], chunk c's shard j = units c W 256 + j 256 + [0, 256).
      Shard j of every rank goes to rank j (RS phase), rank j sums it in rank order and pushes the
      bf16 result to every rank (AG phase). grid = min(G_TS, ceil(n16 / (W 256))).
    - "rs" (reduce-scatter, SGLang's reduce_scatter_tensor): x [W n16 units] (rank j's block = units
      j n16 ..), y [n16 units] = the sum of every rank's block ``rank``. The RS phase only; chunk c's
      shard j = units j n16 + c 256 + [0, 256). grid = min(G_TS, ceil(n16 / 256)).

    The modes share the region and the counters (each step re-arms what it read)."""
    keyed = key_tuple(locals(), SOURCES)
    key = ("ts", W, stop, mode)
    if key in _BUILDS:
        return _BUILDS[key]
    assert mode in ("ar", "rs"), mode
    AR = mode == "ar"
    lay = layout(W)
    OFF, NB = lay["ts"], lay["ts_bytes"]
    DEAD = NB // 4
    CH = W * TPB if AR else TPB  # units of a rank's chunk ("ar": the whole chunk)
    XB = 1 if AR else W  # input bytes / output bytes

    def at(bid, copy, phase, src, tid):
        return (((bid * 2 + copy) * 2 + phase) * W + src) * SLOT_W + tid * 4

    @flyc.kernel(name=f"xfab_{mode}2_w{W}_s{int(stop)}", known_block_size=[TPB, 1, 1])
    def k(x: Int64, y: Int64, n16: Int32, peers: Int64, own: Int64, rank: Int32, ctl: Int64, grid: Int32):
        with guard.scope(_guard(ctl, own, peers, rank, W, lay, stop)):
            tid, bid = fx.thread_idx.x, fx.block_idx.x
            ctr = uniform(ld_i32(ctl, CTR_TS + bid, CM_DEV))
            nch = (n16 + (CH - 1)) // CH
            steps = (nch - bid + grid - 1) // grid
            ybytes = fx.Int64(n16) * 16
            xbytes = ybytes * XB
            for s in range(steps):
                c = bid + s * grid
                cp = (ctr + s) & 1
                if const_expr(AR):
                    units = [c * CH + q * TPB + tid for q in range(W)]
                    lives = [units[q] < n16 for q in range(W)]
                else:
                    o = c * TPB + tid
                    units = [n16 * q + o for q in range(W)]
                    lives = [o < n16 for q in range(W)]
                r_x = rsrc(x, xbytes)
                coded = [[_code(w) for w in _ld(r_x, units[q] * 4, 4)] for q in range(W)]
                live_r = lives[0]
                own_w = coded[0]
                for q in range_constexpr(1, W):
                    is_q = fx.Int32(q) == rank
                    own_w = [is_q.select(coded[q][e], own_w[e]) for e in range(4)]
                    live_r = is_q.select(lives[q], live_r)
                # RS: my shard q -> rank q
                rs_mine = at(bid, cp, 0, rank, tid)
                for q in range_constexpr(W):
                    to_q = (fx.Int32(q) != rank) & lives[q]
                    _st(
                        rsrc(_peer(peers, q) + fx.Int64(OFF), NB),
                        to_q.select(rs_mine, fx.Int32(DEAD)), coded[q], CM_SYS,
                    )  # fmt: skip
                r_own = rsrc(own + fx.Int64(OFF), NB)
                rs_offs = [
                    ((fx.Int32(q) != rank) & live_r).select(at(bid, cp, 0, q, tid), fx.Int32(DEAD))
                    for q in range(W)
                ]
                got = _wait(r_own, rs_offs, _sent_pending, _sent_done)
                words_of = [
                    [(fx.Int32(q) == rank).select(own_w[e], got[q][e]) for e in range(4)] for q in range(W)
                ]
                red = [_code(w) for w in _sum_rank_order(words_of, W)]
                for q in range_constexpr(W):
                    _st(r_own, rs_offs[q], [fx.Int32(SENT)] * 4, CM_SYS)
                # release: the re-arms are performed before this thread's next push, which a peer needs before it
                # pushes into this copy again (step + 2); without it a late re-arm can land on that push
                wait_stores()
                r_y = rsrc(y, ybytes)
                if const_expr(not AR):
                    _st(r_y, o * 4, red)
                if const_expr(AR):
                    # AG: my reduced shard -> every rank, and to my output
                    ag_mine = at(bid, cp, 1, rank, tid)
                    for q in range_constexpr(W):
                        to_q = (fx.Int32(q) != rank) & live_r
                        _st(
                            rsrc(_peer(peers, q) + fx.Int64(OFF), NB),
                            to_q.select(ag_mine, fx.Int32(DEAD)), red, CM_SYS,
                        )  # fmt: skip
                    u_r = units[0]
                    for q in range_constexpr(1, W):
                        u_r = (fx.Int32(q) == rank).select(units[q], u_r)
                    _st(r_y, u_r * 4, red)
                    ag_offs = [
                        ((fx.Int32(q) != rank) & lives[q]).select(at(bid, cp, 1, q, tid), fx.Int32(DEAD))
                        for q in range(W)
                    ]
                    gat = _wait(r_own, ag_offs, _sent_pending, _sent_done)
                    for q in range_constexpr(W):
                        # q == rank: past the output (its words are stored above)
                        yo = (fx.Int32(q) != rank).select(units[q] * 4, n16 * 4)
                        _st(r_y, yo, gat[q])
                    for q in range_constexpr(W):
                        _st(r_own, ag_offs[q], [fx.Int32(SENT)] * 4, CM_SYS)
                    wait_stores()  # (the release above, for the AG copy)
            _bump(ctl, CTR_TS + bid, ctr + steps, tid)

    @flyc.jit
    def launch(
        x: Int64, y: Int64, n16: Int32, peers: Int64, own: Int64, rank: Int32, ctl: Int64, grid: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        k(x, y, n16, peers, own, rank, ctl, grid).launch(grid=(grid,), block=(TPB,), stream=stream)

    _BUILDS[key] = launch
    return launch


def build_bgather(W: int, stop: bool, mode: str = "ag"):
    """Big all-gather ("ag") or all-to-all ("a2a", equal blocks: SGLang's Ulysses all_to_all_single) of any
    payload (prefill), in the ``bg`` region. "ag": x [n16 units of 16 B] this rank's block, y [W n16 units] in
    rank order. "a2a": x [W n16 units], block q for rank q; y [W n16 units], block q from rank q.
    CTA b runs chunks b, b + grid,
    ... of 256 units (grid = min(G_TS, ceil(n16 / 256))). A chunk: every thread stores its unit to
    every peer's data slot (plain system-scope stores, 1x the bytes), the CTA drains its stores, then
    wave q's lane 0 raises this rank's flag on rank q (tag = the CTA's counter + 1, so nothing is
    re-armed), and wave q's lane 0 waits for rank q's flag here before the CTA reads rank q's slot.
    The storecnt drain before the flag is the release (system-scope stores are acknowledged once
    performed at system scope)."""
    keyed = key_tuple(locals(), SOURCES)
    key = ("bg", W, stop, mode)
    if key in _BUILDS:
        return _BUILDS[key]
    assert W <= TPB // WAVE, "a wave a peer"
    assert mode in ("ag", "a2a"), mode
    A2A = mode == "a2a"
    XB = W if A2A else 1  # input bytes / a block's
    lay = layout(W)
    OFF, NB = lay["bg"], lay["bg_bytes"]
    FOFF, FNB = lay["bf"], lay["bf_bytes"]
    DEAD = NB // 4
    FDEAD = FNB // 4

    @flyc.kernel(name=f"xfab_{mode}_flag_w{W}_s{int(stop)}", known_block_size=[TPB, 1, 1])
    def k(x: Int64, y: Int64, n16: Int32, peers: Int64, own: Int64, rank: Int32, ctl: Int64, grid: Int32):
        with guard.scope(_guard(ctl, own, peers, rank, W, lay, stop)):
            tid, bid = fx.thread_idx.x, fx.block_idx.x
            wave = uniform(tid // WAVE)
            lane0 = (tid % WAVE) == 0
            ctr = uniform(ld_i32(ctl, CTR_BG + bid, CM_DEV))
            nch = (n16 + (TPB - 1)) // TPB
            steps = (nch - bid + grid - 1) // grid
            xbytes = fx.Int64(n16) * 16
            for s in range(steps):
                c = bid + s * grid
                cp = (ctr + s) & 1
                tag = ctr + s + 1
                o = c * TPB + tid
                live = o < n16
                r_x = rsrc(x, xbytes * XB)
                if const_expr(A2A):
                    srcs = [_ld(r_x, (n16 * q + o) * 4, 4) for q in range(W)]
                    mine = srcs[0]
                    for q in range_constexpr(1, W):
                        is_q = fx.Int32(q) == rank
                        mine = [is_q.select(srcs[q][e], mine[e]) for e in range(4)]
                else:
                    mine = _ld(r_x, o * 4, 4)
                    srcs = [mine] * W
                at_mine = ((bid * 2 + cp) * W + rank) * SLOT_W + tid * 4
                for q in range_constexpr(W):
                    to_q = (fx.Int32(q) != rank) & live
                    _st(rsrc(_peer(peers, q) + fx.Int64(OFF), NB), to_q.select(at_mine, fx.Int32(DEAD)), srcs[q], CM_SYS)
                r_y = rsrc(y, xbytes * W)
                _st(r_y, live.select((rank * n16 + o) * 4, n16 * (4 * W)), mine)
                wait_stores()
                gpu.barrier()
                # wave q, lane 0: this rank's flag on rank q (q != rank), then rank q's flag here
                fl_mine = (bid * 2 + cp) * W + rank
                fl_q = (bid * 2 + cp) * W + wave
                flag_on = (wave < W) & (wave != rank) & lane0
                peer_q = sload64(peers + fx.Int64(8) * fx.Int64(fx.min(wave, W - 1)))
                bo.buffer_store(
                    fx.Int32(tag), rsrc(peer_q + fx.Int64(FOFF), FNB),
                    flag_on.select(fl_mine, fx.Int32(FDEAD)), cache_modifier=CM_SYS,
                )  # fmt: skip
                r_fl = rsrc(own + fx.Int64(FOFF), FNB)
                fo = flag_on.select(fl_q, fx.Int32(FDEAD))
                _wait1(r_fl, fo, flag_on, tag)
                gpu.barrier()
                r_own = rsrc(own + fx.Int64(OFF), NB)
                for q in range_constexpr(W):
                    from_q = (fx.Int32(q) != rank) & live
                    w = _ld(r_own, from_q.select(((bid * 2 + cp) * W + q) * SLOT_W + tid * 4, fx.Int32(DEAD)), 4, CM_SYS)
                    _st(r_y, from_q.select((q * n16 + o) * 4, n16 * (4 * W)), w)
            _bump(ctl, CTR_BG + bid, ctr + steps, tid)

    @flyc.jit
    def launch(
        x: Int64, y: Int64, n16: Int32, peers: Int64, own: Int64, rank: Int32, ctl: Int64, grid: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        k(x, y, n16, peers, own, rank, ctl, grid).launch(grid=(grid,), block=(TPB,), stream=stream)

    _BUILDS[key] = launch
    return launch


def _wait1(r, off, on, tag):
    """One flag word at ``off`` of this rank's region ``r`` until it is ``tag`` (lanes with ``on`` false:
    at once), guarded."""

    def load(prev):
        return fx.Vector.from_elements([fx.Int32(bo.buffer_load(r, off, vec_width=1, dtype=T.i32, cache_modifier=CM_SYS))], fx.Int32)

    def pending(v):
        return on & (v[0] != tag)

    return _spin_masked(load, pending, 1)


def build_gather(W: int, stop: bool):
    """All-gather of any 32-bit payload: CTA b copies units [256 b, 256 b + 256) (8 B a thread) of
    every rank's input as tagged pairs (tag = its counter + 1); grid = ceil(m8 / 256) <= ``G_AG``.
    Args: x, y ([W] x m8 units, rank order), m8 (8 B units a rank), peers, own, rank, ctl, grid."""
    keyed = key_tuple(locals(), SOURCES)
    key = ("ag", W, stop)
    if key in _BUILDS:
        return _BUILDS[key]
    lay = layout(W)
    OFF, NB = lay["ag"], lay["ag_bytes"]
    DEAD = NB // 4

    @flyc.kernel(name=f"xfab_ag_w{W}_s{int(stop)}", known_block_size=[TPB, 1, 1])
    def k(x: Int64, y: Int64, m8: Int32, peers: Int64, own: Int64, rank: Int32, ctl: Int64, grid: Int32):
        with guard.scope(_guard(ctl, own, peers, rank, W, lay, stop)):
            tid, bid = fx.thread_idx.x, fx.block_idx.x
            ctr = uniform(ld_i32(ctl, CTR_AG + bid, CM_DEV))
            copy = ctr & 1
            tag = ctr + 1
            u = bid * TPB + tid
            live = u < m8
            mine = _ld(rsrc(x, fx.Int64(m8) * 8), u * 2, 2)
            base = (bid * 2 + copy) * W
            at_mine = (base + rank) * SLOT_W + tid * 4
            pair = [mine[0], tag, mine[1], tag]
            for q in range_constexpr(W):
                to_q = (fx.Int32(q) != rank) & live
                _st(rsrc(_peer(peers, q) + fx.Int64(OFF), NB), to_q.select(at_mine, fx.Int32(DEAD)), pair, CM_SYS)
            r_y = rsrc(y, fx.Int64(m8) * (8 * W))
            ydead = m8 * (2 * W)
            _st(r_y, live.select((rank * m8 + u) * 2, ydead), mine)
            r_own = rsrc(own + fx.Int64(OFF), NB)
            lives = [(fx.Int32(q) != rank) & live for q in range(W)]
            deads = [(fx.Int32(q) == rank) | (u >= m8) for q in range(W)]
            offs = [lives[q].select((base + q) * SLOT_W + tid * 4, fx.Int32(DEAD)) for q in range(W)]
            pend_of, done_of = _tag_tests(lives, deads, tag)
            got = _wait(r_own, offs, pend_of, done_of)
            for q in range_constexpr(W):
                _st(r_y, lives[q].select((q * m8 + u) * 2, ydead), [got[q][0], got[q][2]])
            _bump(ctl, CTR_AG + bid, ctr + 1, tid)

    @flyc.jit
    def launch(
        x: Int64, y: Int64, m8: Int32, peers: Int64, own: Int64, rank: Int32, ctl: Int64, grid: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        k(x, y, m8, peers, own, rank, ctl, grid).launch(grid=(grid,), block=(TPB,), stream=stream)

    _BUILDS[key] = launch
    return launch


def compile_all(W: int, stop: bool) -> list:
    """Compile the launches for this process without running them (FlyDSL COMPILE_ONLY, as
    ``precompile.compile_only``); returns [one-shot AR, two-shot AR, RS, gather, big gather, all-to-all]."""
    import torch

    launches = [
        build_oneshot(W, stop), build_twoshot(W, stop, "ar"), build_twoshot(W, stop, "rs"),
        build_gather(W, stop), build_bgather(W, stop, "ag"), build_bgather(W, stop, "a2a"),
    ]  # fmt: skip
    # (a CPU-only compile has no device: the launch's default stream)
    kw = {"stream": torch.cuda.current_stream()} if torch.cuda.is_available() else {}
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        for fn in launches:
            fn(0, 0, 0, 0, 0, 0, 0, 1, **kw)
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old
    return launches
