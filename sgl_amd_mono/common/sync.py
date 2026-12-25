# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/device/sync.py
"""The tagged mailbox between CTAs (device scope) and GPUs (system scope)."""

from enum import Enum

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    bf2_f32,
    bf16_pair,
    rsrc,
    uniform,
    wait_vmem,
)

POLL_MAX = 12  # mailbox specs polled per batch (bounds live registers)
MASK_OOB = 0x7FFFFFF0  # a masked poll's buffer size (bytes): its skipped loads' offset
CHECK_POLLS = 64  # a pending wait checks its deadline and the failure flags this often
# (opt-in, trace time) the instruction-prefetch window, in KB, a wait issues before its first poll, so the code it
# runs when the wait ends is in the I$ by then (s_prefetch_inst_pc_rel, 4 KB a request; ROCm/ATOM 989796dea,
# adbd20c42). A build's body sets IPF_KB[0] while it traces; 0 (default): nothing is emitted. Every prefetched byte
# must stay inside the loaded code image (a window past its end faults): check the built ISA.
IPF_KB = [0]
# IPF_GUARD[0] (with IPF_KB): each 4 KB request is issued only once a compare with ``.Lfunc_end0`` (the kernel's end:
# one kernel a module) proves the window lies inside the code image, so a wait near the kernel's end cannot fault
IPF_GUARD = [False]


def _ipf():
    if IPF_GUARD[0] and IPF_KB[0] > 0:
        uid = "${:uid}"
        asm = [f".Lsipf_base{uid}:", f"s_mov_b32 $0, .Lfunc_end0-.Lsipf_base{uid}"]
        for off in range(0, IPF_KB[0] * 1024, 4096):
            asm += [
                f"s_cmp_lt_i32 $0, {off + 4096 + 512}",
                f"s_cbranch_scc1 .Lsipf_done{uid}",
                f"s_prefetch_inst_pc_rel {off}, null, 31",
            ]
        asm.append(f".Lsipf_done{uid}:")
        llvm.inline_asm(T.i32, [], "\n".join(asm), "=s,~{scc}", has_side_effects=True)
        return
    for off in range(0, IPF_KB[0] * 1024, 4096):
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {off}, null, 31", "", has_side_effects=True)


def ipf_window(kb: int):
    """The guarded I$ window of ``kb`` KB of code from here (``_ipf``'s form, whatever IPF_KB[0] is), only where the
    build checks windows against the kernel's end (IPF_GUARD)."""
    if IPF_GUARD[0] and kb > 0:
        saved = IPF_KB[0]
        IPF_KB[0] = kb
        _ipf()
        IPF_KB[0] = saved


def _first_load(load_all, first):
    """``first`` when the first load is in flight already, else ``load_all()`` (plain
    Python: the choice is made at trace time)."""
    return load_all() if first is None else first


@flyc.jit
def _spin(load_all, pending, guarded=True, first=None, gap=1):
    """Re-issue ``load_all`` until ``pending`` clears (``first``: the first load's
    words, issued already), ``s_sleep(gap)`` between the polls.

    Under a guard (``guard.scope``) the wait also stops once its deadline passes
    or once this GPU or a peer failed: a timeout sets the error word and the
    peers' flags, a failure seen elsewhere sets the ``peer`` word, and then the
    launch stops (``guard.stop_launch``): it never runs on with words that did not
    come. ``guarded=False``: a wait the guard need not bound"""
    g = guard.current()
    _ipf()
    if const_expr(g is None or not guarded):
        v = _first_load(load_all, first)
        while pending(v):
            rocdl.s_sleep(gap)
            v = load_all()
        return v
    site = g.next_site()
    # bound before the traced loops: a local whose method a loop calls becomes loop state
    deadline_of, stopped, fail, note_peer = g.deadline, g.stopped, g.fail, g.note_peer
    v = _first_load(load_all, first)
    if const_expr(g.stop and g.fault_site != site):
        # a failed check stops the launch inside the loop, so the loop carries no stop
        # value: one copies the polled words every poll and spills at large batches
        scalar_deadline, has_peers = g.scalar_deadline, g.has_peers
        t0 = fx.Int64(0)
        polls = fx.Int32(0)
        while pending(v):
            rocdl.s_sleep(gap)
            v = load_all()
            polls = uniform(polls + 1)
            if (polls & (CHECK_POLLS - 1)) == 0:
                now = guard.clock()
                t0 = (polls == CHECK_POLLS).select(now, t0)
                if fx.Int32((now - t0) >> guard.TICK_SHIFT) > scalar_deadline():
                    fail(site)
                # a failed wait on this GPU has stopped the launch already
                if const_expr(has_peers):
                    if stopped():
                        note_peer()
        return v
    stop = fx.Int32(0)  # 1: this wait timed out; 2: a failure elsewhere
    if const_expr(g.fault_site == site):
        # SGLANG_AMD_MONO_FAULT_INJECT: once armed, this rank stalls here until the deadline
        armed = g.armed()
        t0 = guard.clock()
        deadline = deadline_of()
        while armed & (stop == 0):
            rocdl.s_sleep(gap)
            v = load_all()
            late = (guard.clock() - t0) > deadline
            stop = late.select(fx.Int32(1), stopped().select(fx.Int32(2), fx.Int32(0)))
    # a wait the data reaches within CHECK_POLLS polls checks nothing; the deadline
    # runs from the first check
    t0 = fx.Int64(0)
    polls = fx.Int32(0)
    while pending(v) & (stop == 0):
        rocdl.s_sleep(gap)
        v = load_all()
        polls = polls + 1
        if (polls & (CHECK_POLLS - 1)) == 0:
            now = guard.clock()
            t0 = (polls == CHECK_POLLS).select(now, t0)
            late = (now - t0) > deadline_of()
            stop = late.select(fx.Int32(1), stopped().select(fx.Int32(2), fx.Int32(0)))
    if stop == 1:
        fail(site)
    if stop == 2:
        note_peer()
    return v


@flyc.jit
def _spin_masked(load, pending, gap, first=None):
    """``_spin`` whose re-polls load only what is still pending: ``load(v)`` re-loads
    the specs of ``v`` not yet current (``load(None)``: every spec; ``first``: its
    words, issued already). The wait a guard bounds as ``_spin``'s stopping branch
    does; a fault-injection site or an unguarded wait re-polls every spec as
    ``_spin`` does."""
    g = guard.current()
    if const_expr(g is None or not g.stop or g.fault_site == g._sites + 1):
        return _spin(lambda: load(None), pending, first=first, gap=gap)
    _ipf()
    site = g.next_site()
    scalar_deadline, has_peers = g.scalar_deadline, g.has_peers
    stopped, fail, note_peer = g.stopped, g.fail, g.note_peer
    v = _first_load(lambda: load(None), first)
    t0 = fx.Int64(0)
    polls = fx.Int32(0)
    while pending(v):
        rocdl.s_sleep(gap)
        v = load(v)
        polls = uniform(polls + 1)
        if (polls & (CHECK_POLLS - 1)) == 0:
            now = guard.clock()
            t0 = (polls == CHECK_POLLS).select(now, t0)
            if fx.Int32((now - t0) >> guard.TICK_SHIFT) > scalar_deadline():
                fail(site)
            if const_expr(has_peers):
                if stopped():
                    note_peer()
    return v


@flyc.jit
def _spin_masked_pipe(issue, merge, pending, gap, first=None):
    """``_spin_masked`` with two rounds in flight: round i + 2 goes out (masked by what rounds <= i returned) before
    round i + 1 is read, so a round goes out about every half round trip instead of every round trip and a sleep.
    ``issue(k)``: a round's raw words, loads of the specs not current in state ``k`` (``None``: every spec), nothing
    read; ``merge(k, f)``: state ``k`` with raw round ``f``'s current specs taken in (``k`` None: round ``f`` alone).
    ``first``: round 1's raw words, issued already by the caller (e.g. plain loads ahead of a prologue), else
    ``issue(None)`` here. The last round may still be in flight at exit (its registers are dead; the waitcnt pass
    orders any reuse). Guarded as ``_spin_masked``'s stopping branch; a fault-injection site, an unguarded wait or a
    non-stopping guard re-poll every spec through ``_spin`` (as ``_spin_masked`` does)."""
    g = guard.current()
    if const_expr(g is None or not g.stop or g.fault_site == g._sites + 1):
        k0 = None if first is None else merge(None, first)
        return _spin(lambda: merge(None, issue(None)), pending, gap=gap, first=k0)
    _ipf()
    site = g.next_site()
    scalar_deadline, has_peers = g.scalar_deadline, g.has_peers
    stopped, fail, note_peer = g.stopped, g.fail, g.note_peer
    k = merge(None, issue(None) if first is None else first)
    # round 2, masked by round 1 (every load out of bounds, no traffic, when round 1 found every spec current), in
    # flight while round 1 is checked
    f = issue(k)
    t0 = fx.Int64(0)
    polls = fx.Int32(0)
    while pending(k):
        rocdl.s_sleep(gap)
        n = issue(k)  # round i + 2, issued before round i + 1 is read
        k = merge(k, f)
        f = n
        polls = uniform(polls + 1)
        if (polls & (CHECK_POLLS - 1)) == 0:
            now = guard.clock()
            t0 = (polls == CHECK_POLLS).select(now, t0)
            if fx.Int32((now - t0) >> guard.TICK_SHIFT) > scalar_deadline():
                fail(site)
            if const_expr(has_peers):
                if stopped():
                    note_peer()
    return k


class Space(Enum):
    SCRATCH = "scratch"  # this GPU's memory: device-scope hand-off between CTAs
    PEER = "peer"  # a peer-symmetric region: system-scope hand-off between GPUs


class Addr(msgspec.Struct, frozen=True):
    """A mailbox region's name, space and traced address; the space sets the scope."""

    region: str
    space: Space
    value: object


def sreg(base, offset, region):
    """Scratch region ``region`` at byte ``offset`` of ``base``."""
    return Addr(region, Space.SCRATCH, base + fx.Int64(offset))


def preg(base, offset, region):
    """Return the address of peer-symmetric region ``region`` at byte ``offset`` of buffer ``base``."""
    return Addr(region, Space.PEER, base + fx.Int64(offset))


def shift(a, delta):
    """``a`` moved by ``delta`` bytes (a traced or Python integer), same region."""
    return Addr(a.region, a.space, a.value + delta)


# (MONO-A task graph, Step 0) the host-side observer of every hand-off site a build traces: ``SITE_HOOK[0](op, addrs,
# what)`` with op "put" / "poll" / "rearm", the regions' Addr objects and the method's name. Called at trace time only and
# emits no IR, so a build's code is the same with or without it (``gfx1250.taskgraph.SiteRecorder`` checks every site
# against the task graph's edges). None (default): nothing.
SITE_HOOK = [None]


def _addrs(x):
    if isinstance(x, Addr):
        return [x]
    if isinstance(x, (list, tuple)):
        return [a for y in x for a in _addrs(y)]
    return []


def _site(op, x, what):
    h = SITE_HOOK[0]
    if h is not None:
        h(op, _addrs(x), what)


# the store / load cache policy of a hand-off in each space
_SCOPE_CM = {Space.SCRATCH: CM_DEV, Space.PEER: CM_SYS}


def _masked_load(specs, tag, cm):
    """``Mailbox.poll_masked``'s round: ``load(prev)`` re-loads (cache policy ``cm``) only the
    specs of ``prev`` whose tags are not ``tag`` yet (the others read past the buffer: no
    traffic); ``load(None)`` loads every spec."""
    bases = [a.value for a, _, _ in specs]

    def load(prev):
        # every spec's load issued before any select (``poll_masked``)
        ws, dones, e = [], [], 0
        for b, (_, i, n) in zip(bases, specs):
            off = fx.Int32(i) * 2
            if const_expr(prev is not None):
                done = prev[e + 1] == tag
                for q in range_constexpr(1, n):
                    done = done & (prev[e + 2 * q + 1] == tag)
                off = done.select(fx.Int32(MASK_OOB // 4), off)
                dones.append(done)
            ws.append(fx.Vector(bo.buffer_load(rsrc(b, MASK_OOB), off, vec_width=2 * n, dtype=T.i32, cache_modifier=cm)))
            e += 2 * n
        if const_expr(prev is not None):
            rocdl.sched_barrier(0)
        words, e = [], 0
        for k, (_, _, n) in enumerate(specs):
            for q in range_constexpr(2 * n):
                if const_expr(prev is None):
                    words.append(ws[k][q])
                else:
                    words.append(dones[k].select(prev[e + q], ws[k][q]))
            e += 2 * n
        return fx.Vector.from_elements(words, fx.Int32)

    return load


class Mailbox:
    """Tagged-pair hand-off between CTAs or GPUs: each value is stored next to the launch tag.
    ``peer_gap``: the ``s_sleep`` between the re-polls of a peer (system-scope) batch; ``dev_gap``: of a
    device-scope batch. Many waves re-polling peers back to back can starve the producers' stores; every CTA
    re-polling one device-scope line back to back does the same within the GPU."""

    def __init__(self, tag, peer_gap: int = 1, dev_gap: int = 1):
        self.tag = tag
        self.peer_gap = peer_gap
        self.dev_gap = dev_gap

    def _gap(self, specs, gap: int = 1) -> int:
        """The sleep between the re-polls of batch ``specs`` (one space)."""
        return max(gap, self.peer_gap if specs[0][0].space == Space.PEER else self.dev_gap)

    def put(self, a, i, v):
        _site("put", a, "put")
        bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
        bo.buffer_store(
            fx.Vector.from_elements([bits, self.tag], fx.Int32),
            rsrc(a.value),
            i * 2,
            cache_modifier=_SCOPE_CM[a.space],
        )

    def put_live(self, a, i, v, live):
        """``put`` where ``live`` (a traced flag) holds; elsewhere the store's offset is past the buffer
        (``MASK_OOB``, the masked polls' size), which the hardware drops: no traffic, no branch."""
        _site("put", a, "put_live")
        bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
        bo.buffer_store(
            fx.Vector.from_elements([bits, self.tag], fx.Int32),
            rsrc(a.value, MASK_OOB),
            live.select(fx.Int32(i) * 2, fx.Int32(MASK_OOB // 4)),
            cache_modifier=_SCOPE_CM[a.space],
        )

    def put_bf(self, a, i, vs):
        """Store elements i .. i + len(vs) as packed bf16 pairs in one store."""
        _site("put", a, "put_bf")
        words = []
        for j in range_constexpr(len(vs) // 2):
            words += [bf16_pair(vs[2 * j], vs[2 * j + 1]).bitcast(fx.Int32), self.tag]
        bo.buffer_store(
            fx.Vector.from_elements(words, fx.Int32),
            rsrc(a.value),
            i,
            cache_modifier=_SCOPE_CM[a.space],
        )

    def put_words(self, a, i, words):
        """Store raw 32-bit words at pairs i..; integer payloads must use this path."""
        _site("put", a, "put_words")
        vals = []
        for w in words:
            vals += [fx.Int32(w), self.tag]
        bo.buffer_store(
            fx.Vector.from_elements(vals, fx.Int32),
            rsrc(a.value),
            i * 2,
            cache_modifier=_SCOPE_CM[a.space],
        )

    def put_words_rep(self, a, i, words, nrep, stride):
        """``put_words`` into nrep copies of the region ``stride`` bytes apart (muse_spark K2_OGR): one buffer
        resource, copy r at the store's scalar offset r stride (no descriptor a copy)."""
        _site("put", a, "put_words_rep")
        vals = []
        for w in words:
            vals += [fx.Int32(w), self.tag]
        v = fx.Vector.from_elements(vals, fx.Int32)
        rs = rsrc(a.value)
        for r in range_constexpr(nrep):
            bo.buffer_store(v, rs, i * 2, cache_modifier=_SCOPE_CM[a.space], soffset_bytes=r * stride)

    def poll(self, specs, batch=POLL_MAX):
        """Poll the pairs in ``specs`` (one space) until every tag is current; return the value words."""
        _site("poll", specs, "poll")
        if const_expr(len(specs) == 0):
            return []
        if const_expr(len(specs) > batch):
            return self.poll(specs[:batch], batch) + self.poll(specs[batch:], batch)
        load_all, pending, unpack = self._batch(specs)
        return unpack(_spin(load_all, pending, gap=self._gap(specs)))

    def poll_masked(self, specs, gap=1, limit=POLL_MAX, first_cm=None, plain_first=False, first=None):
        """``poll(specs)`` (one batch) whose re-polls skip the specs already current:
        their loads read past the buffer (no traffic), so a wait on many producers
        re-reads only the late ones' words instead of every word every round (a wide
        wait's re-polls at full width flood the fabric). ``limit``: the specs a batch
        may hold (its live registers). ``first_cm`` (None: the space's scope): the first
        round's cache policy. A pair whose tag is current holds this launch's value at
        any scope (each pair is stored once a tag, value and tag in one store), so a
        reader that comes after the producers may take its first round from a cache;
        the stale pairs are re-polled at the space's scope.
        ``plain_first``: the first round with plain loads (no device-scope serialization on lines many CTAs
        read), the stale pairs then re-polled at the space's scope: exact by the tag (a stale copy fails it).
        ``first``: the first round's words (every spec's 2 n words in order, e.g. copied to LDS by the caller),
        checked by the tag as a plain round's."""
        _site("poll", specs, "poll_masked")
        assert 0 < len(specs) <= limit, len(specs)
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        cm = _SCOPE_CM[spaces.pop()]
        cm0 = cm if first_cm is None else first_cm
        bases = [a.value for a, _, _ in specs]
        tag = self.tag
        _, pending, unpack = self._batch(specs)
        if const_expr(first is None and plain_first):
            ws0 = [
                fx.Vector(bo.buffer_load(rsrc(b), fx.Int32(i) * 2, vec_width=2 * n, dtype=T.i32))
                for b, (_, i, n) in zip(bases, specs)
            ]
            first = fx.Vector.from_elements([w[q] for w, (_, _, n) in zip(ws0, specs) for q in range(2 * n)], fx.Int32)

        def load(prev, lcm=cm):
            # every spec's load issued before any select: the selects into the loop's
            # registers otherwise each waited for their load (a round trip a spec)
            ws, dones, e = [], [], 0
            for b, (_, i, n) in zip(bases, specs):
                off = fx.Int32(i) * 2
                if const_expr(prev is not None):
                    done = prev[e + 1] == tag
                    for q in range_constexpr(1, n):
                        done = done & (prev[e + 2 * q + 1] == tag)
                    off = done.select(fx.Int32(MASK_OOB // 4), off)
                    dones.append(done)
                ws.append(
                    fx.Vector(
                        bo.buffer_load(
                            rsrc(b, MASK_OOB),
                            off,
                            vec_width=2 * n,
                            dtype=T.i32,
                            cache_modifier=lcm,
                        )
                    )
                )
                e += 2 * n
            if const_expr(prev is not None):
                rocdl.sched_barrier(0)
            words, e = [], 0
            for k, (_, _, n) in enumerate(specs):
                for q in range_constexpr(2 * n):
                    if const_expr(prev is None):
                        words.append(ws[k][q])
                    else:
                        words.append(dones[k].select(prev[e + q], ws[k][q]))
                e += 2 * n
            return fx.Vector.from_elements(words, fx.Int32)

        # (first_cm: the first round issued here, so every re-poll, the guard's fallback loops' too, is at cm)
        if const_expr(first is None and first_cm is not None):
            first = load(None, cm0)
        return unpack(_spin_masked(load, pending, self._gap(specs, gap), first=first))

    def poll_masked_pipe(self, specs, gap=1, limit=POLL_MAX, first=None):
        """``poll_masked(specs)`` with two rounds in flight (``_spin_masked_pipe``). The state between rounds is the
        specs' value words and a current-spec bit mask (one word), not the tagged pairs: three rounds' registers
        would not fit beside the rest of a stage. ``first``: round 1's words as ``poll_issue_masked(specs)``
        returned them (plain or scoped loads, checked by the tag like any round)."""
        _site("poll", specs, "poll_masked_pipe")
        assert 0 < len(specs) <= min(limit, 31), len(specs)
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        cm = _SCOPE_CM[spaces.pop()]
        bases = [a.value for a, _, _ in specs]
        tag = self.tag
        nv = sum(n for _, _, n in specs)
        full = (1 << len(specs)) - 1

        def issue(k):
            ws = []
            for s, (b, (_, i, n)) in enumerate(zip(bases, specs)):
                off = fx.Int32(i) * 2
                if const_expr(k is not None):
                    off = ((k[nv] & (1 << s)) != 0).select(fx.Int32(MASK_OOB // 4), off)
                w = fx.Vector(
                    bo.buffer_load(rsrc(b, MASK_OOB), off, vec_width=2 * n, dtype=T.i32, cache_modifier=cm)
                )
                ws += [w[q] for q in range(2 * n)]
            return fx.Vector.from_elements(ws, fx.Int32)

        def merge(k, f):
            vals, mask, e, v = [], fx.Int32(0), 0, 0
            for s, (_, _, n) in enumerate(specs):
                cur = f[e + 1] == tag
                for q in range_constexpr(1, n):
                    cur = cur & (f[e + 2 * q + 1] == tag)
                if const_expr(k is None):
                    vals += [f[e + 2 * q] for q in range(n)]
                else:
                    had = (k[nv] & (1 << s)) != 0  # a spec current in k keeps k's words (f skipped it)
                    vals += [had.select(k[v + q], f[e + 2 * q]) for q in range(n)]
                mask = mask | cur.select(fx.Int32(1 << s), fx.Int32(0))
                e += 2 * n
                v += n
            if const_expr(k is not None):
                mask = mask | k[nv]
            return fx.Vector.from_elements(vals + [mask], fx.Int32)

        def pending(k):
            return k[nv] != full

        k = _spin_masked_pipe(issue, merge, pending, self._gap(specs, gap), first=first)
        outs, v = [], 0
        for _, _, n in specs:
            outs.append([k[v + q] for q in range(n)])
            v += n
        return outs

    def poll_issue(self, specs):
        """Issue the first loads of ``poll(specs)`` (at most ``POLL_MAX``) now, ahead of
        loads that would otherwise hold their results back (loads return in issue
        order); ``poll_wait`` checks them."""
        _site("poll", specs, "poll_issue")
        assert 0 < len(specs) <= POLL_MAX, len(specs)
        return self._batch(specs)[0]()

    def poll_wait(self, specs, first):
        """``poll(specs)`` from the words ``poll_issue(specs)`` returned."""
        load_all, pending, unpack = self._batch(specs)
        return unpack(_spin(load_all, pending, first=first, gap=self._gap(specs)))

    def poll_issue_masked(self, specs, plain=False, limit=POLL_MAX):
        """The first round of a masked poll of ``specs`` (one space, at most ``limit``) issued now, ahead of
        loads and async copies that would otherwise hold its results back; ``poll_wait_masked`` checks it.
        ``plain``: plain loads (no device-scope serialization on lines many CTAs read; a stale copy fails
        the tag and is re-polled at the space's scope)."""
        _site("poll", specs, "poll_issue_masked")
        assert 0 < len(specs) <= limit, len(specs)
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        kw = {} if plain else {"cache_modifier": _SCOPE_CM[spaces.pop()]}
        ws = [
            fx.Vector(bo.buffer_load(rsrc(a.value), fx.Int32(i) * 2, vec_width=2 * n, dtype=T.i32, **kw))
            for a, i, n in specs
        ]
        return fx.Vector.from_elements([w[q] for w, (_, _, n) in zip(ws, specs) for q in range(2 * n)], fx.Int32)

    def poll_issue_lane(self, a, i, active):
        """``poll_issue_masked([(a, i, 1)])`` issued by every lane with no branch (so its words live past any ``if``):
        a lane that is not ``active`` reads past the buffer (no memory traffic) and must not wait on the words.
        ``poll_wait_masked([(a, i, 1)], words)`` on the active lanes checks them. The base stays uniform: a per-lane
        base would make the buffer resource divergent (a waterfall loop whose s_wait_loadcnt 0 drains the round)."""
        _site("poll", [(a, i, 1)], "poll_issue_lane")
        off = active.select(fx.Int32(i) * 2, fx.Int32(MASK_OOB // 4))
        return fx.Vector(
            bo.buffer_load(rsrc(a.value, MASK_OOB), off, vec_width=2, dtype=T.i32, cache_modifier=_SCOPE_CM[a.space])
        )

    def poll_issue_lanes(self, specs, active, limit=POLL_MAX):
        """``poll_issue_masked(specs)`` where ``active`` (a traced flag) holds; elsewhere every spec reads past the
        buffer (no traffic, no branch, uniform bases). ``poll_wait_masked(specs, words)`` on the active lanes only."""
        _site("poll", specs, "poll_issue_lanes")
        assert 0 < len(specs) <= limit, len(specs)
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        cm = _SCOPE_CM[spaces.pop()]
        ws = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(a.value, MASK_OOB),
                    active.select(fx.Int32(i) * 2, fx.Int32(MASK_OOB // 4)),
                    vec_width=2 * n,
                    dtype=T.i32,
                    cache_modifier=cm,
                )
            )
            for a, i, n in specs
        ]
        return fx.Vector.from_elements([w[q] for w, (_, _, n) in zip(ws, specs) for q in range(2 * n)], fx.Int32)

    def poll_wait_masked(self, specs, first, gap=1, limit=POLL_MAX):
        """``poll_masked(specs)`` from the words ``poll_issue_masked(specs)`` returned: the re-polls load
        only the specs still stale."""
        assert 0 < len(specs) <= limit, len(specs)
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        _, pending, unpack = self._batch(specs)
        load = _masked_load(specs, self.tag, _SCOPE_CM[spaces.pop()])
        return unpack(_spin_masked(load, pending, self._gap(specs, gap), first=first))

    # ------------------------------------------------ sentinel words: half a tagged pair's bytes
    # A bulk hand-off (a partial row to every rank) as plain words in a sentinel region (``SENT`` below): no tag
    # word, so half the bytes on the fabric. The region's rules (``poll_sent_words``): every word is read by one
    # thread, which re-arms it (SENT back); a word is pushed again only after that re-arm is performed. The
    # reading thread's next ``release_stores`` must come before anything the pusher waits for ahead of its next
    # push to the word (or keep two copies of the region, alternated by layer, with a hop between their uses).
    # The host arms a region once (``arm_sent_regions``); an integer payload must never be SENT (-1).

    def put_sent_words(self, a, i, words):
        """Words i .. i + len(words) (1, 2 or 4 Int32 / Float32 words: one store, 16 B at most) of sentinel
        region ``a`` := ``words``, each through ``sent_word``."""
        _site("put", a, "put_sent_words")
        assert len(words) in (1, 2, 4), len(words)
        ws = [sent_word(w) for w in words]
        bo.buffer_store(
            ws[0] if len(ws) == 1 else fx.Vector.from_elements(ws, fx.Int32),
            rsrc(a.value),
            fx.Int32(i),
            cache_modifier=_SCOPE_CM[a.space],
        )

    def put_sent_bf(self, a, i, vs):
        """Values ``vs`` (2, 4 or 8) as packed bf16 pairs at word i .. of sentinel region ``a``."""
        self.put_sent_words(a, i, [bf16_pair(vs[2 * j], vs[2 * j + 1]).bitcast(fx.Int32) for j in range(len(vs) // 2)])  # fmt: skip

    def poll_sent_words(self, specs, rearm=True, gap=1, limit=POLL_MAX):
        """The words of sentinel specs [(region, word index, n words: 1, 2 or 4)] (one space, at most ``limit``
        specs) once none is SENT: a list of n words a spec. Re-polls load only the specs still pending (as
        ``poll_masked``); the guard bounds the wait as ``poll``'s. Each spec is re-armed after unless ``rearm`` is
        off (``rearm_sent_words`` then, before this thread's next release)."""
        _site("poll", specs, "poll_sent_words")
        assert 0 < len(specs) <= limit, len(specs)
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        cm = _SCOPE_CM[spaces.pop()]
        bases = [a.value for a, _, _ in specs]
        assert all(n in (1, 2, 4) for _, _, n in specs), specs
        nw = sum(n for _, _, n in specs)
        sent = fx.Int32(SENT)

        def pending(v):
            bad = v[0] == sent
            for e in range_constexpr(1, nw):
                bad = bad | (v[e] == sent)
            return bad

        def load(prev):
            # every spec's load issued before any select (``poll_masked``)
            ws, dones, e = [], [], 0
            for b, (_, i, n) in zip(bases, specs):
                off = fx.Int32(i)
                if const_expr(prev is not None):
                    done = prev[e] != sent
                    for q in range_constexpr(1, n):
                        done = done & (prev[e + q] != sent)
                    off = done.select(fx.Int32(MASK_OOB // 4), off)
                    dones.append(done)
                r = bo.buffer_load(rsrc(b, MASK_OOB), off, vec_width=n, dtype=T.i32, cache_modifier=cm)
                if const_expr(n == 1):
                    ws.append([fx.Int32(r)])
                else:
                    r = fx.Vector(r)
                    ws.append([r[q] for q in range(n)])
                e += n
            if const_expr(prev is not None):
                rocdl.sched_barrier(0)
            words, e = [], 0
            for k, (_, _, n) in enumerate(specs):
                for q in range_constexpr(n):
                    if const_expr(prev is None):
                        words.append(ws[k][q])
                    else:
                        words.append(dones[k].select(prev[e + q], ws[k][q]))
                e += n
            return fx.Vector.from_elements(words, fx.Int32)

        v = _spin_masked(load, pending, self._gap(specs, gap))
        if const_expr(rearm):
            self.rearm_sent_words(specs)
        outs, e = [], 0
        for _, _, n in specs:
            outs.append([v[e + q] for q in range(n)])
            e += n
        return outs

    def poll_sent_words_pipe(self, specs, rearm=True, gap=1, limit=POLL_MAX):
        """``poll_sent_words(specs)`` with two rounds in flight (``_spin_masked_pipe``, as ``poll_masked_pipe`` for
        tagged pairs): the state between rounds is the specs' words and a done-spec bit mask (one word). The same
        words: a spec's words are taken from the first round that holds none SENT. Re-armed after unless ``rearm``
        is off (the last round may still be in flight then: its loads are dead, and a re-arm store after it only
        has to precede this thread's next release, as ``poll_sent_words``')."""
        _site("poll", specs, "poll_sent_words_pipe")
        assert 0 < len(specs) <= min(limit, 31), len(specs)
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        cm = _SCOPE_CM[spaces.pop()]
        bases = [a.value for a, _, _ in specs]
        assert all(n in (1, 2, 4) for _, _, n in specs), specs
        nv = sum(n for _, _, n in specs)
        full = (1 << len(specs)) - 1
        sent = fx.Int32(SENT)

        def issue(k):
            ws = []
            for s, (b, (_, i, n)) in enumerate(zip(bases, specs)):
                off = fx.Int32(i)
                if const_expr(k is not None):
                    off = ((k[nv] & (1 << s)) != 0).select(fx.Int32(MASK_OOB // 4), off)
                r = bo.buffer_load(rsrc(b, MASK_OOB), off, vec_width=n, dtype=T.i32, cache_modifier=cm)
                if const_expr(n == 1):
                    ws.append(fx.Int32(r))
                else:
                    r = fx.Vector(r)
                    ws += [r[q] for q in range(n)]
            return fx.Vector.from_elements(ws, fx.Int32)

        def merge(k, f):
            vals, mask, v = [], fx.Int32(0), 0
            for s, (_, _, n) in enumerate(specs):
                cur = f[v] != sent
                for q in range_constexpr(1, n):
                    cur = cur & (f[v + q] != sent)
                if const_expr(k is None):
                    vals += [f[v + q] for q in range(n)]
                else:
                    had = (k[nv] & (1 << s)) != 0  # a spec done in k keeps k's words (f skipped it)
                    vals += [had.select(k[v + q], f[v + q]) for q in range(n)]
                mask = mask | cur.select(fx.Int32(1 << s), fx.Int32(0))
                v += n
            if const_expr(k is not None):
                mask = mask | k[nv]
            return fx.Vector.from_elements(vals + [mask], fx.Int32)

        def pending(k):
            return k[nv] != full

        k = _spin_masked_pipe(issue, merge, pending, self._gap(specs, gap))
        if const_expr(rearm):
            self.rearm_sent_words(specs)
        outs, v = [], 0
        for _, _, n in specs:
            outs.append([k[v + q] for q in range(n)])
            v += n
        return outs

    def poll_sent_words_pipe_x(self, specs, gap=1, limit=POLL_MAX):
        """(NEXTL_XSP; kept apart from CRFIX PSN's ``poll_sent_words_pipe`` in the c1stack3 merge so PSN / HPIPE builds stay
        byte-identical) ``poll_sent_words(specs, rearm=False)`` with two rounds in flight (``_spin_masked_pipe``): round i + 2 goes
        out, masked by what rounds <= i returned, before round i + 1 is read. State between rounds: the specs' words
        and a current-spec bit mask (one word). The same words once none is SENT."""
        _site("poll", specs, "poll_sent_words_pipe_x")
        assert 0 < len(specs) <= min(limit, 31), len(specs)
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        cm = _SCOPE_CM[spaces.pop()]
        bases = [a.value for a, _, _ in specs]
        assert all(n in (1, 2, 4) for _, _, n in specs), specs
        nw = sum(n for _, _, n in specs)
        full = (1 << len(specs)) - 1
        sent = fx.Int32(SENT)

        def issue(k):
            ws = []
            for s, (b, (_, i, n)) in enumerate(zip(bases, specs)):
                off = fx.Int32(i)
                if const_expr(k is not None):
                    off = ((k[nw] & (1 << s)) != 0).select(fx.Int32(MASK_OOB // 4), off)
                r = bo.buffer_load(rsrc(b, MASK_OOB), off, vec_width=n, dtype=T.i32, cache_modifier=cm)
                if const_expr(n == 1):
                    ws.append(fx.Int32(r))
                else:
                    r = fx.Vector(r)
                    ws += [r[q] for q in range(n)]
            # (the round's loads go out before the previous round is read: without the barrier the scheduler put the
            # previous round's checks, and their s_wait_loadcnt 0, ahead of these loads: one round in flight)
            rocdl.sched_barrier(0)
            return fx.Vector.from_elements(ws, fx.Int32)

        def merge(k, f):
            vals, mask, e = [], fx.Int32(0), 0
            for s, (_, _, n) in enumerate(specs):
                cur = f[e] != sent
                for q in range_constexpr(1, n):
                    cur = cur & (f[e + q] != sent)
                if const_expr(k is None):
                    vals += [f[e + q] for q in range(n)]
                else:
                    had = (k[nw] & (1 << s)) != 0  # a spec current in k keeps k's words (f skipped it)
                    vals += [had.select(k[e + q], f[e + q]) for q in range(n)]
                mask = mask | cur.select(fx.Int32(1 << s), fx.Int32(0))
                e += n
            if const_expr(k is not None):
                mask = mask | k[nw]
            return fx.Vector.from_elements(vals + [mask], fx.Int32)

        def pending(k):
            return k[nw] != full

        k = _spin_masked_pipe(issue, merge, pending, self._gap(specs, gap))
        outs, e = [], 0
        for _, _, n in specs:
            outs.append([k[e + q] for q in range(n)])
            e += n
        return outs

    def rearm_sent_words(self, specs):
        """SENT back into sentinel specs [(region, word index, n words)] this thread read."""
        _site("rearm", specs, "rearm_sent_words")
        for a, i, n in specs:
            s = [fx.Int32(SENT) for _ in range(n)]
            bo.buffer_store(
                s[0] if n == 1 else fx.Vector.from_elements(s, fx.Int32),
                rsrc(a.value),
                fx.Int32(i),
                cache_modifier=_SCOPE_CM[a.space],
            )

    def _batch(self, specs):
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        cm = _SCOPE_CM[spaces.pop()]
        bases = [a.value for a, _, _ in specs]
        tag = self.tag

        def load_all():
            words = []
            for b, (_, i, n) in zip(bases, specs):
                w = fx.Vector(
                    bo.buffer_load(
                        rsrc(b),
                        fx.Int32(i) * 2,
                        vec_width=2 * n,
                        dtype=T.i32,
                        cache_modifier=cm,
                    )
                )
                words += [w[e] for e in range(2 * n)]
            return fx.Vector.from_elements(words, fx.Int32)

        nw = sum(2 * n for _, _, n in specs)

        def pending(v):
            bad = v[1] != tag
            for e in range_constexpr(3, nw, 2):
                bad = bad | (v[e] != tag)
            return bad

        def unpack(v):
            outs, e = [], 0
            for _, _, n in specs:
                outs.append([v[e + 2 * q] for q in range(n)])
                e += 2 * n
            return outs

        return load_all, pending, unpack


@flyc.jit
def publish(put, a, i, v, who):
    """Drain this CTA's plain stores, then store mailbox pair (``a``, i) := v from thread ``who``."""
    wait_vmem()
    gpu.barrier()
    if who:
        put(a, i, v)


# ---------------------------------------------------------------- sentinel words
# A sentinel region holds plain words, not tagged pairs: an unwritten word is
# SENT (all ones, a bf16 -NaN pair) and a pushed word never is (``sent_word``).
# Its reader polls a word off SENT and re-arms it, so a region needs no tag,
# half a tagged pair's bytes, and nothing to zero a step. A word must not be
# pushed again before its reader re-armed it: the caller alternates two copies.
SENT = -1
SENT_NAN = -4128832  # 0xFFC0FFC0: what a pushed SENT word becomes


def arm_sent_regions(buf, layout) -> None:
    """Host: every sentinel region of ``layout`` (name -> (byte offset, bytes); a name ending in ``_s``) of the
    byte buffer ``buf`` := SENT words. Once, after the buffer is zeroed; a region's readers re-arm it after."""
    for name, (off, nb) in layout.items():
        if name.endswith("_s"):
            buf[off : off + nb].fill_(0xFF)


def sent_word(w):
    """A bf16-pair word to push to a sentinel region (never SENT)."""
    w = w.bitcast(fx.Int32) if isinstance(w, fx.Float32) else fx.Int32(w)
    return (w == fx.Int32(SENT)).select(fx.Int32(SENT_NAN), w)


def put_sent(a, i, word):
    """Word ``i`` of sentinel region ``a`` := ``word`` (from ``sent_word``)."""
    _site("put", a, "put_sent")
    bo.buffer_store(fx.Int32(word), rsrc(a.value), i, cache_modifier=_SCOPE_CM[a.space])


def poll_sent(a, idxs, lives=None, rearm=True):
    """Words ``idxs`` of this rank's sentinel region ``a`` once none is SENT,
    re-armed unless ``rearm`` is off (the caller's ``rearm_sent`` then). A dead
    index (``lives``) is neither waited for nor re-armed. A read consumes the
    word: one thread a word."""
    _site("poll", a, "poll_sent")
    cm = _SCOPE_CM[a.space]
    base = a.value

    def load_all():
        return fx.Vector.from_elements(
            [
                fx.Int32(
                    bo.buffer_load(
                        rsrc(base),
                        fx.Int32(i),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=cm,
                    )
                )
                for i in idxs
            ],
            fx.Int32,
        )

    def pending(v):
        bad = None
        for e in range_constexpr(len(idxs)):
            b = v[e] == fx.Int32(SENT)
            if const_expr(lives is not None):
                b = b & lives[e]
            bad = b if bad is None else bad | b
        return bad

    v = _spin(load_all, pending)
    if const_expr(rearm):
        rearm_sent(a, idxs, lives)
    return [v[e] for e in range(len(idxs))]


def rearm_sent(a, idxs, lives=None):
    """Words ``idxs`` of this rank's sentinel region ``a`` := SENT (a dead index
    skipped), after this thread read them."""
    _site("rearm", a, "rearm_sent")
    cm = _SCOPE_CM[a.space]
    for e in range_constexpr(len(idxs)):
        if const_expr(lives is None):
            bo.buffer_store(
                fx.Int32(SENT), rsrc(a.value), fx.Int32(idxs[e]), cache_modifier=cm
            )
        else:
            _rearm(a.value, idxs[e], lives[e], cm)


@flyc.jit
def _rearm(base, i, live, cm):
    if live:
        bo.buffer_store(fx.Int32(SENT), rsrc(base), fx.Int32(i), cache_modifier=cm)


def sent_ix(src, col, t, s, width):
    """The word of (source rank, bf16 pair at ``col``, token t) in a [rank][token]
    [width] sentinel all-reduce region, blocked [src][16 columns][token][8 pairs]
    so ``sent_item``'s consecutive items read consecutive words."""
    return ((src * (width // 16) + col // 16) * s + t) * 8 + (col % 16) // 2


def sent_item(idx, s):
    """Reduce item ``idx``'s (token, column pair) within a 128-column task."""
    g = idx // (8 * s)
    r = idx % (8 * s)
    return r // 8, g * 8 + r % 8


def sent_sum(own, col, t, s, width, tp, rearm=True):
    """The ``tp`` ranks' words of (col pair, t) in sentinel region ``own``,
    summed in fp32 in rank order (as ``ops.sum_partials``)."""
    _site("poll", own, "sent_sum")
    ws = poll_sent(
        own, [sent_ix(src, col, t, s, width) for src in range(tp)], rearm=rearm
    )
    acc0, acc1 = bf2_f32(ws[0])
    for src in range_constexpr(1, tp):
        lo, hi = bf2_f32(ws[src])
        acc0 = acc0 + lo
        acc1 = acc1 + hi
    return acc0, acc1
