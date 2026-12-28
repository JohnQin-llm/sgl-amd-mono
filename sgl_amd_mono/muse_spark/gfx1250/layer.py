# SPDX-License-Identifier: Apache-2.0
"""Build the Muse Spark launches: K1 (``build_k1``) and K-attn (``build_kattn``) standalone,
and the whole layer (``build_layer``: attention, K2, K3 and the next layer's K1 in one launch)."""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from flydsl.expr import const_expr
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import CM_DEV, KernArgs
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources, key_tuple
from sgl_amd_mono.common import sync as csync
from sgl_amd_mono.common.sync import Mailbox, preg, sreg
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx1250.config import FP8R, K1W, LAYER_SLOTS, LOCAL_Q_HEADS, MAX_TOKENS, Q_K, TP
from sgl_amd_mono.muse_spark.gfx1250.device import (
    ATTNX_OROT,
    OROT_T,
    ATTNX_OSR,
    ATTNX_PFREP,
    ATTNX_RIPF,
    DEV_GAP,
    FEW_GAP,
    XF_GAP,
    FLAG_STRIDE,
    IPF,
    CREC,
    MGAP,
    NOVOPD,
    PEER_GAP,
    PFEN,
    KVT,
    QDIE,
    CRFIX_OGR,
    ATTNX_RTE,
    CRFIX_K1F,
    CRFIX_DOMH,
    DOMH_LATE,
    CRFIX_PSN,
    ROT,
    tail_pad,
    acquire_loads,
    global_atomic,
    ipf_windows,
    pin_add,
    poll_flags,
    prefetch_enable,
    role_bid,
    role_enter,
    role_exit,
    step_tag,
)
from sgl_amd_mono.muse_spark.gfx1250.layout import (
    BND2,
    BX,
    K1PR,
    GATE_TASKS,
    HEAD_TASKS,
    K1_QP,
    K1_XSN,
    K1_XSP,
    K1_XSN_WORDS,
    K2_XINS,
    XINS_W,
    XINS_WORDS,
    ATTNX_OGS,
    OGS_WORDS,
    attn_rows,
    k1_scratch_layout,
    kattn_scratch_layout,
    scratch_bytes,
)
from sgl_amd_mono.muse_spark.gfx1250.stages import attention, attention_vr, pre_attn
from sgl_amd_mono.muse_spark.gfx1250.stages.ffn import K3_WAVE

BRIDGE = compat.install()  # FlyDSL 0.3.2: the upstream helpers the image lacks
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

# SGLANG_AMD_MONO_MUSE_NEXTL_FD (NEXTL F-d; default 0): the next layer's attention starts before the launch that ran its K1
# ends. With 1, every K1 (the standalone one and a merged launch's next K1) publishes its head / gate outputs with
# device-scope stores and flags ``k1_done`` under the next layer's tag (``run_k1``'s done_flag form, B1 mid's), and a
# sliding merged launch's attention waits for those flags inside its first task (B1 v1's ``k1_wait`` hook, after its
# page ids and an old head chunk's copies) and reads Q at device scope (``q_dev``). Such launches are named ``nx3``
# (others ``nx1``) and are launched with the AQL barrier bit clear (hipExtAnyOrderLaunch, ``nextl_launch.py``; NEXTL_AO=0
# keeps them ordered), so their CTAs take the CUs the previous launch frees. The same values in the same order
# (bitwise); the knob changes where the waits sit, not what is computed.
NEXTL = int(os.environ.get("SGLANG_AMD_MONO_MUSE_NEXTL_FD", "0"))
assert NEXTL in (0, 1), NEXTL
# SGLANG_AMD_MONO_MUSE_NEXTL_FDF (with NEXTL_FD; default 0): the full layers' split builds are F-d consumers too: launched
# any-order (``nx3``), their attention loads its page ids and copies its two head chunks (where those end before the step's
# new keys) before the k1_done wait, then Q (``attention.run_kattn``'s k1_wait, FL). The same copies into the same slots: bitwise.
NEXTL_FDF = NEXTL == 1 and os.environ.get("SGLANG_AMD_MONO_MUSE_NEXTL_FDF", "0") == "1"
# SGLANG_AMD_MONO_MUSE_NEXTL_QP (NEXTL QP; with NEXTL_FD; bit mask, default 0): the k1_done wait's post-wait path.
# Bit 1 (Q pairs): every K1's q head tasks also store their q rows as tagged pairs (layout ``k1_qp``). The sliding
# consumer's attention task CTAs then poll, in one batch, their task's Q pairs (128 threads) and only the 20 k / v
# head and gate flags (20 threads): no q head flags, no separate Q load after the wait. Their later stages read no q
# from ``q_out``. The pairs' and the 20 flags' first round goes out per task after the page ids, before the copies.
# Bit 2 (lazy): an F-d consumer CTA without an attention task polls the 36 k1_done flags at s_sleep NEXTL_LAZY_GAP
# (not DEV_GAP). It needs the flags only before its K2 / K3 work, and ~200 such CTAs re-polling the flags' 3 lines at
# device scope crowd the lines the previous launch's head tasks store to and the task CTAs poll.
NEXTL_QP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_NEXTL_QP", "0"))
# Bit 4 (KVP, layout ``k1_kvp`` / ``kvp_word``): the k / v head tasks also store the new tokens' fp8 K / V words as tagged
# pairs (producer: CRFIX, stage_head's k / v branch). With bit 1, the sliding consumer's attention takes the step's new
# keys from them: every task issues its chunk's K / V copies before the wait (the new keys' lines may be stale) and its
# wave that holds a new key overwrites that key's LDS words with the pairs once its copies landed; the first task waits
# only for the 16 gate flags (with its Q pairs). The cache append stays (later launches read it).
# Bit 8 (poll first, without bit 1): the sliding consumer's first attention task issues the 36 flags' first poll round
# (lane i: flag i) after its page id loads and before its head chunk's async copies; the old wait point checks it and
# re-polls only stale flags. A CTA's poll queues behind its own earlier async copies on gfx1250 (~1.2 us at np8);
# loadcnt completes in order, so a round issued before the page ids would hold their wait (and the copies) back.
assert 0 <= NEXTL_QP <= 15 and (not NEXTL_QP or NEXTL), (NEXTL_QP, NEXTL)
assert not (NEXTL_QP & 1 and NEXTL_QP & 8), "NEXTL_QP: bit 1 polls first already; bit 8 is the QP-off form"
assert not (NEXTL_QP & 4) or NEXTL_QP & 1, "NEXTL_QP bit 4 (KVP): its consumer is the QP (bit 1) wait's"
assert bool(NEXTL_QP & 1) == K1_QP, (NEXTL_QP, K1_QP)  # (layout reads the same knob for the k1_qp region)
NEXTL_LAZY_GAP = 64  # (NEXTL_QP bit 2) s_sleep 64: ~64 x 64 cycles between a task-less CTA's re-polls


class K1Build(msgspec.Struct, frozen=True):
    """A K1 build: the step's row count and the fault injection site
    (SGLANG_AMD_MONO_FAULT_INJECT: the wait this rank stalls at, once
    ``fault_after`` launches have run)."""

    tokens: int
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False  # stage stamps into the ``k1_trace`` region (``device.stamp``)
    defer: bool = False  # a merged launch's K1 with the boundary's norms deferred (``stage_gemv_deferred``)
    kv_rows: int = 0  # the full layers' KV pool rows when it is head-major ([head][row][dim]; 0: NHD)
    swa_rows: int = (
        0  # the sliding layers' (SWA) KV pool rows when it is head-major (0: NHD)
    )
    kv5d: bool = False  # bf16 KV in SGLang's vectorized_5d layout, 64-key pages (else fp8 NHD, 16-key pages)
    tp: int = TP  # the TP size the shapes are built for (config.TP): keys the FlyDSL cache, which hashes sources only
    dev_gap: int = DEV_GAP  # device.DEV_GAP (the device-scope polls' s_sleep): read at import, so in the key
    nextl: bool = bool(NEXTL)  # (NEXTL) the head / gate outputs at device scope + the ``k1_done`` flags
    qp: int = NEXTL_QP & 1  # (NEXTL QP bit 1) the q head tasks' q rows also as tagged pairs (``k1_qp``)
    kvp: int = (NEXTL_QP >> 2) & 1  # (NEXTL KVP, QP bit 4) the k / v head tasks' fp8 K / V words also as tagged pairs (``k1_kvp``)
    xsn: bool = K1_XSN  # (NEXTL_XS) a standalone K1 re-arms the sentinel x copy its merged launch's K1 polls
    xsp: bool = K1_XSP  # (NEXTL_XSP: read at import, so in the key) the sentinel x poll with two rounds in flight
    axo: bool = ATTNX_OGS  # (ATTNX_OGS) a standalone K1 re-arms the og sentinel copy its run's first merged layer writes
    xins: bool = K2_XINS  # (K2_XINS) a standalone K1 re-arms the xin sentinel parity its run's first merged layer writes
    k1w: int = K1W  # config.K1W (K1's weight form, FP8QKV): read at import, so in the key


@flyc.jit
def k1_xs_rearm(c, scratch, layout, layer, tokens: int):
    """(NEXTL_XS) A standalone K1 starts a run of merged launches. It writes SENT into the sentinel x copy that the
    run's first in-launch K1 (layer + 1) polls: parity (layer + 1) & 1, both die copies, rows < ``tokens``.
    A merged launch re-arms only its own layer's parity, the copy the previous launch's K1 read. The copy that the
    last K1-carrying launch of the previous run read therefore stays written. When the run had an odd number of such
    launches, that copy is this parity (the harness's 3-launch chain; any run that ends in a launch carrying a K1).
    The head / gate task CTAs write it (a standalone K1's task is its bid: 0 .. HEAD_TASKS + GATE_TASKS - 1), before
    their head / gate work. Under NEXTL_FD, their release_stores + k1_done put orders these stores before the merged
    launch's k1_done waits; that launch's boundary writes and K1 polls of this parity both come after the waits.
    Otherwise the launch boundary orders them. This launch is ordered: every earlier launch, and so every reader of the
    copy, has ended."""
    from flydsl.expr import range_constexpr

    from sgl_amd_mono.muse_spark.gfx1250.config import HIDDEN

    ntask = HEAD_TASKS + GATE_TASKS
    n16 = tokens * HIDDEN // 8  # 16 B units in a die copy's rows < tokens (a row: HIDDEN bf16 = HIDDEN / 2 words)
    assert tokens * HIDDEN % 8 == 0, tokens
    per = -(-n16 // (ntask * THREADS))
    reg = sreg(scratch, layout["k1_xsn_s"][0], "k1_xsn_s")
    base = ((layer + 1) & 1) * (2 * K1_XSN_WORDS)
    bid = fx.Int32(c["bid"])
    tid = fx.Int32(fx.thread_idx.x)
    if bid < ntask:
        for k in range_constexpr(per):
            u = (bid + k * ntask) * THREADS + tid
            if u < n16:
                for d in range_constexpr(2):
                    c["put"].__self__.rearm_sent_words([(reg, base + d * K1_XSN_WORDS + u * 4, 4)])


@flyc.jit
def k1_xins_task_rearm(c, reg, base, j, tokens: int):
    """(K2_XINS) The K1 of layer l re-arms the xin sentinel parity layer l's K2 xn writes (``base`` = (l & 1)
    XINS_WORDS), both dies' rows < ``tokens``, 16 B a thread, from its k / v head and gate task CTAs before their tasks,
    as ``k1_ogs_task_rearm`` (the same ordering argument: the parity's last readers, layer l - 2's K3 PFX staging,
    ended before this K1 runs; its writer, layer l's xn, comes after the launch boundary or the k1_done flags)."""
    from flydsl.expr import range_constexpr

    ntask = HEAD_TASKS + GATE_TASKS - LOCAL_Q_HEADS
    nd16 = tokens * XINS_W // 4  # 16 B units in a die's rows < tokens
    n16 = 2 * nd16
    per = -(-n16 // (ntask * THREADS))
    tid = fx.Int32(fx.thread_idx.x)
    jr = j - LOCAL_Q_HEADS
    if jr >= 0:
        for k in range_constexpr(per):
            u = (jr + k * ntask) * THREADS + tid
            if u < n16:
                d = u // nd16
                c["put"].__self__.rearm_sent_words([(reg, base + d * (MAX_TOKENS * XINS_W) + (u - d * nd16) * 4, 4)])


def _with_xins_rearm(c, reg, base, tokens):
    """(K2_XINS) chain the xin re-arm after an existing task_pre hook (ATTNX_OGS's), or set it."""
    prev = c.get("task_pre")

    def pre(j):
        if prev is not None:
            prev(j)
        k1_xins_task_rearm(c, reg, base, j, tokens)

    c["task_pre"] = pre


@flyc.jit
def k1_ogs_task_rearm(c, reg, base, j, tokens: int):
    """(ATTNX_OGS) The K1 of layer l re-arms the og sentinel copy layer l's rte attention writes (parity l & 1: ``base``),
    rows < ``tokens``, 16 B a thread, from its k / v head and gate task CTAs (task index ``j`` >= LOCAL_Q_HEADS of 0 ..
    HEAD_TASKS + GATE_TASKS - 1) before their tasks (``pre_attn.run_k1``'s task_pre hook). The copy's last readers (layer
    l - 2's K2 o tasks) ended before this K1 runs: layer l - 2's o pushes come before layer l - 1's K3, before this K1's x.
    Its writer (layer l's attention) comes after: the launch boundary, or under NEXTL F-d the k1_done flags these CTAs put
    after a release. Not the q head task CTAs: under NEXTL QP bit 1 the attention takes Q from their tagged pairs and does
    not wait for their flags, so their earlier stores are not ordered before its og writes."""
    from flydsl.expr import range_constexpr

    ntask = HEAD_TASKS + GATE_TASKS - LOCAL_Q_HEADS  # the k / v head and gate tasks (their flags: every F-d wait's)
    n16 = tokens * Q_K // 8  # 16 B units in the rows < tokens (a row: Q_K bf16 = Q_K / 2 words)
    per = -(-n16 // (ntask * THREADS))
    tid = fx.Int32(fx.thread_idx.x)
    jr = j - LOCAL_Q_HEADS
    if jr >= 0:
        for k in range_constexpr(per):
            u = (jr + k * ntask) * THREADS + tid
            if u < n16:
                c["put"].__self__.rearm_sent_words([(reg, base + u * 4, 4)])


@flyc.jit
def orot_rearm(sym, sy_rot: int, tag, layer, npes: int):
    """(ATTNX_OROT) SENT into this layer's slot of the next step ((step + 1) % 3, layer) of ``attn_rot_s``: CTA b its
    1 / BLOCKS of the slot, 16 B a thread, system scope, no release. The slot's readers were step - 2's boundaries; its
    writers are step + 1's pushes, which every rank sends after this step's last launch (the step's logits gather in
    between), so no flag orders them."""
    from flydsl.expr import range_constexpr

    from sgl_amd_mono.muse_spark.gfx1250.stages import post_attn

    reg = preg(sym, sy_rot, "attn_rot_s")
    nw = post_attn.orot_slot_words(npes)
    assert nw % (BLOCKS * 4) == 0, nw
    per = nw // BLOCKS  # words a CTA
    units = per // 4  # 16 B stores a CTA
    base = post_attn.orot_slot(tag, layer, npes, nxt=1) + fx.Int32(fx.block_idx.x) * per
    tid = fx.Int32(fx.thread_idx.x)
    for k in range_constexpr(-(-units // THREADS)):
        u = tid + k * THREADS
        if u < units:
            _orot_put_sent(tag, reg, base + u * 4)


def _orot_put_sent(tag, reg, word):
    """(ATTNX_OROT) 4 SENT words at ``word`` of ``reg`` (plain Python, outside the traced body: the mailbox is not a
    traced value)."""
    Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP).rearm_sent_words([(reg, word, 4)])


@flyc.jit
def orot_tail(sym, sy_rot: int, tag, layer, npes: int, S: int):
    """(ATTNX_OROT 3) at the end of an 8-row merged launch: each boundary thread puts SENT back into the words of this
    launch's slot (step % 3, layer) it polled (``post_attn.orot_tail_specs``: ``stage_a_part``'s specs), system scope,
    no release after them. Every word of the slot has one reader, so the launch that wrote the slot leaves it armed,
    whatever the step counter does before the slot's next use. The next push to these words is a launch of this layer
    two step bumps later at least (step % 3 repeats), past this launch's completion and the step's end."""
    from sgl_amd_mono.muse_spark.gfx1250.stages import post_attn

    AP, A_PARTS = post_attn.ap0(S), post_attn.a_parts(S)
    bid = fx.Int32(fx.block_idx.x)
    if (bid >= AP) & (bid < AP + A_PARTS * S):
        _orot_tail_put(sym, sy_rot, tag, layer, npes, S, (bid - AP) // A_PARTS, (bid - AP) % A_PARTS)


def _orot_tail_put(sym, sy_rot, tag, layer, npes, S, t, part):
    """(ATTNX_OROT 3) ``orot_tail``'s stores (plain Python, outside the traced body: the region and the mailbox are
    not traced values)."""
    from sgl_amd_mono.muse_spark.gfx1250.stages import post_attn

    reg = preg(sym, sy_rot, "attn_rot_s")
    specs = post_attn.orot_tail_specs(reg, tag, layer, npes, S, t, part, fx.Int32(fx.thread_idx.x))
    Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP).rearm_sent_words(specs)


def k1_context(
    key: K1Build,
    lds,
    args: dict,
    scratch,
    tag,
    layout: dict,
    merged: bool = False,
    layer=None,
) -> dict:
    """K1's context: LDS views, the mailbox, the scratch regions and arguments.
    ``merged``: x comes from this launch's earlier stages (device-scope loads)."""
    s = key.tokens
    tid = fx.thread_idx.x
    mb = Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP)
    c = {
        "S": s,
        "tid": tid,
        "bid": role_bid(),
        "lane": tid % WAVE,
        "wave": tid // WAVE,
        "red": lds.red.ptr,
        "put": mb.put,
        "put_words": mb.put_words,
        "poll": mb.poll,
        "poll_few": mb.poll if FEW_GAP == DEV_GAP else Mailbox(tag, peer_gap=PEER_GAP, dev_gap=FEW_GAP).poll,
        "poll_x": mb.poll if XF_GAP == DEV_GAP else Mailbox(tag, peer_gap=PEER_GAP, dev_gap=XF_GAP).poll,
        "args": args,
        "x_cm": CM_DEV
        if merged
        else 0,  # x from this launch: past the L2 (another XCD wrote it)
        "defer": key.defer,
        "kv_rows": key.kv_rows,
        "swa_rows": key.swa_rows,
        "kv5d": key.kv5d,
        "trace_on": key.trace,
        "layer": layer,
    }
    for region, (off, _) in layout.items():
        c[region[3:]] = sreg(scratch, off, region)  # "k1_part" -> c["part"]
    return c


def build_k1(key: K1Build):
    """``@flyc.jit`` launcher of K1 for a step of ``key.tokens`` rows."""
    tokens = key.tokens
    assert 1 <= tokens <= MAX_TOKENS
    assert key.tp == TP and key.dev_gap == DEV_GAP, (key, TP, DEV_GAP)  # shapes from config.TP
    name = kernel_symbol(
        "muse_spark_k1",
        **({"tp": key.tp} if key.tp != 8 else {}),
        s=tokens,
        f=key.fault_site,
        t=int(key.trace),
        **({"hm": key.kv_rows} if key.kv_rows else {}),
        **({"hs": key.swa_rows} if key.swa_rows else {}),
        **({"kv": 5} if key.kv5d else {}),
        **({"nx": 1} if key.nextl else {}),
        **({"qp": 1} if key.nextl and key.qp else {}),
        **({"kvp": 1} if key.nextl and key.kvp else {}),
        **({"xs": 1} if key.xsn else {}), **({"xsp": 1} if key.xsp else {}),
        **({"axo": 1} if key.axo else {}),
        **({"xin": 1} if key.xins else {}),
        **({"k1w": key.k1w} if key.k1w else {}),
    )
    assert key.xsn == K1_XSN and key.xsp == K1_XSP, (key.xsn, K1_XSN, key.xsp)  # (NEXTL_XS / XSP: read at import)
    assert key.k1w == K1W, (key.k1w, K1W)
    assert key.xins == K2_XINS, (key.xins, K2_XINS)  # (K2_XINS: the region exists only with the knob)
    assert key.axo == ATTNX_OGS, (key.axo, ATTNX_OGS)  # (ATTNX_OGS: the region exists only with the knob)
    keyed = key_tuple(key, SOURCES)
    fault_site, fault_after = key.fault_site, key.fault_after
    layout = k1_scratch_layout()
    Lds = pre_attn.k1_lds(tokens)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k1(
        x: Int64,
        w: Int64,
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
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
        use_rope: Int32,
        use_swa: Int32,
        slot64: Int32,
        swa64: Int32,
    ):
        # every wait runs under the guard (deadline, error words); K1 exchanges
        # nothing with its peers, so a failure stays on this GPU
        with guard.scope(
            guard.Guard(epoch, fault_site=fault_site or None, fault_after=fault_after)
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            args = {
                "x": x, "w": w, "cos_sin": cos_sin, "positions": positions, "slots": slots,
                "swa_map": swa_map, "k_cache": k_cache, "v_cache": v_cache, "q_out": q_out,
                "k_out": k_out, "v_out": v_out, "g_out": g_out, "use_rope": use_rope,
                "use_swa": use_swa, "slot64": slot64, "swa64": swa64,
            }  # fmt: skip
            c = k1_context(
                key, lds, args, scratch, step_tag(epoch, layer), layout, layer=layer
            )
            if const_expr(key.xsn):
                k1_xs_rearm(c, scratch, layout, layer, tokens)  # (NEXTL_XS) before the head / gate tasks
            if const_expr(key.axo):
                # (ATTNX_OGS) this layer's og sentinel parity, re-armed by the head / gate task CTAs before their tasks
                ogs_k = sreg(scratch, layout["k1_ogs_s"][0], "k1_ogs_s")
                c["task_pre"] = lambda j: k1_ogs_task_rearm(c, ogs_k, (layer & 1) * OGS_WORDS, j, tokens)
            if const_expr(key.xins):
                # (K2_XINS) this layer's xin sentinel parity, re-armed by the k / v head and gate task CTAs before their tasks
                _with_xins_rearm(c, sreg(scratch, layout["k1_xins_s"][0], "k1_xins_s"), (layer & 1) * XINS_WORDS, tokens)
            if const_expr(key.nextl):
                # (NEXTL) the step's first K1: its outputs at device scope + k1_done under this layer's tag, which
                # the layer's merged launch polls (it may start before this launch ends)
                c["qp_on"] = bool(key.qp)  # (NEXTL QP bit 1) the q rows also as tagged pairs
                c["kvp_on"] = bool(key.kvp)  # (NEXTL KVP) the new tokens' fp8 K / V words also as tagged pairs
                pre_attn.run_k1(c, c["bid"], done_flag=c["done"])
            else:
                pre_attn.run_k1(c, c["bid"])

    @flyc.jit
    def launch(
        x: Int64,
        w: Int64,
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
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
        use_rope: Int32,
        use_swa: Int32,
        slot64: Int32,
        swa64: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k1(
            x, w, cos_sin, positions, slots, swa_map, k_cache, v_cache, q_out, k_out,
            v_out, g_out, scratch, epoch, layer, use_rope, use_swa, slot64, swa64,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


# K-attn's chunk-loop variant bits for builds that don't set ``KAttnBuild.lv`` (the merged layers' too): read at
# import, so in the build key. Default 196671 at TP4: 63 (pk8 upcast, the scale in the exponent's FMA, the tree row
# sum, one key bound a tile, key-major copies, Q by async copy), 65536 (tagged partials: sliding builds only,
# other builds ignore it) and 131072 (TH = NT on the fp8 KV copies: a long full layer's KV sweep leaves the stages
# after it more of L2 / the memory-side cache). TP8 adds CO (bit 28) and LA (bit 30): 1342373951, the set attention
# gated at TP8 (npes 1, fp64 / bitwise); the reference loop (lv 0, TP8's old default) spills 41 VGPRs in the full
# merged layer at TP8 (LA / CO: 0)
ATTN_LV = int(os.environ.get("SGLANG_AMD_MONO_ATTN_LV", "196671" if TP == 4 else "1342373951"))


class KAttnBuild(msgspec.Struct, frozen=True):
    """A K-attn build: the step's row count and rows a request, the row tiles a
    task shares its K / V loads over (clamped to the row tiles of ``q_len``; four
    spill registers, two fit), and the fault injection site."""

    tokens: int
    q_len: int = 8
    nt: int = 2
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    kind: str = ""  # "sliding": a sliding layer's own build (attention.run_kattn's SL); "": any layer
    kv_rows: int = (
        0  # the full layers' KV pool rows when head-major ([head][row][dim]; 0: NHD)
    )
    swa_rows: int = 0  # the sliding layers' (SWA) KV pool rows when head-major (0: NHD)
    kv5d: bool = False  # bf16 KV in SGLang's vectorized_5d layout, 64-key pages (else fp8 NHD, 16-key pages)
    plan_in: bool = False  # the step's partition plan comes from the plan launch (``build_attn_plan``)
    tp: int = TP  # the TP size the shapes are built for (config.TP): keys the FlyDSL cache, which hashes sources only
    dev_gap: int = DEV_GAP  # device.DEV_GAP (the device-scope polls' s_sleep): read at import, so in the key
    lv: int = ATTN_LV  # the chunk loop's variant bits (attention.run_kattn's LV; SGLANG_AMD_MONO_ATTN_LV)
    rd: int = 0  # the K / V ring's depth (0: layout.ATTN_RING_DEPTH)
    rg: int = 0  # 2: the row-group build (attention.run_kattn's RG2: a task every row tile, the KV copied once a head)
    # a merged launch's o hand-off to K2 (K2Build.og_tag drives both): the merge also writes its og words as tagged
    # pairs into K2's k2_og region and raises its o flag as a hint (no release); K2 polls the pairs
    og_tag: bool = False
    msplit: int = 1  # merge jobs a row tile (1, 2, 4: each takes 16 / msplit rows; K2 polls msplit o flags a tile)
    orep: int = 1  # a merged launch's o flags in orep copies (K2's CTA b polls copy b % orep; k2_oflag holds orep x)
    # (S3, sliding merged launches; K2Build.part_k2 drives both) K2 merges the TGP partials itself: the attention
    # runs no merge jobs, o flags or og puts
    part_k2: bool = False


def _attn_views(lds):
    """The K-attn LDS views of a union holding them as (loop, tree) or (aloop, atree)."""
    if hasattr(lds, "aloop"):
        return lds.aloop.peek(), lds.atree.peek()
    return lds.loop.peek(), lds.tree.peek()


def kattn_context(
    key: KAttnBuild, lds, args: dict, scratch, tag, layout: dict, layer=None, q_dev=False
) -> dict:
    """K-attn's context: LDS views, the mailbox, the scratch region and arguments. ``q_dev``: q is written
    earlier in this launch (the layer loop), so device-scope loads; else an earlier launch wrote it."""
    tid = fx.thread_idx.x
    mb = Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP)
    c = {
        "S": key.tokens,
        "QL": key.q_len,
        "NT": min(key.nt, (attn_rows(key.q_len) + 15) // 16),
        "tid": tid,
        "bid": role_bid(),
        "lane": tid % WAVE,
        "wave": tid // WAVE,
        **attention.lds_views(*_attn_views(lds)),
        "put": mb.put,
        "poll": mb.poll,
        "args": args,
        "trace_on": key.trace,
        "layer": layer,
        "KIND": key.kind,
        "kv_rows": key.kv_rows,
        "swa_rows": key.swa_rows,
        "kv5d": key.kv5d,
        "plan_in": key.plan_in,
        "q_dev": q_dev,
        "LV": key.lv,
        "RD": key.rd,
        "RG": key.rg,
        "OG_TAG": key.og_tag,
        "MSPLIT": key.msplit,
        "OREP": key.orep,
        "PART_K2": key.part_k2,
        "put_words": mb.put_words,
    }
    for region in (
        "attn_part",
        "attn_pflag",
        "attn_l2",
        "attn_l2flag",
        "attn_trace",
        "attn_plan",
        "attn_pre",
    ):
        c[region[5:]] = sreg(
            scratch, layout[region][0], region
        )  # "attn_part" -> c["part"]
    return c


def build_kattn(key: KAttnBuild):
    """``@flyc.jit`` launcher of K-attn for ``key.tokens`` rows, ``key.q_len`` a request."""
    S, QL, NT = key.tokens, key.q_len, key.nt
    assert QL in (1, 8) and S % QL == 0 and 1 <= S <= MAX_TOKENS
    row_tiles = (attn_rows(QL) + 15) // 16
    NT = min(NT, row_tiles)
    assert row_tiles % NT == 0, (row_tiles, NT)
    assert key.tp == TP and key.dev_gap == DEV_GAP, (key, TP, DEV_GAP)  # shapes from config.TP
    name = kernel_symbol(
        "muse_spark_kattn",
        **({"tp": key.tp} if key.tp != 8 else {}),
        s=S,
        q=QL,
        n=NT,
        f=key.fault_site,
        t=int(key.trace),
        **({"k": key.kind} if key.kind else {}),
        **({"hm": key.kv_rows} if key.kv_rows else {}),
        **({"hs": key.swa_rows} if key.swa_rows else {}),
        **({"kv": 5} if key.kv5d else {}),
        **({"pl": 1} if key.plan_in else {}),
        **({"lv": key.lv} if key.lv else {}),
        **({"rd": key.rd} if key.rd else {}),
        **({"rg": key.rg} if key.rg else {}),
        **({"ogt": 1} if key.og_tag else {}),
        **({"ms": key.msplit} if key.msplit != 1 else {}),
        **({"or": key.orep} if key.orep != 1 else {}),
        **({"pk": 1} if key.part_k2 else {}),
    )
    keyed = key_tuple(key, SOURCES)
    fault_site, fault_after = key.fault_site, key.fault_after
    layout = kattn_scratch_layout(S, QL)
    Loop, Tree = attention.kattn_lds(NT, key.kv5d, key.rd, key.rg, own_comb=bool(key.lv & (1 << 28)))

    @fx.union
    class Lds:
        loop: Loop  # type: ignore[valid-type]
        tree: Tree  # type: ignore[valid-type]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kattn(
        q: Int64,
        o: Int64,
        k_cache: Int64,
        v_cache: Int64,
        page_table: Int64,
        table_stride: Int32,  # int32 entries a request's row of the table
        table_bytes: Int32,  # the table's size: a key past the row reads page 0
        seq_lens: Int64,  # int32 / int64: the request's keys before this step's rows
        lens64: Int32,  # seq_lens is int64
        extra: Int32,  # keys past seq_lens (the step's rows a verify adds: QL; 0 for decode)
        window: Int32,  # the sliding window (keys), 0 for full attention
        part_in: Int32,  # keys a partition (a multiple of CHUNK); 0: sized here
        scale_bits: Int32,  # the softmax scale, f32 bits
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
    ):
        with guard.scope(
            guard.Guard(epoch, fault_site=fault_site or None, fault_after=fault_after)
        ):
            lds = fx.SharedAllocator().allocate(Lds)
            args = {
                "q": q, "o": o, "k_cache": k_cache, "v_cache": v_cache, "page_table": page_table,
                "table_stride": table_stride, "table_bytes": table_bytes, "seq_lens": seq_lens,
                "lens64": lens64, "extra": extra, "window": window, "part_in": part_in,
                "scale_bits": scale_bits,
            }  # fmt: skip
            c = kattn_context(
                key, lds, args, scratch, step_tag(epoch, layer), layout, layer=layer
            )
            attention.run_kattn(c)

    @flyc.jit
    def launch(
        q: Int64,
        o: Int64,
        k_cache: Int64,
        v_cache: Int64,
        page_table: Int64,
        table_stride: Int32,
        table_bytes: Int32,
        seq_lens: Int64,
        lens64: Int32,
        extra: Int32,
        window: Int32,
        part_in: Int32,
        scale_bits: Int32,
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kattn(
            q, o, k_cache, v_cache, page_table, table_stride, table_bytes, seq_lens, lens64,
            extra, window, part_in, scale_bits, scratch, epoch, layer,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


class PlanBuild(msgspec.Struct, frozen=True):
    """The attention plan launch of a step of ``tokens`` rows, ``q_len`` a request (``nt`` as the attention's)."""

    tokens: int
    q_len: int = 8
    nt: int = 2
    tp: int = TP  # the TP size the shapes are built for (config.TP): keys the FlyDSL cache, which hashes sources only
    # (K-attn lv bit 29, PI; q_len 8) the launch also stages every CTA's prologue block of both layer kinds
    # (``attention.run_attn_plan_pi``): BLOCKS CTAs, and the full / sliding page tables as arguments
    pre: bool = False


def _plan_shape(key: PlanBuild):
    """A plan build's (tokens, q_len, row tiles): all from ``key``, which ``keyed`` holds."""
    S, QL = key.tokens, key.q_len
    return S, QL, min(key.nt, (attn_rows(QL) + 15) // 16)


def build_attn_plan(key: PlanBuild):
    """``@flyc.jit`` launcher of the step's attention plan (``attention.run_attn_plan``): one wave computes the
    partition and every request's partition count of both layer kinds and stores them in K-attn's scratch
    (``attn_plan``), where the step's attention launches built with ``plan_in`` load them. Once a step, ahead of
    its first attention."""
    S, QL, NT = _plan_shape(key)
    assert QL in (1, 8) and S % QL == 0 and 1 <= S <= MAX_TOKENS
    assert key.tp == TP, (key.tp, TP)  # shapes from config.TP
    if key.pre:
        assert QL == 8, key  # (the blocks follow the q_len 8 builds' job map)
        return _build_attn_plan_pi(key)
    name = kernel_symbol(
        "muse_spark_attn_plan",
        **({"tp": key.tp} if key.tp != 8 else {}), s=S, q=QL, n=NT)
    keyed = key_tuple(key, SOURCES)
    off = kattn_scratch_layout(S, QL)["attn_plan"][0]

    @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
    def plan(
        seq_lens: Int64,  # int32 / int64: the request's keys before this step's rows
        lens64: Int32,  # seq_lens is int64
        extra: Int32,  # keys past seq_lens (the step's rows a verify adds: QL; 0 for decode)
        window: Int32,  # the sliding layers' window (keys)
        part_in: Int32,  # keys a partition (a multiple of CHUNK); 0: sized here
        scratch: Int64,  # K-attn's scratch
    ):
        a = {
            "seq_lens": seq_lens,
            "lens64": lens64,
            "extra": extra,
            "window": window,
            "part_in": part_in,
        }
        attention.run_attn_plan(S, QL, NT, a, sreg(scratch, off, "attn_plan"))

    @flyc.jit
    def launch(
        seq_lens: Int64,
        lens64: Int32,
        extra: Int32,
        window: Int32,
        part_in: Int32,
        scratch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        plan(seq_lens, lens64, extra, window, part_in, scratch).launch(
            grid=(1,), block=(WAVE,), stream=stream
        )

    return launch


def _build_attn_plan_pi(key: PlanBuild):
    """(PlanBuild.pre) The plan launch with the staged prologue blocks: BLOCKS CTAs; the plan launch's arguments,
    then the full and the sliding layers' page tables (address, row stride in ids, bytes)."""
    S, QL, NT = _plan_shape(key)
    name = kernel_symbol(
        "muse_spark_attn_plan",
        **({"tp": key.tp} if key.tp != 8 else {}), s=S, q=QL, n=NT, pi=1)
    keyed = key_tuple(key, SOURCES)
    lay = kattn_scratch_layout(S, QL)
    off, pre_off = lay["attn_plan"][0], lay["attn_pre"][0]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def plan(
        seq_lens: Int64,
        lens64: Int32,
        extra: Int32,
        window: Int32,
        part_in: Int32,
        scratch: Int64,
        full_pt: Int64,  # the full layers' page table (int32 ids, ``full_stride`` a request)
        full_stride: Int32,
        full_bytes: Int32,
        swa_pt: Int64,  # the sliding layers' page table
        swa_stride: Int32,
        swa_bytes: Int32,
    ):
        a = {
            "seq_lens": seq_lens,
            "lens64": lens64,
            "extra": extra,
            "window": window,
            "part_in": part_in,
            "full_pt": full_pt,
            "full_stride": full_stride,
            "full_bytes": full_bytes,
            "swa_pt": swa_pt,
            "swa_stride": swa_stride,
            "swa_bytes": swa_bytes,
        }
        attention.run_attn_plan_pi(
            S, QL, NT, a, sreg(scratch, off, "attn_plan"), sreg(scratch, pre_off, "attn_pre")
        )

    @flyc.jit
    def launch(
        seq_lens: Int64,
        lens64: Int32,
        extra: Int32,
        window: Int32,
        part_in: Int32,
        scratch: Int64,
        full_pt: Int64,
        full_stride: Int32,
        full_bytes: Int32,
        swa_pt: Int64,
        swa_stride: Int32,
        swa_bytes: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        plan(
            seq_lens, lens64, extra, window, part_in, scratch, full_pt, full_stride, full_bytes, swa_pt,
            swa_stride, swa_bytes,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


def k1_late(tokens: int, npes: int, yd: bool = True) -> list:
    """A merged launch's CTAs that reach the next K1 late, [(first CTA, count)]: the
    boundary CTAs and, where the others can hold their tiles, the active unpool CTAs
    (``ffn.k3_bases``); the GEMV spreads over the others (``pre_attn.spread_tiles``)."""
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn
    from sgl_amd_mono.muse_spark.gfx1250.stages.pre_attn import spread_max_tiles

    b = ffn.k3_bases(tokens, npes, yd)  # (yd: the K3 key's ``build_k3.yd_build``; K3_DRF only)
    # (K3_DRF: the first 2 S fin CTAs hold the bnd tasks and as many re-arming die-0 copies)
    late = [(b["bnd0"], tokens * (2 if b.get("drf", False) and b["bnd0"] else 1)), (b["unp0"], b["unp_jobs"])]
    # Where the fin CTAs are few (plain decode below 8 rows) the unpool CTAs fit below BLOCKS, and the rule below
    # would leave the GEMV to the few CTAs left (slower than with every CTA but the boundary's); the unpool ends
    # well before the boundary's x. SGLANG_AMD_MONO_K1_LATE_UNP=1 keeps the unpool CTAs out.
    spread_all = os.environ.get("SGLANG_AMD_MONO_K1_LATE_UNP", "0") != "1"
    if (
        spread_all
        or b["unp0"] + b["unp_jobs"] > BLOCKS
        or spread_max_tiles(late) > SPREAD_TILES_MAX
    ):
        late = late[
            :1
        ]  # (wider steps: the unpool CTAs keep their part; the registers cap a CTA's tiles)
    if BND2 and tokens == 8 and b["bnd0"] == 8 and late == [(8, 8)]:
        late = [(8, 16)]  # (layout.BND2) the second bnd copies, CTAs 16 .. 23, take no GEMV tiles either
    return late


SPREAD_TILES_MAX = 14  # row tiles a CTA's GEMV holds in flight at most (two VGPR quads a tile and k-step)
BX_GAP = 2  # (layout.BX) the wave sums' re-poll s_sleep (one polling wave a K1 CTA: a light hop)

# SGLANG_AMD_MONO_MUSE_TB (merged layer ``build_layer``; opt-in, default 0; a bit mask: 1 K2, 2 K3, 4 the next K1):
# the stage's tid / lane / wave from an opaque copy of the thread id taken at the stage's start (the loop's
# ``_rebind_tb``), so the compiler cannot merge a stage's thread-derived values (tid & 3, lane, ...) with the ones
# the attention computes at the entry and keep them live, spilled, through the earlier stages. The same values in
# the same order: bitwise.
MUSE_TB = int(os.environ.get("SGLANG_AMD_MONO_MUSE_TB", "0"))
assert 0 <= MUSE_TB <= 7, MUSE_TB


def rebind_tid(c) -> None:
    """``c``'s tid / lane / wave from an opaque copy of the thread id (``MUSE_TB``), masked to the block so the
    divisions stay shifts."""
    t = pin_add(fx.thread_idx.x, 0) & fx.Int32(THREADS - 1)
    c["tid"] = t
    c["lane"] = t & fx.Int32(WAVE - 1)
    c["wave"] = t >> fx.Int32(WAVE.bit_length() - 1)


# ---------------------------------------------------------------- the role table (campaign contract 7)
# One source, per hand-off window of a merged layer, of which CTAs GATE the window and which are BULK. A gating CTA has
# no async copies or bulk loads of its own in flight when it polls the window's gate (contracts.md 8.3 / 8.4: its poll
# would return only after them, ~72 GB/s/CU); a bulk CTA may stream weights for a later window meanwhile. gating and
# bulk partition range(BLOCKS) in every window. A window not listed below has every CTA gating (no bulk until its owner
# measures one). Lanes take their roles from here, not from bid constants of their own.
ROLE_WINDOWS = ("k1_x", "k1_gemv", "attn", "k2_o", "k2_front", "k3_stream", "k3_tail")


def _bids(spans) -> frozenset:
    return frozenset(b for a0, n in spans for b in range(a0, min(a0 + n, BLOCKS)))


def role_table(kind: str, S: int, npes: int = TP) -> dict:
    """{window: {"gating": frozenset of bids, "bulk": frozenset of bids}} of a merged layer at ``S`` rows (``kind``:
    "sliding" / "full" / ""). Host-side and static.
    - k1_x (the bnd's x -> the next K1): gating = the bnd CTAs (and the active unpool CTAs where ``k1_late`` keeps them
      out): they poll the unpool AG and run the norms; bulk = every other CTA: its K1 tiles stream into its LDS before
      x (pre_attn.K1_RES) and it polls x with nothing of its own in flight.
    - k1_gemv (the GEMV partials -> the head / gate tasks): gating = the head and gate CTAs (they poll the partials);
      bulk = the rest (free for the next attention's prefetch).
    - attn (sliding, <= 8 rows): gating = bids 0 .. 39 and 224 .. 255 (the attention CTAs in the s14 sliding trace,
      kernels 08:2xZ); bulk = 40 .. 223. Under S1 (ATTN_LV bit 20) 0 .. 79 and 224 .. 255."""
    from sgl_amd_mono.muse_spark.gfx1250.layout import GATE_TASKS, HEAD_TASKS, HT0

    every = frozenset(range(BLOCKS))
    gate = {
        "k1_x": _bids(k1_late(S, npes)),
        "k1_gemv": _bids([(HT0, HEAD_TASKS + GATE_TASKS)]),
    }
    if kind == "sliding" and S <= 8:
        # (S1, attention lv bit 20: one row tile a task, twice the tasks -> 80 attention CTAs, bids 0 .. 79. In a
        # merged layer they run at the next launch's entry, K1_RES's slots at this launch's end: no shared window)
        na = 80 if ATTN_LV & (1 << 20) else 40
        gate["attn"] = frozenset(range(na)) | frozenset(range(224, BLOCKS))
    out = {}
    for w in ROLE_WINDOWS:
        g = gate.get(w, every)
        out[w] = {"gating": g, "bulk": every - g}
    return out


def is_gating(c, window: str, kind: str = ""):
    """The traced test ``bid in role_table(kind, S)[window]["gating"]`` (contiguous spans compare as ranges)."""
    g = sorted(role_table(kind, c["S"])[window]["gating"])
    bid = c["bid"]
    if not g:
        return bid < 0
    spans, a0, prev = [], g[0], g[0]
    for b in g[1:]:
        if b != prev + 1:
            spans.append((a0, prev + 1))
            a0 = b
        prev = b
    spans.append((a0, prev + 1))
    t = None
    for lo, hi in spans:
        u = (bid >= lo) & (bid < hi)
        t = u if t is None else (t | u)
    return t


# SGLANG_AMD_MONO_MUSE_NOSCAL=1 (opt-in; MONO-A M-dev D5): the merged layer compiles with
# amdgpu-scalarize-global-loads=False. LLVM otherwise turns uniform plain global loads into s_load, and that choice
# moves the whole body's register allocation (ROCm/ATOM 337348ee1: two compile states of one source, 43% of the
# instructions different). The same loads and arithmetic: the outputs are the same bits.
NOSCAL = os.environ.get("SGLANG_AMD_MONO_MUSE_NOSCAL", "0") == "1"


class LayerBuild(msgspec.Struct, frozen=True):
    """A whole-layer build: the step's row count and rows a request, the TP / EP
    size, whether the next layer's K1 ends the launch, whether the FFN boundary is
    the last layer's, and the fault injection site."""

    tokens: int
    q_len: int = 8
    npes: int = 8
    next_k1: bool = True
    last: bool = False
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    # (FP8R) the pooler and unpooler as packed W8A16 copies, replicated; in the key (symbol p8)
    fp8_dense: bool = FP8R
    tpx: bool = False  # TP experts (``K3Build.tpx``)
    defer_k1: bool = (
        False  # the next K1 folds the FFN boundary's norms itself (needs next_k1)
    )
    xq_pre: bool = True  # K2's xn hands K3 the expert input as MXFP4 blocks (S <= 16; K3Build.xq_pre)
    ug_dyn: bool = (
        False  # K3's ug items from a launch-wide queue (with xq_pre; K3Build.ug_dyn)
    )
    pshard: bool = (
        False  # the pooler sharded by rows over the ranks (K2Build.pshard; npes 4 or 8)
    )
    kshard: bool = False  # the K-sharded boundary (K2Build.kshard; with pshard, 8 rows at npes == 8)
    kind: str = (
        ""  # "sliding": the sliding layers' own build (KAttnBuild.kind); "": any layer
    )
    kv_rows: int = 0  # the full layers' KV pool rows when head-major (the K1 writes, the full layers' reads; 0: NHD)
    swa_rows: int = 0  # the sliding layers' (SWA) KV pool rows when head-major (K1's SWA writes, the sliding reads; 0: NHD)
    kv5d: bool = False  # bf16 KV in SGLang's vectorized_5d layout, 64-key pages (K1Build / KAttnBuild.kv5d)
    pf: bool = False  # before the next K1, warm each XCD's L2 with the next layer's kernel code (code_prefetch)
    plan_in: bool = False  # the attention's partition plan comes from the plan launch (KAttnBuild.plan_in)
    bf16_exp: bool = False  # bf16 experts in place (layers 0 and 61: K3Build.bf16_exp)
    buddy: bool = False  # ring-buddy experts (K3Build.buddy; the runner passes ffn.K3_BUDDY_ENV): in the key
    rlocal: int = 0  # every expert's router logits on every rank (K2Build.rlocal: 16 or 32 router CTAs a K part)
    rskip: bool = False  # CTAs without a router job skip the router weight loads (K2Build.rskip)
    rw_early: bool = False  # the router weights loaded before the x wait (K2Build.rw_early)
    pfirst: bool = False  # the pooler groups before the router job (K2Build.pfirst)
    # the merge -> K2 o hand-off as tagged og pairs (KAttnBuild and K2Build.og_tag) and merge jobs a row tile
    # (KAttnBuild and K2Build.msplit): both halves of the launch from these fields
    og_tag: bool = False
    msplit: int = 1
    og_skew: bool = False  # the og rows' LDS token pitch skewed by 16 B (K2Build.og_skew)
    bfree: bool = False  # (pshard) the boundary CTAs without a router / pooler job (K2Build.bfree)
    part_k2: bool = False  # (S3; KAttnBuild and K2Build.part_k2) K2 merges the attention's TGP partials itself
    # the DFlash aux capture in the FFN boundary (``ffn.store_aux``): the aux row stride in bf16 elements (the
    # captures x HIDDEN), the layer's slot address in ``arg_pad`` (0: the layer captures nothing). 0: not built
    aux_ld: int = 0
    fold: bool = False  # the pooler / router folded into the o all-reduce (K2Build.fold; the fold weights in arg_pad)
    tp: int = TP  # the TP size the shapes are built for (config.TP): keys the FlyDSL cache, which hashes sources only
    k3_wave: int = K3_WAVE  # SGLANG_AMD_MONO_K3_WAVE (K3's item form: 2 served): read at import, so in the key
    peer_gap: int = PEER_GAP  # device.PEER_GAP (the peer polls' s_sleep): read at import, so in the key
    dev_gap: int = DEV_GAP  # device.DEV_GAP (the device-scope polls' s_sleep): read at import, so in the key
    rot: str = ROT  # device.ROT (the CTA role rotation, SGLANG_AMD_MONO_MUSE_ROT): read at import, so in the key
    ipf: str = IPF  # device.IPF (the waits' I$ prefetch windows, SGLANG_AMD_MONO_MUSE_IPF_KB): read at import, so in the key
    novopd: bool = NOVOPD  # device.NOVOPD (no VOPD pairing): read at import, so in the key
    pfen: bool = PFEN  # device.PFEN (MODE.SCALAR_PREFETCH_EN at entry): read at import, so in the key
    kvt: bool = KVT  # device.KVT (sliding builds: K1 touches the next layer's window K / V into MALL): read at import, so in the key
    qdie: bool = QDIE  # device.QDIE (K1's q head tasks on their KV head's die): read at import, so in the key
    crfix_ogr: bool = CRFIX_OGR  # device.CRFIX_OGR (the o tasks' og B operands straight into VGPRs): read at import, so in the key
    axr: bool = ATTNX_RTE  # device.ATTNX_RTE (sliding 8-row builds: attention_vr's rte form): read at import, so in the key
    crfix_k1f: bool = CRFIX_K1F  # device.CRFIX_K1F (K1's A fragments before the x poll): read at import, so in the key
    domh_late: int = DOMH_LATE  # device.DOMH_LATE (CRFIX_DOMH's split by arrival): read at import, so in the key
    crfix_domh: bool = CRFIX_DOMH  # device.CRFIX_DOMH (K1's tasks and their partials by die): read at import, so in the key
    crfix_psn: bool = CRFIX_PSN  # device.CRFIX_PSN (K1's partials as sentinel words): read at import, so in the key
    k1w: int = K1W  # config.K1W (the next K1's weight form, FP8QKV): read at import, so in the key
    noscal: bool = NOSCAL  # NOSCAL (amdgpu-scalarize-global-loads=False): read at import, so in the key
    mgap: bool = MGAP  # device.MGAP (the sliding merge poll's s_sleep at DEV_GAP): read at import, so in the key
    crec: bool = CREC  # device.CREC (observe-only c record, word ROT_SEEN): read at import, so in the key
    # (B1, R3 arm 2) where the launch boundary sits. "": the attention, K2, K3 and the next K1 (today). The cut after
    # K2's o push (``post_attn.run_k2`` parts "pre" / "post"): "head" = the attention and K2's o stages (a step's
    # first layer); "mid" = K2's rest, K3, the next K1 (its head / gate tasks flag ``k1_done``), every CTA's wait on
    # those flags, then the NEXT layer's attention and o stages; "tail" = K2's rest, K3 and (``next_k1``) the next K1.
    # A mid launch's attention-side arguments are the next layer's: k_cache / v_cache (= this layer's k_cache1 /
    # v_cache1), page_table, table_stride, table_bytes, window, scale_bits and w_o; everything else is this layer's
    # (K2's rest and K3 read none of those). Its attention reads q from this launch (device scope, ``q_dev``)
    cut: str = ""
    # (B1 v1, cut "mid") the next attention's prologue before the K1 wait: its plan, its first task's page ids and
    # head chunk copies (an old chunk), then the k1_done wait inside the attention (``attention.run_kattn``'s k1_wait)
    b1_hoist: bool = False
    # (NEXTL) this launch's next K1 publishes k1_done (device-scope outputs); a sliding build's attention also waits
    # for its own layer's k1_done (the previous launch's K1) and reads Q at device scope: ``NEXTL`` above
    nextl: bool = bool(NEXTL)
    qp: int = NEXTL_QP  # (NEXTL QP) the k1_done wait's post-wait options (bit 2: the task-less CTAs' lazy wait)
    nxf: bool = NEXTL_FDF  # (NEXTL_FDF: read at import, so in the key) the full split builds consume k1_done too
    # (NEXTL BND-XS, layout.K1_XSN: read at import, so in the key) x through the sentinel words, re-armed at K3 entry
    xsn: bool = K1_XSN
    # (NEXTL_XSP, layout.K1_XSP: read at import, so in the key) K1's sentinel x poll with two rounds in flight
    xsp: bool = K1_XSP
    # (ATTNX_OGS, layout.ATTNX_OGS: read at import, so in the key) the rte og rows through the sentinel words, re-armed by
    # the next K1's head / gate task CTAs (parity (layer + 1) & 1: ``k1_ogs_task_rearm``)
    axo: bool = ATTNX_OGS
    # (K2_XINS, layout.K2_XINS: read at import, so in the key) the xn's MX FP8 input as sentinel words K3 polls; the next
    # K1's head / gate task CTAs re-arm parity (layer + 1) & 1 (``k1_xins_task_rearm``)
    xins: bool = K2_XINS
    # (ATTNX_OSR, post_attn.OSR: read at import, so in the key) the o all-reduce as sentinel words in two layer-parity
    # copies of ``attn`` (re-armed by the boundary after its ss put)
    osr: bool = ATTNX_OSR
    # (ATTNX_RIPF, device.ATTNX_RIPF: read at import, so in the key) the rte stage's entry I$ window, KB (0 off)
    ripf: int = ATTNX_RIPF
    # (ATTNX_PFREP, device.ATTNX_PFREP: read at import, so in the key) the next-launch code prefetch per base die (with pf)
    pfrep: int = ATTNX_PFREP
    # (ATTNX_OROT, device.ATTNX_OROT: read at import, so in the key) the 8-row o round as sentinel words in per-layer
    # slots rotated by step. 3: the 8-row build's boundary threads re-arm the words they polled at the launch's end
    # (orot_tail). 1 / 2 (screen only): every width's merged build re-arms its layer's next-step slot (1: after the
    # attention stage, 2: at the launch's entry)
    orot: int = ATTNX_OROT
    # (layout.BX: read at import, so in the key) a merged launch with a next K1: the boundary as one hand-off (no bnd
    # task, no x hop: ``pre_attn.bx_x`` / ``bx_store``)
    bx: int = BX
    # (layout.K1PR: read at import, so in the key) the next K1's paced ring (KB of async copies in flight a CTA; 0: off)
    k1pr: int = K1PR


# The code prefetch's table, past K1's scratch: entry (tokens, layer) = the code (address, bytes) of the kernel the
# next layer launches, filled by the runner once that kernel is loaded (0 bytes: nothing). A kernel switch (the
# sliding / full builds alternate) waits for instruction fetch from HBM otherwise: the other build's code
# has left L2. The warm-up only reads: exact.
def pf_table_offset() -> int:
    return (scratch_bytes(k1_scratch_layout()) + 255) // 256 * 256


def pf_table_bytes() -> int:
    return (MAX_TOKENS + 1) * LAYER_SLOTS * 16


def pf_entry(tokens: int, layer: int) -> int:
    return pf_table_offset() + (tokens * LAYER_SLOTS + layer) * 16


@flyc.jit
def prefetch_code(entry, lds_ptr, bid):
    """Wave 0 of each CTA: the table entry by a scalar load, then one 4 B async LDS copy a 128 B line of the
    code (line bid * WAVE + lane) into a dead LDS word; lanes past the code's bytes (and 0 bytes) read
    nothing. Nothing waits on the copy: it only warms L2 (the launch's end drains it)."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl.expr.typing import as_ir_value

    from sgl_amd_mono.muse_spark.gfx1250.device import lds_dma_4

    tid = fx.thread_idx.x
    if tid < WAVE:
        v4 = llvm.inline_asm(
            ir.VectorType.get([4], ir.IntegerType.get_signless(32)),
            [as_ir_value(fx.Int64(entry))],
            "s_load_b128 $0, $1, 0x0\n\ts_wait_kmcnt 0x0",
            "=s,s",
            has_side_effects=True,
        )
        w = fx.Vector(v4, (4,), fx.Int32)
        addr = (fx.Int64(w[1]) << 32) | fx.Int64(fx.Uint32(w[0]))
        voff = (bid * WAVE + tid) * 128
        if voff < w[2]:
            lds_dma_4(addr, lds_ptr, voff)


@flyc.jit
def prefetch_code_rep(entry, lds_ptr, nent: int):
    """(ATTNX_PFREP) ``prefetch_code`` with every base die covering the whole code: wave 0 of the block of rank k on its
    die copies lines k WAVE + lane + j DIE_BLOCKS WAVE (j < PFREP_PASSES) of table entry ``entry`` and, at ``nent`` 2,
    of the entry after it (the code two layers on). Lines at or past an entry's bytes read nothing. Nothing waits on
    the copies: they only warm L2 (the launch's end drains them)."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl.expr import range_constexpr
    from flydsl.expr.typing import as_ir_value

    from sgl_amd_mono.muse_spark.gfx1250.device import lds_dma_4
    from sgl_amd_mono.muse_spark.gfx1250.die import DIE_BLOCKS, die_pos

    tid = fx.thread_idx.x
    if tid < WAVE:
        _, k = die_pos()
        for e in range_constexpr(nent):
            v4 = llvm.inline_asm(
                ir.VectorType.get([4], ir.IntegerType.get_signless(32)),
                [as_ir_value(fx.Int64(entry) + fx.Int64(16 * e))],
                "s_load_b128 $0, $1, 0x0\n\ts_wait_kmcnt 0x0",
                "=s,s",
                has_side_effects=True,
            )
            w = fx.Vector(v4, (4,), fx.Int32)
            addr = (fx.Int64(w[1]) << 32) | fx.Int64(fx.Uint32(w[0]))
            for j in range_constexpr(PFREP_PASSES):
                voff = ((k + j * DIE_BLOCKS) * WAVE + tid) * 128
                if voff < w[2]:
                    lds_dma_4(addr, lds_ptr, voff)


PFREP_PASSES = 2  # (ATTNX_PFREP) 2 x DIE_BLOCKS x WAVE lines of 128 B a die: 512 KB at 256 blocks


@flyc.jit
def prefetch_code_at(entry, lds_byte, bid, lim: int):
    """``prefetch_code`` with its dead words at LDS byte address ``lds_byte`` (Int32, 4 B a lane), on the CTAs
    below ``lim`` only (``pre_attn.pf_alias``: K1_RES's slot tail)."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl.expr.typing import as_ir_value

    from sgl_amd_mono.muse_spark.gfx1250.device import async_copy4

    tid = fx.thread_idx.x
    if (tid < WAVE) & (bid < lim):
        v4 = llvm.inline_asm(
            ir.VectorType.get([4], ir.IntegerType.get_signless(32)),
            [as_ir_value(fx.Int64(entry))],
            "s_load_b128 $0, $1, 0x0\n\ts_wait_kmcnt 0x0",
            "=s,s",
            has_side_effects=True,
        )
        w = fx.Vector(v4, (4,), fx.Int32)
        addr = (fx.Int64(w[1]) << 32) | fx.Int64(fx.Uint32(w[0]))
        voff = (bid * WAVE + tid) * 128
        if voff < w[2]:
            async_copy4(addr + fx.Int64(voff), lds_byte + tid * 4)


PF_ALIAS_SITE = 4000  # the error word's site of the fail-stop below (not a wait site: none is consumed)


def pf_alias_stop():
    """A CTA that prefetches holds a tile in slot RES_RING - 1 (``pre_attn.pf_alias``'s build-time spread disagrees
    with the launch's): the prefetch's words would land in a tile it reads. Fail-stop (the guard's error word and
    the peers' flags, or the null-page store without a guard)."""
    g = guard.current()
    if g is None:
        guard.stop_launch()
    else:
        g.fail(PF_ALIAS_SITE)


def build_layer(key: LayerBuild):
    """``@flyc.jit`` launcher of a whole MXFP4 layer: the attention, K2, K3 and,
    with ``key.next_k1``, the next layer's K1, in one launch for ``key.tokens``
    rows, ``key.q_len`` a request, on a rank of a ``key.npes``-way TP / EP group.

    Every stage boundary is a mailbox flag: the attention's merge tasks flag each
    (request, KV head, row tile)'s o rows for K2's og tasks; K2's route / xn tasks
    flag each token for K3; K3's boundary task flags each token's x for the next
    layer's K1 (under that layer's tag). The LDS is the union of the stages' (a
    CTA is done with a stage's rows before it starts the next); the stages'
    scratch regions stay separate. A CTA runs the next layer's K1 only after its
    K3 stages, which every CTA's attention and K2 stages precede (K3's chain of
    flags runs through every token's route and expert input), so K1's q / g
    outputs are written after every read of this layer's.
    """
    from sgl_amd_mono.muse_spark.gfx1250.build_k2 import K2Build, k2_context
    from sgl_amd_mono.muse_spark.gfx1250.build_k3 import K3Build, k3_context, yd_build
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn, post_attn
    from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import (
        k2_scratch_layout,
        sym_bytes,
    )

    S, QL, W, next_k1, last = key.tokens, key.q_len, key.npes, key.next_k1, key.last
    assert (
        1 <= S <= MAX_TOKENS
        and S % QL == 0
        and QL in (1, 8)
        and 1 <= W <= guard.FLAG_WORDS
    )
    assert key.tp == TP, (key.tp, TP)  # shapes from config.TP
    assert key.k3_wave == K3_WAVE and key.peer_gap == PEER_GAP and key.dev_gap == DEV_GAP, (
        key, K3_WAVE, PEER_GAP, DEV_GAP)  # fmt: skip
    assert (key.rot, key.ipf, key.novopd, key.mgap, key.crec) == (ROT, IPF, NOVOPD, MGAP, CREC), key  # (read by the stages)
    assert (key.pfen, key.noscal, key.kvt, key.qdie, key.crfix_ogr, key.axr, key.crfix_k1f, key.crfix_domh, key.crfix_psn) == (PFEN, NOSCAL, KVT, QDIE, CRFIX_OGR, ATTNX_RTE, CRFIX_K1F, CRFIX_DOMH, CRFIX_PSN), key
    assert key.k1w == K1W, (key.k1w, K1W)
    assert key.domh_late == DOMH_LATE, (key.domh_late, DOMH_LATE)
    assert not (key.crfix_domh and key.qdie), "CRFIX_DOMH places the q head tasks by die itself (QDIE's placement)"
    ipf_main, ipf_k1 = ipf_windows(key.ipf)
    name = kernel_symbol(
        "muse_spark_layer",
        **({"tp": key.tp} if key.tp != 8 else {}), s=S, q=QL, w=W, n=int(next_k1), l=int(last), f=key.fault_site, t=int(key.trace), p8=int(key.fp8_dense), x=int(key.tpx), d=int(key.defer_k1 and next_k1), xq=int(key.xq_pre and S <= 16 and not key.bf16_exp), u=int(key.ug_dyn and key.xq_pre and S == 16 and not key.bf16_exp), ps=int(key.pshard), ks=int(key.kshard), **({"k": key.kind} if key.kind else {}), **({"hm": key.kv_rows} if key.kv_rows else {}), **({"hs": key.swa_rows} if key.swa_rows else {}), **({"kv": 5} if key.kv5d else {}), **({"pf": 1} if key.pf and next_k1 else {}), **({"pl": 1} if key.plan_in else {}), **({"bf": 1} if key.bf16_exp else {}), **({"bud": 1} if key.buddy else {}), **({"rl": key.rlocal} if key.rlocal else {}), **({"rs": 1} if key.rskip else {}), **({"re": 1} if key.rw_early else {}), **({"pq": 1} if key.pfirst else {}), **({"ogt": 1} if key.og_tag else {}), **({"ms": key.msplit} if key.msplit != 1 else {}), **({"sk": 1} if key.og_skew else {}), **({"bfr": 1} if key.bfree else {}), **({"ax": key.aux_ld} if key.aux_ld else {}), **({"rot": key.rot} if key.rot else {}), **({"ipf": key.ipf.replace(",", "_")} if key.ipf else {}), **({"nvd": 1} if key.novopd else {}), **({"pe": 1} if key.pfen else {}), **({"kvt": 1} if key.kvt and key.kind == "sliding" else {}), **({"qd": 1} if key.qdie else {}), **({"cog": 1} if key.crfix_ogr else {}), **({"axr": 1} if key.axr and key.kind == "sliding" else {}), **({"k1f": 1} if key.crfix_k1f and next_k1 else {}), **({"dmh": 1 + key.domh_late} if key.crfix_domh and next_k1 else {}), **({"psn": 1} if key.crfix_psn and next_k1 else {}), **({"nsc": 1} if key.noscal else {}), **({"mg": 1} if key.mgap else {}), **({"cr": 1} if key.crec else {}), **({"fd": 1} if key.fold else {}), **({"pk": 1} if key.part_k2 else {}), **({"cut": key.cut} if key.cut else {}), **({"bh": 1} if key.b1_hoist else {}), **({"nx": 1 + 2 * int(key.kind == "sliding" or (key.nxf and key.kind == "full"))} if key.nextl else {}), **({"qp": key.qp if key.kind == "sliding" else key.qp & 1} if key.nextl and (key.qp & 1 or (key.qp and key.kind == "sliding")) else {}), **({"kvp": 1} if key.nextl and key.qp & 4 and next_k1 else {}), **({"xs": 1} if key.xsn else {}), **({"xsp": 1} if key.xsp else {}), **({"axo": 1} if key.axo else {}), **({"osr": 1} if key.osr else {}), **({"orot": key.orot} if key.orot else {}), **({"xi": 1} if key.xins else {}), **({"bx": key.bx} if key.bx and next_k1 else {}), **({"kpr": key.k1pr} if key.k1pr and next_k1 else {}), **({"rip": key.ripf} if key.ripf and key.axr and key.kind == "sliding" and S == QL == 8 else {}), **({"pr": key.pfrep} if key.pfrep and key.pf and next_k1 else {}), **({"k1w": key.k1w} if key.k1w and next_k1 else {}))  # fmt: skip
    keyed = key_tuple(key, SOURCES)
    cut = key.cut
    assert cut in ("", "head", "mid", "tail"), cut
    assert key.bx == BX and key.k1pr == K1PR, (key.bx, BX, key.k1pr, K1PR)  # (read at import by the stages)
    # (B1) the attention side of a cut launch: today's unfolded boundary (``run_k2``'s parts), no S3 partials in K2,
    # no QH diagnostic (it reads the previous launch's K1 partials), the next K1 not deferred; a mid launch has one
    assert not cut or not (key.fold or key.part_k2 or key.defer_k1), key
    assert cut != "mid" or next_k1, "a mid launch runs the next K1"
    assert cut != "head" or not next_k1, "a head launch ends at K2's o push"
    assert not key.b1_hoist or (cut == "mid" and key.kind == "sliding"), "b1_hoist: mid launches, the sliding build"
    # (NEXTL) producer: the next K1 flags k1_done; consumer (sliding builds): the attention waits for them ("nx3")
    assert key.xsn == K1_XSN and key.xsp == K1_XSP and (not key.xsn or not cut), (key.xsn, K1_XSN, cut)  # (NEXTL_XS: merged launches)
    # (ATTNX_OGS) with rte, merged launches; this build's rte attention hands og through the sentinel words (and its K2
    # polls them) when attention_vr runs here: a sliding build at one request of 8 rows
    # (ATTNX_OSR) merged per-layer launches with the one-stage boundary (no fold, no cut: a cut K2 part runs another
    # launch's boundary)
    assert key.osr == ATTNX_OSR and (not key.osr or (not key.fold and not cut)), (key.osr, ATTNX_OSR, key.fold, cut)
    # (ATTNX_RIPF / ATTNX_PFREP: read at import, so in the key)
    assert (key.ripf, key.pfrep) == (ATTNX_RIPF, ATTNX_PFREP), (key.ripf, key.pfrep, ATTNX_RIPF, ATTNX_PFREP)
    # (ATTNX_OROT) merged per-layer launches with the one-stage boundary (not the fold, not cut launches)
    assert key.orot == ATTNX_OROT and (not key.orot or (not key.fold and not cut)), (key.orot, ATTNX_OROT, key.fold, cut)
    # (the sentinel o round: 8-row builds. OROT 3: they re-arm what they read (orot_tail); 1 / 2: every build re-arms
    # its layer's next-step slot)
    orot_on = bool(key.orot) and S == OROT_T
    assert key.axo == ATTNX_OGS and (not key.axo or (key.axr and not cut and not key.defer_k1)), (
        key.axo, ATTNX_OGS, key.axr, cut, key.defer_k1)  # fmt: skip
    ogs_on = key.axo and key.kind == "sliding" and S == QL == 8
    # (K2_XINS) merged per-layer launches (no cut: the xn and K3 of a layer in one launch); the MX FP8 layers only
    assert key.xins == K2_XINS and (not key.xins or not cut), (key.xins, K2_XINS, cut)
    xins_on = key.xins and key.xq_pre and S <= 16 and not key.bf16_exp
    nx_prod = key.nextl and next_k1
    assert key.nxf == NEXTL_FDF, (key.nxf, NEXTL_FDF)
    nx_cons = key.nextl and (key.kind == "sliding" or (key.nxf and key.kind == "full"))
    nx_sl = nx_cons and key.kind == "sliding"  # (the NEXTL QP forms: the sliding consumer's)
    # (layout.BX) a whole merged launch with a next K1 that is not deferred; every other launch keeps the bnd task
    bx_on = key.bx and next_k1 and not key.defer_k1 and cut == "" and not last
    # (NEXTL QP bit 1: the q head tasks' flags are not waited on, but the storers' head task release orders the stream)
    assert not (bx_on and key.qp & 1), "BX: not with NEXTL_QP bit 1"
    qp1_on = bool(key.qp & 1) and bool(key.nextl)  # (NEXTL QP bit 1, a Python constant for the traced body)
    qp1_cons = qp1_on and nx_sl
    if nx_cons:
        from sgl_amd_mono.muse_spark.gfx1250 import nextl_launch

        nextl_launch.maybe_install()  # (the host side: _nx3 launches with the barrier bit clear; NEXTL_AO=0 keeps them ordered)
    assert not key.nextl or (cut == "" and not key.defer_k1 and not key.plan_in), "NEXTL: merged launches, no defer / plan"
    fault_site, fault_after, tr = key.fault_site, key.fault_after, key.trace
    defer = key.defer_k1 and next_k1
    # (MUSE_TB; always with FP8R: otherwise LLVM merges the pooler's index math with the attention's and the full
    # build spills)
    tb = MUSE_TB | (1 if key.fp8_dense else 0)
    k1_key = K1Build(
        S,
        fault_site,
        fault_after,
        tr,
        defer,
        key.kv_rows,
        swa_rows=key.swa_rows,
        kv5d=key.kv5d,
    )
    ka_key = KAttnBuild(
        S,
        QL,
        fault_site=fault_site,
        fault_after=fault_after,
        trace=tr,
        kind=key.kind,
        kv_rows=key.kv_rows,
        swa_rows=key.swa_rows,
        kv5d=key.kv5d,
        plan_in=key.plan_in,
        og_tag=getattr(key, "og_tag", False),
        msplit=getattr(key, "msplit", 1),
        orep=getattr(key, "orep", 1),
        part_k2=getattr(key, "part_k2", False),
    )
    # K2's half of the o hand-off polls what only the attention's half writes: both halves or neither
    assert (getattr(ka_key, "og_tag", False), getattr(ka_key, "msplit", 1)) == (key.og_tag, key.msplit), (
        "og_tag / msplit: the attention half is not in this build"
    )
    xq = key.xq_pre and S <= 16 and not key.bf16_exp
    assert not key.pshard or (W in (4, 8) and not key.fp8_dense), (
        "the sharded pooler: TP 4 or 8, bf16"
    )
    assert key.fp8_dense == FP8R, ("fp8_dense: SGLANG_AMD_MONO_MUSE_FP8R's W8A16 pooler / unpooler", key.fp8_dense, FP8R)
    k2_key = K2Build(
        S,
        W,
        fault_site,
        fault_after,
        tr,
        key.fp8_dense,
        defer,
        xq,
        key.pshard,
        key.kshard,
        rlocal=key.rlocal,
        rskip=key.rskip,
        rw_early=key.rw_early,
        pfirst=key.pfirst,
        og_tag=key.og_tag,
        msplit=key.msplit,
        og_skew=key.og_skew,
        bfree=key.bfree,
        fold=key.fold,
        part_k2=key.part_k2,
    )
    assert not key.part_k2 or key.kind == "sliding", "part_k2: sliding merged launches (TGP partials) only"
    assert not cut or not (ka_key.lv & (1 << 24)), "B1: no QH (attention lv bit 24)"
    ugd = key.ug_dyn and xq and S >= 16  # (it pays from 16 rows on: more items a CTA)
    k3_key = K3Build(
        S,
        W,
        last,
        fault_site,
        fault_after,
        tr,
        key.fp8_dense,
        key.tpx,
        defer,
        xq,
        ugd,
        key.bf16_exp,
        buddy=key.buddy,
    )
    k1_layout, ka_layout = k1_scratch_layout(), kattn_scratch_layout(S, QL)
    k2_layout, k3_layout = k2_scratch_layout(), ffn.k3_scratch_layout()
    sy = ffn.k3_sym_layout(W)
    flags_offset = sym_bytes(W)
    ALoop, ATree = attention.kattn_lds(
        min(ka_key.nt, (attn_rows(QL) + 15) // 16), key.kv5d, own_comb=bool(ka_key.lv & (1 << 28))
    )
    K2Lds, K3Lds, K1Lds = (
        post_attn.k2_lds(S, key.fold),
        ffn.k3_lds(S, bf16_exp=key.bf16_exp, buddy=key.buddy),
        pre_attn.k1_lds(S),
    )

    @fx.struct
    class PfLds:
        buf: fx.Array[
            fx.Float32, 64, 16
        ]  # the code prefetch's dead DMA words (its own LDS symbol)

    @fx.union
    class Lds:
        aloop: ALoop  # type: ignore[valid-type]
        atree: ATree  # type: ignore[valid-type]
        k2: K2Lds  # type: ignore[valid-type]
        k3: K3Lds  # type: ignore[valid-type]
        k1: K1Lds  # type: ignore[valid-type]

    def layer_body(
        # hot entry + attention args first (default preload=8 args = 16 dwords into user SGPRs;
        # zero alignment padding throughout)
        epoch: Int64, q: Int64, k_cache: Int64, v_cache: Int64, page_table: Int64,
        seq_lens: Int64, scratch_a: Int64, o: Int64, g: Int64,
        layer: Int32, table_stride: Int32, table_bytes: Int32, lens64: Int32, extra: Int32,
        window: Int32, part_in: Int32, scale_bits: Int32, last_in: Int32, rank: Int32,
        # K2 pointers (reloaded stage-locally via KernArgs)
        sym: Int64, peers: Int64,
        res: Int64, w_o: Int64, alpha: Int64, beta: Int64, pre_w: Int64, w_router: Int64,
        arg_pad: Int64, bias: Int64, w_pool: Int64, xn_w: Int64, ids: Int64, scores: Int64,
        xin: Int64, scratch2: Int64,
        # K3 pointers (reloaded stage-locally via KernArgs)
        w13: Int64, s13: Int64, w2: Int64, s2: Int64, pen_w: Int64, pfw: Int64,
        alpha2: Int64, beta2: Int64, npw: Int64, w_unpool: Int64, attn_out: Int64, scratch3: Int64,
        # next K1 pointers (reloaded stage-locally via KernArgs)
        w1: Int64, cos_sin: Int64, positions: Int64, slots: Int64, swa_map: Int64, k_cache1: Int64,
        v_cache1: Int64, k_out: Int64, v_out: Int64, scratch1: Int64,
        # trailing Int32 scalars
        local_start: Int32, use_rope1: Int32, use_swa1: Int32, slot64: Int32, swa64: Int32,
    ):  # fmt: skip
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=W,
                flags_offset=flags_offset,
                fault_site=fault_site or None,
                fault_after=fault_after,
            )  # fmt: skip
        ):
            lds_alloc = fx.SharedAllocator()
            lds = lds_alloc.allocate(Lds)
            pf = key.pf and next_k1
            # K1_RES: the prefetch's words in K1's slot tail, not an LDS symbol of their own (``pre_attn.pf_alias``)
            pf_alias = pf and not defer and pre_attn.k1_res_on(S, k1_late(S, W, yd_build(k3_key)))
            if const_expr(pf and not pf_alias):
                pfl = lds_alloc.allocate(PfLds)
            tag = step_tag(epoch, layer)
            if const_expr(key.pfen):
                prefetch_enable()  # (PFEN) before any wait: s_prefetch_inst works on this wave
            bid = role_enter(epoch, key.rot, key.crec)  # (ROT: the stage roles rotated; else the block id. CREC: c recorded)
            csync.IPF_KB[0] = ipf_main  # (IPF: the waits' I$ prefetch window while this body traces)
            csync.IPF_GUARD[0] = key.pfen  # (PFEN: the windows checked against the kernel's end)
            if const_expr(ugd and cut != "head"):
                # K3's ug queue starts at 0: CTA 0 zeroes it before its xn task (token 0),
                # whose flag (after a release) every K3 CTA polls before its first ticket
                if (bid == 0) & (fx.thread_idx.x == 0):
                    a_ug = ka("scratch3")
                    global_atomic(
                        a_ug.scratch3 + fx.Int64(k3_layout["k3_ugq"][0]), 0, xchg=True
                    )

            def stage_attn(
                a_args, scratch_x, tag_x, layer_x, q_dev, k1w=None, rebind=None, nx_own=False, k1w_lazy=None, k1p=None
            ):
                # ---- Stage 1: Attention (loads only scratch2 for o_flag). Cut "" / "head": this layer's, from the
                # preloaded entry args; "mid": the next layer's (stage-local KernArgs; its q from this launch's K1)
                aa = ka("scratch2")
                oflag_a = sreg(aa.scratch2, k2_layout["k2_oflag"][0], "k2_oflag")
                ca = kattn_context(
                    ka_key, lds, a_args, scratch_x, tag_x, ka_layout, layer=layer_x, **({"q_dev": True} if q_dev else {})
                )
                ca["og"] = sreg(aa.scratch2, k2_layout["k2_og"][0], "k2_og")
                if const_expr(q_dev if rebind is None else rebind):
                    rebind_tid(ca)  # (a mid launch: after K1 and K3) its own lane-derived values, as K2's o stages'
                if const_expr(k1w is not None):
                    ca["k1_wait"] = k1w  # (b1_hoist) the K1 wait inside the attention, after its prologue
                if const_expr(k1w_lazy is not None):
                    ca["k1_wait_lazy"] = k1w_lazy  # (NEXTL QP bit 2) the task-less CTAs' wait, at a long poll gap
                if const_expr(k1p is not None):
                    ca["k1_probe"] = k1p  # (NEXTL QP bit 8) the k1 wait's first round, issued before the copies
                if const_expr(nx_own and qp1_cons):
                    # (NEXTL QP bit 1) the task CTAs' wait: their Q pairs + the k / v head and gate flags
                    aqp = ka("scratch1")
                    ca["qp_on"] = True
                    ca["qp"] = sreg(aqp.scratch1, k1_layout["k1_qp"][0], "k1_qp")
                    ca["k1_done"] = sreg(aqp.scratch1, k1_layout["k1_done"][0], "k1_done")
                    if const_expr(bool(key.qp & 4)):
                        # (NEXTL KVP) the new keys' K / V words from the k / v head tasks' tagged pairs
                        ca["kvp_on"] = True
                        ca["kvp"] = sreg(aqp.scratch1, k1_layout["k1_kvp"][0], "k1_kvp")
                if const_expr(nx_own):
                    ca["nx_own"] = True  # (NEXTL F-d) this launch's own layer: q / g / new keys from the previous K1
                if const_expr(bool(ka_key.lv & ((1 << 24) | (1 << 39) | (1 << 40)))):
                    # (attention lv bit 24, QH: a timing-only diagnostic; bit 39, HC) the previous launch's K1
                    # partials, positions and RoPE table, for the attention's q rows (HC: and the merges' o_gate rows)
                    a1p = ka("scratch1", "positions", "cos_sin")
                    ca["k1part"] = sreg(a1p.scratch1, k1_layout["k1_part"][0], "k1_part")
                    ca["positions"], ca["cos_sin"] = a1p.positions, a1p.cos_sin
                if const_expr(ogs_on):
                    # (ATTNX_OGS) this layer's parity of the og sentinel words (attention_vr writes them; ax_on on the whole context)
                    assert attention_vr.ax_on(ca, oflag_a), "ATTNX_OGS: the rte attention runs on this build"
                    aog = ka("scratch1")
                    ca["ogs"] = (sreg(aog.scratch1, k1_layout["k1_ogs_s"][0], "k1_ogs_s"), (fx.Int32(layer_x) & 1) * OGS_WORDS)
                if const_expr(key.axr):
                    attention_vr.run_attn(ca, o_flag=oflag_a)  # (ATTNX rte: sliding 8-row builds; else run_kattn)
                else:
                    attention.run_kattn(ca, o_flag=oflag_a)
                ae_n = (ka_key.lv >> 52) & 15
                if const_expr(ae_n > 0 and key.kind == "sliding" and QL == 8 and not q_dev):
                    # (attention lv bits 52-55, AE; timing only, bitwise) the roles with no sliding attention task or
                    # merge job (the sliding-only build's at most (S / QL) H 4 x ((WINDOW + QL) / CHUNK + 2) tasks on the
                    # low roles, its (S / QL) H 4 MSPLIT merge jobs on the top ones) start K2 (the w_o ring's first
                    # tiles, 64 KB a CTA) ae_n x s_sleep 16 later, so that burst does not queue the attention's Q / K / V
                    # copies in flight at launch entry; K2's og arrives several us after it. This layer's attention at
                    # launch entry only (not a mid launch's next-layer attention)
                    ae_lo = (S // QL) * attention.LOCAL_KV_HEADS * 4 * ((attention.WINDOW + QL) // attention.CHUNK + 2)
                    if const_expr(key.axr and attention_vr.ax_on(ca, oflag_a)):
                        ae_lo = attention_vr.MEMBERS  # (ATTNX rte) its members are blocks 0 .. MEMBERS - 1
                    ae_hi = BLOCKS - (S // QL) * attention.LOCAL_KV_HEADS * 4 * ka_key.msplit
                    if (fx.Int32(bid) >= ae_lo) & (fx.Int32(bid) < ae_hi):
                        for _ in attention.range_constexpr(ae_n):
                            attention.rocdl.s_sleep(16)

            def stage_k2(part, shift):
                # ---- Stage 2: K2 (stage-local KernArgs issued before the barrier so s_loads hide under it). ``part``:
                # run_k2's "all" / "pre" (o stages) / "post"; ``shift`` 1: the next layer's (a mid launch's o stages)
                a2 = ka(
                    "o", "g", "res", "w_o", "alpha", "beta", "pre_w", "w_router", "bias",
                    "w_pool", "xn_w", "ids", "local_start", "scores", "xin", "npw", "alpha2",
                    "scratch2", "sym", "peers", "rank", "layer",
                )  # fmt: skip
                k2_args = {
                    "o": a2.o, "g": a2.g, "res": a2.res, "w_o": a2.w_o, "alpha": a2.alpha,
                    "beta": a2.beta, "pre_w": a2.pre_w, "w_router": a2.w_router, "bias": a2.bias,
                    "w_pool": a2.w_pool, "xn_w": a2.xn_w, "ids": a2.ids, "local_start": a2.local_start,
                    "scores": a2.scores, "xin": a2.xin, "npw": a2.npw, "alpha2": a2.alpha2,
                }  # fmt: skip
                if const_expr(key.fold):
                    k2_args["fold_w"] = ka("arg_pad").arg_pad  # (K2Build.fold: the layer's fold weights)
                if const_expr(key.part_k2):
                    # (S3) attention.sl_nparts reads the request keys and the window; merge_rows the partials
                    apk = ka("seq_lens", "lens64", "extra", "window", "scratch_a")
                    k2_args.update(seq_lens=apk.seq_lens, lens64=apk.lens64, extra=apk.extra, window=apk.window)
                c2 = k2_context(
                    k2_key,
                    lds.k2.peek(),
                    k2_args,
                    a2.scratch2,
                    a2.sym,
                    a2.peers,
                    a2.rank,
                    (tag + 1) if shift else tag,
                    k2_layout,
                    layer=(a2.layer + 1) if shift else a2.layer,
                )
                if const_expr(orot_on and not shift):
                    # (ATTNX_OROT) this layer's slot of ``attn_rot_s``: the o pushes' and the boundary's words
                    sy_rot = post_attn.sym_layout(W)["attn_rot_s"][0]
                    c2["orot"] = True
                    c2["sy_rot"] = sy_rot
                    c2["own_rot"] = preg(a2.sym, sy_rot, "attn_rot_s")
                if const_expr(ogs_on and part != "post" and not shift):
                    # (ATTNX_OGS) the o tasks poll this layer's parity of the og sentinel words (no hint flags)
                    aog2 = ka("scratch1")
                    c2["ogs"] = (sreg(aog2.scratch1, k1_layout["k1_ogs_s"][0], "k1_ogs_s"), (fx.Int32(a2.layer) & 1) * OGS_WORDS)
                if const_expr(xins_on and part != "pre"):
                    # (K2_XINS) the xn's sentinel words: this layer's parity
                    axi2 = ka("scratch1")
                    c2["xins"] = (sreg(axi2.scratch1, k1_layout["k1_xins_s"][0], "k1_xins_s"), (fx.Int32((a2.layer + 1) if shift else a2.layer) & 1) * XINS_WORDS)  # fmt: skip
                if const_expr(key.part_k2):
                    c2["part"] = sreg(apk.scratch_a, ka_layout["attn_part"][0], "attn_part")
                    c2["QL"] = QL
                if const_expr(part != "all"):
                    c2["k2_part"] = part
                if const_expr(shift):
                    # (a mid launch's o stages) lane-derived values from an opaque thread id: else the compiler shares
                    # them with K2's rest at the launch's start (the same expressions) and holds them across it (spills)
                    rebind_tid(c2)
                ffn.lds_barrier()  # this CTA is done with the attention's LDS
                if const_expr(tb & 1):
                    rebind_tid(c2)
                post_attn.run_k2(
                    c2,
                    route_flag=c2["rflag"],
                    xin_flag=c2["xinflag"],
                    o_flag=c2["oflag"],
                    QL=QL,
                )

            def stage_k3k1(done):
                # ---- Stage 3: K3 (stage-local KernArgs issued before the barrier)
                a3 = ka(
                    "xin", "ids", "scores", "local_start", "w13", "s13", "w2", "s2", "pen_w",
                    "res", "pfw", "alpha2", "beta2", "npw", "w_unpool", "attn_out", "last_in",
                    "scratch2", "scratch3", "sym", "peers", "rank", "layer",
                    *(("scratch1",) if next_k1 else ()), *(("arg_pad",) if key.aux_ld else ()),
                )  # fmt: skip
                k3_args = {
                    "xin": a3.xin, "ids": a3.ids, "scores": a3.scores, "local_start": a3.local_start,
                    "w13": a3.w13, "s13": a3.s13, "w2": a3.w2, "s2": a3.s2, "pen_w": a3.pen_w,
                    "res": a3.res, "pfw": a3.pfw, "alpha": a3.alpha2, "beta": a3.beta2, "npw": a3.npw,
                    "w_unpool": a3.w_unpool, "attn_out": a3.attn_out, "last": a3.last_in,
                    "xinq": a3.scratch2 + fx.Int64(k2_layout["k2_xinq"][0]),
                }  # fmt: skip
                if const_expr(key.aux_ld):
                    k3_args["aux"] = a3.arg_pad  # the layer's DFlash aux slot (0: none)
                c3 = k3_context(
                    k3_key,
                    lds.k3.peek(),
                    k3_args,
                    a3.scratch3,
                    a3.sym,
                    a3.peers,
                    a3.rank,
                    tag,
                    k3_layout,
                    sy,
                    layer=a3.layer,
                )
                if const_expr(key.aux_ld):
                    c3["aux_ld"] = key.aux_ld
                if const_expr(xins_on):
                    # (K2_XINS) K3's PFX staging polls this layer's parity of the xin sentinel words (its die's rows)
                    axi3 = ka("scratch1")
                    c3["xins"] = (sreg(axi3.scratch1, k1_layout["k1_xins_s"][0], "k1_xins_s"), (fx.Int32(a3.layer) & 1) * XINS_WORDS)  # fmt: skip
                # (K3_BND_NOREL) this layer ends with the launch: a whole merged launch or a cut "tail" / "mid" one
                # whose next layer is in the next launch; not a deferred K1 (it reads the stream in this launch)
                c3["ends_launch"] = not defer
                if const_expr(bx_on):
                    c3["bx"] = True  # (layout.BX) no bnd task: the next K1 runs the boundary
                rflag3 = sreg(a3.scratch2, k2_layout["k2_rflag"][0], "k2_rflag")
                xinflag3 = sreg(a3.scratch2, k2_layout["k2_xinflag"][0], "k2_xinflag")
                resflag3 = sreg(a3.scratch2, k2_layout["k2_resflag"][0], "k2_resflag")
                idx3 = sreg(a3.scratch2, k2_layout["k2_idx"][0], "k2_idx")
                ffn.lds_barrier()
                if const_expr(key.xsn):
                    # (NEXTL_XS) re-arm the sentinel x copy of this launch's own layer (parity layer & 1: the x K1(layer)
                    # read in the previous launch; every CTA is past those reads here, under NEXTL_FD too: its attention
                    # waited for k1_done). CTA b: die copy b >> 7, its 1/128 of the S rows, 16 B a thread, SENT at device
                    # scope; this wave's next release performs the stores long before launch layer + 1's boundary writes
                    # this parity again (x of layer + 2)
                    axs = ka("scratch1", "layer")
                    xs_reg = sreg(axs.scratch1, k1_layout["k1_xsn_s"][0], "k1_xsn_s")
                    xs_n16 = S * 1024 // (BLOCKS // 2)  # 16 B units a CTA: S x HIDDEN / 2 words a copy / 4 / 128 CTAs
                    assert S * 1024 % (BLOCKS // 2) == 0, S
                    xs_tid = fx.thread_idx.x
                    # S > 32: more units a CTA than threads, so a thread re-arms xs_n16 / THREADS of them (one pass
                    # at S <= 32, the same code as before)
                    for xs_k in attention.range_constexpr(-(-xs_n16 // THREADS)):
                        xs_u = xs_tid if xs_k == 0 else xs_tid + xs_k * THREADS
                        if xs_u < xs_n16:
                            xs_b = fx.Int32(fx.block_idx.x)
                            xs_w = (axs.layer & 1) * (2 * K1_XSN_WORDS) + (xs_b >> 7) * K1_XSN_WORDS + ((xs_b & 127) * xs_n16 + xs_u) * 4
                            Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP).rearm_sent_words([(xs_reg, xs_w, 4)])
                if const_expr(tb & 2):
                    rebind_tid(c3)
                if const_expr(next_k1):
                    tag1 = tag + 1
                    xflag3 = sreg(a3.scratch1, k1_layout["k1_xflag"][0], "k1_xflag")
                    xput3 = Mailbox(tag1, peer_gap=PEER_GAP, dev_gap=DEV_GAP).put
                    ffn.run_k3(
                        c3,
                        route_flag=rflag3,
                        xin_flag=xinflag3,
                        x_flag=xflag3,
                        x_put=xput3,
                        res_flag=(resflag3, S * post_attn.a_parts(S)),
                        ids_mb=idx3,
                        sc_mb=c3.get("own_scx"),
                    )
                    # ---- Stage 4: Next layer's K1 (stage-local KernArgs issued before the barrier)
                    a1 = ka(
                        "w1", "pfw", "beta2", "npw", "cos_sin", "positions", "slots", "swa_map",
                        "k_cache1", "v_cache1", "q", "k_out", "v_out", "g", "use_rope1", "use_swa1",
                        "slot64", "swa64", "scratch1", "layer",
                        *(("scratch2", "scratch3", "sym") if defer else ("attn_out",)),
                    )  # fmt: skip
                    k1_args = {
                        "x": (a1.scratch2 + fx.Int64(k2_layout["k2_c1"][0])) if defer else a1.attn_out,
                        "w": a1.w1, "pfw": a1.pfw, "beta2": a1.beta2, "npw": a1.npw,
                        "cos_sin": a1.cos_sin, "positions": a1.positions, "slots": a1.slots,
                        "swa_map": a1.swa_map, "k_cache": a1.k_cache1, "v_cache": a1.v_cache1,
                        "q_out": a1.q, "k_out": a1.k_out, "v_out": a1.v_out, "g_out": a1.g,
                        "use_rope": a1.use_rope1, "use_swa": a1.use_swa1, "slot64": a1.slot64,
                        "swa64": a1.swa64,
                    }  # fmt: skip
                    c1 = k1_context(
                        k1_key,
                        lds.k1.peek(),
                        k1_args,
                        a1.scratch1,
                        tag1,
                        k1_layout,
                        merged=True,
                        layer=a1.layer + 1,
                    )
                    c1["late"] = k1_late(S, W, yd_build(k3_key))
                    if const_expr(key.axo):
                        # (ATTNX_OGS) layer + 1's og sentinel parity, re-armed by this K1's head / gate task CTAs
                        ogs_k1 = sreg(a1.scratch1, k1_layout["k1_ogs_s"][0], "k1_ogs_s")
                        c1["task_pre"] = lambda j: k1_ogs_task_rearm(
                            c1, ogs_k1, ((a1.layer + 1) & 1) * OGS_WORDS, j, S)  # fmt: skip
                    if const_expr(key.xins):
                        # (K2_XINS) layer + 1's xin sentinel parity, re-armed by this K1's k / v head and gate task CTAs
                        _with_xins_rearm(c1, sreg(a1.scratch1, k1_layout["k1_xins_s"][0], "k1_xins_s"), ((a1.layer + 1) & 1) * XINS_WORDS, S)  # fmt: skip
                    c1["npes"] = W  # (pre_attn.k1_plan: K3's CTA map)
                    c1["qdie"] = key.qdie  # (QDIE) q head tasks on their KV head's die
                    c1["crfix_k1f"] = key.crfix_k1f  # (CRFIX_K1F) the A fragments before the x poll
                    c1["domh_late"] = key.domh_late  # (DOMH_LATE) smaller shares for the unpool CTAs
                    c1["crfix_domh"] = key.crfix_domh  # (CRFIX_DOMH) the tasks and their partials by die
                    c1["psn"] = key.crfix_psn  # (CRFIX_PSN) the partials as sentinel words (merged launches only)
                    if const_expr(key.k1pr):
                        # (layout.K1PR) the paced ring; the K3 unpool CTAs (slot u: CTA u < S, then unp0 + u - S)
                        # issue unpaced
                        bk3 = ffn.k3_bases(S, W, yd_build(k3_key))
                        nu = min(bk3["unp_jobs"], bk3["unp_stride"])
                        c1["k1pr"] = key.k1pr
                        c1["pr_skip"] = [(0, min(S, nu)), (bk3["unp0"], max(0, nu - S))]
                    if const_expr(bx_on):
                        # (layout.BX) the boundary's operands (K3's), its flags and regions, the rstd LDS
                        bk3 = ffn.k3_bases(S, W, yd_build(k3_key))
                        a1x = ka("alpha2", "res", "sym", "scratch2", "last_in", *(("arg_pad",) if key.aux_ld else ()))
                        c1["bx"] = {
                            "form": key.bx, "st0": bk3["bnd0"], "pfw": a1.pfw, "alpha": a1x.alpha2, "beta": a1.beta2, "npw": a1.npw,
                            "res": a1x.res, "attn_out": a1.attn_out, "last": a1x.last_in,
                            "aux": a1x.arg_pad if key.aux_ld else None, "aux_ld": key.aux_ld,
                            "mb": Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP),
                            "resf": sreg(a1x.scratch2, k2_layout["k2_resflag"][0], "k2_resflag"),
                            "resn": S * post_attn.a_parts(S),
                            "umb": Mailbox(tag, peer_gap=ffn.K3_BND_GAP or PEER_GAP, dev_gap=ffn.K3_BND_GAP or DEV_GAP),
                            "unp": preg(a1x.sym, sy["unp"][0], "unp"),
                            "xmb": Mailbox(tag1, peer_gap=PEER_GAP, dev_gap=BX_GAP),
                            "bxs": sreg(a1.scratch1, k1_layout["k1_bxs"][0], "k1_bxs"),
                            # (BX=4) the storers' copy of the rows (K1 scratch, K1's tag) and its poll (the x hop's gap)
                            **({"bxu": sreg(a1.scratch1, k1_layout["k1_bxu"][0], "k1_bxu"),
                                "cmb": Mailbox(tag1, peer_gap=PEER_GAP, dev_gap=DEV_GAP)} if key.bx == 4 else {}),
                            "lds": lds.k1.peek().bxr.ptr,
                        }  # fmt: skip
                    if const_expr(key.kvt and key.kind == "sliding" and S == QL and not key.kv5d and not key.swa_rows):
                        # (KVT) the next layer's window K / V into MALL after the GEMV (this sliding layer's page table
                        # is the sliding pool's: the next layer's too when it is sliding, use_swa1)
                        akv = ka("seq_lens", "extra", "page_table", "table_bytes")
                        c1["kvt"] = {
                            "seq_lens": akv.seq_lens, "extra": akv.extra, "page_table": akv.page_table,
                            "table_bytes": akv.table_bytes, "k_cache": a1.k_cache1, "v_cache": a1.v_cache1,
                            "use_swa": a1.use_swa1, "ql": QL,
                        }  # fmt: skip
                    if const_expr(bool(ka_key.lv & (1 << 24)) and not (ka_key.lv & (1 << 25))):
                        # (attention lv bit 24, QH) the next attention builds its q rows (bit 25: K1 keeps its heads, the
                        # QH q check: the attention's q rows from the partials, everything else as without QH)
                        c1["no_heads"] = True
                    if const_expr(bool(ka_key.lv & (1 << 39))):
                        # (attention lv bit 39, HC) the next attention builds its q rows and its merges the o_gate
                        # rows from the partials: K1 runs only its k / v head tasks (the new keys' cache rows)
                        c1["kv_heads_only"] = True
                    if const_expr(defer):
                        # the unpooled rows and the scalars are this layer's (K3's tag)
                        c1.update(
                            d_poll=Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP).poll,
                            d_unp=preg(a1.sym, sy["unp"][0], "unp"),
                            d_nscal=sreg(a1.scratch3, k3_layout["k3_nscal"][0], "k3_nscal"),
                        )
                    ffn.lds_barrier()
                    csync.IPF_KB[0] = ipf_k1  # (the launch's tail: K1's waits)
                    if const_expr(pf_alias):
                        from sgl_amd_mono.muse_spark.gfx1250.device import lds_addr

                        assert key.pfrep == 0, "ATTNX_PFREP: the plain prefetch only (not K1_RES's pf_alias)"
                        c1["pf_alias"] = True
                        pf_off, pf_lim = pre_attn.pf_alias(S, c1["late"])
                        _, pf_cnt = pre_attn.spread_tiles(c1, bid)
                        # the launch's spread against the build's: a prefetching CTA holds no tile in the words' slot
                        if (bid < pf_lim) & (pf_cnt >= pre_attn.RES_RING):
                            pf_alias_stop()
                        prefetch_code_at(
                            a1.scratch1
                            + fx.Int64(pf_entry(S, 0))
                            + fx.Int64(a1.layer) * 16,
                            lds_addr(lds.k1.peek().red.ptr) + pf_off,
                            bid,
                            pf_lim,
                        )
                    elif const_expr(pf and key.pfrep > 0):
                        prefetch_code_rep(
                            a1.scratch1
                            + fx.Int64(pf_entry(S, 0))
                            + fx.Int64(a1.layer) * 16,
                            pfl.peek().buf.ptr,
                            key.pfrep,
                        )
                    elif const_expr(pf):
                        prefetch_code(
                            a1.scratch1
                            + fx.Int64(pf_entry(S, 0))
                            + fx.Int64(a1.layer) * 16,
                            pfl.peek().buf.ptr,
                            bid,
                        )
                    if const_expr(done):
                        # (a mid launch) the head / gate tasks flag k1_done under tag1 after device-scope q / k / v /
                        # g stores and a release (``run_k1``'s layer-loop form)
                        done1 = sreg(a1.scratch1, k1_layout["k1_done"][0], "k1_done")
                        c1["qp_on"] = qp1_on  # (NEXTL QP bit 1) q rows also as tagged pairs
                        c1["kvp_on"] = bool(key.qp & 4) and bool(key.nextl)  # (NEXTL KVP) K / V words as pairs too
                        pre_attn.run_k1(c1, bid, x_flag=c1["xflag"], done_flag=done1)
                    else:
                        pre_attn.run_k1(c1, bid, x_flag=c1["xflag"])
                else:
                    ffn.run_k3(
                        c3,
                        route_flag=rflag3,
                        xin_flag=xinflag3,
                        res_flag=(resflag3, S * post_attn.a_parts(S)),
                        ids_mb=idx3,
                        sc_mb=c3.get("own_scx"),
                    )

            def k1_done_wait(own=False, gap=None, first=None):
                # (a mid launch) every CTA waits for the next layer's K1 (its 20 head + 16 gate tasks' k1_done flags,
                # tag1) before that layer's attention: the poll, a barrier (this CTA is done with K1's LDS), an acquire.
                # ``own`` (NEXTL): this launch's own layer, flagged under ``tag`` by the previous launch's K1.
                # ``first`` (NEXTL_QP bit 8): this lane's first round, from ``k1_done_probe``; re-polled only if stale
                a_sy = ka("scratch1")
                done_reg = sreg(a_sy.scratch1, k1_layout["k1_done"][0], "k1_done")
                if const_expr(first is None):
                    poll_flags(
                        {"tid": fx.thread_idx.x, "poll": Mailbox(tag if own else tag + 1, peer_gap=PEER_GAP, dev_gap=gap or DEV_GAP).poll},
                        [(done_reg, 0, K1_DONE_COUNT, FLAG_STRIDE)],
                        sync=False,
                    )
                else:
                    tid_w = fx.thread_idx.x
                    if tid_w < K1_DONE_COUNT:  # lane i: flag i (poll_flags' one flag a thread); no Mailbox local (traced if)
                        Mailbox(tag if own else tag + 1, peer_gap=PEER_GAP, dev_gap=gap or DEV_GAP).poll_wait_masked(
                            [(done_reg, tid_w * FLAG_STRIDE, 1)], first
                        )
                ffn.lds_barrier()
                acquire_loads()

            def k1_done_probe(active=None, own=False):
                # (NEXTL_QP bit 8) ``k1_done_wait``'s first round, issued by every lane (lane i < 36 and ``active``
                # (None: always): flag i; any other lane reads past the buffer: no traffic), so its words live past
                # the wait's ``if``s
                a_sy = ka("scratch1")
                done_reg = sreg(a_sy.scratch1, k1_layout["k1_done"][0], "k1_done")
                tid_p = fx.thread_idx.x
                live = tid_p < K1_DONE_COUNT
                if const_expr(active is not None):
                    live = live & active
                mb = Mailbox(tag if own else tag + 1, peer_gap=PEER_GAP, dev_gap=DEV_GAP)
                return mb.poll_issue_lane(done_reg, tid_p * FLAG_STRIDE, live)

            if const_expr(key.orot == 2):
                orot_rearm(sym, post_attn.sym_layout(W)["attn_rot_s"][0], tag, layer, W)  # (ATTNX_OROT 2) at entry
            if const_expr(cut == ""):
                stage_attn(
                    {
                        "q": q, "o": o, "k_cache": k_cache, "v_cache": v_cache, "page_table": page_table,
                        "table_stride": table_stride, "table_bytes": table_bytes, "seq_lens": seq_lens,
                        "lens64": lens64, "extra": extra, "window": window, "part_in": part_in,
                        "scale_bits": scale_bits, "g": g,
                    },
                    scratch_a, tag, layer, nx_cons, (lambda first=None: k1_done_wait(True, first=first)) if nx_cons else None, False, nx_cons,
                    (lambda: k1_done_wait(True, gap=NEXTL_LAZY_GAP)) if nx_sl and key.qp & 2 else None,
                    (lambda active=None: k1_done_probe(active, True)) if nx_sl and key.qp & 8 else None,
                )  # fmt: skip
                if const_expr(key.orot == 1):
                    # (ATTNX_OROT 1) after this CTA's attention stage (its last task or merge, or none)
                    orot_rearm(sym, post_attn.sym_layout(W)["attn_rot_s"][0], tag, layer, W)
                stage_k2("all", 0)
                stage_k3k1(nx_prod)
                if const_expr(key.orot == 3 and orot_on):
                    # (ATTNX_OROT 3) the boundary threads re-arm the words they polled, after the CTA's last release
                    orot_tail(sym, post_attn.sym_layout(W)["attn_rot_s"][0], tag, layer, W, S)
            elif const_expr(cut == "head"):
                stage_attn(
                    {
                        "q": q, "o": o, "k_cache": k_cache, "v_cache": v_cache, "page_table": page_table,
                        "table_stride": table_stride, "table_bytes": table_bytes, "seq_lens": seq_lens,
                        "lens64": lens64, "extra": extra, "window": window, "part_in": part_in,
                        "scale_bits": scale_bits, "g": g,
                    },
                    scratch_a, tag, layer, False,
                )  # fmt: skip
                stage_k2("pre", 0)
            elif const_expr(cut == "tail"):
                stage_k2("post", 0)
                stage_k3k1(False)
            else:
                stage_k2("post", 0)
                stage_k3k1(True)
                if const_expr(key.b1_hoist):
                    ffn.lds_barrier()  # this CTA is done with K1's LDS before the attention's copies land in it
                else:
                    k1_done_wait()
                csync.IPF_KB[0] = ipf_main
                # the next layer's attention side: its arguments in this launch's attention slots (``LayerBuild.cut``)
                am = ka(
                    "q", "o", "k_cache", "v_cache", "page_table", "table_stride", "table_bytes", "seq_lens",
                    "lens64", "extra", "window", "part_in", "scale_bits", "g", "scratch_a", "layer",
                )  # fmt: skip
                stage_attn(
                    {
                        "q": am.q, "o": am.o, "k_cache": am.k_cache, "v_cache": am.v_cache,
                        "page_table": am.page_table, "table_stride": am.table_stride,
                        "table_bytes": am.table_bytes, "seq_lens": am.seq_lens, "lens64": am.lens64,
                        "extra": am.extra, "window": am.window, "part_in": am.part_in,
                        "scale_bits": am.scale_bits, "g": am.g,
                    },
                    am.scratch_a, tag + 1, am.layer + 1, True, k1_done_wait if key.b1_hoist else None,
                )  # fmt: skip
                stage_k2("pre", 1)
            role_exit()
            tail_pad()  # (attn-unified) the K1 tail's I$ windows inside the image, whatever .text's start
            csync.IPF_KB[0] = 0
            csync.IPF_GUARD[0] = False

    ka = KernArgs(
        [
            (n, 8 if t is Int64 else 4)
            for n, t in layer_body.__annotations__.items()
            if n != "return"
        ]
    )
    layer_ = flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])(layer_body)

    @flyc.jit
    def launch(
        q: Int64, o: Int64, k_cache: Int64, v_cache: Int64, page_table: Int64, table_stride: Int32,
        table_bytes: Int32, seq_lens: Int64, lens64: Int32, extra: Int32, window: Int32, part_in: Int32,
        scale_bits: Int32, scratch_a: Int64,
        g: Int64, res: Int64, w_o: Int64, alpha: Int64, beta: Int64, pre_w: Int64, w_router: Int64,
        arg_pad: Int64, bias: Int64, w_pool: Int64, xn_w: Int64, ids: Int64, scores: Int64, xin: Int64,
        scratch2: Int64,
        local_start: Int32, w13: Int64, s13: Int64, w2: Int64, s2: Int64, pen_w: Int64, pfw: Int64,
        alpha2: Int64, beta2: Int64, npw: Int64, w_unpool: Int64, attn_out: Int64, scratch3: Int64,
        w1: Int64, cos_sin: Int64, positions: Int64, slots: Int64, swa_map: Int64, k_cache1: Int64,
        v_cache1: Int64, k_out: Int64, v_out: Int64, scratch1: Int64, use_rope1: Int32, use_swa1: Int32,
        slot64: Int32, swa64: Int32,
        sym: Int64, peers: Int64, rank: Int32, epoch: Int64, layer: Int32, last_in: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        layer_(
            epoch, q, k_cache, v_cache, page_table,
            seq_lens, scratch_a, o, g,
            layer, table_stride, table_bytes, lens64, extra,
            window, part_in, scale_bits, last_in, rank,
            sym, peers,
            res, w_o, alpha, beta, pre_w, w_router,
            arg_pad, bias, w_pool, xn_w, ids, scores,
            xin, scratch2,
            w13, s13, w2, s2, pen_w, pfw,
            alpha2, beta2, npw, w_unpool, attn_out, scratch3,
            w1, cos_sin, positions, slots, swa_map, k_cache1,
            v_cache1, k_out, v_out, scratch1,
            local_start, use_rope1, use_swa1, slot64, swa64,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    preload = int(os.environ.get("SGLANG_AMD_MONO_KERNARG_PRELOAD", "8"))
    opts = {"amdgpu-kernarg-preload-count": preload} if preload > 0 else {}
    if key.novopd:  # (no VOPD pairing: v_dual_* off)
        opts["amdgpu-enable-vopd"] = False
    if key.noscal:  # (NOSCAL) uniform global loads stay vector loads (ROCm/ATOM 337348ee1: the faster compile state)
        opts["amdgpu-scalarize-global-loads"] = False
    if opts:
        launch = flyc.compile[{"llvm_options": opts}](launch)
    return launch


# ---------------------------------------------------------------- persistent multi-layer loop
DESC_STRIDE = 256  # bytes per layer descriptor (aligned to 256 B; 64 layers = 16 KB)
DESC_FIELDS = (
    # 25 Int64 pointers (bytes 0..199)
    ("k_cache", 8),
    ("v_cache", 8),
    ("page_table", 8),  # 0 => pick is_swa ? swa_pt : full_pt from launch args
    ("w_o", 8),
    ("alpha", 8),
    ("beta", 8),
    ("pre_w", 8),
    ("w_router", 8),
    ("bias", 8),
    ("w_pool", 8),
    ("xn_w", 8),
    ("w13", 8),
    ("s13", 8),
    ("w2", 8),
    ("s2", 8),
    ("pen_w", 8),
    ("pfw", 8),
    ("alpha2", 8),
    ("beta2", 8),
    ("npw", 8),
    ("w_unpool", 8),
    ("w1", 8),
    ("cos_sin1", 8),
    ("k_cache1", 8),
    ("v_cache1", 8),
    # 6 Int32 scalars (bytes 200..223)
    ("window", 4),
    ("is_swa", 4),
    ("scale_bits", 4),
    ("last_in", 4),
    ("use_rope1", 4),
    ("use_swa1", 4),
    # (K2Build.fold) the layer's fold weights (``post_attn.fold_weights``), 0 otherwise (bytes 224..231)
    ("fold_w", 8),
)
K1_DONE_COUNT = HEAD_TASKS + GATE_TASKS  # 20 head + 16 gate = 36 flags


def _desc_offsets():
    offs, off = {}, 0
    for name, nb in DESC_FIELDS:
        off = -(-off // nb) * nb
        offs[name] = (off, nb)
        off += nb
    assert off <= DESC_STRIDE, off
    return offs


DESC_OFFSETS = _desc_offsets()


def pack_layer_desc(entries: list, device):
    """Pack a list of per-layer descriptor dicts (None entries left zeroed) into a
    contiguous GPU byte buffer of shape ``(len(entries), DESC_STRIDE)``."""
    import struct

    import torch

    buf = bytearray(len(entries) * DESC_STRIDE)
    for i, e in enumerate(entries):
        if e is None:
            continue
        base = i * DESC_STRIDE
        for name, (off, nb) in DESC_OFFSETS.items():
            val = e.get(name, 0)
            struct.pack_into("<Q" if nb == 8 else "<i", buf, base + off, int(val))
    t = torch.frombuffer(buf, dtype=torch.uint8).clone()
    return t.view(len(entries), DESC_STRIDE).to(device)


class LayerLoopBuild(msgspec.Struct, frozen=True):
    """A persistent multi-layer build: executes a contiguous run of MXFP4 layers
    ``[start_layer .. end_layer)`` (each running Attention -> K2 -> K3 -> next K1)
    in ONE kernel launch, reloading per-layer pointers from a prebuilt GPU descriptor
    table stage-locally."""

    tokens: int
    q_len: int = 1
    npes: int = 8
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    fp8_dense: bool = FP8R  # (LayerBuild.fp8_dense: config.FP8R)
    k1w: int = K1W  # (LayerBuild.k1w: config.K1W)
    tpx: bool = False
    defer_k1: bool = False
    xq_pre: bool = True
    ug_dyn: bool = False
    pshard: bool = False
    kshard: bool = False
    kv_rows: int = 0
    swa_rows: int = 0
    kv5d: bool = False
    plan_in: bool = False
    buddy: bool = False  # ring-buddy experts (K3Build.buddy; the runner passes ffn.K3_BUDDY_ENV): in the key
    rlocal: int = 0  # every expert's router logits on every rank (K2Build.rlocal: 16 or 32 router CTAs a K part)
    rskip: bool = False  # CTAs without a router job skip the router weight loads (K2Build.rskip)
    rw_early: bool = False  # the router weights loaded before the x wait (K2Build.rw_early)
    pfirst: bool = False  # the pooler groups before the router job (K2Build.pfirst)
    # the merge -> K2 o hand-off as tagged og pairs (KAttnBuild and K2Build.og_tag) and merge jobs a row tile
    # (KAttnBuild and K2Build.msplit): both halves of the launch from these fields
    og_tag: bool = False
    msplit: int = 1
    og_skew: bool = False  # the og rows' LDS token pitch skewed by 16 B (K2Build.og_skew)
    bfree: bool = False  # (pshard) the boundary CTAs without a router / pooler job (K2Build.bfree)
    # K3 in ``ffn.K3_PFX``'s order (the plan and the ug prologue ahead of the expert input's wait); False: the plain
    # order whatever K3_PFX is (bitwise the same; the runner's ``LOOP_LEAN`` builds, whose registers it would spill)
    pfx: bool = True
    # "sliding" (q_len 8, at most 7 requests: the shapes of the runner's split builds): every layer of the launch is
    # a sliding one and runs the split sliding build's attention (KAttnBuild.kind "sliding": the runner's
    # sliding-only segments, SGLANG_AMD_MONO_MUSE_LOOP_SPLIT); "": the general build's attention for any layer
    kind: str = ""
    fold: bool = False  # the pooler / router folded into the o all-reduce (K2Build.fold; the fold weights in arg_pad)
    # both kinds' attention in the loop (q_len 8, at most 7 requests: the shapes of the runner's split builds): a
    # layer's descriptor is_swa picks the sliding build's attention (KAttnBuild.kind "sliding") or the full one's
    # ("full") at run time, each the bits of the general build; else the general build's for every layer
    dual: bool = False
    tp: int = TP  # the TP size the shapes are built for (config.TP): keys the FlyDSL cache, which hashes sources only
    k3_wave: int = K3_WAVE  # SGLANG_AMD_MONO_K3_WAVE (K3's item form: 2 served): read at import, so in the key
    peer_gap: int = PEER_GAP  # device.PEER_GAP (the peer polls' s_sleep): read at import, so in the key
    dev_gap: int = DEV_GAP  # device.DEV_GAP (the device-scope polls' s_sleep): read at import, so in the key


def build_layer_loop(key: LayerLoopBuild):
    """``@flyc.jit`` persistent multi-layer launcher executing ``[start_layer .. end_layer)``
    MXFP4 layers in one launch without inter-layer HIP launch gaps."""
    # (NEXTL_XS) the boundary and K1 read the knob at import, but only the merged per-layer launches and the standalone
    # K1 re-arm the sentinel x words: the loop would read words it never re-armed
    assert not K1_XSN, "NEXTL_XS: merged per-layer launches only (the layer loop does not re-arm the sentinel x words)"
    assert not K2_XINS, "K2_XINS: merged per-layer launches only (the layer loop does not re-arm the xin words)"
    assert not K1_QP, "NEXTL QP bit 1: merged per-layer launches only (the layer loop's K1 writes no q pairs)"
    assert not ATTNX_OGS, "ATTNX_OGS: merged per-layer launches only (the layer loop does not re-arm the og words)"
    assert not ATTNX_OSR, "ATTNX_OSR: merged per-layer launches only (the layer loop is not gated with it)"
    assert not (ATTNX_RIPF or ATTNX_PFREP), "ATTNX_RIPF / ATTNX_PFREP: merged per-layer launches only (not in the loop's key)"
    assert not ATTNX_OROT, "ATTNX_OROT: merged per-layer launches only (the layer loop does not re-arm its slots)"
    from types import SimpleNamespace

    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl.expr.typing import T

    from sgl_amd_mono.common.ops import uniform
    from sgl_amd_mono.common.plan import WAVES
    from sgl_amd_mono.muse_spark.gfx1250.build_k2 import K2Build, k2_context
    from sgl_amd_mono.muse_spark.gfx1250.build_k3 import K3Build, k3_context, yd_build
    from sgl_amd_mono.muse_spark.gfx1250.stages import ffn, post_attn
    from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import (
        k2_scratch_layout,
        sym_bytes,
    )

    S, QL, W = key.tokens, key.q_len, key.npes
    assert (
        1 <= S <= MAX_TOKENS
        and S % QL == 0
        and QL in (1, 8)
        and 1 <= W <= guard.FLAG_WORDS
    )
    assert key.tp == TP and key.k1w == K1W, (key.tp, TP, key.k1w, K1W)  # shapes from config.TP; K1W read at import
    assert key.k3_wave == K3_WAVE and key.peer_gap == PEER_GAP and key.dev_gap == DEV_GAP, (
        key, K3_WAVE, PEER_GAP, DEV_GAP)  # fmt: skip
    name = kernel_symbol(
        "muse_spark_layers_loop",
        **({"tp": key.tp} if key.tp != 8 else {}),
        **({"k1w": key.k1w} if key.k1w else {}),
        s=S,
        q=QL,
        w=W,
        f=key.fault_site,
        t=int(key.trace),
        p8=int(key.fp8_dense),
        x=int(key.tpx),
        d=int(key.defer_k1),
        xq=int(key.xq_pre and S <= 16),
        u=int(key.ug_dyn and key.xq_pre and S == 16),
        ps=int(key.pshard),
        ks=int(key.kshard),
        **({"hm": key.kv_rows} if key.kv_rows else {}),
        **({"hs": key.swa_rows} if key.swa_rows else {}),
        **({"kv": 5} if key.kv5d else {}),
        **({"pl": 1} if key.plan_in else {}),
        **({"bud": 1} if key.buddy else {}),
        **({"rl": key.rlocal} if key.rlocal else {}),
        **({"rs": 1} if key.rskip else {}),
        **({"re": 1} if key.rw_early else {}),
        **({"pq": 1} if key.pfirst else {}),
        **({"ogt": 1} if key.og_tag else {}),
        **({"ms": key.msplit} if key.msplit != 1 else {}),
        **({"sk": 1} if key.og_skew else {}),
        **({"bfr": 1} if key.bfree else {}),
        **({"npf": 1} if not key.pfx else {}),
        **({"k": key.kind} if key.kind else {}),
        **({"fd": 1} if key.fold else {}),
        **({"dk": 1} if key.dual else {}),
    )
    keyed = key_tuple(key, SOURCES)
    assert key.kind in ("", "sliding") and (not key.kind or (QL == 8 and S // QL <= 7)), (
        "kind: the split sliding build's shapes only", key)  # fmt: skip
    assert not key.dual or (QL == 8 and S // QL <= 7), ("dual: the split builds' shapes only", key)
    fault_site, fault_after, tr = key.fault_site, key.fault_after, key.trace
    defer = key.defer_k1
    k1_key = K1Build(
        S,
        fault_site,
        fault_after,
        tr,
        defer,
        key.kv_rows,
        swa_rows=key.swa_rows,
        kv5d=key.kv5d,
    )
    ka_key = KAttnBuild(
        S,
        QL,
        fault_site=fault_site,
        fault_after=fault_after,
        trace=tr,
        kind=key.kind,
        kv_rows=key.kv_rows,
        swa_rows=key.swa_rows,
        kv5d=key.kv5d,
        plan_in=key.plan_in,
        og_tag=getattr(key, "og_tag", False),
        msplit=getattr(key, "msplit", 1),
        orep=getattr(key, "orep", 1),
    )
    # K2's half of the o hand-off polls what only the attention's half writes: both halves or neither
    assert (getattr(ka_key, "og_tag", False), getattr(ka_key, "msplit", 1)) == (key.og_tag, key.msplit), (
        "og_tag / msplit: the attention half is not in this build"
    )
    xq = key.xq_pre and S <= 16
    assert not key.pshard or (W in (4, 8) and not key.fp8_dense), (
        "the sharded pooler: TP 4 or 8, bf16"
    )
    assert key.fp8_dense == FP8R, ("fp8_dense: SGLANG_AMD_MONO_MUSE_FP8R's W8A16 pooler / unpooler", key.fp8_dense, FP8R)
    k2_key = K2Build(
        S,
        W,
        fault_site,
        fault_after,
        tr,
        key.fp8_dense,
        defer,
        xq,
        key.pshard,
        key.kshard,
        rlocal=key.rlocal,
        rskip=key.rskip,
        rw_early=key.rw_early,
        pfirst=key.pfirst,
        og_tag=key.og_tag,
        msplit=key.msplit,
        og_skew=key.og_skew,
        bfree=key.bfree,
        fold=key.fold,
    )
    ugd = key.ug_dyn and xq and S >= 16
    k3_key = K3Build(
        S,
        W,
        False,
        fault_site,
        fault_after,
        tr,
        key.fp8_dense,
        key.tpx,
        defer,
        xq,
        ugd,
        False,
        buddy=key.buddy,
    )
    k1_layout, ka_layout = k1_scratch_layout(), kattn_scratch_layout(S, QL)
    k2_layout, k3_layout = k2_scratch_layout(), ffn.k3_scratch_layout()
    sy = ffn.k3_sym_layout(W)
    flags_offset = sym_bytes(W)
    ALoop, ATree = attention.kattn_lds(
        min(ka_key.nt, (attn_rows(QL) + 15) // 16), key.kv5d, own_comb=bool(ka_key.lv & (1 << 28))
    )
    K2Lds, K3Lds, K1Lds = (
        post_attn.k2_lds(S, key.fold),
        ffn.k3_lds(S, bf16_exp=False, buddy=key.buddy),
        pre_attn.k1_lds(S),
    )

    @fx.union
    class Lds:
        aloop: ALoop  # type: ignore[valid-type]
        atree: ATree  # type: ignore[valid-type]
        k2: K2Lds  # type: ignore[valid-type]
        k3: K3Lds  # type: ignore[valid-type]
        k1: K1Lds  # type: ignore[valid-type]

    def _tie_s64(v64, li):
        return fx.Int64(
            llvm.inline_asm(
                T.i64,
                [fx.Int64(v64).ir_value(), fx.Int32(li).ir_value()],
                "s_mov_b64 $0, $1",
                "=s,s,s",
                has_side_effects=True,
            )
        )

    def _tie_s32(v32, li):
        return fx.Int32(
            llvm.inline_asm(
                T.i32,
                [fx.Int32(v32).ir_value(), fx.Int32(li).ir_value()],
                "s_mov_b32 $0, $1",
                "=s,s,s",
                has_side_effects=True,
            )
        )

    def _tie_v32(v32, li):
        return fx.Int32(
            llvm.inline_asm(
                T.i32,
                [fx.Int32(v32).ir_value(), fx.Int32(li).ir_value()],
                "v_mov_b32 $0, $1",
                "=v,v,s",
                has_side_effects=True,
            )
        )

    def ka_at(li, *names):
        ptr4 = ir.Type.parse("!llvm.ptr<4>")
        seg = llvm.call_intrinsic(ptr4, "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
        base = _tie_s64(fx.Int64(llvm.ptrtoint(T.i64, seg)), li)
        got = {}
        for nm in names:
            off, nb = ka.offs[nm]
            p = llvm.inttoptr(ptr4, (base + fx.Int64(off)).ir_value())
            v = llvm.load(T.i64 if nb == 8 else T.i32, p, alignment=nb, invariant=True)
            got[nm] = fx.Int64(v) if nb == 8 else fx.Int32(v)
        return SimpleNamespace(**got)

    def da(dt, li, *names):
        ptr4 = ir.Type.parse("!llvm.ptr<4>")
        base = _tie_s64(dt + fx.Int64(uniform(li)) * fx.Int64(DESC_STRIDE), li)
        got = {}
        for nm in names:
            off, nb = DESC_OFFSETS[nm]
            p = llvm.inttoptr(ptr4, (base + fx.Int64(off)).ir_value())
            v = llvm.load(T.i64 if nb == 8 else T.i32, p, alignment=nb, invariant=True)
            got[nm] = fx.Int64(v) if nb == 8 else fx.Int32(v)
        return SimpleNamespace(**got)

    def _rebind_tb(c, li, uwave: bool = False):
        """Tie tid / bid / lane / wave to ``li`` for this stage so LLVM LICM cannot hoist
        stage-local VGPR/SGPR offsets out of the outer layer loop, while masking ``tid``
        and optionally deriving wave-uniform ``wave = uniform(t >> 5) & (WAVES - 1)``
        in SGPR (bounded to ``[0, WAVES)`` so LLVM keeps zero signed-div fixups and zero
        loop-carried SGPRs, restoring scalar ``v_s_exp_f32`` and lower VGPRs at S <= 4)."""
        t = _tie_v32(fx.thread_idx.x, li) & fx.Int32(THREADS - 1)
        b = _tie_s32(fx.block_idx.x, li)
        c["tid"] = t
        c["bid"] = b
        c["lane"] = t & fx.Int32(WAVE - 1)
        c["wave"] = (
            (uniform(t >> fx.Int32(5)) & fx.Int32(WAVES - 1))
            if uwave
            else (t >> fx.Int32(5))
        )
        return b

    # At S <= 4, SGPR headroom allows keeping wave uniform in SGPR (all 4 stages at S == 1;
    # Attention/K2/K1 at 1 < S <= 4), dropping VGPRs/VALU shifts and restoring v_s_exp_f32
    # with s_sp <= 1; at S >= 8 SGPRs are at the 107 ceiling so wave stays in VGPR (s_sp=2).
    uwave_stage = S <= 4
    uwave_k3 = S == 1

    def loop_body(
        # preloaded hot args (first 8 args = 16 dwords)
        epoch: Int64, desc_table: Int64, q: Int64, o: Int64, g: Int64,
        seq_lens: Int64, scratch_a: Int64, scratch1: Int64,
        # shared step buffers (reloaded stage-locally via KernArgs)
        full_pt: Int64, swa_pt: Int64,
        sym: Int64, peers: Int64,
        res: Int64, ids: Int64, scores: Int64, xin: Int64, scratch2: Int64,
        attn_out: Int64, scratch3: Int64,
        positions: Int64, slots: Int64, swa_map: Int64, k_out: Int64, v_out: Int64,
        # trailing Int32 scalars
        start_layer: Int32, end_layer: Int32, rank: Int32, local_start: Int32,
        full_table_stride: Int32, full_table_bytes: Int32,
        swa_table_stride: Int32, swa_table_bytes: Int32,
        lens64: Int32, extra: Int32, part_in: Int32,
        slot64: Int32, swa64: Int32,
    ):  # fmt: skip
        lds = fx.SharedAllocator().allocate(Lds)
        s_lo = ka("start_layer").start_layer
        s_hi = ka("end_layer").end_layer

        def stage_guard(a_g):
            return guard.scope(
                guard.Guard(
                    a_g.epoch,
                    own=a_g.sym,
                    peers=a_g.peers,
                    rank=a_g.rank,
                    npes=W,
                    flags_offset=flags_offset,
                    fault_site=fault_site or None,
                    fault_after=fault_after,
                )
            )

        for li in range(s_lo, s_hi):
            li_u = uniform(li)
            # Wait for previous iteration's K1 (head + gate CTAs); q/g/res use CM_DEV and each
            # layer has its own distinct KV cache (never previously read in this launch).
            if li_u > ka_at(li_u, "start_layer").start_layer:
                a_sy = ka_at(li_u, "scratch1", "epoch", "sym", "peers", "rank")
                with stage_guard(a_sy):
                    k1_done_reg = sreg(
                        a_sy.scratch1, k1_layout["k1_done"][0], "k1_done"
                    )
                    poll_flags(
                        {
                            "tid": _tie_v32(fx.thread_idx.x, li_u)
                            & fx.Int32(THREADS - 1),
                            "poll": Mailbox(step_tag(a_sy.epoch, li_u), peer_gap=PEER_GAP, dev_gap=DEV_GAP).poll,
                        },
                        [(k1_done_reg, 0, K1_DONE_COUNT, FLAG_STRIDE)],
                        sync=False,
                    )
                    ffn.lds_barrier()
                    acquire_loads()
            if const_expr(ugd):
                if (_tie_s32(fx.block_idx.x, li_u) == 0) & (
                    _tie_v32(fx.thread_idx.x, li_u) == 0
                ):
                    a_ug = ka_at(li_u, "scratch3")
                    global_atomic(
                        a_ug.scratch3 + fx.Int64(k3_layout["k3_ugq"][0]), 0, xchg=True
                    )
            # ---- Stage 1: Attention
            aa = ka_at(
                li_u, "desc_table", "q", "o", "g", "seq_lens", "scratch_a", "scratch2",
                "full_pt", "swa_pt",
                "full_table_stride", "full_table_bytes",
                "swa_table_stride", "swa_table_bytes",
                "lens64", "extra", "part_in",
                "epoch", "sym", "peers", "rank",
            )  # fmt: skip
            d1 = da(
                aa.desc_table,
                li_u,
                "k_cache",
                "v_cache",
                "page_table",
                "window",
                "is_swa",
                "scale_bits",
            )
            use_swa_pt = d1.is_swa != 0
            has_pt = d1.page_table != 0
            pt = has_pt.select(d1.page_table, use_swa_pt.select(aa.swa_pt, aa.full_pt))
            t_stride = has_pt.select(
                aa.full_table_stride,
                use_swa_pt.select(aa.swa_table_stride, aa.full_table_stride),
            )
            t_bytes = has_pt.select(
                aa.full_table_bytes,
                use_swa_pt.select(aa.swa_table_bytes, aa.full_table_bytes),
            )
            a_args = {
                "q": aa.q, "o": aa.o, "k_cache": d1.k_cache, "v_cache": d1.v_cache,
                "page_table": pt, "table_stride": t_stride, "table_bytes": t_bytes,
                "seq_lens": aa.seq_lens, "lens64": aa.lens64, "extra": aa.extra,
                "window": d1.window, "part_in": aa.part_in, "scale_bits": d1.scale_bits,
                "g": aa.g,
            }  # fmt: skip
            oflag_a = sreg(aa.scratch2, k2_layout["k2_oflag"][0], "k2_oflag")
            with stage_guard(aa):
                ca = kattn_context(
                    ka_key,
                    lds,
                    a_args,
                    aa.scratch_a,
                    step_tag(aa.epoch, li_u),
                    ka_layout,
                    layer=li_u,
                    q_dev=True,
                )
                ca["og"] = sreg(aa.scratch2, k2_layout["k2_og"][0], "k2_og")
                _rebind_tb(ca, li_u, uwave=uwave_stage)
                if const_expr(key.dual):
                    # the layer's kind from its descriptor (wave-uniform): the split builds' attention, as the
                    # runner's ``_kind`` picks them (is_swa: "sliding", else "full")
                    if use_swa_pt:
                        attention.run_kattn({**ca, "KIND": "sliding"}, o_flag=oflag_a)
                    else:
                        attention.run_kattn({**ca, "KIND": "full"}, o_flag=oflag_a)
                else:
                    attention.run_kattn(ca, o_flag=oflag_a)
            # ---- Stage 2: K2 (reloaded before barrier so scalar loads hide under it)
            a2 = ka_at(
                li_u, "desc_table", "o", "g", "res", "ids", "local_start", "scores", "xin",
                "scratch2", "epoch", "sym", "peers", "rank",
            )  # fmt: skip
            d2 = da(
                a2.desc_table, li_u, "w_o", "alpha", "beta", "pre_w", "w_router", "bias",
                "w_pool", "xn_w", "npw", "alpha2",
            )  # fmt: skip
            k2_args = {
                "o": a2.o, "g": a2.g, "res": a2.res, "w_o": d2.w_o, "alpha": d2.alpha,
                "beta": d2.beta, "pre_w": d2.pre_w, "w_router": d2.w_router, "bias": d2.bias,
                "w_pool": d2.w_pool, "xn_w": d2.xn_w, "ids": a2.ids, "local_start": a2.local_start,
                "scores": a2.scores, "xin": a2.xin, "npw": d2.npw, "alpha2": d2.alpha2,
            }  # fmt: skip
            if const_expr(key.fold):
                k2_args["fold_w"] = da(a2.desc_table, li_u, "fold_w").fold_w  # (K2Build.fold)
            with stage_guard(a2):
                c2 = k2_context(
                    k2_key,
                    lds.k2.peek(),
                    k2_args,
                    a2.scratch2,
                    a2.sym,
                    a2.peers,
                    a2.rank,
                    step_tag(a2.epoch, li_u),
                    k2_layout,
                    layer=li_u,
                )
                _rebind_tb(c2, li_u, uwave=uwave_stage)
                c2["res_cm"] = CM_DEV  # (fold) the stream: the previous layer's K3 wrote it in this launch
                ffn.lds_barrier()
                post_attn.run_k2(
                    c2,
                    route_flag=c2["rflag"],
                    xin_flag=c2["xinflag"],
                    o_flag=c2["oflag"],
                    QL=QL,
                )
            # ---- Stage 3: K3
            a3 = ka_at(
                li_u, "desc_table", "xin", "ids", "scores", "local_start", "res", "attn_out",
                "scratch2", "scratch3", "scratch1", "epoch", "sym", "peers", "rank",
            )  # fmt: skip
            d3 = da(
                a3.desc_table, li_u, "w13", "s13", "w2", "s2", "pen_w", "pfw",
                "alpha2", "beta2", "npw", "w_unpool", "last_in",
            )  # fmt: skip
            k3_args = {
                "xin": a3.xin, "ids": a3.ids, "scores": a3.scores, "local_start": a3.local_start,
                "w13": d3.w13, "s13": d3.s13, "w2": d3.w2, "s2": d3.s2, "pen_w": d3.pen_w,
                "res": a3.res, "pfw": d3.pfw, "alpha": d3.alpha2, "beta": d3.beta2, "npw": d3.npw,
                "w_unpool": d3.w_unpool, "attn_out": a3.attn_out, "last": d3.last_in,
                "xinq": a3.scratch2 + fx.Int64(k2_layout["k2_xinq"][0]),
            }  # fmt: skip
            with stage_guard(a3):
                tag3 = step_tag(a3.epoch, li_u)
                c3 = k3_context(
                    k3_key,
                    lds.k3.peek(),
                    k3_args,
                    a3.scratch3,
                    a3.sym,
                    a3.peers,
                    a3.rank,
                    tag3,
                    k3_layout,
                    sy,
                    layer=li_u,
                )
                _rebind_tb(c3, li_u, uwave=uwave_k3)
                if not key.pfx:
                    c3["no_pfx"] = True  # (``ffn.run_k3``: the plain order)
                rflag3 = sreg(a3.scratch2, k2_layout["k2_rflag"][0], "k2_rflag")
                xinflag3 = sreg(a3.scratch2, k2_layout["k2_xinflag"][0], "k2_xinflag")
                resflag3 = sreg(a3.scratch2, k2_layout["k2_resflag"][0], "k2_resflag")
                idx3 = sreg(a3.scratch2, k2_layout["k2_idx"][0], "k2_idx")
                xflag3 = sreg(a3.scratch1, k1_layout["k1_xflag"][0], "k1_xflag")
                xput3 = Mailbox(tag3 + 1, peer_gap=PEER_GAP, dev_gap=DEV_GAP).put
                ffn.lds_barrier()
                ffn.run_k3(
                    c3,
                    route_flag=rflag3,
                    xin_flag=xinflag3,
                    x_flag=xflag3,
                    x_put=xput3,
                    res_flag=(resflag3, S * post_attn.a_parts(S)),
                    ids_mb=idx3,
                    sc_mb=c3.get("own_scx"),
                )
            # ---- Stage 4: Next layer's K1 (signals k1_done under tag1 for iteration li + 1)
            a1 = ka_at(
                li_u, "desc_table", "positions", "slots", "swa_map", "q", "k_out", "v_out", "g",
                "slot64", "swa64", "scratch1", "epoch", "sym", "peers", "rank",
                *(("scratch2", "scratch3") if defer else ("attn_out",)),
            )  # fmt: skip
            d4 = da(
                a1.desc_table, li_u, "w1", "cos_sin1", "k_cache1", "v_cache1", "use_rope1", "use_swa1",
                *(("pfw", "beta2", "npw") if defer else ()),
            )  # fmt: skip
            k1_args = {
                "x": (a1.scratch2 + fx.Int64(k2_layout["k2_c1"][0])) if defer else a1.attn_out,
                "w": d4.w1,
                **({"pfw": d4.pfw, "beta2": d4.beta2, "npw": d4.npw} if defer else {}),
                "cos_sin": d4.cos_sin1, "positions": a1.positions, "slots": a1.slots,
                "swa_map": a1.swa_map, "k_cache": d4.k_cache1, "v_cache": d4.v_cache1,
                "q_out": a1.q, "k_out": a1.k_out, "v_out": a1.v_out, "g_out": a1.g,
                "use_rope": d4.use_rope1, "use_swa": d4.use_swa1, "slot64": a1.slot64,
                "swa64": a1.swa64,
            }  # fmt: skip
            with stage_guard(a1):
                tag1 = step_tag(a1.epoch, li_u + 1)
                c1 = k1_context(
                    k1_key,
                    lds.k1.peek(),
                    k1_args,
                    a1.scratch1,
                    tag1,
                    k1_layout,
                    merged=True,
                    layer=li_u + 1,
                )
                bid1 = _rebind_tb(c1, li_u, uwave=uwave_stage)
                c1["late"] = k1_late(S, W, yd_build(k3_key))
                c1["npes"] = W  # (pre_attn.k1_plan: K3's CTA map)
                if const_expr(defer):
                    c1.update(
                        d_poll=Mailbox(tag1 - 1, peer_gap=PEER_GAP, dev_gap=DEV_GAP).poll,
                        d_unp=preg(a1.sym, sy["unp"][0], "unp"),
                        d_nscal=sreg(a1.scratch3, k3_layout["k3_nscal"][0], "k3_nscal"),
                    )
                done1 = sreg(a1.scratch1, k1_layout["k1_done"][0], "k1_done")
                ffn.lds_barrier()
                pre_attn.run_k1(c1, bid1, x_flag=c1["xflag"], done_flag=done1)

    ka = KernArgs(
        [
            (n, 8 if t is Int64 else 4)
            for n, t in loop_body.__annotations__.items()
            if n != "return"
        ]
    )
    loop_ = flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])(loop_body)

    @flyc.jit
    def launch(
        epoch: Int64, desc_table: Int64, q: Int64, o: Int64, g: Int64,
        seq_lens: Int64, scratch_a: Int64, scratch1: Int64,
        full_pt: Int64, swa_pt: Int64,
        sym: Int64, peers: Int64,
        res: Int64, ids: Int64, scores: Int64, xin: Int64, scratch2: Int64,
        attn_out: Int64, scratch3: Int64,
        positions: Int64, slots: Int64, swa_map: Int64, k_out: Int64, v_out: Int64,
        start_layer: Int32, end_layer: Int32, rank: Int32, local_start: Int32,
        full_table_stride: Int32, full_table_bytes: Int32,
        swa_table_stride: Int32, swa_table_bytes: Int32,
        lens64: Int32, extra: Int32, part_in: Int32,
        slot64: Int32, swa64: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        loop_(
            epoch, desc_table, q, o, g,
            seq_lens, scratch_a, scratch1,
            full_pt, swa_pt,
            sym, peers,
            res, ids, scores, xin, scratch2,
            attn_out, scratch3,
            positions, slots, swa_map, k_out, v_out,
            start_layer, end_layer, rank, local_start,
            full_table_stride, full_table_bytes,
            swa_table_stride, swa_table_bytes,
            lens64, extra, part_in,
            slot64, swa64,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    preload = int(os.environ.get("SGLANG_AMD_MONO_KERNARG_PRELOAD", "8"))
    if preload > 0:
        launch = flyc.compile[
            {"llvm_options": {"amdgpu-kernarg-preload-count": preload}}
        ](launch)
    return launch
