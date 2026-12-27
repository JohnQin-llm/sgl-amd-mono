# SPDX-License-Identifier: Apache-2.0
"""Muse Spark's gfx1250 device helpers that ``sgl_amd_mono.common`` does not hold:
the step's mailbox tag, the fences of a plain-words hand-off and the async
global -> LDS copies (gfx1250 counts stores apart from loads, and its LDS copies on
their own counter, ``s_wait_asynccnt``)."""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.ops import CM_DEV, clock, rsrc, uniform, wait_stores
from sgl_amd_mono.common.plan import BLOCKS, PAIR_BYTES, THREADS, WAVES
from sgl_amd_mono.muse_spark import TP
from sgl_amd_mono.muse_spark.gfx1250.config import HIDDEN, LAYER_SLOTS, MAX_TOKENS, Q_K


def step_tag(epoch_ptr, layer):
    """The layer's mailbox tag this step, ``step * LAYER_SLOTS + layer + 1``: the
    step is word 0 of the epoch buffer, which the host moves on after a step's last
    launch. Graph-safe, and no mailbox is cleared between steps."""
    step = uniform(bo.buffer_load(rsrc(epoch_ptr), 0, vec_width=1, dtype=T.i32))
    return step * LAYER_SLOTS + layer + 1


# ---------------------------------------------------------------- CTA role rotation (opt-in)
# The hardware places block b of a launch on XCD (b + c) & 7 (FCD = XCD >> 2), c = (4 - PIPE - 4 QUEUE) & 7 from
# HW_ID2 (QUEUE bits 3:0, PIPE 5:4; analysis/handoff_rootcause.md 5b): c follows the queue state, so which roles
# share an XCD / FCD changes from process to process. SGLANG_AMD_MONO_MUSE_ROT set: the merged layer's stage roles
# take role = (b + c + r) & (BLOCKS - 1), so role R runs on XCD (R - r) & 7 whatever c is (each role computes what
# it always did: the outputs are the same bits). "w": r is epoch word ROT_WORD (the host writes it; probe), and
# block 0 stores c + 16 to word ROT_SEEN; "0".."7": r is that constant; "x" (probe): roles by block id (not
# rotated) and block 0 ORs bit c into word ROT_SEEN every launch. "" (default): roles by block id.
ROT = os.environ.get("SGLANG_AMD_MONO_MUSE_ROT", "")
assert ROT in ("", "w", "x") or ROT in tuple("01234567"), ROT
ROT_WORD = 6  # epoch buffer words past the guard's (guard.py: 0-5 used, GUARD_WORDS 8)
ROT_SEEN = 7
# SGLANG_AMD_MONO_MUSE_CREC=1 (observe-only c record, with any ROT but "w"): block 0 of every merged-layer launch ORs
# bit c into epoch word ROT_SEEN (the outputs are the same bits); the runner copies the word to the host and clears
# it at each step's end and logs per rank the c sets of sampled steps ("[muse c-record]"): which placement class the
# served graph stream gets (unrotated roles: class (-c) & 3, best 0; ROT=0 makes it 0 for any c).
CREC = os.environ.get("SGLANG_AMD_MONO_MUSE_CREC", "0") == "1"
assert not (CREC and ROT == "w"), "SGLANG_AMD_MONO_MUSE_CREC and ROT=w both use epoch word ROT_SEEN"
_ROLE: list = []  # the role index the stage contexts read (``role_bid``), set by a build's body at trace time
# SGLANG_AMD_MONO_MUSE_IPF_KB (opt-in): "<kb>[,<k1 kb>]": every wait of the merged layer prefetches the next kb KB of
# code into the I$ before its first poll (common.sync.IPF_KB); the next layer's K1 (the launch's tail: a window past
# the loaded image faults) takes <k1 kb> (default kb). "": off. SGLANG_AMD_MONO_MUSE_NOVOPD=1: the merged layer is
# compiled without VOPD pairing (amdgpu-enable-vopd=False, ROCm/ATOM 7e9a491db).
IPF = os.environ.get("SGLANG_AMD_MONO_MUSE_IPF_KB", "")
NOVOPD = os.environ.get("SGLANG_AMD_MONO_MUSE_NOVOPD", "0") == "1"
# SGLANG_AMD_MONO_MUSE_PFEN=1 (opt-in; MONO-A M-dev D1): every wave of the merged layer sets MODE.SCALAR_PREFETCH_EN
# (MODE bit 24) at entry. s_prefetch_inst is a no-op without it, and a wave starts with it set only if it is the first
# of its program on the WGP (aiter 908a0b02b, gemm_common_gfx1250.prefetch_kernel_code), so the IPF windows above did
# nothing on relaunches of the same binary. The bit gates scalar prefetch only: the outputs are the same bits.
PFEN = os.environ.get("SGLANG_AMD_MONO_MUSE_PFEN", "0") == "1"
# SGLANG_AMD_MONO_MUSE_KVT=1 (opt-in, ATTN3 12-25): on a sliding layer build whose launch runs the next layer's K1, the
# K1 CTAs past KVT0 touch the next (sliding) layer's window K / V pages into the memory-side cache after their GEMV
# (``pre_attn.kv_touch``), so that layer's attention reads them from MALL, not HBM, at the next launch's entry (a 0.53 MB
# set survives <= ~48 MB of other traffic [M node-a probe]). Plain-scope prefetches of old keys only: same bits.
KVT = os.environ.get("SGLANG_AMD_MONO_MUSE_KVT", "0") == "1"
KVT0 = 96  # the first K1 CTA that touches a page (the CTAs from 96 have no head / gate task and are not late at TP8)
# SGLANG_AMD_MONO_MUSE_QDIE=1 (opt-in, ATTN3 12-25; read at import, in LayerBuild's key): the merged launch's K1 runs
# q head j's task on a CTA of base die j / 8 (the die of its KV head's attention tasks under the attention's DM
# placement, role die ((bid - ROT) & 7) >> 2), not on CTA j: the next attention's Q copy then reads lines written on
# its own die (a cross-die line costs ~0.6 us idle, ~1.1 us loaded [M XJ]). The same head tasks on other CTAs of
# 0 .. 15: the same bits.
QDIE = os.environ.get("SGLANG_AMD_MONO_MUSE_QDIE", "0") == "1"
# SGLANG_AMD_MONO_MUSE_CRFIX_PSN=1 (opt-in, CRFIX 12-25; in LayerBuild's key; layout.K1_PSN reads the same knob): the
# merged launch's K1 partials as sentinel words (``layout.K1_PSN``). Same sums in the same order: bitwise on finite
# values (a partial whose bits are all ones, a NaN, is stored as 0xFFFFFFFE: still NaN, only the payload changes).
CRFIX_PSN = os.environ.get("SGLANG_AMD_MONO_MUSE_CRFIX_PSN", "0") == "1"
# SGLANG_AMD_MONO_MUSE_CRFIX_OGR=1 (opt-in, CRFIX 12-25; in LayerBuild's key): a merged launch's non-fold o tasks take their
# WMMA B operands straight from the og tagged pairs into VGPRs (``post_attn.og_frag_specs`` / ``og_frags``, OGREG's
# fragments: 16 VGPRs a lane at TP8), not through ``xs``: no og LDS stores, no barrier, no LDS reads before the first o
# WMMA. Same words, WMMAs and sums: bitwise.
CRFIX_OGR = os.environ.get("SGLANG_AMD_MONO_MUSE_CRFIX_OGR", "0") == "1"
# SGLANG_AMD_MONO_MUSE_ATTNX_RTE=1 (opt-in, ATTNX 12-25; read at import, in LayerBuild's key and the symbol as axr): a
# merged launch's sliding attention at one request of 8 rows runs ``stages.attention_vr`` (VR's per-32-key-block form,
# 8 key eighths a row tile, one die-local record exchange, the combine + norm-gate on the same CTAs) instead of the task
# loop and the merge jobs. NOT bitwise: the reduction order of the sliding softmax (fp64-judged; main 12-25 ~07:2xZ).
ATTNX_RTE = os.environ.get("SGLANG_AMD_MONO_MUSE_ATTNX_RTE", "0") == "1"
# SGLANG_AMD_MONO_MUSE_ATTNX_OSR=1 (opt-in, ATTNX 12-25; read at import, in LayerBuild's / K2Build's key and the symbols as
# osr): the o all-reduce as sentinel words in two layer-parity copies of ``attn`` (``stages.post_attn.OSR``). Bitwise.
ATTNX_OSR = os.environ.get("SGLANG_AMD_MONO_MUSE_ATTNX_OSR", "0") == "1"
# SGLANG_AMD_MONO_MUSE_ATTNX_RIPF=<kb> (opt-in, ATTNX 12-26 KSW; read at import, in LayerBuild's key and the symbol as rip;
# 0 off, else a multiple of 4 up to 32): wave 0 of each working CTA of the rte stage (``stages.attention_vr.run_ax``)
# issues one guarded I$ window of <kb> KB at the stage's entry, so the stage's code is in flight while the CTA waits for
# its lengths, page ids and k1_done (the task form has AIPF / AIPFF; rte had none); wave 0 of every other CTA issues one
# where its path leaves the stage for its k1_done wait and K2. An instruction prefetch only (PFEN's guard against the
# code's end): bitwise.
ATTNX_RIPF = int(os.environ.get("SGLANG_AMD_MONO_MUSE_ATTNX_RIPF", "0"))
assert ATTNX_RIPF % 4 == 0 and 0 <= ATTNX_RIPF <= 32, ATTNX_RIPF
# SGLANG_AMD_MONO_MUSE_ATTNX_PFREP (opt-in, ATTNX 12-26 KSW; read at import, in LayerBuild's key
# and the symbol as pr): the next-launch code prefetch (``layer.prefetch_code``) per base die. The L2 sits on the two
# base dies and the plain prefetch gives each 128 B line to one block, so a line is warmed on one die only. 1: the
# blocks of each die warm the whole next object; 2: also the object two layers on (the kinds alternate). Reads only,
# within each entry's code range: bitwise.
ATTNX_PFREP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_ATTNX_PFREP", "0"))
assert ATTNX_PFREP in (0, 1, 2), ATTNX_PFREP
# SGLANG_AMD_MONO_MUSE_ATTNX_OROT (opt-in, ATTNX 12-25; read at import, in LayerBuild's key and the symbol as orot): the
# 8-row merged launch's o all-reduce as sentinel words (half the tagged bytes) in per-layer slots rotated by step,
# slot (step % 3, layer) of ``attn_rot_s`` (``stages.post_attn``). Bitwise. 3 (the served form): each boundary thread
# re-arms the words it polled at the end of its launch (``layer.orot_tail``), after its last release, so every slot is
# armed again by the launch that wrote it, whatever the step counter does between launches. 1 / 2: each merged launch
# re-arms its layer's slot of the NEXT step (1: every CTA after its attention stage; 2: at the launch's entry); a step
# that moves the counter without that layer's merged launch (a width > 16 step on a BF16_MONO layer,
# SGLANG_AMD_MONO_MUSE_SKIP, a harness pass that skips layers) leaves a slot holding old words, and a later poll returns
# them. (12-26: 1 is the served value of env/c1_d1226.env and OROT 3 lost a c=8 np8 screen, so the
# import refusal of 1 / 2 without SGLANG_AMD_MONO_MUSE_ATTNX_OROT_SCREEN=1 is dropped on this branch; objects unchanged.)
ATTNX_OROT = int(os.environ.get("SGLANG_AMD_MONO_MUSE_ATTNX_OROT", "0"))
assert ATTNX_OROT in (0, 1, 2, 3), ATTNX_OROT
OROT_T = 8  # (ATTNX_OROT) the rows a slot holds: the sentinel form serves 8-row builds only
# SGLANG_AMD_MONO_MUSE_CRFIX_K1F=1 (opt-in, CRFIX 12-25; read at import, in LayerBuild's key): the merged launch's K1 ring
# GEMV at one K step a wave (TP8) waits for its own ring copies and reads every tile's WMMA A fragments into VGPRs
# before the x poll, not after x lands: a CTA's ~160 KB of fragment reads (LDS-bound, ~0.65 us at 128 B/clk) leave the
# x -> partials path. The same fragments, WMMAs and order: the same bits.
CRFIX_K1F = os.environ.get("SGLANG_AMD_MONO_MUSE_CRFIX_K1F", "0") == "1"
# SGLANG_AMD_MONO_MUSE_CRFIX_DOMH=1 (opt-in, CRFIX 12-25; read at import, in LayerBuild's key): the merged launch's K1 at
# TP8 8 rows (16 K parts, 36 head / gate tasks, the boundary's CTAs 8 .. 15 late) by die: die d's 18 tasks (q heads
# 8 d .., k / v head d, gates 8 d ..; q head j on its KV head's die as QDIE) and their 72 row tiles x 16 K parts all on
# die d's CTAs, so a task's partials come from its own die (in-GPU hand-off ~0.3 vs ~0.65 us idle, 0.6 vs 1.1 loaded).
# A CTA keeps one K part and contiguous die tiles (9, or 10 / 11 in the 4 parts that lose a boundary CTA). Every
# (tile, part) partial is the same sum on any CTA: the same bits.
CRFIX_DOMH = os.environ.get("SGLANG_AMD_MONO_MUSE_CRFIX_DOMH", "0") == "1"
# SGLANG_AMD_MONO_MUSE_DOMH_LATE (with CRFIX_DOMH; default 0; read at import, in LayerBuild's key): the die split by arrival. The
# unpool CTAs (0 .. 7 and 72 .. 127) enter K1 ~5 us before the boundary's x and their tile copies end after it lands (npes-8
# trace: they are the GEMV's last CTAs, ~0.9 us behind the others), while the rest wait >= 13 us. 1: 6 tiles a late CTA, 10 an
# early one (12 in the 4 parts that lose a boundary CTA); 2: at most 11 (those 4 parts' late CTAs 9 and 8). A CTA copies only
# its own tiles (DOMH copies DOMH_MAXT everywhere). Every (tile, part) partial is the same sum on any CTA: the same bits.
DOMH_LATE = int(os.environ.get("SGLANG_AMD_MONO_MUSE_DOMH_LATE", "0")) if CRFIX_DOMH else 0
assert DOMH_LATE in (0, 1, 2), DOMH_LATE


def l2_prefetch_plain(gaddr):
    """``global_prefetch_b8`` of this lane's ``PF_LINE`` line at ``gaddr`` (Int64) at a non-DEV / SYS scope (llvm.prefetch
    locality 2, SCOPE_SE): the line comes through GL2 and the memory-side cache. No data, no counter; keep the address in
    the buffer. Give it a wave-uniform SGPR base + a 32-bit lane offset (``l2_prefetch_plain_gvs``): the saddr form."""
    g = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(gaddr))).result
    llvm.intr_prefetch(g, 0, 2, 1)


def l2_prefetch_plain_gvs(base, lane_off):
    """``l2_prefetch_plain`` in the SGPR-base form (``l2_prefetch_gvs``'s): ``base`` wave-uniform (uniform64), ``lane_off``
    this lane's unsigned Int32 byte offset."""
    l2_prefetch_plain(base + fx.Int64(fx.Uint32(lane_off)))
# SGLANG_AMD_MONO_MUSE_PIPE2 (opt-in bits; MONO-A M-dev D4; read at import, not in a key: a cache dir an arm): two poll
# rounds in flight (``Mailbox.poll_masked_pipe``) at bit 1 the og pairs (post_attn.stage_og_rows, OGJ 0 / 1), bit 2
# the next K1's x pairs (pre_attn x poll, K1_XPF 0, no K1_XA), bit 4 the dn's mids pairs (ffn.stage_mid_q, K3_DNJ: its
# first round as today, then the pipe): a round goes out about every half round trip instead of every round trip +
# s_sleep. The same words: bitwise. (The fin task's y poll in the pipe spilled 22 VGPRs at TP8: not offered.)
PIPE2 = int(os.environ.get("SGLANG_AMD_MONO_MUSE_PIPE2", "0"))
_HWREG_MODE_SCALAR_PREFETCH_EN = 1 | (24 << 6)  # hwreg(HW_REG_MODE, 24, 1)


def prefetch_enable():
    """Set MODE.SCALAR_PREFETCH_EN on this wave (``PFEN``)."""
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [fx.Int32(_HWREG_MODE_SCALAR_PREFETCH_EN).ir_value(), fx.Int32(1).ir_value()],
        [],
        [],
    )
# SGLANG_AMD_MONO_MUSE_MGAP=1 (opt-in): the sliding merge's tagged-record poll (attention.tagged_recs) re-polls at
# DEV_GAP like every other device-scope poll, not s_sleep 1 (analysis/sync_hygiene_audit.md (D))
MGAP = os.environ.get("SGLANG_AMD_MONO_MUSE_MGAP", "0") == "1"


def ipf_windows(ipf: str):
    """(main window, K1 window) in KB of an IPF string."""
    if not ipf:
        return 0, 0
    w = [int(x) for x in ipf.split(",")]
    assert all(x % 4 == 0 and 0 <= x <= 32 for x in w), ipf
    return w[0], (w[1] if len(w) > 1 else w[0])


def role_bid():
    """This CTA's stage-role index: the rotated one inside ``role_enter`` / ``role_exit``, else the block id."""
    return _ROLE[-1] if _ROLE else fx.block_idx.x


def hw_rotation():
    """The launch's dispatch rotation c (wave-uniform: every block of a launch reports the same queue)."""
    v = fx.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32), [], "s_getreg_b32 $0, hwreg(24, 0, 32)", "=s", has_side_effects=True
        )
    )
    return (fx.Int32(4) - ((v >> 4) & 3) - ((v & 15) << 2)) & 7


@flyc.jit
def _rot_seen(epoch_ptr, c):
    """(probe) block 0 stores the launch's c + 16 to epoch word ROT_SEEN, for the host to read."""
    if (fx.block_idx.x == 0) & (fx.thread_idx.x == 0):
        bo.buffer_store(c + 16, rsrc(epoch_ptr), ROT_SEEN, cache_modifier=CM_DEV)


@flyc.jit
def _rot_mask(epoch_ptr, c):
    """(probe "x") block 0 ORs bit c into epoch word ROT_SEEN: the set of every launch's c since the host cleared it."""
    if (fx.block_idx.x == 0) & (fx.thread_idx.x == 0):
        ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(epoch_ptr) + fx.Int64(ROT_SEEN * 4))).result
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp._or, ptr, as_ir_value(fx.Int32(1) << c), llvm.AtomicOrdering.monotonic, syncscope="agent"
        )


def role_enter(epoch_ptr, rot: str, crec: bool = False):
    """Start the rotated roles (``rot`` as ``ROT``) for the stage contexts built after it; returns the role index.
    ``role_exit`` ends them (a build's body calls both at trace time). ``crec`` (as ``CREC``): record c (word
    ROT_SEEN)."""
    _ROLE.clear()
    b = fx.block_idx.x
    if not rot and not crec:
        return b
    assert not (crec and rot == "w"), "CREC and ROT=w both use epoch word ROT_SEEN"
    c = hw_rotation()
    if rot == "x" or crec:
        _rot_mask(epoch_ptr, c)
    if rot in ("", "x"):
        return b
    if rot == "w":
        r = uniform(bo.buffer_load(rsrc(epoch_ptr), ROT_WORD, vec_width=1, dtype=T.i32))
        _rot_seen(epoch_ptr, c)
    else:
        r = fx.Int32(int(rot))
    role = (b + c + r) & (BLOCKS - 1)
    _ROLE.append(role)
    return role


def role_exit():
    _ROLE.clear()


def release_stores():
    """Order this wave's earlier device-scope stores before a flag that other CTAs
    poll: wait for them (a workgroup release fence alone does not wait for global
    stores), then the fence."""
    wait_stores()
    llvm.FenceOp(llvm.AtomicOrdering.release, syncscope="workgroup")


def acquire_loads():
    """Order this thread's later loads after a flag it polled."""
    llvm.FenceOp(llvm.AtomicOrdering.acquire, syncscope="workgroup")


# ---------------------------------------------------------------- stage trace
WTRACE0 = (
    32  # the first per-wave stamp slot (``wstamp``): WTRACE0 + point * WAVES + wave
)
WTRACE_POINTS = 4  # per-wave stamp points a kernel
# the CTAs whose waves stamp (a clock read costs tens of ns and the reads queue); SGLANG_AMD_MONO_WTRACE_BIDS=""
# turns the per-wave stamps off (they delay their CTAs by a few us)
WTRACE_BIDS = tuple(
    int(x)
    for x in os.environ.get("SGLANG_AMD_MONO_WTRACE_BIDS", "8,40,72").split(",")
    if x
)
# Trace builds are timing-neutral by default: no stamp waits for stores / loads to complete (trace_release, lstamp,
# draft stamp 12). Such waits held the 128 unpool CTAs ~4.2 us until their pushes were acked (stage_unpool stamp
# 11 -> 26), so traced K3-tail / unpool / K1 spans were wrong. SGLANG_AMD_MONO_TRACE_WAITS=1 restores the waits (store /
# load completion stamps; NOT timing-neutral). Untraced builds are unchanged either way.
TRACE_WAITS = os.environ.get("SGLANG_AMD_MONO_TRACE_WAITS", "0") == "1"
TRACE_SLOTS = 96  # stamps a CTA: int64 clock ticks (100 MHz) at trace[((layer % TRACE_LAYERS) BLOCKS + bid) TRACE_SLOTS + idx]
TRACE_LAYERS = 64  # a layer's own stamp slots (``c["layer"]``): a server snapshot keeps every layer's last launch
TRACE_BLOCKS = BLOCKS  # CTAs a launch


# SGLANG_AMD_MONO_MUSE_TRACE_KEEP="region:i,j .. region:*" (trace builds only; untraced builds are unchanged): only
# these stamps are compiled in (``stamp_kept``, TP8X's form); a region not listed keeps none, "region:*" every one.
# Empty (default): every stamp. Each stamp holds a few VGPRs at its point: a full-only traced layer at 255 + the
# stamps spills (node-a kc 21:2xZ), so its twin keeps the chain's levels only. Read at import: a cache dir an arm.
TRACE_KEEP_SPEC = " ".join(os.environ.get("SGLANG_AMD_MONO_MUSE_TRACE_KEEP", "").replace(";", " ").split())
TRACE_KEEP = {
    reg: (None if idx == "*" else frozenset(int(i) for i in idx.split(",") if i))
    for reg, _, idx in (tok.partition(":") for tok in TRACE_KEEP_SPEC.split())
}


def stamp_kept(c, idx) -> bool:
    """(trace builds) whether stamp ``idx`` of ``c``'s region is compiled in (``TRACE_KEEP``)."""
    if not TRACE_KEEP:
        return True
    keep = TRACE_KEEP.get(getattr(c["trace"], "region", ""), frozenset())
    return keep is None or (isinstance(idx, int) and idx in keep)


@flyc.jit
def stamp(c, idx: int):
    """Trace stamp ``idx`` of this CTA, compiled in by a build with ``trace``: the
    100 MHz realtime clock, an int64 in the launch's ``*_trace`` scratch region
    (``c["trace"]``, a pair a stamp), written by thread 0."""
    if const_expr(not c.get("trace_on", False)):
        return
    if const_expr(not stamp_kept(c, idx)):
        return
    layer = c.get("layer")
    if const_expr(layer is None):
        base = c["bid"] * TRACE_SLOTS
    else:
        base = (layer % TRACE_LAYERS) * (TRACE_BLOCKS * TRACE_SLOTS) + c[
            "bid"
        ] * TRACE_SLOTS
    if c["tid"] == 0:
        now = clock()
        addr = c["trace"].value + fx.Int64((base + idx) * 8)
        ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr)).result
        llvm.StoreOp(as_ir_value(now), ptr, alignment=8)


@flyc.jit
def wstamp(c, point: int):
    """Per-wave trace stamp ``point`` (0 .. WTRACE_POINTS - 1) of the ``WTRACE_BIDS`` CTAs: every wave's lane 0
    stores the clock at slot WTRACE0 + point * WAVES + wave (``stamp``'s region and build switch)."""
    if const_expr(not c.get("trace_on", False) or not WTRACE_BIDS):
        return
    assert 0 <= point < WTRACE_POINTS
    layer = c.get("layer")
    if const_expr(layer is None):
        base = c["bid"] * TRACE_SLOTS
    else:
        base = (layer % TRACE_LAYERS) * (TRACE_BLOCKS * TRACE_SLOTS) + c[
            "bid"
        ] * TRACE_SLOTS
    bid = c["bid"]
    hit = bid == WTRACE_BIDS[0]
    for b in WTRACE_BIDS[1:]:
        hit = hit | (bid == b)
    if hit & (c["lane"] == 0):
        now = clock()
        addr = c["trace"].value + fx.Int64(
            (base + WTRACE0 + point * WAVES + c["wave"]) * 8
        )
        ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr)).result
        llvm.StoreOp(as_ir_value(now), ptr, alignment=8)


# SGLANG_AMD_MONO_OG_ONCE (default 1; a merged launch): the attention's merge writes the normed, gated o rows (the
# o projection's operand) where it would write o; the o tasks copy them into LDS instead of every CTA rebuilding
# them from o and the gate, a round a token pair. The same values (the expressions and their order are the og
# rows'). 0: the first form.
OG_ONCE = os.environ.get("SGLANG_AMD_MONO_OG_ONCE", "1") == "1"


def _push_set():
    """SGLANG_AMD_MONO_PUSH_ALL: the exchanges whose pushes go out from every wave of the CTA, a wave to one
    rank (``wave_rank``): "o" (the attention all-reduce), "pred" (the pooled slices), "fin" (the experts'
    all-reduce), "unp" (the unpooled rows); "1" / "all": every one, "0": none (the first forms: a thread stores
    its values to the ranks in turn). Default: "o" at TP 4, every one from TP 8 (seven peers: a thread's stores in
    turn put a fan-out's last peer seven stores behind its first)."""
    v = os.environ.get("SGLANG_AMD_MONO_PUSH_ALL", "o" if TP <= 4 else "all")
    if v in ("1", "all"):
        return frozenset(("o", "pred", "fin", "unp"))
    if v in ("0", ""):
        return frozenset()
    out = frozenset(x for x in v.split(",") if x)
    assert out <= {"o", "pred", "fin", "unp"}, v
    return out


PUSH_SET = _push_set()
# SGLANG_AMD_MONO_MUSE_FANOUT (A/B probes, default none; read at import, not in a key: a cache dir an arm. Bitwise: the
# same stores and the same sums in the same order, from other waves or to the ranks in another order). A wave's later
# loads and its release (``s_wait_storecnt 0``) wait for its earlier remote stores' round trips, and pushes that start
# at rank 0 on every rank queue on one link first. "rot": an all-waves push's wave group g stores to rank
# (rank + 1 + g) % npes, and a thread's serial pushes (the pred task's first form) go to the ranks in that order;
# "split": the o tasks push from waves 0 .. WAVES / 2 only, and the attention boundary (its poll of the ranks' partial
# o rows, the sums and x halves, the norm sums, the stream update) runs on waves WAVES / 2 .. with two threads'
# columns a thread (``post_attn.bsplit``); "msk": the boundary's poll re-polls only the words not yet current
# (``Mailbox.poll_masked``); "xfw": K1's x-flag poll from the last wave (the unpool pushes leave from the first).
FANOUT = frozenset(x for x in os.environ.get("SGLANG_AMD_MONO_MUSE_FANOUT", "").split(",") if x)
assert FANOUT <= {"rot", "split", "msk", "xfw"}, FANOUT
# SGLANG_AMD_MONO_ATTN_CM (default 1; 0: the first layout): the attention all-reduce's region CTA-major,
# [source][o CTA][token][the CTA's task slot][16 columns], instead of [source][token][column]. A remote store
# instruction is fast when its lanes fill whole 128 B blocks and several times slower when it writes a block in
# part. An o task's rows of a token are 64 B and their column neighbours are other CTAs' tasks; CTA-major, a CTA's
# task slots of a token are 384 contiguous bytes (a round's four slots 256 B, its last two 128 B).
ATTN_CM = os.environ.get("SGLANG_AMD_MONO_ATTN_CM", "1") == "1"
ATTN_SLOTS = -(
    -(HIDDEN // 16) // BLOCKS
)  # o tasks (16 columns) a CTA: post_attn.O_PER_CTA
ATTN_COLS = (
    BLOCKS * ATTN_SLOTS * 16 if ATTN_CM else HIDDEN
)  # columns a (source, token) of ``attn``


def wave_rank(c, npes: int, waves: int = WAVES):
    """The rank this thread's wave stores to in an all-waves push (THREADS / npes threads a rank: whole waves),
    as a wave-uniform scalar, and the thread's index among the rank's threads. ``waves`` < WAVES: only the first
    ``waves`` waves push (waves * WAVE / npes threads a rank; the caller masks the other threads). FANOUT "rot":
    wave group g stores to rank (rank + 1 + g) % npes (every rank starts at its next peer)."""
    nt = waves * WAVE
    tpd = nt // npes
    assert nt % npes == 0 and tpd % WAVE == 0 and npes & (npes - 1) == 0, (npes, waves)
    g = uniform(c["tid"] // tpd)
    if "rot" in FANOUT and npes > 1 and "rank" in c:
        g = uniform((c["rank"] + 1 + g) & (npes - 1))
    return g, c["tid"] % tpd, tpd


def peer_order(c, npes: int, j: int):
    """The rank a thread's j-th serial push goes to: j, or with FANOUT "rot" (rank + 1 + j) % npes (a wave-uniform
    scalar: pick the base with ``rank_base``)."""
    if "rot" in FANOUT and npes > 1:
        return uniform((c["rank"] + 1 + j) & (npes - 1))
    return j


def rank_base(bases, dest):
    """``bases[dest]`` (Int64 addresses) for the wave-uniform scalar ``dest`` by scalar selects: the store's
    resource stays in SGPRs (a per-lane select makes LLVM loop over the lanes' resources)."""
    b = fx.Int64(bases[0])
    for p in range(1, len(bases)):
        b = (dest == p).select(fx.Int64(bases[p]), b)
    return b


FLAG_STRIDE = 8  # pairs between a broadcast flag and the next: a 64 B line each (every CTA polls them)
# the s_sleep between a peer (cross-GPU) poll's re-polls (``Mailbox.peer_gap``): with s_sleep 1 the waves of
# every CTA re-polling the fabric back to back starved the producers' stores and hung a persistent MI455X MoE
# kernel (the fork's K2); 32 is ~1 us at most a wait. The default is 8 (~0.25 us a wait) at every TP size: K3 alone
# -0.9 us/layer at 8 rows (4x MI455X), bit-identical, 100k-call stress clean at 8 (TP4; TP8 unmeasured: its first
# npes-8 runs gate it). The env overrides.
PEER_GAP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_PEER_GAP", "8"))
# the s_sleep between a device-scope (in-launch) poll's re-polls (``Mailbox.dev_gap``): the waits every CTA polls
# (K2's x, K3's entry flags, the merged launch's stage hand-offs) re-polled with s_sleep 1 serialized on their few
# lines and starved the producers: a merged TP4 layer took 849 us at 1, 686 at 4, 118 at 16 and 119 at 32 (8 rows, 4x MI455X)
DEV_GAP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_DEV_GAP", "16"))
# SGLANG_AMD_MONO_MUSE_K1_RV=1 (A/B, default off): K1's ring GEMV sums its waves' accumulators a lane vector a thread
# (``pre_attn.stage_gemv_ring``: 8 rows from two 16 B LDS loads a wave, no bank conflicts) instead of a row a thread
# (eight 4 B loads a row, four lanes on a bank); the same wave order: bit-identical
K1_RV = os.environ.get("SGLANG_AMD_MONO_MUSE_K1_RV", "0") == "1"
# SGLANG_AMD_MONO_MUSE_FEW_GAP (A/B probe; default DEV_GAP: off): the device-scope re-poll sleep at the waits few
# CTAs poll (K2's pred task on the pooler partials, K1's head / gate tasks on the GEMV partials). Read at import and
# not in a build key: an A/B takes a cache directory an arm.
FEW_GAP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_FEW_GAP", str(DEV_GAP)))
# SGLANG_AMD_MONO_MUSE_XF_GAP (A/B probe; default DEV_GAP: off): the re-poll sleep at K1's x-flag wait (one coarse
# line a token, one wave of every CTA polling). Read at import and not in a build key: a cache directory an arm.
XF_GAP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_XF_GAP", str(DEV_GAP)))
# SGLANG_AMD_MONO_MUSE_OG_HINT (A/B; default 1): with og_tag, K2's o CTAs wait for the merge's hint flags (one
# thread a flag, then a CTA barrier) before they poll the tagged og pairs. 0: no hint wait, every thread polls its
# tagged pairs at once (the flags carry no release, so the og words were never ordered behind them). Bitwise: the
# same words. OG_GAP (default DEV_GAP): the re-poll sleep of that og poll. Root-cause jA4 (1 GPU, 8 producers ->
# 256 CTAs, served placement): hint + tagged 3.48 us a hand-off, tagged without the hint 2.64. Both read at import
# and not in a build key: an A/B takes a cache directory an arm.
OG_HINT = os.environ.get("SGLANG_AMD_MONO_MUSE_OG_HINT", "1") == "1"
OG_GAP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_OG_GAP", str(DEV_GAP)))
# SGLANG_AMD_MONO_K2_OGR (default 1) nrep: the merge's tagged og pairs written into nrep copies of ``k2_og``
# (``OG_COPY_BYTES`` apart, every writer every copy), so a line has ~BLOCKS / nrep readers instead of BLOCKS. K2's
# block reads copy ``die.og_copy(nrep)``: copies by XCD group, so a copy's readers share one L2 (2: a copy a die, 4:
# an XCD pair, 8: an XCD, 16: half an XCD). The same words in every copy, the readers' words unchanged: bitwise.
# Needs the og_tag hand-off. Read at import and not in a build key: an A/B takes a cache directory an arm.
# (JOIN 5a17e80's OGR hunks, ported onto T4max b9600ba: r16o)
K2_OGR = int(os.environ.get("SGLANG_AMD_MONO_K2_OGR", "1") or 1)
assert K2_OGR in (1, 2, 4, 8, 16), K2_OGR
OG_COPY_BYTES = MAX_TOKENS * Q_K // 2 * PAIR_BYTES  # one ``k2_og`` copy: an og dword a (word, tag) pair
# (XND, 12-25) SGLANG_AMD_MONO_MUSE_K2_XND=1 (default 0): K2's xn task (a token's pooled row -> norm -> the MX
# FP8 expert input ``k2_xinq`` + its flag ``k2_xinflag``) runs once a die: the token's usual CTA (XN0 + t) and the CTA
# ``post_attn.xnd_block(S, t)``, whose XCD is 4 away (the other die under the plain dispatch). Each copy writes its own
# die's ``k2_xinq`` / ``k2_xinflag`` copy (``cta_die``); K3 polls and stages its own die's. A K3 CTA's 8-producer flag
# fan-in then has no cross-die member (np8 trace: xn done -> input staged >= 3.55 us max, 2.58 p50; a fan-in with any
# cross-die member is ~2.3-2.6 us loaded, die-local ~0.9 [M]). Both copies poll the same ``poolr`` words and
# compute the same values; the bf16 ``xin`` row stays one buffer that both copies store (the same bits): bitwise.
# Read at import and not in a build key: an A/B takes a cache directory an arm.
K2_XND = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_XND", "0") == "1"
XND_COPIES = 2 if K2_XND else 1  # ``k2_xinq`` / ``k2_xinflag`` copies (a die each under K2_XND)


@flyc.jit
def poll_flags(c, regions, first=0, sync=True):
    """Wait for the flags ``regions`` = [(region, n) | (region, base, n) | (region,
    base, n, stride), ...] (flags base, base + stride, .. of each, n of them), one
    flag a thread, then a barrier and an acquire: one round trip whatever the count
    (a thread polling every flag takes a round trip per ``POLL_MAX`` specs). Every
    thread of the CTA must call it (the barrier)."""
    tid = c["tid"]
    off = first  # the first polling thread (``first`` > 0: off wave 0, which works meanwhile)
    for spec in regions:
        region, base, n, stride = (
            spec
            if len(spec) == 4
            else ((*spec, 1) if len(spec) == 3 else (spec[0], 0, spec[1], 1))
        )
        if (tid >= off) & (tid < off + n):
            c["poll"]([(region, base + (tid - off) * stride, 1)])
        off += n
    if isinstance(off, int):
        assert off <= THREADS, off
    if const_expr(sync):
        # (``sync`` False: the caller's next barrier and ``acquire_loads`` close the wait)
        # Use workgroup LDS/signal-wait barrier rather than gpu.barrier() so unrelated
        # in-flight HBM weight prefetches (e.g. plan_pw_loads, unp_w_loads) do not drain.
        rocdl.s_wait_dscnt(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
        acquire_loads()


def lds_dma_16(addr, lds_ptr, voffset, policy: int = 0):
    """``global_load_async_to_lds_b128``: 16 B a lane from global address ``addr`` +
    byte ``voffset`` (per lane) into LDS at ``lds_ptr`` (wave-uniform) + 16 lane. The
    compiler does not count these copies: the caller waits ``wait_lds_dma`` (they
    complete in issue order) before anything reads the LDS. ``policy``: a cache policy
    (``CM_DEV`` for data another CTA stored in this launch)."""
    _async_copy(addr, lds_ptr, voffset, 16, policy)


def lds_dma_4(addr, lds_ptr, voffset, policy: int = 0):
    """``global_load_async_to_lds_b32``: 4 B a lane, ``lds_dma_16``'s rules."""
    _async_copy(addr, lds_ptr, voffset, 4, policy)


def _async_copy(addr, lds_ptr, voffset, nbytes, policy):
    lane = fx.Int32(fx.thread_idx.x) % 32
    g = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<1>"),
        as_ir_value(fx.Int64(addr) + fx.Int64(fx.Int32(voffset))),
    ).result
    base = fx.Int32(llvm.ptrtoint(T.i32, lds_ptr.llvm_ptr))
    lp = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<3>"), as_ir_value(base + lane * nbytes)
    ).result
    op = (
        rocdl.global_load_async_to_lds_b128
        if nbytes == 16
        else rocdl.global_load_async_to_lds_b32
    )
    op(g, lp, 0, aux=_aux(policy))


def _aux(policy: int):
    """The async copy's cache policy as the op's attribute (None: the default)."""
    return ir.IntegerAttr.get(T.i32, policy) if policy else None


def async_copy16(gaddr, lds_addr, policy: int = 0):
    """``global_load_async_to_lds_b128`` with this lane's own global address (Int64)
    and LDS byte address (Int32): any per-lane placement, e.g. a swizzle. Counted by
    ``wait_lds_dma``."""
    g = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(gaddr))
    ).result
    lp = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<3>"), as_ir_value(fx.Int32(lds_addr))
    ).result
    rocdl.global_load_async_to_lds_b128(g, lp, 0, aux=_aux(policy))


def async_copy4(gaddr, lds_addr, policy: int = 0):
    """``global_load_async_to_lds_b32`` with this lane's own global address (Int64) and LDS byte
    address (Int32), ``async_copy16``'s rules."""
    g = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(gaddr))
    ).result
    lp = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<3>"), as_ir_value(fx.Int32(lds_addr))
    ).result
    rocdl.global_load_async_to_lds_b32(g, lp, 0, aux=_aux(policy))


def async_copy16_at(lds_reg, g64, off: int, nt: bool = False):
    """``global_load_async_to_lds_b128`` as written: 16 B a lane, LDS[``lds_reg`` + ``off``] <- memory[``g64`` +
    ``off``] (``lds_reg`` an i32 and ``g64`` an i64 lane value, taken as they are: nothing is rebuilt around the
    copy). The instruction's one offset field reaches both addresses only below 64 KB: the global address takes
    the whole 24-bit signed field, the LDS address only its low 16 bits (zero-extended). Counted by
    ``wait_lds_dma``."""
    assert 0 <= off <= 0xFFFF, off  # gfx1250: the LDS address takes the low 16 bits of the offset only
    th = " th:TH_LOAD_NT" if nt else ""
    llvm.inline_asm(
        None,
        [as_ir_value(fx.Int32(lds_reg)), as_ir_value(fx.Int64(g64))],
        f"global_load_async_to_lds_b128 $0, $1, off offset:{off}{th}",
        "v,v",
        has_side_effects=True,
    )


def async_copy4_at(lds_reg, g64, off: int, nt: bool = False):
    """``global_load_async_to_lds_b32`` as written: 4 B a lane, ``async_copy16_at``'s rules."""
    assert 0 <= off <= 0xFFFF, off  # gfx1250: the LDS address takes the low 16 bits of the offset only
    th = " th:TH_LOAD_NT" if nt else ""
    llvm.inline_asm(
        None,
        [as_ir_value(fx.Int32(lds_reg)), as_ir_value(fx.Int64(g64))],
        f"global_load_async_to_lds_b32 $0, $1, off offset:{off}{th}",
        "v,v",
        has_side_effects=True,
    )


def wait_xcnt():
    """``s_wait_xcnt 0``: every memory access this wave issued has had its address taken. The compiler puts this
    wait before it overwrites a register an access it issued still reads (a replayed access reads it again); it
    does not see the raw copies (``async_copy16_at``), so the code that renews or drops their operand registers
    waits here."""
    llvm.inline_asm(None, [], "s_wait_xcnt 0x0", "", has_side_effects=True)


# SGLANG_AMD_MONO_MUSE_IPF (A/B probe; default 0: off): KB of code ``iprefetch`` pulls into the instruction cache
# before the o all-reduce waits (the boundary's partials, the norm sums) and the pooled-row wait. Read at import and
# not in a build key: an A/B takes a cache directory an arm.
IPF_KB = int(os.environ.get("SGLANG_AMD_MONO_MUSE_IPF", "0"))
IPF_CHUNK = 32 * 128  # bytes one s_prefetch_inst_pc_rel covers (32 lines of 128 B, its maximum)
# Code bytes after a merged layer launch's last wait (attn-unified, every layer build): the K1 tail's waits prefetch I$
# windows of up to 8 KB (IPF's k1 field) past themselves, and a build whose .text starts one page later (a longer kernel
# symbol moves it from 0x1000 to 0x2100, ATTNF 12-25) brings the last window up to 4 KB nearer the image's end
# (pfstamp ipfcheck OVER +836 B). 12 KB = 8 KB window + 4 KB page shift, branched over by one s_branch a CTA.
TAIL_PAD_WORDS = 3072


def tail_pad():
    """``TAIL_PAD_WORDS`` s_nop words the CTA branches over, as one inline asm with one line a word (LLVM's size
    estimate of an inline asm counts its lines, so branch relaxation sees the bytes; ATTNX cd8bcb7's form)."""
    uid = "${:uid}"
    asm = [f"s_branch .Ltailpad_end{uid}"] + ["s_nop 0"] * TAIL_PAD_WORDS + [f".Ltailpad_end{uid}:"]
    llvm.inline_asm(None, [], "\n".join(asm), "", has_side_effects=True)


def iprefetch(kb: int = IPF_KB):
    """Instruction prefetch of the ``kb`` KB of code after this point, issued before a wait so the stage after it
    starts warm (the layer's code is larger than the instruction cache). A prefetch past the end of the code object
    faults, so each chunk is prefetched only once a compare with ``.Lfunc_end0`` (the kernel's end: one kernel a
    module) proves it lies inside; +512 covers the distance from the base label to the prefetch. No code at 0."""
    if kb <= 0:
        return
    uid = "${:uid}"
    asm = [f".Lipf_base{uid}:", f"s_mov_b32 $0, .Lfunc_end0-.Lipf_base{uid}"]
    for i in range((kb * 1024 + IPF_CHUNK - 1) // IPF_CHUNK):
        off = i * IPF_CHUNK
        asm += [
            f"s_cmp_lt_i32 $0, {off + IPF_CHUNK + 512}",
            f"s_cbranch_scc1 .Lipf_done{uid}",
            f"s_prefetch_inst_pc_rel {off}, null, {IPF_CHUNK // 128 - 1}",
        ]
    asm.append(f".Lipf_done{uid}:")
    llvm.inline_asm(T.i32, [], "\n".join(asm), "=s,~{scc}", has_side_effects=True)


def pin_add(v, const: int):
    """``v`` + ``const`` as one opaque instruction (an i32 lane value in a register of its own)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [as_ir_value(fx.Int32(v))],
            f"v_add_nc_u32 $0, {const & 0xFFFFFFFF:#x}, $1",
            "=v,v",
            has_side_effects=True,
        )
    )


def pin64(v):
    """An i64 lane value pinned in a register pair (an opaque move a half: the compiler cannot re-derive it from a
    shared base, so a copy that names it rebuilds nothing)."""
    v = fx.Int64(v)
    lo = llvm.inline_asm(
        T.i32,
        [as_ir_value(fx.Int32(v))],
        "v_mov_b32 $0, $1",
        "=v,v",
        has_side_effects=True,
    )
    hi = llvm.inline_asm(
        T.i32,
        [as_ir_value(fx.Int32(v >> 32))],
        "v_mov_b32 $0, $1",
        "=v,v",
        has_side_effects=True,
    )
    return (fx.Int64(fx.Int32(hi)) << 32) | fx.Int64(fx.Uint32(fx.Int32(lo)))


def gstore_raw(addr, value, align: int):
    """A plain store of ``value`` (a scalar or a vector of any element type: 2 B for a bf16) at the 64-bit global
    address ``addr`` (Int64), ``align`` bytes aligned."""
    ptr = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(addr))
    ).result
    llvm.StoreOp(as_ir_value(value), ptr, alignment=align)


def gstore_dev(addr, value, align: int):
    """Device-scope store (``scope:SCOPE_DEV``, L2-coherent across CTAs) of 8 B (``align == 8``)
    or 2 B (``align == 2``) at the 64-bit global address ``addr`` (Int64)."""
    ptr = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(addr))
    ).result
    ity = T.i64 if align == 8 else ir.IntegerType.get_signless(16)
    bits = llvm.BitcastOp(ity, as_ir_value(value)).result
    llvm.StoreOp(
        bits,
        ptr,
        alignment=align,
        ordering=llvm.AtomicOrdering.monotonic,
        syncscope="agent",
    )


PF_LINE = 128  # bytes one prefetch lane covers (a GL2 line)


def l2_prefetch(gaddr):
    """``global_prefetch_b8`` (``llvm.prefetch``, locality 1 = SCOPE_DEV): the
    ``PF_LINE`` line at this lane's global address ``gaddr`` (Int64) into GL2 (and the
    memory-side cache on its way). No data comes back and no counter moves, so no
    later wait sees it; keep the address inside the buffer."""
    g = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(gaddr))
    ).result
    llvm.intr_prefetch(g, 0, 1, 1)


def l2_prefetch_gvs(base, lane_off, imm: int = 0):
    """``l2_prefetch`` of ``base`` + ``lane_off`` + ``imm`` in the instruction's SGPR-base form: ``base`` wave-uniform
    (pass it through ``uniform64``: SGPRs), ``lane_off`` this lane's unsigned Int32, computed once and kept unchanged
    over a run of prefetches, ``imm`` a constant (the offset field). Such a run rewrites no address register, so
    the XNACK-replay rule (``s_wait_xcnt`` before a register an untranslated access reads is overwritten) puts no
    wait between them; a per-prefetch 64-bit VGPR address gets one wait each."""
    l2_prefetch(base + fx.Int64(fx.Uint32(lane_off)) + fx.Int64(imm))


def wave_prefetch(gaddr, nbytes: int, lane):
    """This wave's lanes prefetch the ``nbytes`` (a Python int) at ``gaddr`` into GL2, a
    ``PF_LINE`` line a lane and instruction; lanes past the end take the last line
    again (no traced branch)."""
    lines = -(-nbytes // PF_LINE)
    for i in range(-(-lines // WAVE)):
        line = i * WAVE + lane
        if (i + 1) * WAVE > lines:
            line = fx.min(line, fx.Int32(lines - 1))
        l2_prefetch(fx.Int64(gaddr) + fx.Int64(line * PF_LINE))


def lds_load4(lds_addr):
    """The i32 at LDS byte address ``lds_addr`` (volatile, as ``lds_load16``)."""
    p = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<3>"), as_ir_value(fx.Int32(lds_addr))
    ).result
    return fx.Int32(llvm.LoadOp(T.i32, p, alignment=4, volatile_=True).result)


def lds_load16(lds_addr):
    """16 B (4 x i32) at LDS byte address ``lds_addr`` (volatile: it reads what async
    copies wrote, which the compiler does not see)."""
    p = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<3>"), as_ir_value(fx.Int32(lds_addr))
    ).result
    return fx.Vector(
        llvm.LoadOp(T.vec(4, T.i32), p, alignment=16, volatile_=True).result
    )


def lds_addr(ptr):
    """The LDS byte address (Int32) of an LDS pointer."""
    return fx.Int32(llvm.ptrtoint(T.i32, ptr.llvm_ptr))


def wait_lds_dma(n: int = 0):
    """Wait until at most ``n`` of this wave's async LDS copies are in flight."""
    rocdl.s_wait_asynccnt(n)


DMA_DEV = CM_DEV  # ``lds_dma_16``'s policy for data stored in this launch


def global_atomic(addr, val, xchg=False):
    """Device-scope atomic add (or exchange) of ``val`` on the int32 at global
    address ``addr`` (Int64); the word's previous value."""
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr)).result
    op = llvm.AtomicRMWOp(
        llvm.AtomicBinOp.xchg if xchg else llvm.AtomicBinOp.add, ptr, as_ir_value(fx.Int32(val)),
        llvm.AtomicOrdering.monotonic, syncscope="agent",
    )  # fmt: skip
    return fx.Int32(op.result)


def lds_atomic_add(ptr, val):
    """Atomic add of ``val`` to the LDS word at ``ptr`` (workgroup scope); the word's
    previous value."""
    op = llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add,
        ptr.llvm_ptr,
        as_ir_value(fx.Int32(val)),
        llvm.AtomicOrdering.monotonic,
        syncscope="workgroup",
    )
    return fx.Int32(op.result)
