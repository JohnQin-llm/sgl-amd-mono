# SPDX-License-Identifier: Apache-2.0
"""Build the Muse Spark K3 launch (``build_k3``): the MXFP4 experts, the finalize
and its all-reduce, the sharded unpooler and the FFN boundary of one layer,
standalone (the merged layer launch reuses ``stages.ffn.run_k3`` on its own
context)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from flydsl.expr import const_expr
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import peer_bases
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Mailbox, preg, sreg
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx1250.config import FP8R, MAX_TOKENS, TP
from sgl_amd_mono.muse_spark.gfx1250.device import DEV_GAP, PEER_GAP, role_bid, step_tag
from sgl_amd_mono.muse_spark.gfx1250.stages import ffn

BRIDGE = compat.install()
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)


class K3Build(msgspec.Struct, frozen=True):
    """A K3 build: the step's row count, the TP / EP group size (the ranks the
    partials are pushed to and summed over; 1 for the one-GPU tests), whether the
    boundary is the last layer's (the stream rounded to bf16 before the final norm:
    compiled in here, or selected by the launch's ``last`` argument), and the fault
    injection site (SGLANG_AMD_MONO_FAULT_INJECT: the wait this rank stalls at, once
    ``fault_after`` launches have run)."""

    tokens: int
    npes: int = 8
    last: bool = False
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    # (FP8R) w_unpool is the packed W8A16 copy (codes, then fp32 row scales), whole rows on every rank; in the key
    fp8_unpool: bool = FP8R
    tpx: bool = False  # TP experts: w13 / s13 / w2 / s2 are the rank's slices of every expert (ffn module notes)
    defer_k1: bool = False  # the boundary publishes a token's two norm scalars (``k3_nscal``) for the next K1
    xq_pre: bool = False  # the expert input's MXFP4 blocks come from K2 (``xinq`` arg), staged once for every token
    ug_dyn: bool = False  # the ug items past each CTA's first from a launch-wide queue (``k3_ugq``; merged + xq_pre)
    bf16_exp: bool = False  # bf16 experts in place (layers 0 and 61: w13 [E, 2I, H], w2 [E, H, I] bf16)
    tp: int = TP  # the TP size the shapes are built for (config.TP): keys the FlyDSL cache, which hashes sources only
    k3_wave: int = ffn.K3_WAVE  # SGLANG_AMD_MONO_K3_WAVE (the item form: 2 served): read at import, so in the key
    k3_sent: int = ffn.K3_SENT  # SGLANG_AMD_MONO_K3_SENT (sentinel-word hand-offs): read at import, so in the key
    peer_gap: int = PEER_GAP  # device.PEER_GAP (the peer polls' s_sleep): read at import, so in the key
    dev_gap: int = DEV_GAP  # device.DEV_GAP (the device-scope polls' s_sleep): read at import, so in the key
    # ring-buddy experts (EP4 / EP8): rank r - 1's w13 / s13 / w2 / s2 copies, their addresses in the ``k3_budtab``
    # scratch table (written by the host, a row a layer). Opt-in: the runner passes ``ffn.K3_BUDDY_ENV``
    # (SGLANG_AMD_MONO_MUSE_K3_BUDDY, its switch for the copies) to every K3 / layer build, with k3_lds's alike
    buddy: bool = False


def yd_build(key) -> bool:
    """Whether a K3 / layer build takes ``K3_YD``'s y-direct form: TP4 at npes 4 (or 1: the one-GPU dry run, whose
    routing must keep every pick on rank 0's experts: a slot of a rank that does not run is never pushed), the item
    form's ring dn (MXFP4 experts, ``dn_epilogue``), the fin's 8-row form (``WA == TOP_K``), the tokens within a
    parity half, no buddy."""
    if not ffn.K3_YD:
        return False
    s = key.tokens
    ap = ffn.ar_parts(s)
    wa = (ffn.MOE_HIDDEN // ap) // (2 * ffn.fin_ppt(ap) * WAVE)
    return (
        key.npes in (1, 4)
        and ffn.K3_WAVE == 2
        and not key.bf16_exp
        and not getattr(key, "buddy", False)
        and not key.tpx
        and ffn.dnq_max(s) == 0
        and wa == ffn.TOP_K
        and s <= ffn.YD_HALF
    )


def k3_context(
    key: K3Build,
    lds,
    args: dict,
    scratch,
    sym,
    peers,
    rank,
    tag,
    layout: dict,
    sym_layout: dict,
    layer=None,
) -> dict:
    """K3's context: LDS views, the mailbox, the scratch and peer regions (this
    rank's own ``ffn`` / ``unp`` for polling, every rank's for the pushes, the peer
    bases loaded once), the CTA map and the arguments."""
    s, npes = key.tokens, key.npes
    assert not (ffn.UNP_FULL and key.defer_k1), (
        "UNP_FULL: the deferred K1 polls the peers' unp region"
    )
    assert not key.fp8_unpool or (ffn.UNP_FULL and not ffn.K3_UP3 and not key.tpx), (
        "fp8_unpool: UNP_FULL's register-load unpool (not K3_UP3), EP experts", key)
    assert not (ffn.K3_SENT & 2 and key.defer_k1), (
        "K3_SENT unp: a sentinel word has one reader (the bnd), the deferred K1 reads the rows too"
    )
    tid = fx.thread_idx.x
    mb = Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP)
    bases = peer_bases(peers, npes)
    ffn_off, unp_off = sym_layout["ffn"][0], sym_layout["unp"][0]
    c = {
        "S": s,
        "W": npes,
        "tid": tid,
        "bid": role_bid(),
        "lane": tid % WAVE,
        "wave": tid // WAVE,
        "red": lds.red.ptr,
        "xcol": lds.xcol.ptr,
        "misc": lds.misc.ptr,
        "sums": lds.sums.ptr,
        "pick_of": lds.pick_of.ptr,
        "cnt_of": lds.cnt_of.ptr,
        "tile_of": lds.tile_of.ptr,
        "nt": lds.nt.ptr,
        "pw": lds.pw.ptr,
        "ring": lds.ring.ptr,
        **({"ystg": lds.ystg.ptr} if ffn.K3_YDBM else {}),
        **({"l1m": lds.l1m.ptr} if ffn.L1FFN else {}),
        "put": mb.put,
        "put_bf": mb.put_bf,
        "put_words": mb.put_words,
        "poll": mb.poll,
        "args": args,
        "rank": rank,
        "last": key.last,
        "trace_on": key.trace,
        "layer": layer,
        "fp8_unpool": key.fp8_unpool,
        "bases": ffn.k3_bases(s, npes, yd_build(key)),
        "ar_parts": ffn.ar_parts(s),
        "own_ffn": preg(sym, ffn_off, "ffn"),
        "own_unp": preg(sym, unp_off, "unp"),
        "peer_ffn": [preg(base, ffn_off, "ffn") for base in bases],
        "peer_unp": [preg(base, unp_off, "unp") for base in bases],
        "own_fred": preg(sym, sym_layout["fred"][0], "fred"),
        **({"fbs": preg(sym, sym_layout["fbs"][0], "fbs")} if "fbs" in sym_layout else {}),
        "mb": mb,
        **{  # (``K3_SENT``'s sentinel regions: ``k3_sym_layout`` holds both at every TP size)
            f"{p}{r}_s": (
                preg(sym, sym_layout[f"{r}_s"][0], f"{r}_s")
                if p == "own_"
                else [preg(base, sym_layout[f"{r}_s"][0], f"{r}_s") for base in bases]
            )
            for p in ("own_", "peer_")
            for r in ("ffn", "unp")
            if f"{r}_s" in sym_layout
        },
        "peer_fred": [preg(base, sym_layout["fred"][0], "fred") for base in bases],
        # ``K3_YD`` (y-direct) on the builds whose dn is ``dn_epilogue``'s and whose fin is the 8-row form
        **(
            {
                "yd": True,
                "own_yd_s": preg(sym, sym_layout["yd_s"][0], "yd_s"),
                "own_ssd": preg(sym, sym_layout["ssd"][0], "ssd"),
                "peer_yd_s": [preg(base, sym_layout["yd_s"][0], "yd_s") for base in bases],
                "peer_ssd": [preg(base, sym_layout["ssd"][0], "ssd") for base in bases],
            }
            if yd_build(key)
            else {}
        ),
        "tpx": key.tpx,
        "defer_k1": key.defer_k1,
        "xq_pre": key.xq_pre,
        "ug_dyn": key.ug_dyn,
        "bf16_exp": key.bf16_exp,
        "start_of": lds.start_of.ptr,
        "buddy": getattr(key, "buddy", False),
    }
    for region, (off, _) in layout.items():
        c[region[3:]] = sreg(scratch, off, region)  # "k3_mid" -> c["mid"]
    return c


def build_k3(key: K3Build):
    """``@flyc.jit`` launcher of K3 for a step of ``key.tokens`` rows on a rank of a
    ``key.npes``-way TP / EP group. Arguments: ``xin`` bf16 [S, MOE_HIDDEN], ``ids``
    int32 [S, TOP_K], ``scores`` fp32 [S, TOP_K], ``local_start`` (the rank's first
    expert), the Quark u8 experts ``w13`` [32, 2 INTER, MOE_HIDDEN / 2] / ``s13``
    [32, 2 INTER, MOE_HIDDEN / 32] / ``w2`` [32, MOE_HIDDEN, INTER / 2] / ``s2``,
    ``pen_w`` bf16 [MOE_HIDDEN], ``res`` fp32 [S, HIDDEN] (the stream, updated in
    place), ``pfw`` bf16 [HIDDEN], ``alpha`` / ``beta`` fp32 [HIDDEN], ``npw`` bf16
    [HIDDEN], ``w_unpool`` bf16 [HIDDEN, MOE_HIDDEN], ``attn_out`` bf16 [S, HIDDEN]
    (the next attention input), ``scratch`` (``k3_scratch_layout`` bytes), ``sym``
    (this rank's peer buffer: ``k3_sym_layout`` bytes + the guard's flags), ``peers``
    (every rank's base, int64), ``rank``, ``epoch``, ``layer``, ``last`` (1: the
    last-layer rule, when the build did not compile it in)."""
    S, npes = key.tokens, key.npes
    assert 1 <= S <= MAX_TOKENS and 1 <= npes <= WAVES, (S, npes)
    # gfx1250: the experts as SGLang holds them there (aiter's A8W4 layout); the
    # gfx950 TP-expert slices and ug queue are not built (FP8R: the packed unpooler copy)
    if key.tpx or key.ug_dyn:
        raise NotImplementedError(f"gfx1250 K3: {key} (tpx / ug_dyn)")
    assert key.fp8_unpool == FP8R, ("fp8_unpool: SGLANG_AMD_MONO_MUSE_FP8R's W8A16 unpooler", key)
    assert key.tp == TP, (key.tp, TP)  # shapes from config.TP
    assert key.k3_wave == ffn.K3_WAVE and key.peer_gap == PEER_GAP and key.dev_gap == DEV_GAP, (
        key, ffn.K3_WAVE, PEER_GAP, DEV_GAP)  # fmt: skip
    assert key.k3_sent == ffn.K3_SENT, (key, ffn.K3_SENT)
    name = kernel_symbol(
        "muse_spark_k3",
        **({"tp": key.tp} if key.tp != 8 else {}),
        s=S,
        w=npes,
        l=int(key.last),
        f=key.fault_site,
        t=int(key.trace),
        p8=int(key.fp8_unpool),
        x=int(key.tpx),
        d=int(key.defer_k1),
        xq=int(key.xq_pre),
        u=int(key.ug_dyn),
        **({"bf": 1} if key.bf16_exp else {}),
        **({"bud": 1} if key.buddy else {}),
    )
    keyed = key_tuple(key, SOURCES)
    ffn.k3_raw_cover(S)  # this width's raw async copies: offsets, LDS regions and buffers (refused here, not run)
    fault_site, fault_after = key.fault_site, key.fault_after
    layout = ffn.k3_scratch_layout()
    sym_layout = ffn.k3_sym_layout(npes)
    sym_bytes = ffn.k3_sym_flags(npes)  # (the guard flags' offset)
    Lds = ffn.k3_lds(S, bf16_exp=key.bf16_exp, buddy=key.buddy)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k3(
        xin: Int64,
        ids: Int64,
        scores: Int64,
        local_start: Int32,
        w13: Int64,
        s13: Int64,
        w2: Int64,
        s2: Int64,
        pen_w: Int64,
        res: Int64,
        pfw: Int64,
        alpha: Int64,
        beta: Int64,
        npw: Int64,
        w_unpool: Int64,
        attn_out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        last: Int32,
    ):
        # every wait runs under the guard; with peers, a failure flags every rank
        if const_expr(npes > 1):
            g = guard.Guard(
                epoch, own=sym, peers=peers, rank=rank, npes=npes, flags_offset=sym_bytes,
                fault_site=fault_site or None, fault_after=fault_after,
            )  # fmt: skip
        else:
            g = guard.Guard(
                epoch, fault_site=fault_site or None, fault_after=fault_after
            )
        with guard.scope(g):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            args = {
                "xin": xin, "ids": ids, "scores": scores, "local_start": local_start, "w13": w13,
                "s13": s13, "w2": w2, "s2": s2, "pen_w": pen_w, "res": res, "pfw": pfw,
                "alpha": alpha, "beta": beta, "npw": npw, "w_unpool": w_unpool,
                "attn_out": attn_out, "last": last,
            }  # fmt: skip
            if const_expr(key.xq_pre):
                # standalone: ``xin`` holds the expert input's MX FP8 blocks (K2's ``k2_xinq``
                # layout); the merged launch passes them as its own ``xinq``
                args["xinq"] = xin
            c = k3_context(
                key,
                lds,
                args,
                scratch,
                sym,
                peers,
                rank,
                step_tag(epoch, layer),
                layout,
                sym_layout,
                layer=layer,
            )
            ffn.run_k3(c)

    @flyc.jit
    def launch(
        xin: Int64,
        ids: Int64,
        scores: Int64,
        local_start: Int32,
        w13: Int64,
        s13: Int64,
        w2: Int64,
        s2: Int64,
        pen_w: Int64,
        res: Int64,
        pfw: Int64,
        alpha: Int64,
        beta: Int64,
        npw: Int64,
        w_unpool: Int64,
        attn_out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        last: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k3(
            xin, ids, scores, local_start, w13, s13, w2, s2, pen_w, res, pfw, alpha, beta,
            npw, w_unpool, attn_out, scratch, sym, peers, rank, epoch, layer, last,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch
