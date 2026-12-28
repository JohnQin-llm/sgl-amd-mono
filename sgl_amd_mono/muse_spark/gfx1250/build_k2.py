# SPDX-License-Identifier: Apache-2.0
"""Build the Muse Spark K2 launch standalone (``build_k2``): the attention
output through the experts' input, with the attention all-reduce embedded
(every rank's bf16 partial rows pushed into every rank's peer buffer, summed in
rank order). To be merged into ``layer.py`` with the other builders."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from flydsl.expr import const_expr
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import peer_bases
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Mailbox, preg, sreg
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx1250.config import FP8R, MAX_TOKENS, TP
from sgl_amd_mono.muse_spark.gfx1250.device import DEV_GAP, FEW_GAP, OG_GAP, PEER_GAP, PIPE2, role_bid, step_tag
from sgl_amd_mono.muse_spark.gfx1250.stages import post_attn
from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import (
    k2_scratch_layout,
    sym_bytes,
    sym_layout,
)

BRIDGE = compat.install()
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

# the launch's pointer arguments, in order (the scalars follow: rank, epoch, layer)
K2_ARGS = (
    "o",  # bf16 [S, Q_K]: the attention output
    "g",  # bf16 [S, Q_K]: K1's o_gate
    "res",  # fp32 [S, HIDDEN]: the residual stream, updated in place
    "w_o",  # bf16 [HIDDEN, Q_K]: o_proj (this rank's K shard)
    "alpha",  # fp32 [HIDDEN]: the attention residual gate's stream coefficient
    "beta",  # fp32 [HIDDEN]: its branch coefficient
    "pre_w",  # bf16 [HIDDEN]: pre_feedforward_layernorm's effective weight
    "w_router",  # fp32 [HIDDEN, EXPERTS]: the router's weight, the model's own tensor
    "arg_pad",  # unused (pass 0): eight bytes that keep the argument block at the size the merged launch is fast with;
    # with ``fold`` the layer's fold weights (``post_attn.fold_weights``: FOLD_BYTES, this rank's)
    "bias",  # fp32 [EXPERTS]: expert_bias
    "w_pool",  # bf16 [MOE_HIDDEN, HIDDEN]: pre_expert_proj (``pshard``: the rank's row slice), read in place
    "xn_w",  # bf16 [MOE_HIDDEN]: pre_expert_norm's effective weight
    "ids",  # int32 [S, TOP_K] out
    "scores",  # fp32 [S, TOP_K] out
    "xin",  # bf16 [S, MOE_HIDDEN] out: the expert input
    "scratch",  # this rank's scratch (k2_scratch_layout)
    "sym",  # this rank's peer buffer base (sym_layout, then the guard flags)
    "peers",  # int64 [npes]: every rank's peer buffer base
)


class K2Build(msgspec.Struct, frozen=True):
    """A K2 build: the step's row count, the TP size (the ranks of the embedded
    all-reduce) and the fault injection site (SGLANG_AMD_MONO_FAULT_INJECT: the
    wait this rank stalls at, once ``fault_after`` launches have run)."""

    tokens: int
    npes: int = 8
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    # (FP8R) w_pool is the packed W8A16 copy of the whole pooler (codes, then fp32 row scales); in the key
    fp8_pool: bool = FP8R
    defer_k1: bool = (
        False  # the boundary also writes the next K1's first operand half (``k2_c1``)
    )
    xq_pre: bool = (
        False  # xn also writes the expert input as MXFP4 blocks (``k2_xinq``) for K3
    )
    pshard: bool = False  # w_pool is the rank's 1 / npes of the pooler rows; their fp32 sums to every rank (``poolr``)
    kshard: bool = (
        False  # (not built on gfx1250: the K-sharded boundary of the gfx950 kernels)
    )
    tp: int = TP  # the TP size the shapes are built for (config.TP): keys the FlyDSL cache, which hashes sources only
    peer_gap: int = PEER_GAP  # device.PEER_GAP (the peer polls' s_sleep): read at import, so in the key
    dev_gap: int = DEV_GAP  # device.DEV_GAP (the device-scope polls' s_sleep): read at import, so in the key
    # every rank computes every expert's router logits on ``rlocal`` CTAs a K part (16 or 32; 0: its own experts,
    # pushed to every rank's ``lgx``): the route reads this GPU's ``k2_lgl``, no cross-GPU hop. Bit-identical
    rlocal: int = 0
    # a CTA without a router job skips its (unused) router weight loads: an empty buffer resource. Bit-identical
    rskip: bool = False
    # the router weights' register loads issued before the norm sums' wait instead of after it. Bit-identical
    rw_early: bool = False
    # the pooler groups before the router job on every CTA (their pred / xn hand-off starts sooner). Bit-identical
    pfirst: bool = False
    # a merged launch's o hand-off (KAttnBuild.og_tag / msplit, set together by LayerBuild): the merge also writes
    # its og words as tagged pairs to ``k2_og`` and raises its o flags as a hint (no release); K2 polls the flags,
    # then the pairs. ``msplit``: merge jobs a (request, KV head, row tile), a flag each
    og_tag: bool = False
    msplit: int = 1
    # the og rows (the o GEMV's B rows) in LDS at a token pitch of Q_K / 2 + 4 floats, not Q_K / 2: a 16 B skew a
    # token spreads the tokens' B-operand loads over the banks (at Q_K / 2 every token's row starts on one bank).
    # Bit-identical
    og_skew: bool = False
    # (pshard) the boundary CTAs take no router / pooler job (their tiles spread over the part's other CTAs): their
    # pred task starts right after the boundary part, not behind a pass that waited for x late. Bit-identical
    bfree: bool = False
    # the pooler and router folded into the o GEMV's all-reduce (``post_attn.fold_ok``: TP4 / TP8, 2 .. 16 rows): the
    # layer's fold weights in ``arg_pad``, ``w_pool`` the whole pooler (read in place). Changes the arithmetic on
    # purpose (closer to float64 than the unfolded chain: tp4mono/kwork/fold64.py)
    fold: bool = False
    # (test hook) ``o`` holds the og rows already (the merged launch's ``device.OG_ONCE`` form) and no o flags: a K2
    # launch on its own fed a merged launch's og rows
    og_in: bool = False
    # (S3, sliding merged launches; needs post_attn.O_TILE) each o CTA merges its head pair's rows from the
    # attention's TGP partials (``attention.merge_rows``) instead of polling the merge's og rows. Bitwise
    part_k2: bool = False
    # (ATTNX_OSR, post_attn.OSR: read at import, so in the key) the o all-reduce as sentinel words in two layer-parity
    # copies of ``attn``, re-armed by the boundary after its ss put. Bitwise
    osr: bool = post_attn.OSR


def k2_context(
    key: K2Build,
    lds,
    args: dict,
    scratch,
    sym,
    peers,
    rank,
    tag,
    layout: dict,
    layer=None,
) -> dict:
    """K2's context: LDS views, the mailbox, the scratch and peer regions, the
    ranks' peer buffer bases (loaded once a CTA) and the arguments."""
    tid = fx.thread_idx.x
    mb = Mailbox(tag, peer_gap=PEER_GAP, dev_gap=DEV_GAP)
    sy = sym_layout(key.npes)
    assert key.rlocal in (0, 16, 32) and (not key.rlocal or key.tokens <= 16), key
    assert key.msplit in (1, 2, 4) and (not key.og_tag or post_attn.OG_ONCE), key
    assert not key.fold or (
        post_attn.fold_ok(key.tokens, key.npes)
        and not (key.pshard or key.bfree or key.pfirst or key.rlocal or key.fp8_pool)
    ), key
    assert not key.og_in or (post_attn.OG_ONCE and not key.og_tag), key
    assert not key.fp8_pool or not (key.pshard or key.bfree or key.fold or post_attn.K2_PFT), (
        "fp8_pool: the whole W8A16 pooler on every rank (no pshard / bfree / fold / K2_PFT)", key)
    assert not ((post_attn.O_SELF or post_attn.O_TILE) and key.fold), "O_SELF / O_TILE: not with the fold"
    assert not key.part_k2 or (post_attn.O_TILE and not key.og_in), "part_k2: O_TILE builds"
    # the fold's partials: two layer-parity copies of [source][token][FOLD_W] fp32 words a region, in K3's layout
    # (``ffn.k3_sym_layout``: one layout for every launch, so K3 alone finds the guard flags where K2 does)
    fold_bytes = 2 * key.npes * post_attn.MAX_TOKENS * post_attn.FOLD_W * 4
    assert not key.fold or all(sy.get(r, (0, 0))[1] == fold_bytes for r in ("k2p_s", "k2s_s")), (
        "K2Build.fold: ffn.k3_sym_layout has no k2p_s / k2s_s regions of the fold's size (SGLANG_AMD_MONO_MUSE_FOLD)"
    )
    c = {
        "S": key.tokens,
        "W": key.npes,
        "tid": tid,
        "bid": role_bid(),
        "lane": tid % WAVE,
        "wave": tid // WAVE,
        "xs": lds.xs.ptr,
        "red": lds.red.ptr,
        "misc": lds.misc.ptr,
        "sig": lds.sig.ptr,
        "ring": lds.ring.ptr,
        "rdump": lds.xs.ptr if key.fold else post_attn.k2_rdump(lds, key.tokens),  # (the fold has no router dump)
        "put": mb.put,
        "put_bf": mb.put_bf,
        "put_words": mb.put_words,
        "put_sent_bf": mb.put_sent_bf,  # (post_attn.O_SENT)
        "poll_sent_words": mb.poll_sent_words,
        "mb": mb,
        "poll": mb.poll,
        "poll_few": mb.poll if FEW_GAP == DEV_GAP else Mailbox(tag, peer_gap=PEER_GAP, dev_gap=FEW_GAP).poll,
        "poll_masked": mb.poll_masked,
        # (device.OG_GAP) the og tagged pairs' poll (post_attn.stage_og_rows)
        # (PIPE2 bit 1) two rounds in flight; every round at the space's scope (the pipe's fallback re-issues round 1)
        "poll_og": (lambda specs, limit, first_cm=None, _p=(mb if OG_GAP == DEV_GAP else Mailbox(tag, peer_gap=PEER_GAP, dev_gap=OG_GAP)).poll_masked_pipe: _p(specs, limit=limit))  # fmt: skip
        if PIPE2 & 1
        else (mb.poll_masked if OG_GAP == DEV_GAP else Mailbox(tag, peer_gap=PEER_GAP, dev_gap=OG_GAP).poll_masked),
        # (post_attn.OGJ 2 / 4) the og poll split: its first round issued, then its wait (device.OG_GAP)
        "poll_og_issue": (mb if OG_GAP == DEV_GAP else Mailbox(tag, peer_gap=PEER_GAP, dev_gap=OG_GAP)).poll_issue_masked,
        "poll_og_wait": (mb if OG_GAP == DEV_GAP else Mailbox(tag, peer_gap=PEER_GAP, dev_gap=OG_GAP)).poll_wait_masked,
        # (post_attn.O_SELF) the own rank's o rows from L2: device scope, re-polled at the peer polls' gap
        "mb_self": Mailbox(tag, peer_gap=PEER_GAP, dev_gap=PEER_GAP),
        # (post_attn.O_TILE) the head-pair partials' poll: one reader a line, re-polled at gap 2
        "mb_otile": Mailbox(tag, peer_gap=PEER_GAP, dev_gap=2),
        "args": args,
        "rank": rank,
        "sym": sym,
        "bases": peer_bases(peers, key.npes),
        "sy_attn": sy["attn"][0],
        "own_attn": preg(sym, sy["attn"][0], "attn"),
        "trace_on": key.trace,
        "layer": layer,
        "fp8_pool": key.fp8_pool,
        "defer_k1": key.defer_k1,
        "xq_pre": key.xq_pre,
        "pshard": key.pshard,
        "kshard": key.kshard,
        "rl": key.rlocal,
        "rskip": key.rskip,
        "rw_early": key.rw_early,
        "pfirst": key.pfirst,
        "og_tag": key.og_tag,
        "part_k2": key.part_k2,
        "msplit": key.msplit,
        "og_skew": key.og_skew,
        "bfree": key.bfree,
        "fold": key.fold,
        "og_in": key.og_in,
        # (fold) the stream's loads: plain, it is an earlier launch's (the layer loop sets CM_DEV: its K3 wrote it)
        "res_cm": 0,
        "sy": sy,
        "own_kss": preg(sym, sy["kss"][0], "kss"),
        "own_vx2": preg(sym, sy["vx2"][0], "vx2"),
        "own_lgx": preg(sym, sy["lgx"][0], "lgx"),
        "own_poolq": sym + fx.Int64(sy["poolq"][0]),
        "own_poolf": sym + fx.Int64(sy["poolf"][0]),
    }
    if key.fold:
        c["ring_n"] = post_attn.fold_ring(key.tokens)
        c["aw"] = lds.aw.ptr
    c["own_ared"] = preg(sym, sy["ared"][0], "ared")
    c["own_poolr"] = preg(sym, sy["poolr"][0], "poolr")
    c["peer_poolr"] = [preg(base, sy["poolr"][0], "poolr") for base in c["bases"]]
    c["peer_ared"] = [preg(base, sy["ared"][0], "ared") for base in c["bases"]]
    c["peer_lgx"] = [preg(base, sy["lgx"][0], "lgx") for base in c["bases"]]
    for region, (off, _) in layout.items():
        if region in ("k2_xbuf", "k2_xbuf2", "k2_c1", "k2_xinq"):
            c[region[3:]] = scratch + fx.Int64(
                off
            )  # plain bf16 words, not a mailbox region
        else:
            c[region[3:]] = sreg(scratch, off, region)  # "k2_og" -> c["og"]
    if key.fp8_pool:
        # (FP8R) x as tagged pairs in the x buffers' bytes (xta: 16 B a column pair, xtv: 8 B)
        H = post_attn.HIDDEN
        assert key.tokens > 16 or (key.tokens * H * 8 <= layout["k2_xbuf"][1] and key.tokens * H * 4 <= layout["k2_xbuf2"][1]), key
        c["xta"] = sreg(scratch, layout["k2_xbuf"][0], "k2_xbuf")
        c["xtv"] = sreg(scratch, layout["k2_xbuf2"][0], "k2_xbuf2")
    return c


def build_k2(key: K2Build):
    """``@flyc.jit`` launcher of K2 for a step of ``key.tokens`` rows on a rank
    of a ``key.npes``-way TP group."""
    S, W = key.tokens, key.npes
    assert 1 <= S <= MAX_TOKENS and 1 <= W <= guard.FLAG_WORDS
    # gfx1250: the BF16 pooler / router read in place (``pshard``: w_pool is the rank's
    # contiguous row slice), or (FP8R) the packed W8A16 copy of the whole pooler, without the K-sharded boundary
    if key.kshard:
        raise NotImplementedError(f"gfx1250 K2: {key} (kshard)")
    assert key.fp8_pool == FP8R and not (key.fp8_pool and (key.pshard or key.bfree or key.fold)), (
        "fp8_pool: SGLANG_AMD_MONO_MUSE_FP8R's replicated W8A16 pooler (no pshard / bfree / fold)", key)
    assert not key.bfree or key.pshard, key  # (bfree: the boundary CTAs' pred task, a pshard one)
    assert not key.kshard or (key.pshard and S == 8 and W == 8), (
        "the K-sharded boundary: 8 rows at TP 8"
    )
    assert key.tp == TP, (key.tp, TP)  # shapes from config.TP
    assert key.peer_gap == PEER_GAP and key.dev_gap == DEV_GAP, (key, PEER_GAP, DEV_GAP)
    name = kernel_symbol(
        "muse_spark_k2",
        **({"tp": key.tp} if key.tp != 8 else {}),
        s=S,
        w=W,
        f=key.fault_site,
        t=int(key.trace),
        p8=int(key.fp8_pool),
        d=int(key.defer_k1),
        xq=int(key.xq_pre),
        ps=int(key.pshard),
        ks=int(key.kshard),
        **({"rl": key.rlocal} if key.rlocal else {}),
        **({"rs": 1} if key.rskip else {}),
        **({"re": 1} if key.rw_early else {}),
        **({"pq": 1} if key.pfirst else {}),
        **({"ogt": 1} if key.og_tag else {}),
        **({"ms": key.msplit} if key.msplit != 1 else {}),
        **({"sk": 1} if key.og_skew else {}),
        **({"bfr": 1} if key.bfree else {}),
        **({"fd": 1} if key.fold else {}),
        **({"pk": 1} if key.part_k2 else {}),
        **({"oi": 1} if key.og_in else {}),
        **({"osr": 1} if key.osr else {}),
    )
    assert key.osr == post_attn.OSR and (not key.osr or not key.fold), (key.osr, post_attn.OSR, key.fold)
    keyed = key_tuple(key, SOURCES)
    fault_site, fault_after = key.fault_site, key.fault_after
    flags_offset = sym_bytes(W)
    layout = k2_scratch_layout()
    Lds = post_attn.k2_lds(S, key.fold, key.og_in)  # (no o flags: og_in alone takes the og rows as given)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2(
        o: Int64,
        g: Int64,
        res: Int64,
        w_o: Int64,
        alpha: Int64,
        beta: Int64,
        pre_w: Int64,
        w_router: Int64,
        arg_pad: Int64,
        bias: Int64,
        w_pool: Int64,
        xn_w: Int64,
        ids: Int64,
        scores: Int64,
        xin: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
    ):
        # every wait runs under the guard: a deadline, the error words, and the
        # peers' flags at the tail of each rank's peer buffer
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
            )
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            args = {
                "o": o, "g": g, "res": res, "w_o": w_o, "alpha": alpha, "beta": beta,
                "pre_w": pre_w, "w_router": w_router, "bias": bias, "w_pool": w_pool,
                "xn_w": xn_w, "ids": ids, "scores": scores, "xin": xin,
            }  # fmt: skip
            if const_expr(key.fold):
                args["fold_w"] = arg_pad
            c = k2_context(
                key,
                lds,
                args,
                scratch,
                sym,
                peers,
                rank,
                step_tag(epoch, layer),
                layout,
                layer=layer,
            )
            post_attn.run_k2(c)

    @flyc.jit
    def launch(
        o: Int64,
        g: Int64,
        res: Int64,
        w_o: Int64,
        alpha: Int64,
        beta: Int64,
        pre_w: Int64,
        w_router: Int64,
        arg_pad: Int64,
        bias: Int64,
        w_pool: Int64,
        xn_w: Int64,
        ids: Int64,
        scores: Int64,
        xin: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2(
            o, g, res, w_o, alpha, beta, pre_w, w_router, arg_pad, bias, w_pool, xn_w, ids, scores,
            xin, scratch, sym, peers, rank, epoch, layer,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch
