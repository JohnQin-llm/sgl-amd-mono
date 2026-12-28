# SPDX-License-Identifier: Apache-2.0
"""D-draft: the DFlash2 draft's layers as one launch, for S = ``tokens`` rows on a
rank of a TP group, each layer D-pre -> D-attn -> D-post -> D-MLP
(``draft_attn_half.py``, ``draft_attn.py``, ``draft_mlp.py``), their arithmetic
unchanged.

The launch boundaries between them become hand-offs (``dl_flags``): each CTA
raises its head flag once its D-pre stages are done (the attention tasks poll
every CTA's: D-post reads the coefficients any CTA reduced, D-MLP rewrites the
rows every CTA's D-pre read), the level-2 merges put the o rows as tagged pairs
(the o GEMV polls them), each D-post CTA raises its attn_out flag (a D-MLP CTA
polls the ``RGS`` of its K part: their column blocks are the part's columns), each
D-MLP CTA its out flag under the next layer's tag (the next D-pre CTA polls the
``RGS`` of its K part). So every wait of a stage follows, through a chain of
hand-offs, every CTA's earlier stages. The data behind a flag is stored and loaded
past the L2 (another XCD's CTA wrote it). With ``COEF_SHARD_NPES`` ranks or more
each rank computes its share of the two kernel projections and pushes it to every
rank (``draft_mlp.coef_shard``; fewer: every rank computes them whole), and with
``RS_NPES`` or more the two TP sums of a layer are a reduce-scatter and an
all-gather (fewer: each rank pushes its partial to every rank, one hop;
``draft_mlp.tp_sum_conv1``). Before a stage's waits its CTA prefetches the next
GEMV's first weights into the L2 (``draft_mlp.gemv_prefetch``). The LDS is the union of the stages' (a
barrier between them); their scratch and peer regions stay separate.

With ``w_final`` (non-zero) the launch ends with the draft's final norm, out =
RMSNorm(bf16(out + res_out)) w_final, in place, and moves the epoch on itself
(``stage_final_norm``): the step is one launch. The shapes are a rank's of TP
``tp`` (64 / tp query heads, 8 / tp KV heads, 28672 / tp intermediate); with npes
> 1 a failed wait flags every rank (the guard's flags in D-post's peer buffer).
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import (
    CM_DEV,
    KernArgs,
    butterfly,
    fresh,
    hw_rsq,
    load_ptr64,
    peer_bases,
    rsrc,
    sload64,
    uniform,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common import sync as csync
from sgl_amd_mono.common.sync import MASK_OOB, Mailbox, preg, sreg
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx1250 import draft_attn as DA
from sgl_amd_mono.muse_spark.gfx1250 import draft_attn_half as DH
from sgl_amd_mono.muse_spark.gfx1250 import draft_mlp as D
from sgl_amd_mono.muse_spark.gfx1250.config import LAYER_SLOTS, MAX_TOKENS
from sgl_amd_mono.muse_spark.gfx1250.device import poll_flags, prefetch_enable

BRIDGE = compat.install()
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

Q_LEN = 8  # rows a request: the draft block
LAYERS = 5
# SGLANG_AMD_MONO_MUSE_DD_LAZY=1 (opt-in, default 0; bitwise): every kernel argument and layer weight pointer
# read where a stage first uses it (``_Args``), not held in SGPRs across the layer loop (637 -> 222 SGPR spills on the
# served word, 438 -> 119 with DFR EH)
DD_LAZY = os.environ.get("SGLANG_AMD_MONO_MUSE_DD_LAZY", "0") == "1"
# the attention output to D-post: each level-2 merge stores its o rows (bf16, device scope) and raises its
# (request, KV head, row tile)'s flag; the o GEMV CTAs poll those few flags, then load o once (else: the o rows
# as tagged pairs every CTA polls word by word, a broadcast poll over the attention)
O_FLAGS = True
# a layer's row of the weight table (int64 addresses)
WEIGHTS = (
    "w_in",
    "w_kpa",
    "base_a",
    "w_qkv",
    "q_norm",
    "k_norm",
    "w_o",
    "w_post",
    "w_kp",
    "base",
    "w_gu",
    "w_down",
)
# (DL0T) the table words (``draft_attn_half.DL0T_WORDS``) follow the layers' rows in ``wtab``
DL0T_BASE = LAYERS * len(WEIGHTS)


def dl_flags_layout(tp: int = D.TP) -> dict:
    """The launch's flags (pairs): a head, an attn_out and an out flag a CTA; the o box:
    the attention output as tagged bf16 pairs."""
    return pair_layout(
        [
            ("dl_hflag", BLOCKS),
            ("dl_aflag", BLOCKS),
            ("dl_xflag", BLOCKS),
            ("dl_obox", MAX_TOKENS * DH.q_k(tp) // 2),
        ],
        align=256,
    )


class DDraftBuild(msgspec.Struct, frozen=True):
    tokens: int
    npes: int = 8
    fault_site: int = 0
    fault_after: int = 0
    trace: bool = False
    # the shapes a rank's of TP tp (npes: the ranks this launch sums over)
    tp: int = D.TP


def _lds_union(key: DDraftBuild):
    S, tp = key.tokens, key.tp
    ALoop, ATree = DA.dattn_lds(
        min(DA.DAttnBuild(S, Q_LEN).nt, (DA.attn_rows(Q_LEN) + 15) // 16)
    )
    PreLds, PostLds, MlpLds = DH.dp_lds(S), DH.do_lds(S, tp), D.dm_lds(S, tp)

    @fx.union
    class Lds:
        loop: ALoop  # type: ignore[valid-type]
        tree: ATree  # type: ignore[valid-type]
        pre: PreLds  # type: ignore[valid-type]
        post: PostLds  # type: ignore[valid-type]
        mlp: MlpLds  # type: ignore[valid-type]

    return Lds


def _own_lanes(c: dict) -> dict:
    """``c`` with its thread ids through an opaque move: the stage's lane math is
    computed in the stage, not hoisted over the launch (or out of D-draft's layer
    loop) into registers that spill."""
    tid = fresh(fx.thread_idx.x)
    c.update(tid=tid, lane=tid % WAVE, wave=tid // WAVE)
    return c


def _attn_args(a: dict, k_cache, v_cache) -> dict:
    """D-attn's arguments of a layer with caches ``k_cache`` / ``v_cache``."""
    return {
        "q": a["q"], "o": a["o"], "k_cache": k_cache, "v_cache": v_cache, "page_table": a["page_table"],
        "table_stride": a["table_stride"], "table_bytes": a["table_bytes"], "req_pool": a["req_pool"],
        "rpi64": a["rpi64"], "seq_lens": a["seq_lens"], "lens64": a["lens64"], "extra": fx.Int32(Q_LEN),
        "window": fx.Int32(0), "part_in": fx.Int32(0), "scale_bits": a["scale_bits"],
    }  # fmt: skip


class _Lazy:
    """A value ``_Args`` builds where it is read (``fn()``), not where it is set."""

    def __init__(self, fn):
        self.fn = fn


class _Args:
    """The launch's arguments by name, read where a stage asks for them first: a kernel argument from the kernarg
    segment (``KernArgs``: one scalar load), a ``_Lazy`` entry by its function, anything else as set; a read value is
    kept for this ``_Args``'s later reads (one SSA value: a poll's first round and its loop share a descriptor) but not
    passed to a ``child``. So no kernel argument and no layer weight pointer is held in SGPRs across the layer loop
    (held, they spilled to VGPR lanes)."""

    def __init__(self, ka, names, vals=None):
        self._ka, self._names, self._vals, self._got = ka, frozenset(names), dict(vals or {}), {}

    def __getitem__(self, k):
        if k in self._got:
            return self._got[k]
        if k in self._vals:
            v = self._vals[k]
            if not isinstance(v, _Lazy):
                return v
            v = v.fn()
        elif k in self._names:
            v = getattr(self._ka(k), k)
        else:
            raise KeyError(k)
        self._got[k] = v
        return v

    def __setitem__(self, k, v):
        self._vals[k] = v

    def __contains__(self, k):
        return k in self._vals or k in self._names

    def get(self, k, default=None):
        return self[k] if k in self else default

    def child(self):
        """A copy whose own entries (a layer's) do not reach this one, nor this one's read values it."""
        return _Args(self._ka, self._names, self._vals)

    def kargs(self, *names):
        """Kernel arguments ``names``, one scalar load each, read here."""
        return self._ka(*names)


def run_layer(key: DDraftBuild, lds, a: dict, tag, layer):
    """Layer ``layer``'s four stages on this CTA (``a``: the launch's arguments with
    the layer's weights and caches)."""
    S, npes, tp = key.tokens, key.npes, key.tp
    fs, fa, tr = key.fault_site, key.fault_after, key.trace
    fl = dl_flags_layout(tp)
    flags = a["flags"]
    hflag, aflag, xflag, obox = (
        sreg(flags, fl[r][0], r)
        for r in ("dl_hflag", "dl_aflag", "dl_xflag", "dl_obox")
    )
    # D-pre: q, the block's K / V, res' and the coefficients past the L2; the head flags
    pre = lds.pre.peek()
    p_args = {
        "x": a["x"], "res": a["res"], "first": a["first"], "w_in": a["w_in"], "w_kp": a["w_kpa"], "base": a["base_a"],
        "w_qkv": a["w_qkv"], "q_norm": a["q_norm"], "k_norm": a["k_norm"], "cos_sin": a["cos_sin"],
        "positions": a["positions"], "pos64": a["pos64"], "slots": a["slots"], "slot64": a["slot64"],
        "k_cache": a["k_cache"], "v_cache": a["v_cache"], "res_out": a["res_pre"], "q": a["q"],
    }  # fmt: skip
    post_peers = peer_bases(a["peers_post"], npes)
    dpc = DH.do_sym_layout(npes)["dpc"][0]
    members = DH.dp_members(pre, S)
    extra = {
        **DH.dp_args(p_args),
        "xcm": CM_DEV,
        "hflag": hflag,
        "xflag": xflag,
    }  # xflag: the previous layer's out (from the second layer)
    dl0t = None
    if DH.dl0t_on(S, tp, npes):
        # (DL0T) the step's table entry, as scalar loads
        dl0t = lambda: DH.dl0t_desc(a["wtab"], DL0T_BASE, a["dl0t_ep"])  # noqa: E731
        extra["dl0t"] = dl0t
    shard = npes >= D.COEF_SHARD_NPES
    s1 = D.s1_mode(npes)  # (``S1SHARD``: 1 side 1 sharded, D-post polls it; 2 EMU, perf-only: no coef_out)
    cpd = D.FDR_CP and not shard and not s1  # (``FDR_CP``: D-post polls D-pre's K parts' partials)
    if not shard and not s1 and not cpd:
        extra["coef_out"] = a["coef"]  # (else D-post polls each rank's share)
    if D.DRH_CTSP and a.get("base_prev") is not None:
        # (``DRH_CTSP``) layers 1-4: the previous D-MLP's box, its side-1 coefficient partials and base, its tag
        assert cpd and npes < D.RS_NPES and D.d8_on(S, tp), "DRH_CTSP needs FDR_CP, D8MLP and the one-hop TP sum"
        extra["ctsp"] = {
            "own": preg(a["sym_mlp"], D.dm_sym_layout(npes)["dm"][0], "dm"), "W": npes, "base": a["base_prev"],
            "cpart": sreg(a["scratch_mlp"], D.dm_scratch_layout(tp)["dm_cpart"][0], "dm_cpart"),
            "poll": Mailbox(tag - 1, peer_gap=D.PEER_GAP, dev_gap=D.DEV_GAP).poll,
        }  # fmt: skip
    cp = DH._common(
        DH.DPreBuild(S, fs, fa, tr, tp=tp), members, p_args, tag, extra, layer=layer
    )
    for region, (off, _) in DH.dp_scratch_layout(tp).items():
        cp[region[3:]] = sreg(a["scratch_pre"], off, region)
    if shard:
        # the kernel projection: this rank's 1 / npes of the rows, pushed to every rank
        D.coef_shard(
            cp,
            npes,
            a["rank"],
            preg(a["sym_post"], dpc, "dpc"),
            [preg(b, dpc, "dpc") for b in post_peers],
        )
    elif s1 == 1:
        # side 0 whole, this rank's share of side 1 pushed to every rank (``D.coef_shard_s1``)
        D.coef_shard_s1(cp, npes, a["rank"], preg(a["sym_post"], dpc, "dpc"), [preg(b, dpc, "dpc") for b in post_peers])  # fmt: skip
    elif s1 == 2:
        D.coef_shard_s1(cp, npes, a["rank"])
    else:
        D.coef_shard(cp, 1, 0)
    nf_pre = DH.run_dpre(_own_lanes(cp))  # (``DFR`` N: D-pre's 1 / rms a token, for D-post's conv1; else None)
    D.hand_barrier()
    # D-post (its context first: the attention prefetches its weights): the o box
    # polled, the attn_out flags
    post = lds.post.peek()
    do_off = DH.do_sym_layout(npes)["do"][0]
    extra = {
        "W": npes, "rank": a["rank"], "own_do": preg(a["sym_post"], do_off, "do"),
        "peer_do": [preg(b, do_off, "do") for b in post_peers],
        "xcm": CM_DEV, "aflag": aflag,
    }  # fmt: skip
    if O_FLAGS:
        n_oflags = (S // Q_LEN) * DA.local_kv_heads(tp) * ((DA.attn_rows(Q_LEN) + 15) // 16)  # fmt: skip
        extra.update(o_flag=obox, o_flags=n_oflags)
    else:
        extra["o_box"] = obox
    if cpd:
        extra["cp_part"] = cp["cpart"]
        if nf_pre is not None:
            extra["dfr_nf_pre"] = nf_pre
    if dl0t is not None:
        extra["dl0t"] = dl0t
    if shard or s1 == 1:
        extra["coef_box"] = preg(a["sym_post"], dpc, "dpc")
    elif s1 == 2:
        extra["s1_emu_coef"] = cp["coef"]  # (EMU: D-post reads side 1 from D-pre's scratch, no tag check)
    if npes >= D.RS_NPES:
        dao = DH.do_sym_layout(npes)["dao"][0]
        extra.update(
            ao_box=preg(a["sym_post"], dao, "dao"), peer_ao=[preg(b, dao, "dao") for b in post_peers],
        )  # fmt: skip
    o_args = {
        "o": a["o"],
        "w_o": a["w_o"],
        "coef": a["coef"],
        "base": a["base_a"],
        "attn_out": a["attn_out"],
    }
    members = DH.do_members(post)
    members["base"] = a["base_a"]
    co = DH._common(
        DH.DPostBuild(S, npes, fs, fa, tr, tp=tp),
        members,
        o_args,
        tag,
        extra,
        layer=layer,
    )
    for region, (off, _) in DH.do_scratch_layout().items():
        co[region[3:]] = sreg(a["scratch_post"], off, region)
    # D-MLP's context (the attention prefetches its weights too): its K part's attn_out
    # flags before the norm, its out flags
    m_args = {
        "res": a["res_pre"], "attn_out": a["attn_out"], "w_post": a["w_post"], "w_kp": a["w_kp"], "base": a["base"],
        "w_gu": a["w_gu"], "w_down": a["w_down"], "res_out": a["res_out"], "out": a["out"],
    }  # fmt: skip
    cm = D.dmlp_context(
        D.DMLPBuild(S, npes, fs, fa, tr, tp=tp), lds.mlp.peek(), m_args, a["scratch_mlp"], a["sym_mlp"],
        a["peers_mlp"], a["rank"], tag, D.dm_scratch_layout(tp), D.dm_sym_layout(npes), layer=layer,
    )  # fmt: skip
    cm.update(
        aflag=aflag,
        xcm=CM_DEV,
        xflag=xflag,
        put_next=Mailbox(tag + 1, peer_gap=D.PEER_GAP, dev_gap=D.DEV_GAP).put,
    )
    if D.FDR_CTS and D.d8_on(S, tp):
        # (``FDR_CTS``) D-MLP's norm sums its K part from the D-post box itself (D-pre's coefficient partials, conv1's taps)
        assert cpd and npes < D.RS_NPES, "FDR_CTS needs FDR_CP and the one-hop TP sum"
        cm.update(cts_own=co["own_do"], cts_w=npes, cts_base=a["base_a"], cts_cpart=cp["cpart"])
    co["pf_next"] = lambda c: D.coef_prefetch(c, c["bid"], a["w_kp"], cm)
    if D.eh_on(S, tp):
        # (``DFR`` EH) each TP sum's wait issues the next front's coefficient head: D-post's D-MLP's, D-MLP's the next
        # layer's D-pre (its W_kp loaded there; none after the last layer)
        assert cpd and npes < D.RS_NPES, "DFR EH needs the whole-row coefficient GEMV (FDR_CP, no shard) and the one-hop TP sum"
        co["eh_issue"] = lambda c: D.eh_mlp(c, cm)
        wtab = a["wtab"]

        def w_next():
            nxt = fx.min(layer + 1, fx.Int32(LAYERS - 1))
            return load_ptr64(wtab, nxt * len(WEIGHTS) + WEIGHTS.index("w_kpa"))

        cm["eh_issue"] = lambda c: D.eh_pre(c, cp, w_next, layer < LAYERS - 1)
    # D-attn: the head flags before the tasks, the o rows into the o box
    attn_key = DA.DAttnBuild(S, Q_LEN, fault_site=fs, fault_after=fa, trace=tr, tp=tp)
    ca = DA.dattn_context(
        attn_key,
        lds,
        _attn_args(a, a["k_cache"], a["v_cache"]),
        a["scratch_attn"],
        tag,
        DA.dattn_scratch_layout(S, Q_LEN, tp),
        layer=layer,
    )
    ca.update(xcm=CM_DEV, hflag=hflag, h_flags=BLOCKS, plan=a["attn_plan"])
    # D-post's W_o share in flight once this CTA's attention tasks are done
    DA.run_dattn(
        _own_lanes(ca),
        o_flag=obox if O_FLAGS else None,
        o_box=None if O_FLAGS else obox,
        prefetch=lambda: _attn_prefetch(key, a, co, cm),
    )
    D.hand_barrier()
    DH.run_dpost(_own_lanes(co))
    D.hand_barrier()
    D.run_dmlp_sel(_own_lanes(cm))
    D.hand_barrier()  # the next layer's stages reuse the LDS


def _attn_prefetch(key: DDraftBuild, a: dict, co: dict, cm: dict):
    """D-attn's prefetch hook (after a CTA's attention tasks): D-post's W_o share (``L2PF``), and with ``DFR`` bit 1 in
    a rows-8 TP-8 launch the idle CTAs' slices of the D-MLP weights (``draft_mlp.dfr_warm``). The window's busy CTAs
    are static at that shape: the task CTAs follow D-pre's (GQA + 2) KV-head head-row jobs (draft_attn ``tb``), at most
    ``MAX_TASKS`` of them (a 2048 + 8 key window: 5 partitions x 4 row tiles), and the level-2 merges sit on the last
    ``n_l2`` CTAs (``mbid``)."""
    DH.o_prefetch(_own_lanes({}), fx.block_idx.x, a["w_o"], co["Q_K"])
    S, tp = key.tokens, key.tp
    if D.DFR & 1 and S == Q_LEN and tp == 8:  # (Python: build-time)
        head_jobs = (DA.GQA + 2) * DA.local_kv_heads(tp) * S
        max_tasks = 5 * ((DA.attn_rows(Q_LEN) + 15) // 16)  # (nt 1: a task a row tile)
        n_l2 = (S // Q_LEN) * DA.local_kv_heads(tp) * ((DA.attn_rows(Q_LEN) + 15) // 16)
        assert DA.DAttnBuild(S, Q_LEN).nt == 1 and head_jobs + max_tasks < BLOCKS - n_l2
        D.dfr_warm(_own_lanes(dict(cm)), head_jobs, head_jobs + max_tasks, BLOCKS - n_l2)


def run_table_layer(key: DDraftBuild, lds, a: dict, ep, layer):
    """Layer ``layer``: its weights from ``wtab``, its caches the layer's of ``kv``; its
    input the first layer's x or the previous layer's out (res: res_out); ``ep`` the
    step (the epoch word, read at the launch's entry)."""
    layer = fx.Int32(layer)
    if not DD_LAZY:
        first = layer == 0
        la = dict(a)
        for j, nm in enumerate(WEIGHTS):
            la[nm] = load_ptr64(a["wtab"], layer * len(WEIGHTS) + j)
        if D.DRH_CTSP:
            # (``DRH_CTSP``) the previous layer's D-MLP base taps (its conv1, which D-pre now applies; layer 0 never reads it)
            la["base_prev"] = load_ptr64(a["wtab"], fx.max(layer - 1, fx.Int32(0)) * len(WEIGHTS) + WEIGHTS.index("base"))
        k, v = a["kv"][0]
        for i in range(1, LAYERS):
            k, v = (
                (layer == i).select(a["kv"][i][0], k),
                (layer == i).select(a["kv"][i][1], v),
            )
        la.update(k_cache=k, v_cache=v)
        la["first"] = first.select(fx.Int32(1), fx.Int32(0))
        la["x"] = first.select(a["x"], a["out"])
        la["res"] = first.select(a["x"], a["res_out"])
        la["dl0t_ep"] = ep
        run_layer(key, lds, la, ep * LAYER_SLOTS + layer + 1, layer)
        return
    la = a.child()
    # (each read where a stage uses it: a scalar load of the layer's wtab row, the select over the kernel arguments)
    for j, nm in enumerate(WEIGHTS):
        la[nm] = _Lazy(lambda j=j: sload64(la["wtab"] + fx.Int64(layer * len(WEIGHTS) + j) * 8))
    if D.DRH_CTSP:
        # (``DRH_CTSP``) the previous layer's D-MLP base taps (its conv1, which D-pre now applies; layer 0 never reads it)
        la["base_prev"] = _Lazy(lambda: load_ptr64(la["wtab"], fx.max(layer - 1, fx.Int32(0)) * len(WEIGHTS) + WEIGHTS.index("base")))

    def cache(t):
        def f():
            ks = la.kargs(*(f"{t}{i}" for i in range(LAYERS)))
            c = getattr(ks, f"{t}0")
            for i in range(1, LAYERS):
                c = (layer == i).select(getattr(ks, f"{t}{i}"), c)
            return c

        return _Lazy(f)

    la["k_cache"], la["v_cache"] = cache("k"), cache("v")
    la["first"] = _Lazy(lambda: (layer == 0).select(fx.Int32(1), fx.Int32(0)))
    la["x"] = _Lazy(lambda: (layer == 0).select(la.kargs("x").x, la.kargs("out").out))
    la["res"] = _Lazy(lambda: (layer == 0).select(la.kargs("x").x, la.kargs("res_out").res_out))
    la["dl0t_ep"] = ep
    run_layer(key, lds, la, ep * LAYER_SLOTS + layer + 1, layer)


@flyc.jit
def stage_final_norm(key: DDraftBuild, lds, a: dict, epoch, ep, w_final):
    """The draft's final norm, out = RMSNorm(out + res_out, the fp32 sum) w_final (eps
    1e-5, bf16, in place: SGLang's fused add + RMSNorm), on the first ``K_PARTS`` CTAs (a K
    part each, D-MLP's ``stage_norm`` lanes), then CTA 0 moves the epoch on (``ep + 1``).

    The last layer's D-MLP CTAs raised their out flags under the next layer's tag
    (``tag_end``); CTA kp polls those of its K part's ``RGS`` CTAs (their column blocks
    are its columns; its res_out columns are its own), publishes the part's sums of
    squares (``dm_ss`` under ``tag_end``) and polls every part's. So CTA 0 has seen
    every CTA past the last layer, and with it past its read of the epoch word."""
    S = key.tokens
    bid = fx.block_idx.x
    if bid < D.K_PARTS:
        kp = bid
        tag_end = ep * LAYER_SLOTS + (LAYERS + 1)
        mb = Mailbox(tag_end, peer_gap=D.PEER_GAP, dev_gap=D.DEV_GAP)
        put = mb.put
        fl = dl_flags_layout(key.tp)
        xflag = sreg(a["flags"], fl["dl_xflag"][0], "dl_xflag")
        ss_reg = sreg(
            a["scratch_mlp"], D.dm_scratch_layout(key.tp)["dm_ss"][0], "dm_ss"
        )
        mlp = lds.mlp.peek()
        ssl, ssw, nf = mlp.ssl.ptr, mlp.ssw.ptr, mlp.nf.ptr
        c = _own_lanes({"S": S, "bid": bid, "poll": mb.poll})
        tid, lane = c["tid"], c["lane"]
        dlv = None
        if const_expr(DH.dl0t_on(S, key.tp, key.npes)):
            # (DL0T) CTA 0 marks this step's new entry readable from the next launch: it has seen every CTA pass the
            # last layer, so no read of the valid word is still pending
            dd = DH.dl0t_desc(a["wtab"], DL0T_BASE, ep)
            dlv = (rsrc(dd["valid"], MASK_OOB), dd["fill"].select(dd["tok"], fx.Int32(MASK_OOB // 4)))
        poll_flags(c, [(xflag, kp * D.RGS, D.RGS)])
        cl, t0 = D.chan_lanes(c)
        ch = kp * D.K_PART + 8 * cl
        r_res, r_out = rsrc(a["res_out"]), rsrc(a["out"])
        wv = fx.Vector(
            bo.buffer_load(rsrc(w_final), ch // 2, vec_width=4, dtype=T.i32)
        ).bitcast(fx.BFloat16)
        NP = -(-S // D.TPP)
        rp = []
        for j in range_constexpr(NP):
            t = fx.min(t0 + D.TPP * j, S - 1)
            ov = fx.Vector(bo.buffer_load(r_out, (t * D.H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV)).bitcast(fx.BFloat16)  # fmt: skip
            rv = fx.Vector(bo.buffer_load(r_res, (t * D.H + ch) // 2, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV)).bitcast(fx.BFloat16)  # fmt: skip
            # the fp32 sum, not rounded
            r8 = [fx.Float32(rv[e]) + fx.Float32(ov[e]) for e in range(8)]
            ss = r8[0] * r8[0]
            for e in range_constexpr(1, 8):
                ss = ss + r8[e] * r8[e]
            ss = butterfly(ss, (1, 2, 4, 8, 16))  # a wave's 32 lanes
            if (t0 + D.TPP * j < S) & (lane == 0):
                fx.ptr_store(ss, ssw + (t * 2 + cl // WAVE))
            rp.append(r8)
        gpu.barrier()
        if tid < S:
            put(ss_reg, kp * MAX_TOKENS + tid, fx.ptr_load(ssw + 2 * tid) + fx.ptr_load(ssw + (2 * tid + 1)))  # fmt: skip
        D.poll_items(
            c, S * D.K_PARTS, S * D.K_PARTS,
            lambda idx: [(ss_reg, (idx % D.K_PARTS) * MAX_TOKENS + idx // D.K_PARTS, 1)],
            lambda idx, got: fx.ptr_store(got[0][0].bitcast(fx.Float32), ssl + idx),
        )  # fmt: skip
        gpu.barrier()
        if (bid == 0) & (tid == 0):
            bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)
            if const_expr(dlv is not None):
                bo.buffer_store(ep + 1, dlv[0], dlv[1], cache_modifier=CM_DEV)
        if tid < S:
            tot = fx.ptr_load(ssl + tid * D.K_PARTS)
            for p in range_constexpr(1, D.K_PARTS):
                tot = tot + fx.ptr_load(ssl + (tid * D.K_PARTS + p))
            fx.ptr_store(hw_rsq(tot / float(D.H) + D.EPS), nf + tid)
        gpu.barrier()
        for j in range_constexpr(NP):
            t = t0 + D.TPP * j
            if t < S:
                f = fx.ptr_load(nf + t)
                hv = fx.Vector.from_elements(
                    [rp[j][e] * f * fx.Float32(wv[e]) for e in range(8)], fx.Float32
                ).to(fx.BFloat16)
                bo.buffer_store(hv.bitcast(fx.Int32), r_out, (t * D.H + ch) // 2, cache_modifier=CM_DEV)  # fmt: skip


def build_ddraft(key: DDraftBuild):
    """``@flyc.jit`` launcher of D-draft for ``key.tokens`` rows on a rank of a
    ``key.npes``-way TP group (the shapes a rank's of TP ``key.tp``). Arguments: ``wtab``
    (int64 [LAYERS, len(WEIGHTS)]: the layers' weights), ``k0`` / ``v0`` .. (the layers'
    fp8 caches), D-pre's other arguments (``build_dpre``; x the first layer's input),
    D-attn's (``build_dattn``, its q / o shared), D-post's (``build_dpost``, its coef
    D-pre's), D-MLP's (``build_dmlp``: its res D-pre's res_out, its attn_out D-post's;
    out / res_out the last layer's), the flags (``dl_flags_layout`` bytes), ``rank``,
    ``epoch``, and ``w_final`` (the final norm's weight, bf16 [H]; 0: no final norm,
    out / res_out the last layer's and the host moves the epoch on)."""
    assert not D.DFR_M5 or key.npes == 1, "DFR bit 32 (timing-only probe, wrong outputs) builds at npes 1 only"
    S, npes = key.tokens, key.npes
    assert S % Q_LEN == 0 and 1 <= S <= MAX_TOKENS and LAYERS == 5
    name = kernel_symbol(
        "muse_spark_ddraft", s=S, w=npes, f=key.fault_site, t=int(key.trace), **D.symbol_params(key)
    )  # fmt: skip
    keyed = key_tuple(key, SOURCES) + D.knob_key() + ((("dd_lazy", DD_LAZY),) if DD_LAZY else ())
    Lds = _lds_union(key)
    # a failed wait flags every rank: the guard's flags follow D-post's peer regions
    flags_offset = DH.do_sym_bytes(npes)

    def launch_guard(epoch, sym_post, peers_post, rank):
        if npes == 1:
            return guard.Guard(epoch, fault_site=key.fault_site or None, fault_after=key.fault_after)  # fmt: skip
        return guard.Guard(
            epoch, own=sym_post, peers=peers_post, rank=rank, npes=npes, flags_offset=flags_offset,
            fault_site=key.fault_site or None, fault_after=key.fault_after,
        )  # fmt: skip

    def ddraft_body(
        wtab: Int64, k0: Int64, v0: Int64, k1: Int64, v1: Int64, k2: Int64, v2: Int64, k3: Int64, v3: Int64,
        k4: Int64, v4: Int64,
        x: Int64, cos_sin: Int64, positions: Int64, pos64: Int32, slots: Int64, slot64: Int32, res_pre: Int64,
        q: Int64, coef: Int64, scratch_pre: Int64,
        o: Int64, page_table: Int64, table_stride: Int32, table_bytes: Int32, req_pool: Int64, rpi64: Int32,
        seq_lens: Int64, lens64: Int32, scale_bits: Int32, scratch_attn: Int64,
        attn_out: Int64, scratch_post: Int64, sym_post: Int64, peers_post: Int64,
        res_out: Int64, out: Int64, scratch_mlp: Int64, sym_mlp: Int64, peers_mlp: Int64,
        flags: Int64, rank: Int32, epoch: Int64, w_final: Int64,
    ):  # fmt: skip
        with guard.scope(launch_guard(epoch, sym_post, peers_post, rank)):
            if D.DRAFT_IPF_KB:  # (the waits' I$ prefetch windows while this body traces)
                prefetch_enable()
                csync.IPF_KB[0], csync.IPF_GUARD[0] = D.DRAFT_IPF_KB, True
            lds = fx.SharedAllocator().allocate(Lds)
            # the step, read once (the final norm moves the epoch word on in the launch);
            # a plain load: an earlier launch or the host wrote it, and every CTA reads
            # the one line (device-scope loads of a hot line serialize, ~100 ns each)
            ep = uniform(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))
            # every argument read where a stage uses it (``_Args``: KernArgs scalar loads), not held over the layers, but:
            # the guard's (held over the launch anyway) and the peer tables (LLVM rematerializes the peer bases at each
            # push from the arguments); D-pre's and D-MLP's scratch bases (read in both arms of divergent branches, a
            # loaded base reaches their polls as a VGPR phi: 16 waterfall loops each)
            held = {
                "sym_post": sym_post, "peers_post": peers_post, "sym_mlp": sym_mlp, "peers_mlp": peers_mlp, "rank": rank,
                "scratch_pre": scratch_pre, "scratch_mlp": scratch_mlp,
            }  # fmt: skip
            a = _Args(ka, [n for n in ka.offs if n not in ("epoch", "w_final")], held)
            if const_expr(not DD_LAZY):
                a = {
                    "wtab": wtab, "kv": [(k0, v0), (k1, v1), (k2, v2), (k3, v3), (k4, v4)],
                    "x": x, "cos_sin": cos_sin, "positions": positions, "pos64": pos64,
                    "slots": slots, "slot64": slot64, "res_pre": res_pre, "q": q, "coef": coef, "scratch_pre": scratch_pre,
                    "o": o, "page_table": page_table, "table_stride": table_stride, "table_bytes": table_bytes,
                    "req_pool": req_pool, "rpi64": rpi64, "seq_lens": seq_lens, "lens64": lens64,
                    "scale_bits": scale_bits, "scratch_attn": scratch_attn, "attn_out": attn_out,
                    "scratch_post": scratch_post, "sym_post": sym_post, "peers_post": peers_post, "res_out": res_out,
                    "out": out, "scratch_mlp": scratch_mlp, "sym_mlp": sym_mlp, "peers_mlp": peers_mlp, "flags": flags,
                    "rank": rank,
                }  # fmt: skip
            # D-attn's plan, every layer's (the step's requests and page table): its
            # loads beside the epoch word's, its page ids in flight over layer 0's D-pre
            a["attn_plan"] = DA.dattn_plan(
                DA.DAttnBuild(S, Q_LEN, tp=key.tp),
                lds,
                _attn_args(a, k0, v0),
                scratch_attn,
            )
            for i in range(LAYERS):
                run_table_layer(key, lds, a, ep, i)
            if const_expr(DD_LAZY):
                fin = ka("epoch", "w_final")
                if fin.w_final != 0:
                    stage_final_norm(key, lds, a, fin.epoch, ep, fin.w_final)
            else:
                if w_final != 0:
                    stage_final_norm(key, lds, a, epoch, ep, w_final)
            csync.IPF_KB[0], csync.IPF_GUARD[0] = 0, False

    ka = KernArgs(
        [(n, 8 if t is Int64 else 4) for n, t in ddraft_body.__annotations__.items() if n != "return"]
    )
    ddraft = flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])(ddraft_body)

    @flyc.jit
    def launch(
        wtab: Int64, k0: Int64, v0: Int64, k1: Int64, v1: Int64, k2: Int64, v2: Int64, k3: Int64, v3: Int64,
        k4: Int64, v4: Int64,
        x: Int64, cos_sin: Int64, positions: Int64, pos64: Int32, slots: Int64, slot64: Int32, res_pre: Int64,
        q: Int64, coef: Int64, scratch_pre: Int64,
        o: Int64, page_table: Int64, table_stride: Int32, table_bytes: Int32, req_pool: Int64, rpi64: Int32,
        seq_lens: Int64, lens64: Int32, scale_bits: Int32, scratch_attn: Int64,
        attn_out: Int64, scratch_post: Int64, sym_post: Int64, peers_post: Int64,
        res_out: Int64, out: Int64, scratch_mlp: Int64, sym_mlp: Int64, peers_mlp: Int64,
        flags: Int64, rank: Int32, epoch: Int64, w_final: Int64, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        ddraft(
            wtab, k0, v0, k1, v1, k2, v2, k3, v3, k4, v4, x, cos_sin, positions, pos64, slots, slot64, res_pre, q,
            coef, scratch_pre, o, page_table, table_stride, table_bytes, req_pool, rpi64, seq_lens, lens64,
            scale_bits, scratch_attn, attn_out, scratch_post, sym_post, peers_post, res_out, out, scratch_mlp,
            sym_mlp, peers_mlp, flags, rank, epoch, w_final,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    if D.DRAFT_NOVOPD:
        launch = flyc.compile[{"llvm_options": {"amdgpu-enable-vopd": False}}](launch)
    return launch
