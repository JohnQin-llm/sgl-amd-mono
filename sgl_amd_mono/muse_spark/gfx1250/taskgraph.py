# SPDX-License-Identifier: Apache-2.0
"""The TEP8 decode layer as one static task graph (MONO-A, Step 0: today's kernel, described, not changed).

Host-side only: the kernels never import this module, so nothing here changes a build. It holds
- ``TASKS``: the task types of a merged layer launch, the stage that runs them and their TG1 events (the trace stamps
  each task already writes: ``part`` is the launch's stamp region, ``stamp`` the slot, ``agg`` max / min over CTAs);
- ``EDGES``: every producer -> consumer hand-off, keyed by the mailbox regions its puts and polls name, with today's
  protocol and scope, and whether it is an in-GPU level, a cross-GPU round or the launch edge;
- ``SiteRecorder``: the observer ``common.sync.SITE_HOOK`` calls at trace time (op, regions, method), and the check
  that every traced site belongs to an edge here and every edge was traced (``check``);
- ``ROWS``: the per-layer rows and rounds of the np8 row split as task / edge spans (``tools/tg_crit.py`` reads them).
Placement stays in the kernel's own helpers (``layer.role_table``, ``k1_late``, the stages' CTA maps); ``placement``
reads them, so the table cannot drift from the code."""

from __future__ import annotations

import collections
import os
import sys
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Task:
    name: str
    stage: str  # the stage function that runs it
    desc: str
    events: dict = field(default_factory=dict)  # event -> (part, stamp, agg)


@dataclass(frozen=True)
class Edge:
    eid: str
    producer: str
    consumer: str
    regions: tuple  # mailbox region names (``Addr.region``) its puts / polls name
    protocol: str  # "pair" (value, tag) | "sent" (sentinel words, reader re-arm) | "flag" (tagged flag word)
    scope: str  # "dev" | "sys"
    kind: str  # "level" | "round" | "launch"
    note: str = ""


# ---------------------------------------------------------------- tasks of one merged sliding layer (rows 8, q_len 8)
TASKS = [
    Task("K1G", "pre_attn.run_k1", "K1 GEMV part: x -> fp32 partial pairs (QKVG rows, one K part)",
         {"x_in": ("k1", 1, "max"), "end": ("k1", 2, "max")}),
    Task("K1H", "pre_attn.stage_head / stage_gate", "K1 head / gate fan-in: 16 parts -> norms, RoPE, q / k / v / g, KV rows",
         {"end": ("k1", 3, "max")}),
    Task("ATT", "attention.run_kattn", "attention task (row tile x key chunk): partial rows",
         {"entry": ("attn", 0, "min"), "end": ("attn", 1, "max")}),
    Task("MRG", "attention.merge_job", "merge (+ o-gate) -> og", {"end": ("attn", 2, "max")}),
    Task("OG", "post_attn.stage_og_rows", "og staged in every o CTA", {"end": ("k2", 1, "max")}),
    Task("O", "post_attn.stage_o_all", "o GEMV tile + push to every rank (R3)",
         {"push_first": ("k2", 2, "min"), "end": ("k2", 2, "max")}),
    Task("BND2", "post_attn.stage_a_part / stage_a_part_res", "o boundary: rank-ordered sum, residual, norm -> x",
         {"o_in": ("k2", 8, "max"), "x_in": ("k2", 4, "max")}),
    Task("PRED", "post_attn.run_passes / stage_pred", "pooler / router GEMV parts + pred push (R4)",
         {"push_first": ("k2", 11, "min"), "pushed": ("k2", 11, "max")}),
    Task("ROUTE", "post_attn.stage_route / stage_xn", "route (top-8 a token) and the expert input",
         {"logits_in": ("k2", 22, "max"), "flag": ("k2", 23, "max")}),
    Task("K3", "ffn.run_k3 (plan, ug, join, dn)", "K3 plan + ug items + join + dn items",
         {"picks_in": ("k3", 19, "max"), "plan": ("k3", 2, "max"), "ug_end": ("k3", 3, "max"),
          "mids_in": ("k3", 12, "max"), "end": ("k3", 4, "max")}),
    Task("FIN", "ffn.stage_fin", "fin task: finalize + score-weighted sum, push (R7), rank-ordered sum",
         {"y_in": ("k3", 15, "max"), "push_first": ("k3", 16, "min"), "pushed": ("k3", 16, "max"),
          "summed": ("k3", 17, "max"), "end": ("k3", 5, "max")}),
    Task("UNP", "ffn.stage_unpool", "unpool 1/8 of HIDDEN + push (R8)",
         {"fin_in": ("k3", 8, "max"), "push_first": ("k3", 11, "min"), "pushed": ("k3", 11, "max")}),
    Task("BND3", "ffn.stage_bnd", "FFN boundary: residual, norms, x stores (+ ack), the next layer's x",
         {"rows_in": ("k3", 13, "max"), "post": ("k3", 14, "max"), "pre": ("k3", 29, "max"),
          "stores": ("k3", 30, "max"), "acked": ("k3", 31, "max"), "end": ("k3", 7, "max")}),
]  # fmt: skip
# the draft chain (ddraft: 5 layers in one launch; dfc: its own launch); TG1 events from its own stamps later
DRAFT_TASKS = [
    Task("DFC", "draft_fc.build_dfc", "D-FC: target hidden -> fc GEMV parts, TP all-gather, norm"),
    Task("DPRE", "draft_attn_half.run_dpre", "D-pre: norm, coefficient / qkv parts, heads (q, the block's K / V)"),
    Task("DATT", "draft_attn.run_dattn", "D-attn tasks: partial records"),
    Task("DMRG", "draft_attn.merge_l1 / merge_l2", "D-attn merges (two levels) -> o box"),
    Task("DPOST", "draft_attn_half.stage_o", "D-post: o GEMV, TP sum, residual, attn_out flags"),
    Task("DMLP", "draft_mlp.run_dmlp", "D-MLP: norm, coef, gate / up, act, down, TP sum -> the next layer's x"),
]
TASK = {t.name: t for t in TASKS + DRAFT_TASKS}

# ---------------------------------------------------------------- rows of the np8 row split (TG1 v0 = today's stamps)
# (name, end event, start event); "next:" = the next layer's launch (its attention entry). Max / min over the CTAs of one
# rank (one clock): the same definitions as lanes/TP8L/kit_tr/rowsplit.py, by task event instead of stamp number.
EXTRA_EVENTS = {"OG.first": ("k2", 1, "min"), "BND3.rows_first": ("k3", 13, "min")}
ROWS = [
    ("layer", "next:ATT.entry", "ATT.entry"),
    ("row2_attn", "OG.end", "ATT.entry"),
    ("row3_o", "BND2.o_in", "OG.end"),
    ("rnd3_lo", "BND2.o_in", "O.push_first"),
    ("rnd3_hi", "BND2.o_in", "OG.first"),
    ("row9a_x", "BND2.x_in", "BND2.o_in"),
    ("row4_route", "K3.picks_in", "BND2.x_in"),
    ("rnd4", "ROUTE.logits_in", "PRED.push_first"),
    ("row6_exp", "K3.end", "K3.picks_in"),
    ("row7_fin", "FIN.summed", "K3.end"),
    ("rnd7", "FIN.summed", "FIN.push_first"),
    ("row8_unp", "BND3.rows_in", "FIN.summed"),
    ("rnd8", "BND3.rows_in", "UNP.push_first"),
    ("row9b_bnd", "BND3.end", "BND3.rows_in"),
    ("k1_xwait", "K1G.x_in", "BND3.end"),
    ("next_entry", "next:ATT.entry", "K1G.x_in"),
    ("a_tasks", "ATT.end", "ATT.entry"),
    ("a_merge", "MRG.end", "ATT.end"),
    ("a_og", "OG.end", "MRG.end"),
    ("k1_gemv", "K1G.end", "K1G.x_in"),
    ("k1_heads", "K1H.end", "K1G.end"),
    ("k1_trans", "next:ATT.entry", "K1H.end"),
    ("b_cols", "BND3.post", "BND3.rows_in"),
    ("b_pre", "BND3.pre", "BND3.post"),
    ("b_st", "BND3.stores", "BND3.pre"),
    ("b_ack", "BND3.acked", "BND3.stores"),
    ("b_end", "BND3.end", "BND3.acked"),
]
# the four cross-GPU rounds, max to max (TP8X): (name, arrival event, last push event); a rank's value is its wait
# for the slowest sender, so (mean over ranks) - (min over ranks) is the skew the round absorbs
ROUNDS = [
    ("x3", "BND2.o_in", "O.end"),
    ("x4", "ROUTE.logits_in", "PRED.pushed"),
    ("x7", "FIN.summed", "FIN.pushed"),
    ("x8", "BND3.rows_in", "UNP.pushed"),
]
# the rounds whose absorbed skew a layer is summed (TP8X skew_genesis: R8 ends at the bnd's post-norm sum, k3 14, where
# the last unpooled column of the row is in)
SKEW_ROUNDS = [
    ("R3", "BND2.o_in", "O.end"),
    ("R4", "ROUTE.logits_in", "PRED.pushed"),
    ("R7", "FIN.summed", "FIN.pushed"),
    ("R8", "BND3.post", "UNP.pushed"),
]


def event(name: str):
    """(next, part, stamp, agg) of an event name ("TASK.event" or "next:TASK.event")."""
    nxt = name.startswith("next:")
    n = name[5:] if nxt else name
    if n in EXTRA_EVENTS:
        return (nxt, *EXTRA_EVENTS[n])
    t, e = n.split(".")
    return (nxt, *TASK[t].events[e])


# ---------------------------------------------------------------- edges (filled from the traced site inventory)
_E = Edge
EDGES: list = [
    # ---- the merged layer launch (attention L, K2 L, K3 L, K1 L+1)
    _E("x_k1", "BND3", "K1G", ("k1_xmb",), "pair", "dev", "level", "bnd x rows -> the next K1 (K1_XDAF 2); the bnd's release waits for the stores' acks"),
    _E("k1_parts", "K1G", "K1H", ("k1_part",), "pair", "dev", "level", "K1 GEMV fp32 partials -> head / gate fan-in"),
    _E("k1_attn", "K1H", "ATT", (), "launch", "dev", "launch", "q / k / v / g -> the next launch's attention (stream order, plain loads)"),
    _E("attn_parts", "ATT", "MRG", ("attn_pflag",), "flag", "dev", "level", "partial records + flags (full / general builds; sliding: tagged records, raw site attention.tagged_recs)"),
    _E("og", "MRG", "OG", ("k2_og", "k2_oflag"), "pair", "dev", "level", "og as tagged pairs (OG_TAG) + hint flags (MSPLIT 2)"),
    _E("o_round", "O", "BND2", ("attn",), "pair", "sys", "round", "R3: o partials to every rank, rank-ordered fp32 sum (O_SENT 0: tagged bf16 pairs)"),
    _E("x_norm", "BND2", "BND2", ("k2_ss",), "pair", "dev", "level", "boundary parts' sums of squares -> the stream update / x"),
    _E("res_k3", "BND2", "K3", ("k2_resflag",), "flag", "dev", "level", "the stream update done -> K3 (its residual read)"),
    _E("pool_parts", "PRED", "PRED", ("k2_pool",), "pair", "dev", "level", "pooler K-part partials -> the pred task"),
    _E("pred_round", "PRED", "ROUTE", ("lgx", "poolr"), "pair", "sys", "round", "R4: router logit parts (lgx) and pooled slices (poolr) to every rank (PSHARD 1)"),
    _E("route_k3", "ROUTE", "K3", ("k2_idx", "k2_rflag"), "pair", "dev", "level", "tagged picks + scores (K3's plan polls k2_idx; k2_rflag written, not polled in the served build)"),
    _E("xin_k3", "ROUTE", "K3", ("k2_xinflag",), "flag", "dev", "level", "xn: the expert input (MX blocks, k2_xinq) + its flag"),
    _E("join", "K3", "K3", ("k3_mid",), "pair", "dev", "level", "ug items' mids -> dn items (MIDK poll first)"),
    _E("dn_fin", "K3", "FIN", ("k3_y", "k3_ss"), "pair", "dev", "level", "dn rows y + their sums of squares -> the fin task (the post-expert norm needs the whole row)"),
    _E("fin_round", "FIN", "FIN", ("ffn_s",), "sent", "sys", "round", "R7: fin partials as sentinel words to every rank, rank-ordered sum (K3_SENT bit 0)"),
    _E("fin_unp", "FIN", "UNP", ("k3_fflag",), "flag", "dev", "level", "fin summed -> unpool (fin flags)"),
    _E("unp_round", "UNP", "BND3", ("unp_s",), "sent", "sys", "round", "R8: unpooled rows as sentinel words to every rank (K3_SENT bit 1)"),
    # ---- the draft (ddraft, dfc)
    _E("d_parts", "DPRE", "DPRE", ("dp_apart", "dp_cpart", "dp_ss"), "pair", "dev", "level", "D-pre partials (qkv / coef parts, sums of squares)"),
    _E("d_coef", "DPRE", "DPOST", ("dpc",), "pair", "sys", "round", "coefficient shard pushes (COEF_SHARD_NPES)"),
    _E("d_heads", "DPRE", "DATT", ("dl_hflag",), "flag", "dev", "level", "every CTA's head flag -> the attention tasks and merges (all-CTA fan-in)"),
    _E("d_attn_parts", "DATT", "DMRG", ("attn_pflag", "attn_l2flag"), "flag", "dev", "level", "partial records -> merge level 1 -> level 2"),
    _E("d_obox", "DMRG", "DPOST", ("dl_obox",), "pair", "dev", "level", "merged o rows -> the o GEMV"),
    _E("d_tpsum", "DPOST", "DMLP", ("do", "dm"), "pair", "sys", "round", "the layer's two TP sums (o, down): partials to every rank"),
    _E("d_aflag", "DPOST", "DMLP", ("dl_aflag",), "flag", "dev", "level", "attn_out flags (a K part's RGS)"),
    _E("d_mlp_parts", "DMLP", "DMLP", ("dm_cpart", "dm_gpart", "dm_ss", "dm_act"), "pair", "dev", "level", "D-MLP partials, sums of squares, act rows"),
    _E("d_mcoef", "DMLP", "DMLP", ("dmc",), "pair", "sys", "round", "D-MLP coefficient shard pushes"),
    _E("d_x", "DMLP", "DPRE", ("dl_xflag",), "flag", "dev", "level", "out flags under the next layer's tag (all-CTA fan-in)"),
    _E("dfc_parts", "DFC", "DFC", ("dfc_part", "dfc_ss"), "pair", "dev", "level", "D-FC GEMV parts + sums of squares"),
    _E("dfc_ag", "DFC", "DPRE", ("dfc_out",), "pair", "sys", "round", "D-FC rows to every rank (all-gather)"),
]  # fmt: skip
# hand-offs whose loads / stores bypass the Mailbox (no SITE_HOOK call): checked to exist in the source instead
RAW_SITES = {"attn_parts": "stages/attention.py:tagged_recs"}


def edges_by_region() -> dict:
    out = {}
    for e in EDGES:
        for r in e.regions:
            out.setdefault(r, []).append(e)
    return out


# ---------------------------------------------------------------- the site recorder (``common.sync.SITE_HOOK``)
_HERE = os.path.dirname(os.path.abspath(__file__))
_SKIP = ("/common/sync.py", "/gfx1250/device.py", "/gfx1250/taskgraph.py")


class SiteRecorder:
    """Collects (build, op, space, region, method, site) at trace time; ``site`` = the first caller frame in the model's
    gfx1250 code outside the sync helpers (file:function)."""

    def __init__(self):
        self.build = "?"
        self.seen = collections.Counter()

    def __call__(self, op, addrs, what):
        f = sys._getframe(2)
        site = "?"
        while f is not None:
            fn = f.f_code.co_filename
            if _HERE in fn and not fn.endswith(_SKIP):
                site = f"{os.path.relpath(fn, _HERE)}:{f.f_code.co_name}"
                break
            f = f.f_back
        for a in addrs:
            self.seen[(self.build, op, a.space.value, a.region, what, site)] += 1

    def install(self):
        from sgl_amd_mono.common import sync

        sync.SITE_HOOK[0] = self
        return self

    def rows(self):
        return sorted(self.seen.items())

    def check(self) -> list:
        """Errors: a traced region no edge claims, an edge region never traced (by any recorded build), a traced region
        whose space disagrees with its edge's scope, a raw site missing from the source."""
        byr = edges_by_region()
        traced = {k[3]: k[2] for k in self.seen}
        errs = [f"UNKNOWN region {r} (no edge)" for r in sorted(set(traced) - set(byr))]
        errs += [f"UNTRACED region {r} of edge {e.eid}" for r, es in sorted(byr.items()) for e in es if r not in traced]
        want = {"dev": "scratch", "sys": "peer"}
        errs += [f"SCOPE region {r}: traced {sp}, edge {e.eid} {e.scope}" for r, sp in sorted(traced.items())
                 for e in byr.get(r, ()) if want[e.scope] != sp]  # fmt: skip
        for eid, site in RAW_SITES.items():
            fn, func = site.split(":")
            with open(os.path.join(_HERE, fn)) as f:
                if f"def {func}(" not in f.read():
                    errs.append(f"RAW site {site} of edge {eid} not in the source")
        return errs

# ---------------------------------------------------------------- hop ledger (KernelForge persistent_multigpu_hop_ledger)
# The layer chain as segments (a ROWS name each), with its kind and its floor: bytes / 16.5 TB/s, 2.0 us a relaxed
# XGMI push, ~1 us a device hop, compute at its 12-21 roofline share. In-kernel under load a cross-GPU hop costs
# 4.1-5.8 us and a device hop 1.3-3.4 whatever the size: price hop removal in those, not in bytes.
LEDGER = [
    # (segment row, kind, floor us, what the floor counts)
    ("row2_attn", "device x3 + compute", 2.0 + 3 * 1.0, "attention math ~2.0 + task -> merge -> og -> o: 3 device hops"),
    ("row3_o", "HBM + XGMI", 0.2 + 2.0, "W_o under attention (0.2 exposed) + one XGMI push (R3)"),
    ("row9a_x", "device", 1.0, "o rows in -> x: one device hop"),
    ("row4_route", "XGMI + device x2", 2.0 + 2 * 1.0, "pred push (R4) + logits -> route -> picks"),
    ("row6_exp", "HBM + device", 173.8 / 16.5 + 1.0, "busiest rank 173.8 MB [12-21 calb] / 16.5 TB/s + the ug -> dn join"),
    ("row7_fin", "device + XGMI", 1.0 + 2.0, "dn -> fin + the fin push (R7)"),
    ("row8_unp", "compute + XGMI", 8.4 / 16.5 + 2.0, "unpooler 1/8 (8.4 MB) + the unpool push (R8)"),
    ("row9b_bnd", "device + compute", 1.0 + 0.3, "rows in -> x stores"),
    ("k1_xwait", "device", 0.3, "x pairs mostly landed already"),
    ("next_entry", "HBM + device + launch", 0.3 + 1.0 + 0.8, "K1 GEMV exposed 0.29 + heads fan-in + launch boundary"),
]
