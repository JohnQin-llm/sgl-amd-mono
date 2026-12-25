# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the TEP8 task graph (``muse_spark/gfx1250/taskgraph.py``), the served word (``tep8_word``) and the
expert layout references (``gfx1250/expert_layout.py``). No GPU, no FlyDSL, no aiter."""

import os

import pytest

torch = pytest.importorskip("torch")

from sgl_amd_mono.muse_spark import tep8_word  # noqa: E402
from sgl_amd_mono.muse_spark.gfx1250 import expert_layout as EL  # noqa: E402
from sgl_amd_mono.muse_spark.gfx1250 import taskgraph as TG  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def test_edges_name_tasks_and_unique_regions():
    seen = {}
    for e in TG.EDGES:
        assert e.producer in TG.TASK and e.consumer in TG.TASK, e
        assert e.protocol in ("pair", "sent", "flag", "launch"), e
        assert e.scope in ("dev", "sys") and e.kind in ("level", "round", "launch"), e
        assert (e.kind == "round") == (e.scope == "sys"), e
        for r in e.regions:
            seen.setdefault(r, []).append(e.eid)
    # a region belongs to one edge, except the attention partial flags shared by the target and the draft builds
    multi = {r: es for r, es in seen.items() if len(es) > 1}
    assert multi == {"attn_pflag": ["attn_parts", "d_attn_parts"]}, multi


def test_rows_and_rounds_resolve():
    for name, a, b in TG.ROWS + TG.ROUNDS + TG.SKEW_ROUNDS:
        for ev in (a, b):
            nxt, part, idx, agg = TG.event(ev)
            assert part in ("attn", "k2", "k3", "k1") and 0 <= idx < 96 and agg in ("max", "min"), (name, ev)
    assert [n for n, _, _ in TG.SKEW_ROUNDS] == ["R3", "R4", "R7", "R8"]


def test_raw_sites_exist():
    rec = TG.SiteRecorder()
    errs = [e for e in rec.check() if e.startswith("RAW")]
    assert not errs, errs


def test_word_matches_served_env():
    path = os.path.join(ROOT, "scripts", "muse_spark_tp4", "env", "mono_tep8_monoa.env")
    env = {}
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                k, v = ln.split("=", 1)
                env[k] = v
    env.pop("SGLANG_AMD_MONO_MUSE_TP")
    assert env == tep8_word.WORD
    e = {"SGLANG_AMD_MONO_K3_PFX": "1"}
    over = tep8_word.apply_word(e)
    assert over == [("SGLANG_AMD_MONO_K3_PFX", "2", "1")] and e["SGLANG_AMD_MONO_K3_DNJ"] == "3"


def test_expert_layout_references_are_permutations():
    w = EL._known((2, 64, 64))
    s = EL._known((2, 64, 4))
    for f, x in ((EL.ref_w13, w), (EL.ref_w2, w), (lambda t: EL.ref_n32k4(t, True), s), (lambda t: EL.ref_n32k4(t, False), s)):
        y = f(x)
        assert y.numel() == x.numel()
        assert torch.equal(torch.sort(y.reshape(-1)).values, torch.sort(x.reshape(-1)).values)
    # GUGU interleave: row 1 of the w13 input before the tile shuffle is the first up row
    g = EL.ref_gugu(w)
    assert torch.equal(g[:, 1], w[:, 32]) and torch.equal(g[:, 2], w[:, 1])
