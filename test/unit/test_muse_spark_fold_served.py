# SPDX-License-Identifier: Apache-2.0
"""The fold's served wiring (CPU, no weights): SGLANG_AMD_MONO_MUSE_FOLD picks the fold builds (the split kinds it
names, 2 .. 16 rows, no bf16-expert or aux build) with the pooler whole (no pshard / bfree); off, no build changes;
at load the fold weights of the covered MXFP4 layers of those kinds are composed and their router sync registered on
SGLang's post-placement hook; the setups the fold builds do not cover are refused."""

import types

import msgspec
import pytest
import torch

from sgl_amd_mono.muse_spark.gfx1250 import layer as LY
from sgl_amd_mono.muse_spark.gfx1250 import runner as R
from sgl_amd_mono.muse_spark.gfx1250.stages import ffn as F
from sgl_amd_mono.muse_spark.gfx1250.stages import post_attn as P

HOOK = "sglang.srt.rocm_muse_spark.expert_placement"


def _stub(**kw):
    r = object.__new__(R.MuseMonoRunner)
    r.__dict__.update(
        dict(npes=4, rank=1, fault_site=0, fault_after=0, fp8_dense=False, tpx=False, kv_rows=0, swa_rows=0,
             kv5d=False, buddy_w=None, pshard=True, loop_verify=False, _layer={}, fold_kinds=frozenset(),
             fold_w=[], fold_sync=None, covered=frozenset(), views=[], modules=[])  # fmt: skip
    )
    r.__dict__.update(kw)
    return r


def _keys(r, monkeypatch, shapes):
    got = []
    monkeypatch.setattr(LY, "build_layer", lambda key: got.append(key) or key)
    monkeypatch.setattr(R, "no_capture", lambda what: None)
    for rows, kind, bf16_exp, aux_ld in shapes:
        r.layer_kernel(rows, 8, True, kind, bf16_exp=bf16_exp, aux_ld=aux_ld)
    return got


SHAPES = [(8, "sliding", False, 0), (16, "sliding", False, 0), (8, "full", False, 0), (8, "sliding", True, 0),
          (8, "sliding", False, 4 * P.HIDDEN), (32, "", False, 0)]  # fmt: skip


def test_fold_off_builds_unchanged(monkeypatch):
    off = _keys(_stub(), monkeypatch, SHAPES)
    assert not any(k.fold for k in off)
    assert [k.pshard for k in off] == [True, True, True, True, True, False]  # (pshard at 16 rows or fewer)


@pytest.mark.skipif(not P.fold_ok(8, 4), reason="the fold builds are TP4's (SGLANG_AMD_MONO_MUSE_TP=4)")
def test_fold_builds(monkeypatch):
    off = _keys(_stub(), monkeypatch, SHAPES)
    on = _keys(_stub(fold_kinds=frozenset({"sliding"})), monkeypatch, SHAPES)
    assert [k.fold for k in on] == [True, True, False, False, False, False]
    for a, b in zip(off, on):
        if b.fold:  # the fold build: the pooler whole (no row shard, no boundary-free split), else the same key
            assert (b.pshard, b.bfree) == (False, False)
            a = msgspec.structs.replace(a, pshard=False, bfree=False, fold=True)
        assert a == b


class _View(types.SimpleNamespace):
    pass


def _model(n_layers):
    views, modules = [], []
    for i in range(n_layers):
        router = torch.nn.Parameter(torch.randn(P.HIDDEN, P.EXPERTS) / 64, requires_grad=False)
        views.append(_View(kind="bf16" if i == 0 else "mxfp4", is_swa=i % 2 == 1, w_router=router.data,
                           w_o=torch.randn(P.HIDDEN, P.Q_K).to(torch.bfloat16), w_pool=None,
                           pre_w=torch.ones(P.HIDDEN, dtype=torch.bfloat16), beta=torch.full((P.HIDDEN,), 0.5)))  # fmt: skip
        modules.append(types.SimpleNamespace(mlp=types.SimpleNamespace(router=types.SimpleNamespace(weight=router))))
    return views, modules


def test_fold_load_and_hook(monkeypatch):
    hooks = []
    monkeypatch.setitem(__import__("sys").modules, HOOK, types.SimpleNamespace(register_post_placement=hooks.append))
    monkeypatch.setattr(F, "FOLD_SYM", True)
    composed = []

    def fake_weights(w_o, w_pool, w_router, pre_w, beta, rank, npes):
        composed.append(w_router.data_ptr())
        return torch.zeros(P.FOLD_BYTES, dtype=torch.uint8)

    monkeypatch.setattr(P, "fold_weights", fake_weights)
    views, modules = _model(5)  # 0 bf16, 1 / 3 sliding, 2 / 4 full; layer 3 not covered
    r = _stub(fold_kinds=frozenset({"sliding"}), views=views, modules=modules, covered=frozenset({0, 1, 2, 4}),
              fold_w=[None] * 5)  # fmt: skip
    r._build_fold()
    assert [w is not None for w in r.fold_w] == [False, True, False, False, False]
    assert composed == [views[1].w_router.data_ptr()]
    assert sorted(r.fold_sync.layers) == [1] and r.fold_sync.layers[1][0] is modules[1].mlp.router.weight
    assert hooks == [r.fold_sync] and hooks[0].refreshes == ("muse_fold",)
    # SGLang's renumbering of layer 1, then its callback: layer 1's router part recomposed
    src = torch.randperm(P.EXPERTS).tolist()
    router = modules[1].mlp.router.weight
    with torch.no_grad():
        router.copy_(router[:, torch.tensor(src)])
    assert hooks[0](modules[1].mlp, src) == [1]


@pytest.mark.skipif(not P.fold_ok(8, 4), reason="the fold builds are TP4's (SGLANG_AMD_MONO_MUSE_TP=4)")
def test_fold_with_aux_fold(monkeypatch):
    """SGLANG_AMD_MONO_MUSE_AUX_FOLD (the served DFLASH env) composes with the fold: not refused at load, and an aux
    build (a capture layer's verify launch) is never a fold build, so its ``arg_pad`` stays the aux slot."""
    monkeypatch.setitem(__import__("sys").modules, HOOK, types.SimpleNamespace(register_post_placement=lambda fn: None))
    monkeypatch.setattr(F, "FOLD_SYM", True)
    monkeypatch.setattr(R, "AUX_FOLD", True)
    r = _stub(fold_kinds=frozenset({"sliding"}))
    r._build_fold()
    assert r._fold_build(8, "sliding", False, 0) and not r._fold_build(8, "sliding", False, 4 * P.HIDDEN)


@pytest.mark.parametrize(
    "kw, sym, hook, why",
    [
        ({"npes": 8}, True, True, "TP 8"),
        ({"loop_verify": True}, True, True, "LOOP_VERIFY"),
        ({"fp8_dense": True}, True, True, "FP8 pooler"),
        ({}, False, True, "FOLD_SYM"),
        ({}, True, False, "register_post_placement"),
    ],
)
def test_fold_refusals(monkeypatch, kw, sym, hook, why):
    mod = types.SimpleNamespace(register_post_placement=lambda fn: None) if hook else types.SimpleNamespace()
    monkeypatch.setitem(__import__("sys").modules, HOOK, mod)
    monkeypatch.setattr(F, "FOLD_SYM", sym)
    r = _stub(fold_kinds=frozenset({"sliding"}), **kw)
    with pytest.raises(RuntimeError, match=why):
        r._build_fold()


def test_fold_regions_after_guard_flags(monkeypatch):
    """FOLD_SYM's regions follow the guard flags, so a fold server's non-fold builds keep T3's region offsets and
    guard flag offset (a build constant: the same ISA), and the peer buffer covers the flags and the fold regions."""
    from sgl_amd_mono.common.guard import FLAG_BYTES

    monkeypatch.setattr(F, "FOLD_SYM", False)
    t3, t3_flags = F.k3_sym_layout(4), P.sym_bytes(4)
    assert t3_flags == max(o + n for o, n in t3.values()) and F.k3_sym_bytes(4) == t3_flags + FLAG_BYTES
    monkeypatch.setattr(F, "FOLD_SYM", True)
    lay = F.k3_sym_layout(4)
    assert lay == P.sym_layout(4) and P.sym_bytes(4) == t3_flags
    assert {k: v for k, v in lay.items() if k not in ("k2p_s", "k2s_s")} == t3
    spans = sorted([(t3_flags, t3_flags + FLAG_BYTES)] + [(o, o + n) for o, n in lay.values()])
    assert all(a1 <= b0 for (_, a1), (b0, _) in zip(spans, spans[1:]))
    assert F.k3_sym_bytes(4) == spans[-1][1] == lay["k2s_s"][0] + lay["k2s_s"][1]
