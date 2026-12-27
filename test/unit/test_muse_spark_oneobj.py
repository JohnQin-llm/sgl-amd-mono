# SPDX-License-Identifier: Apache-2.0
"""SGLANG_AMD_MONO_MUSE_ONEOBJ's build set (CPU, no weights): with AUX_FOLD, ``set_aux`` compiles the aux build of
every MXFP4 layer's (next_k1, kind), not only the capture layers'; bf16-expert layers and fold setups keep theirs."""

import types

import pytest

from sgl_amd_mono.muse_spark.gfx1250 import runner as R

FULL = {1, 5, 9}  # (layer i is full: 1, 5, 9, ... as the model's layer_types)


def _stub(kinds, fold_kinds=frozenset()):
    r = object.__new__(R.MuseMonoRunner)
    r.__dict__.update(
        dict(npes=8, rank=0, use_kernels=True, use_layer=True, aux_ld=0, fold_kinds=fold_kinds,
             views=[types.SimpleNamespace(kind=k) for k in kinds])  # fmt: skip
    )
    r._runs = lambda i: True
    r.merged = lambda i, rows, q_len: True
    r._next_k1 = lambda i: i + 1 < len(kinds)
    r._kind = lambda i, rows, q_len: "full" if i in FULL else "sliding"
    return r


def _built(monkeypatch, oneobj, **kw):
    kinds = ["bf16"] + ["mxfp4"] * 10 + ["bf16"]
    r = _stub(kinds, **kw)
    got = []
    monkeypatch.setattr(R, "AUX_FOLD", True)
    monkeypatch.setattr(R, "ONEOBJ", oneobj)
    monkeypatch.setattr(R, "compile_only", lambda k: None)
    r.layer_kernel = lambda rows, q_len, nk, kind, bf16_exp=False, aux_ld=0: got.append((nk, kind, bf16_exp, aux_ld))
    r.set_aux([6], [8], 8)  # one capture layer, sliding
    return set(got), r.aux_ld


@pytest.mark.parametrize("oneobj", [False, True])
def test_oneobj_builds(monkeypatch, oneobj):
    got, ald = _built(monkeypatch, oneobj)
    assert ald == R.HIDDEN
    want = {(True, "sliding", False, ald)} | ({(True, "full", False, ald)} if oneobj else set())
    assert got == want  # (never a bf16-expert aux build)


def test_oneobj_not_with_fold(monkeypatch):
    got, ald = _built(monkeypatch, True, fold_kinds=frozenset({"sliding"}))
    assert got == {(True, "sliding", False, ald)}
