# SPDX-License-Identifier: Apache-2.0
"""The Muse Spark gfx1250 spec at TP 4 on CPU: the TP size a process builds for (``muse_spark.TP``, from
SGLANG_AMD_MONO_MUSE_TP at import), the TP sizes it admits, one rank's TP 4 shapes, a TP 4 / EP 4 layer accepted
and a TP 8 one refused. Each case runs in a fresh interpreter: the shapes are fixed when the package imports."""

import os
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _run(body: str, tp: str = "4") -> str:
    env = dict(os.environ)
    env.update(
        SGLANG_AMD_MONO_MUSE_TP=tp,
        SGLANG_AMD_MONO_ARCH="gfx1250",
        SGLANG_AMD_MONO_BLOCKS="256",
        PYTHONPATH=os.pathsep.join([ROOT, HERE, env.get("PYTHONPATH", "")]),
    )
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)], env=env, capture_output=True, text=True, timeout=600
    )
    assert out.returncode == 0, out.stderr[-4000:]
    return out.stdout


PRELUDE = """
import os, torch
from types import SimpleNamespace
from unittest import mock
from sgl_amd_mono.muse_spark import TP, spec, weights
import test_muse_spark_spec as base

def tp4_layer(**changes):
    E = weights.LOCAL_EXPERTS
    meta = lambda n: torch.empty(n, dtype=torch.uint8, device="meta")
    H, I = base.MOE_HIDDEN, base.INTER
    experts = base.MuseSpark1xMxfp4Experts(
        gfx1250_a8w4=(meta(E * 2 * I * H // 2), meta(E * H * I // 2), meta(E * 2 * I * H // 32), meta(E * H * I // 32),
                      torch.empty(256, dtype=torch.int32, device="meta")))
    want = {"self_attn.num_heads": weights.LOCAL_Q_HEADS, "self_attn.num_kv_heads": weights.LOCAL_KV_HEADS,
            "self_attn.qkv_proj.weight": base._meta(weights.QKVG_ROWS, base.HIDDEN),
            "self_attn.o_proj.weight": base._meta(base.HIDDEN, weights.Q_K),
            "mlp.tp_size": TP, "mlp.ep_size": TP, "mlp.num_local_experts": E}
    want.update(changes)
    return base._layer(experts=experts, **want)
"""


def test_tp4_shapes_and_admitted_sizes():
    out = _run(
        PRELUDE
        + """
assert TP == 4
assert spec.SPEC.devices["gfx1250"].tp_sizes == (4, 8)
assert spec.SPEC.requires.server_args["ep_size"] == frozenset({4, 8})
assert (weights.LOCAL_Q_HEADS, weights.LOCAL_KV_HEADS, weights.LOCAL_EXPERTS, weights.Q_K, weights.QKVG_ROWS) == (32, 4, 64, 2048, 4608)
from sgl_amd_mono.muse_spark.gfx1250 import config as k
assert (k.LOCAL_Q_HEADS, k.LOCAL_KV_HEADS, k.LOCAL_EXPERTS, k.QKVG_ROWS) == (32, 4, 64, 4608)
print("ok")
"""
    )
    assert out.strip().endswith("ok")


def test_a_tp4_layer_is_accepted_and_a_tp8_layer_refused():
    out = _run(
        PRELUDE
        + """
assert weights.layer_reasons(tp4_layer(), 3) == [], weights.layer_reasons(tp4_layer(), 3)
assert weights.layer_reasons(tp4_layer(sliding=False), 1) == []
why = weights.layer_reasons(tp4_layer(**{"self_attn.num_heads": 16, "self_attn.num_kv_heads": 2}), 3)
assert len(why) == 1 and "heads" in why[0], why
why = weights.layer_reasons(tp4_layer(**{"mlp.tp_size": 8, "mlp.ep_size": 8}), 3)
assert any("EP 4" in w for w in why), why
print("ok")
"""
    )
    assert out.strip().endswith("ok")


@pytest.mark.parametrize("tp", ["4", "8"])
def test_the_launcher_hands_its_tp_size_to_the_workers(tp):
    out = _run(
        PRELUDE
        + f"""
os.environ.pop(spec.TP_ENV, None)
cfg = SimpleNamespace(**(base.CFG.__dict__ | dict(tp_size={tp}, kv_cache_dtype="fp8_e4m3", page_size=16)))
with mock.patch.object(spec, "_has_flydsl", return_value=True):
    assert spec._config_disable_reasons(cfg, base.OMNI) == []
assert os.environ[spec.TP_ENV] == "{tp}"
os.environ[spec.TP_ENV] = "8" if "{tp}" == "4" else "4"
with mock.patch.object(spec, "_has_flydsl", return_value=True):
    why = spec._config_disable_reasons(cfg, base.OMNI)
assert len(why) == 1 and spec.TP_ENV in why[0], why
print("ok")
""",
        tp=tp,
    )
    assert out.strip().endswith("ok")
