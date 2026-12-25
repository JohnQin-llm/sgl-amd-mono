# SPDX-License-Identifier: Apache-2.0
"""The gfx1250 XNACK codegen recipe (CPU): SGLANG_AMD_MONO_NO_XCNT alone picks the XNACK-off codegen, a process that
asks for it where a fault could be replayed fails instead of building the safe codegen under its name, the codegen
variable is never set apart from it, and an XNACK-off build's cache key says so."""

import pytest

from sgl_amd_mono.common import arch
from sgl_amd_mono.common import plan


@pytest.mark.parametrize(
    "gfx1250, no_xcnt, noretry, env, bad",
    [
        (True, True, "1", {}, []),
        (True, True, "1", {"LLVM_GFX1250_ANY_XNACK_CODEGEN": "0", "HSA_XNACK": "0"}, []),
        (True, True, "0", {}, ["noretry"]),
        (True, True, "unreadable (x)", {}, ["noretry"]),
        (True, True, "1", {"HSA_XNACK": "1"}, ["HSA_XNACK"]),
        (True, True, "1", {"LLVM_GFX1250_ANY_XNACK_CODEGEN": "1"}, ["LLVM_GFX1250_ANY_XNACK_CODEGEN=1"]),
        (True, True, "0", {"HSA_XNACK": "1"}, ["noretry", "HSA_XNACK"]),
        (True, False, "0", {}, []),
        (True, False, "0", {"LLVM_GFX1250_ANY_XNACK_CODEGEN": "0"}, ["without SGLANG_AMD_MONO_NO_XCNT"]),
        (False, False, "", {"LLVM_GFX1250_ANY_XNACK_CODEGEN": "0"}, []),
    ],
)
def test_xnack_recipe_errors(gfx1250, no_xcnt, noretry, env, bad):
    why = arch.xnack_recipe_errors(gfx1250, no_xcnt, noretry, env)
    assert len(why) == len(bad) and all(b in w for b, w in zip(bad, why)), why


def test_key_names_the_xnack_off_codegen(monkeypatch):
    key = {"rows": 8, "kind": "sliding"}
    monkeypatch.setattr(plan, "NO_XCNT", False)
    safe = plan.key_tuple(key, "src")
    assert safe == (("rows", 8), ("kind", "sliding"), ("sources", "src"))
    monkeypatch.setattr(plan, "NO_XCNT", True)
    assert plan.key_tuple(key, "src") == (*safe, ("xnack_codegen", "off"))
