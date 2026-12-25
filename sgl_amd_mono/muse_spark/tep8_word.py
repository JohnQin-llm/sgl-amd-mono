# SPDX-License-Identifier: Apache-2.0
"""The TEP8 served word (gfx1250, TP 8 / EP 8, c=1): the build and serving switches the np8 stack runs with, as the
defaults of a TP-8 gfx1250 process (``muse_spark/__init__.py`` sets each with ``os.environ.setdefault``, so an explicit
environment still wins). Same values as ``scripts/muse_spark_tp4/env/mono_tep8_monoa.env`` (the served ``mono_tep8.env`` + MONO-A's steps); a build compiled from this
word alone is the served build (the MONO-A CPU gate compiles one with no switch set and compares objects)."""

WORD = {
    "SGLANG_AMD_MONO_MUSE_COVER": "layer",
    "SGLANG_AMD_MONO_K3_WAVE": "2",
    "SGLANG_AMD_MONO_MUSE_OG_TAG": "1",
    "SGLANG_AMD_MONO_MUSE_MSPLIT": "2",
    "SGLANG_AMD_MONO_DRAFT_KERNELS": "1",
    "SGLANG_AMD_MONO_ATTN_PLAN": "0",
    "SGLANG_AMD_MONO_ATTN_LV": "276221330495",
    "SGLANG_AMD_MONO_K3_PFX": "2",
    "SGLANG_AMD_MONO_MUSE_AUX_FOLD": "1",
    "SGLANG_AMD_MONO_PEER_MEM": "fabric",
    "SGLANG_AMD_MONO_MUSE_K1_RV": "1",
    "SGLANG_AMD_MONO_K1_RES": "0",
    "SGLANG_AMD_MONO_K1_XDAF": "2",
    "SGLANG_AMD_MONO_MUSE_ROT": "0",
    "SGLANG_AMD_MONO_MUSE_NOVOPD": "1",
    "SGLANG_AMD_MONO_MUSE_MGAP": "1",
    "SGLANG_AMD_MONO_UNP_FULL": "0",
    "SGLANG_AMD_MONO_K3_YD": "0",
    "SGLANG_AMD_MONO_K1_HPF": "0",
    "SGLANG_AMD_MONO_K1_HGAP": "0",
    "SGLANG_AMD_MONO_K1_XGAP": "0",
    "SGLANG_AMD_MONO_K1_XPF": "0",
    "SGLANG_AMD_MONO_K1_HPIPE": "0",
    "SGLANG_AMD_MONO_K1_PACK": "0",
    "SGLANG_AMD_MONO_K1_DOM": "0",
    "SGLANG_AMD_MONO_K1_RS": "0",
    "SGLANG_AMD_MONO_K1_XA": "0",
    "SGLANG_AMD_MONO_K1_WL": "0",
    "SGLANG_AMD_MONO_K1_FPL": "0",
    "SGLANG_AMD_MONO_MUSE_K3_PLANREG": "1",
    "SGLANG_AMD_MONO_K3_DNPRE": "1",
    "SGLANG_AMD_MONO_K3_DNJ": "3",
    "SGLANG_AMD_MONO_K3_DIESLOT": "1",
    # S1a: bitwise switches never gated at np8
    "SGLANG_AMD_MONO_MUSE_O_SENT": "1",
    "SGLANG_AMD_MONO_MUSE_OG_HINT": "1",
    "SGLANG_AMD_MONO_MUSE_FEW_GAP": "2",
    "SGLANG_AMD_MONO_K1_HPFN": "1",
    # S2: X2 (R4 gone) + the route task's critical path
    "SGLANG_AMD_MONO_MUSE_PSHARD": "0",
    "SGLANG_AMD_MONO_MUSE_K2_RLOCAL": "32",
    "SGLANG_AMD_MONO_MUSE_K2_BFREE": "0",
    "SGLANG_AMD_MONO_MUSE_K2_RT": "6",
    # t5j (TP8L JOIN; BND_LATE needs K3_SENT bit 2, i.e. UNP_FULL 0)
    "SGLANG_AMD_MONO_K3_BNDJ": "3",
    "SGLANG_AMD_MONO_K3_FIN_LATE": "1",
    "SGLANG_AMD_MONO_K3_BND_LATE": "1",
}


def apply_word(environ) -> list:
    """Set every unset switch of the word in ``environ``; return the ones the environment overrides (name, word value,
    environment value)."""
    over = []
    for k, v in WORD.items():
        have = environ.setdefault(k, v)
        if have != v:
            over.append((k, v, have))
    return over
