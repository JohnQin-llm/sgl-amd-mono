# SPDX-License-Identifier: Apache-2.0
"""Muse Spark monokernels (RFC #43949): the spec and its SGLang glue in ``spec``,
the per-layer checks in ``weights``, and the gfx950 kernels and host runner in
``gfx950``.

Stage 0: the plugin takes every routed step (the TEP8 verify steps of 8, 16, 32
and 64 rows) and runs SGLang's own ROCm decoder layers inside its forward, so the
routing, the rank agreement, the graph coverage and the DFlash aux capture are
exercised with outputs identical to the normal path before a kernel exists.
"""

import os

# Muse Spark's text config the kernels build in (config.json, text_config)
HF_CONFIG = dict(
    hidden_size=8192,
    num_hidden_layers=62,
    num_attention_heads=128,
    num_key_value_heads=16,
    head_dim=64,
    num_local_experts=256,
    num_experts_per_tok=8,
    num_shared_experts=0,
    moe_hidden_size=4096,
    moe_intermediate_size=4096,
    routed_scaling_factor=1.0,
    output_multiplier=0.17677669529663687,
    rms_norm_eps=1e-5,
    post_norm_eps=1e-8,
    residual_gate_temperature=0.3,
    qk_scale_factor=5.4730064863875,
    sliding_window=2048,
)
# attention TP and expert EP (SGLANG_AMD_MONO_MUSE_TP, default 8; the launcher sets it from the server's tp_size)
TP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_TP", "8"))


def _gfx1250() -> bool:
    """``common.arch``'s target test without importing it (its import sizes the grid, which needs a device or
    SGLANG_AMD_MONO_BLOCKS): the override variables first, else the current device."""
    for var in ("SGLANG_AMD_MONO_ARCH", "FLYDSL_COMPILE_ARCH", "FLYDSL_GPU_ARCH"):
        v = os.environ.get(var)
        if v:
            return v.split(":")[0].startswith("gfx125")
    try:
        import torch

        if torch.cuda.is_available() and torch.version.hip:
            return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.startswith("gfx125")
    except Exception:  # noqa: BLE001  (no torch, no device: not gfx1250)
        pass
    return False


WORD_OVERRIDES: list = []
if TP == 8 and _gfx1250():
    # TEP8 on gfx1250: the served word is the default of every switch it names (``tep8_word``); before any module of
    # the model reads them. An explicit environment still wins.
    from sgl_amd_mono.muse_spark.tep8_word import apply_word

    WORD_OVERRIDES = apply_word(os.environ)
# every wait on another CTA or rank (the guard's deadline, written by the host): at most 5 s, whatever SGLang's
# watchdog allows (its default gives min(60, watchdog / 2)); a cross-node stall then stops every rank within 5 s
WAIT_DEADLINE_MAX_S = 5.0
DRAFT_TOKENS = 8  # DFlash2 verifies 8 rows a request; the widths are its multiples
