# SPDX-License-Identifier: Apache-2.0
"""Check mode (``SGLANG_AMD_MONO_CHECK=1``, graphs off) of the DFlash2 draft against float64: each layer's attention
half (D-pre, D-attn, D-post) and MLP half (D-MLP) and SGLang's halves on the same inputs, both graded by
``ref64.judge`` against ``ref64.draft_attn64`` / ``draft_mlp64`` (every rank computes its partial, the partials summed
in float64 over the TP group; rank 0 logs). ``SGLANG_AMD_MONO_CHECK_DRAFT64=0`` turns it off; a stock error above
``SUSPECT`` (both sides far from the reference) is logged as a reference mismatch, not a pass."""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

from sgl_amd_mono.muse_spark import ref64

logger = logging.getLogger(__name__)

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel", '"tp_group"'),
    "srt/models/dflash.py": (
        "self_attn",
        "attention_conv",
        "mlp_conv",
        "block_size",
        "input_layernorm",
        "post_attention_layernorm",
        "q_norm",
        "head_dim",
        "rotary_emb",
    ),
    "srt/layers/layernorm.py": ("variance_epsilon",),
    "srt/layers/radix_attention.py": ("layer_id", "scaling"),
    "srt/layers/attention/triton_backend.py": ("token_to_kv_pool", "req_to_token_pool"),
    "srt/mem_cache/memory_pool.py": ("get_kv_buffer", "req_to_token"),
    "srt/model_executor/forward_batch_info.py": ("req_pool_indices", "seq_lens"),
}

ON = os.environ.get("SGLANG_AMD_MONO_CHECK_DRAFT64", "1") == "1"
SUSPECT = 3e-2  # stock relL2 above this: the reference does not model the layer (a pass would mean nothing)
# SGLANG_AMD_MONO_CHECK_DRAFT64_DUMP=<dir>: rank 0 saves (CPU, torch.save) the inputs and the kernel / stock / float64
# outputs of MLP halves whose out verdict FAILs, at most SGLANG_AMD_MONO_CHECK_DRAFT64_DUMP_N (2) a layer (~0.5 MB each)
DUMP = os.environ.get("SGLANG_AMD_MONO_CHECK_DRAFT64_DUMP", "")
DUMP_N = int(os.environ.get("SGLANG_AMD_MONO_CHECK_DRAFT64_DUMP_N", "2"))
_counts = {"pass": 0, "fail": 0, "suspect": 0}
_dumps: dict = {}


def _group():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_group.device_group


def _all_reduce(t: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(t, group=_group())
    return t


def _rank0() -> bool:
    return not dist.is_initialized() or dist.get_rank(_group()) == 0


def _grade(i: int, half: str, got, stock, ref) -> bool:
    """Grade the half's out and residual; whether the out verdict passed."""
    out_ok = True
    for name, g, s, r in (("out", got[0], stock[0], ref[0]), ("residual", got[1], stock[1], ref[1])):
        v = ref64.judge(f"draft64 layer {i} {half} {name}", g, r, stock=s, floor=ref64.bf16_floor(r), log=None)
        suspect = v.stock is not None and v.stock["rel"] > SUSPECT
        _counts["suspect" if suspect else ("pass" if v.ok else "fail")] += 1
        if name == "out":
            out_ok = bool(v.ok)
        if _rank0():
            logger.info("monokernel check: %s%s", v, " [REF SUSPECT: stock far from float64]" if suspect else "")
    return out_ok


def _dump(i: int, half: str, inputs: dict, got, stock, ref) -> None:
    """Rank 0: one failing half's tensors to ``DUMP`` (CPU copies), at most ``DUMP_N`` a layer and half."""
    if not DUMP or not _rank0() or _dumps.get((i, half), 0) >= DUMP_N:
        return
    k = _dumps[(i, half)] = _dumps.get((i, half), 0) + 1
    os.makedirs(DUMP, exist_ok=True)
    cpu = lambda t: t.detach().to("cpu", copy=True)  # noqa: E731
    path = os.path.join(DUMP, f"draft64_L{i}_{half}_{k}.pt")
    torch.save(
        {
            "layer": i, "half": half, "rows": int(got[0].shape[0]), "rank": 0,
            **{n: cpu(t) for n, t in inputs.items()},
            "got_out": cpu(got[0]), "got_residual": cpu(got[1]), "stock_out": cpu(stock[0]),
            "stock_residual": cpu(stock[1]), "ref_out": cpu(ref[0]), "ref_residual": cpu(ref[1]),
        },
        path,
    )  # fmt: skip
    logger.info("monokernel check: draft64 dump %s", path)


def attn(runner, i: int, layer, h_in, r_in, first: bool, positions, forward_batch, got, stock) -> None:
    """Layer ``i``'s attention half: ``got`` = (attn_out, residual) of the launches, ``stock`` = SGLang's on copies of
    the same inputs. Reads the prefix K / V from the draft's cache (the block's own keys exact)."""
    if not ON:
        return
    rows = got[0].shape[0]
    backend = runner._backend()
    a = layer.self_attn
    k_cache, v_cache = backend.token_to_kv_pool.get_kv_buffer(a.attn.layer_id)
    ref = ref64.draft_attn64(
        h_in[:rows], None if first else r_in[:rows], first, runner.aviews[i], positions[:rows], k_cache, v_cache,
        backend.req_to_token_pool.req_to_token, forward_batch.req_pool_indices, forward_batch.seq_lens,
        block=int(layer.attention_conv.block_size), scale=float(a.attn.scaling),
        eps=float(layer.input_layernorm.variance_epsilon), qk_eps=float(a.q_norm.variance_epsilon),
        head_dim=int(a.head_dim), neox=bool(getattr(a.rotary_emb, "is_neox_style", True)), all_reduce=_all_reduce,
    )  # fmt: skip
    _grade(i, "attn", got, stock, ref)


def mlp(runner, i: int, layer, attn_out, residual, got, stock) -> None:
    """Layer ``i``'s MLP half: ``got`` = (out, residual) of D-MLP, ``stock`` = SGLang's on copies of the same inputs."""
    if not ON:
        return
    rows = got[0].shape[0]
    ref = ref64.draft_mlp64(
        attn_out[:rows], residual[:rows], runner.views[i], block=int(layer.mlp_conv.block_size),
        eps=float(layer.post_attention_layernorm.variance_epsilon), all_reduce=_all_reduce,
    )  # fmt: skip
    if not _grade(i, "mlp", got, stock, ref):
        _dump(i, "mlp", {"attn_out": attn_out[:rows], "residual": residual[:rows]}, got, stock, ref)


def end_step() -> None:
    """After a checked draft step: the running tally (rank 0)."""
    if ON and _rank0():
        logger.info("monokernel check: draft64 tally %s", dict(_counts))
