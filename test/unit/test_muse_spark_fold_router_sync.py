# SPDX-License-Identifier: Apache-2.0
"""The fold's router part follows SGLang's in-place expert renumbering (CPU): after ``_renumber_router``'s
``router.copy_(router[:, perm])`` on the module's Parameter (fp32 [HIDDEN, EXPERTS], ``torch.mm(x, weight)``),
``FoldRouterSync.on_placement(moe, src)`` recomposes A_r and W_r[K_r]^T in place, equal to a fresh compose from the
live router, and leaves C_r untouched."""

import types

import torch

from sgl_amd_mono.muse_spark.gfx1250.stages import post_attn as P


def _renumber_router(moe, src):
    """``expert_placement._renumber_router``'s router and bias lines, verbatim."""
    perm = torch.tensor(src, device=moe.expert_bias.device)
    router = moe.router.weight
    with torch.no_grad():
        router.copy_(router[:, perm] if router.shape[1] == perm.numel() else router[perm])
        moe.expert_bias.copy_(moe.expert_bias[perm])


def test_fold_router_sync_follows_renumbering():
    g = torch.Generator().manual_seed(3)
    H, QK, NE, rank = P.HIDDEN, P.Q_K, P.EXPERTS, 1
    w_o = (torch.randn(H, QK, generator=g) / QK**0.5).to(torch.bfloat16)
    pre_w = (1 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16)
    beta = 0.5 + 0.1 * torch.randn(H, generator=g)
    router = torch.nn.Parameter(torch.randn(H, NE, generator=g) / H**0.5, requires_grad=False)
    moe = types.SimpleNamespace(router=types.SimpleNamespace(weight=router), expert_bias=torch.randn(NE, generator=g))
    d = torch.float64
    w = (pre_w.to(d) * beta.to(d))[:, None] * w_o.to(d)
    out = torch.zeros(P.FOLD_BYTES, dtype=torch.uint8)
    out[: P.FOLD_C_BYTES] = 7  # a C_r stand-in: the sync must not touch it
    P.fold_router_part(out, w, router.detach(), rank)
    a_old = out[P.FOLD_C_BYTES :].view(torch.float32).view(2, NE, QK).clone()

    sync = P.FoldRouterSync(rank)
    sync.track(5, router, out, w_o, pre_w, beta)
    assert sync.sync() == []  # nothing changed: nothing recomposed

    src = torch.randperm(NE, generator=g).tolist()
    _renumber_router(moe, src)
    assert sync.on_placement(moe, src) == [5]  # the post-placement callback, as SGLang calls it
    assert sync.checks == [(5, True, True)]  # changed, and equal to a fresh compose (the served gate's log line)
    fresh = torch.zeros_like(out)
    P.fold_router_part(fresh, w, router.detach(), rank)
    assert torch.equal(out[P.FOLD_C_BYTES :], fresh[P.FOLD_C_BYTES :])
    assert bool((out[: P.FOLD_C_BYTES] == 7).all())
    a_new = out[P.FOLD_C_BYTES :].view(torch.float32).view(2, NE, QK)
    perm = torch.tensor(src)
    assert torch.equal(a_new[1], a_old[1][perm])  # the K slice is a plain copy: exactly the old rows renumbered
    assert torch.allclose(a_new[0], a_old[0][perm], rtol=0, atol=1e-6)  # the composite: the same rows (BLAS order aside)
    assert not torch.equal(a_new[0], a_old[0])  # and not the stale ones
    assert sync.sync() == []  # in step again
