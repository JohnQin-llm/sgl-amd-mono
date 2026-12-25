# SPDX-License-Identifier: Apache-2.0
"""The MXFP4 expert layout K3 reads in place, written out here, and the load-time refusal when SGLang's experts are
in another one (host-side, CPU tensors; nothing here is a kernel).

SGLang's quark MXFP4 MoE shuffles the experts once at load with aiter's ``moe_shuffle_weight`` /
``moe_shuffle_scale``; K3 reads those bytes in place, so its addressing is the layout below (aiter's gfx1250 path as
of the served image): w13 GGUU rows interleaved to GUGU, then the 16 x 32-byte tile shuffle of packed FP4 bytes; w2
the same tile shuffle; scales n32k4 (GUGU-interleaved for w13). A newer aiter / ATOM that re-lays the experts
(e.g. IOD-local) with the same shapes and dtypes would make K3 read wrong bytes silently. ``layout_reasons`` runs
aiter's live shuffles on a small known tensor and compares them with these references: any difference, or a
shuffle that cannot be probed, is a refusal reason."""

from __future__ import annotations

import functools

import torch


def ref_tiles(x: torch.Tensor) -> torch.Tensor:
    """[E, R, C] u8 packed FP4 -> aiter's gfx1250 16-row x 32-byte tile shuffle (16-byte k-groups)."""
    E, R, C = x.shape
    return x.view(E, R // 16, 16, C // 32, 2, 16).permute(0, 1, 3, 4, 2, 5).contiguous().view(E, R, C)


def ref_gugu(x: torch.Tensor) -> torch.Tensor:
    """[E, 2 I, ...] GGUU rows -> GUGU rows (g0, u0, g1, u1, ..)."""
    inter = x.shape[1] // 2
    return torch.stack([x[:, :inter], x[:, inter:]], dim=2).flatten(1, 2).contiguous()


def ref_w13(x):
    return ref_tiles(ref_gugu(x))


def ref_w2(x):
    return ref_tiles(x)


def ref_n32k4(s: torch.Tensor, gate_up: bool) -> torch.Tensor:
    """[E, N, K / 32] u8 e8m0 (K % 128 == 0) -> n32k4 [E, N / 32, K / 32 * 32] (GUGU rows first for w13)."""
    E, N, ks = s.shape
    if gate_up:
        s = s.view(E, 2, N // 2, ks).permute(0, 2, 1, 3).reshape(E, N, ks)
    return s.view(E, N // 32, 32, ks // 4, 4).permute(0, 1, 3, 2, 4).contiguous().reshape(E, N // 32, ks * 32)


def _known(shape) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    # distinct bytes in every 251-run, so any permutation that moves a byte shows
    return (torch.arange(n, dtype=torch.int64) * 7 % 251).to(torch.uint8).view(*shape)


@functools.lru_cache(maxsize=1)
def layout_reasons() -> tuple:
    """Why the experts SGLang loaded may not be in K3's layout (empty: aiter's live shuffles are the reference
    ones). Probed once a process on CPU: E 2, N 64 (I 32), K 128 (64 packed bytes, 4 scales)."""
    try:
        from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight
    except Exception as e:  # noqa: BLE001
        return (f"experts layout: aiter's shuffles cannot be imported ({e!r}); K3 reads the experts in place",)
    w = _known((2, 64, 64))
    s = _known((2, 64, 4))
    probes = (
        ("w13", lambda: moe_shuffle_weight(w.clone(), is_guinterleave=True, gate_up=True), ref_w13(w)),
        ("w2", lambda: moe_shuffle_weight(w.clone()), ref_w2(w)),
        ("s13", lambda: moe_shuffle_scale(s.clone(), experts_cnt=2, is_guinterleave=True, gate_up=True),
         ref_n32k4(s, True)),
        ("s2", lambda: moe_shuffle_scale(s.clone(), experts_cnt=2), ref_n32k4(s, False)),
    )  # fmt: skip
    why = []
    for name, live, want in probes:
        try:
            got = live().view(torch.uint8).reshape(-1)
        except Exception as e:  # noqa: BLE001
            why.append(f"experts layout {name}: aiter's shuffle cannot be probed ({e!r})")
            continue
        if got.numel() != want.numel() or not torch.equal(got, want.reshape(-1)):
            why.append(
                f"experts layout {name}: aiter's live shuffle differs from the layout K3 reads in place "
                "(re-laid experts, e.g. IOD-local): refusing"
            )
    return tuple(why)
