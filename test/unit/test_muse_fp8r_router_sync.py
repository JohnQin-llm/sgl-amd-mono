# SPDX-License-Identifier: Apache-2.0
"""FP8R's packed router across SGLang's expert placement (CPU, no GPU).

K2 under SGLANG_AMD_MONO_MUSE_FP8R reads a load-time packed copy of the fp32 router (``fp8_quant.pack_router_gfx1250``);
SGLang's online expert placement renumbers the router's columns and the expert bias in place
(``expert_placement._renumber_router``). ``runner.RouterKSync`` re-packs the copy on the post-placement hook. This test
applies a non-identity placement the way ``_renumber_router`` does and checks K2's top-k picks read through the packed
copy against the live router's: they differ before the re-pack (the stale copy) and are equal after it, with the
copy's address unchanged (captured graphs keep reading it).

Run as a script with ``--ckpt <Muse Spark checkpoint dir> --layer <i>`` to use a layer's real router and bias."""
import argparse
import json
import os
import sys

import torch

from sgl_amd_mono.muse_spark.fp8_quant import pack_router_gfx1250
from sgl_amd_mono.muse_spark.gfx1250.config import ROUTER_MULT, TOP_K
from sgl_amd_mono.muse_spark.gfx1250.runner import RouterKSync


def unpack_router(packed: torch.Tensor, hidden: int, experts: int) -> torch.Tensor:
    """The [HIDDEN, EXPERTS] router K2 reads through ``pack_router_gfx1250``'s layout."""
    return packed.permute(0, 2, 1, 3).reshape(hidden, experts)


def top_ids(x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    sig = torch.sigmoid((x.double() @ router.double()) * ROUTER_MULT)
    return torch.topk(sig + bias.double(), TOP_K, dim=-1).indices.sort(-1).values


def renumber_router(router: torch.nn.Parameter, bias: torch.Tensor, src: list) -> None:
    """``expert_placement._renumber_router``'s two in-place writes (slot p now holds the expert of slot src[p])."""
    perm = torch.tensor(src)
    with torch.no_grad():
        router.copy_(router[:, perm] if router.shape[1] == perm.numel() else router[perm])
        bias.copy_(bias[perm])


def check(router_w: torch.Tensor, bias: torch.Tensor, x: torch.Tensor, src: list) -> dict:
    hidden, experts = router_w.shape
    router = torch.nn.Parameter(router_w.float().contiguous(), requires_grad=False)
    bias = bias.float().clone()
    packed = pack_router_gfx1250(router.data.float())  # the load-time copy (weights._router_k)
    ptr = packed.data_ptr()
    sync = RouterKSync(rank=0, log=False)
    sync.track(0, router, packed)
    load_equal = torch.equal(top_ids(x, unpack_router(packed, hidden, experts), bias), top_ids(x, router.data, bias))
    renumber_router(router, bias, src)
    live = top_ids(x, router.data, bias)
    before = top_ids(x, unpack_router(packed, hidden, experts), bias)  # no re-pack (a097c1be's behavior)
    sync(None, src)  # the post-placement hook
    after = top_ids(x, unpack_router(packed, hidden, experts), bias)
    return {
        "moved_slots": sum(s != p for p, s in enumerate(src)),
        "load_equal": bool(load_equal),
        "rows": x.shape[0],
        "before_mismatch_rows": int((before != live).any(-1).sum()),
        "before_mismatch_ids": int(sum(len(set(b.tolist()) - set(l.tolist())) for b, l in zip(before, live))),
        "after_equal": bool(torch.equal(after, live)),
        "after_packed_fresh_equal": bool(torch.equal(packed, pack_router_gfx1250(router.data.float()))),
        "address_kept": packed.data_ptr() == ptr,
        "checks": sync.checks,
    }


def _perm(experts: int, seed: int) -> list:
    g = torch.Generator().manual_seed(seed)
    src = torch.randperm(experts, generator=g).tolist()
    assert any(s != p for p, s in enumerate(src))
    return src


def test_router_sync_synthetic():
    g = torch.Generator().manual_seed(1)
    hidden, experts = 1024, 256
    router = torch.randn(hidden, experts, generator=g) * 0.02
    bias = torch.randn(experts, generator=g) * 0.01
    x = torch.randn(64, hidden, generator=g)
    r = check(router, bias, x, _perm(experts, 2))
    assert r["load_equal"]
    assert r["before_mismatch_rows"] > 0  # the stale copy routes the moved slots wrong
    assert r["after_equal"] and r["after_packed_fresh_equal"] and r["address_kept"]
    assert r["checks"] == [(0, True, True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="the checkpoint dir (safetensors + index)")
    ap.add_argument("--pt", help="or a torch.save'd {'weight', 'e_score_correction_bias'} of one layer's gate")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.pt:
        t = torch.load(a.pt)
    else:
        from safetensors import safe_open

        idx = json.load(open(os.path.join(a.ckpt, "model.safetensors.index.json")))["weight_map"]
        pre = f"model.language_model.layers.{a.layer}.mlp.gate."
        t = {}
        for name in ("weight", "e_score_correction_bias"):
            with safe_open(os.path.join(a.ckpt, idx[pre + name]), "pt") as f:
                t[name] = f.get_tensor(pre + name)
    w = t["weight"].float()
    router = w.T.contiguous() if w.shape[0] < w.shape[1] else w  # [HIDDEN, EXPERTS] as SGLang's moe.router.weight
    g = torch.Generator().manual_seed(a.seed)
    x = torch.randn(a.rows, router.shape[0], generator=g)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))
    r = check(router, t["e_score_correction_bias"], x, _perm(router.shape[1], a.seed + 1))
    r["router"] = list(router.shape)
    r["layer"] = a.layer
    print("ROUTER_SYNC " + json.dumps(r), flush=True)
    ok = r["load_equal"] and r["before_mismatch_rows"] > 0 and r["after_equal"] and r["after_packed_fresh_equal"]
    ok = ok and r["address_kept"]
    print("ROUTER_SYNC " + ("PASS" if ok else "FAIL"), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
