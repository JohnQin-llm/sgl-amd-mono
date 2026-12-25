# SPDX-License-Identifier: Apache-2.0
"""K3's ring-buddy copies after SGLang's expert placement (CPU, 4 gloo ranks, no weights).

- ``BuddySync`` on the post-placement hook keeps rank r's copies byte-equal to rank r - 1's live experts, in the same
  buffers, through SGLang's own placement: the gate-only forced rotation and the planner's re-placement.
- Without the refresh the copies go stale, and the byte-exact gate (``stale``) says so.
- The bf16-expert layers K3 runs take copies of their (w13, w2) under ``BUDDY_BF16`` (SGLANG_AMD_MONO_MUSE_K3_BUDDY_BF16),
  with 0 scale entries in ``k3_budtab``; with it off (the default) they take none.
- SGLang's guard: with K3_BUDDY on and no refresh registered, the first forward and any placement raise; with the
  knob off nothing is deferred and the placement runs as before."""

import os
import tempfile
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

R = pytest.importorskip("sgl_amd_mono.muse_spark.gfx1250.runner")
EP = pytest.importorskip("sglang.srt.rocm_muse_spark.expert_placement")
if not hasattr(EP, "refreshable_copies"):
    pytest.skip("SGLang without the deferred placement guard (refreshable_copies)", allow_module_level=True)

NPES, N_LOCAL = 4, 4  # 16 experts, 4 a rank
N_EXPERTS = NPES * N_LOCAL
SHAPES = {"w13": (N_LOCAL, 96), "s13": (N_LOCAL, 12), "w2": (N_LOCAL, 48), "s2": (N_LOCAL, 6)}
SWAPS2 = [(0, 4), (5, 10), (11, 15), (2, 13)]  # the negative control's cross-rank swaps (slot a <-> slot b)
HEAVY = [100, 90, 80, 70] + [1] * (N_EXPERTS - N_LOCAL)  # rank 0's experts heavy: the planner moves them across ranks
BIG = max(EP.MIN_TOKENS, EP.SP_MIN_TOKENS)


def _src(swaps):
    src = list(range(N_EXPERTS))
    for a, b in swaps:
        src[a], src[b] = b, a
    return src


def _fb(mode, rows=1):
    return types.SimpleNamespace(input_ids=torch.zeros(rows, dtype=torch.int32), forward_mode=mode)


def _layer(rank, i):
    g = torch.Generator().manual_seed(1000 * i + rank)
    t = {k: torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for k, s in SHAPES.items()}
    view = types.SimpleNamespace(kind="mxfp4", **t)
    moe = types.SimpleNamespace(
        num_local_experts=N_LOCAL,
        num_experts=N_EXPERTS,
        experts=types.SimpleNamespace(gfx1250_a8w4=(t["w13"], t["w2"], t["s13"], t["s2"], None)),
        expert_bias=torch.arange(N_EXPERTS, dtype=torch.float32),
        router=types.SimpleNamespace(weight=torch.randn(8, N_EXPERTS, generator=g)),
        router_pooler_packed_weight=None,
        expert_load=torch.zeros(N_EXPERTS, dtype=torch.int32),
        expert_load_verify=None,
    )
    return view, moe


BF16_SHAPES = {"w13": (N_LOCAL, 2 * 8, 16), "w2": (N_LOCAL, 16, 8)}  # (layer 0: a bf16-expert layer, no scales)


def _runner(rank):
    r = object.__new__(R.MuseMonoRunner)
    g = torch.Generator().manual_seed(77 + rank)
    bt = {k: torch.randn(*s_, generator=g).to(torch.bfloat16) for k, s_ in BF16_SHAPES.items()}
    views, modules = [types.SimpleNamespace(kind="bf16", s13=None, s2=None, **bt)], [types.SimpleNamespace(mlp=None)]
    for i in (1, 2):
        v, moe = _layer(rank, i)
        views.append(v)
        modules.append(types.SimpleNamespace(mlp=moe))
    r.__dict__.update(npes=NPES, rank=rank, device=torch.device("cpu"), views=views, modules=modules)
    return r


def _equal_prev(r, i):
    """Layer i's copies against rank r - 1's live experts, gathered independently of the code under test."""
    for t, got in zip(r._buddy_own(i), r._buddy_raw[i]):
        every = [torch.empty_like(t) for _ in range(NPES)]
        dist.all_gather(every, t.contiguous())
        if not torch.equal(every[(r.rank - 1) % NPES], got):
            return False
    return True


def _rank_main(rank, init, results):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=NPES)
    import sglang.srt.distributed as sd

    group = types.SimpleNamespace(rank_in_group=rank, ranks=list(range(NPES)), device_group=dist.group.WORLD)
    sd.get_tp_group = lambda: types.SimpleNamespace(device_group=dist.group.WORLD)
    EP.get_parallel = lambda: types.SimpleNamespace(tp_group=group, attn_dp_size=1)
    EP._amd_monokernel = lambda: True
    torch.cuda.synchronize = lambda *a, **k: None  # (CPU ranks: the placement's closing device sync)
    decode, extend = _fb(EP.ForwardMode.DECODE), _fb(EP.ForwardMode.EXTEND, BIG)
    ok = {}

    # knob off: nothing deferred, the startup check passes, the planner's placement runs
    os.environ.pop("SGLANG_AMD_MONO_MUSE_K3_BUDDY", None)
    _, moe0 = _layer(rank, 0)
    p0 = EP.ExpertPlacement([moe0])
    p0.on_forward_end(decode)  # (the warm-up: the check, then the counters restart)
    moe0.expert_load.copy_(torch.tensor(HEAVY, dtype=torch.int32))
    w13 = moe0.experts.gfx1250_a8w4[0].clone()
    p0.on_forward_end(extend)
    ok["knob_off"] = p0._late == [] and p0.placed and not torch.equal(w13, moe0.experts.gfx1250_a8w4[0])

    # knob on: the copies, the refresh (with the test hook's per-layer check), the forced rotation, the planner
    os.environ["SGLANG_AMD_MONO_MUSE_K3_BUDDY"] = "1"
    R.BUDDY_CHECK = True
    EP._FORCE = True
    R.BUDDY_BF16 = True  # (GEMMRF R7: opt-in, default off; this rank's process only)
    r = _runner(rank)
    r.buddy_w = r._load_buddy()
    ok["load"] = r._buddy_stale() == [] and _equal_prev(r, 1) and _equal_prev(r, 2)
    # (BUDDY_BF16) the bf16-expert layer's (w13, w2) copied too, its scale entries None -> k3_budtab 0
    bw = r.buddy_w.get(0)
    ok["bf16"] = (bw is not None and bw[1] is None and bw[3] is None and _equal_prev(r, 0)
                  and bw[0].dtype == torch.bfloat16 and bw[0].shape == r.views[0].w13.shape
                  and r.experts_buddy(0)[1] == 0 and r.experts_buddy(0)[3] == 0 and r.experts_buddy(0)[0] != 0)
    R.BUDDY_BF16 = False
    ok["bf16_off"] = 0 not in r._load_buddy() and sorted(r._buddy_raw) == [1, 2]
    R.BUDDY_BF16 = True
    r.buddy_w = r._load_buddy()
    sync = r._register_buddy_sync()
    ok["registered"] = sync.check and sync in EP._POST_PLACEMENT and "k3_buddy" in EP._refreshed()
    addrs = {i: [t.data_ptr() for t in r._buddy_raw[i]] for i in (1, 2)}
    moe1, moe2 = r.modules[1].mlp, r.modules[2].mlp
    p1 = EP.ExpertPlacement([moe1, moe2])
    ok["deferred"] = [n for n, _ in p1._late] == ["k3_buddy"]
    p1.on_forward_end(decode)  # the startup check (refresh registered), the warm-up
    p1.on_forward_end(decode)  # the forced rotation: rank r's slot 0 -> rank r + 1, both layers
    ok["forced"] = sync.done == [1, 2] and sync.moved == 2 * NPES and r._buddy_stale() == []
    ok["forced"] = ok["forced"] and _equal_prev(r, 1) and _equal_prev(r, 2)
    moe1.expert_load.copy_(torch.tensor(HEAVY, dtype=torch.int32))
    p1.on_forward_end(extend)  # the planner's placement (layer 1 swaps, layer 2's counts are flat)
    ok["planned"] = p1.placed and sync.done[:3] == [1, 2, 1] and r._buddy_stale() == [] and _equal_prev(r, 1)

    # negative control: layer 2 re-placed with the refresh unregistered goes stale, and the gate says so
    EP._POST_PLACEMENT.remove(sync)
    EP._move_experts(moe2, _src(SWAPS2), group)
    EP._renumber_router(moe2, _src(SWAPS2))
    ok["stale_seen"] = r._buddy_stale() == [2] and not _equal_prev(r, 2)
    sync(moe2, _src(SWAPS2))
    EP._POST_PLACEMENT.append(sync)
    ok["recovered"] = r._buddy_stale() == [] and _equal_prev(r, 2)
    ok["in_place"] = all(addrs[i] == [t.data_ptr() for t in r._buddy_raw[i]] for i in (1, 2)) and all(
        r.buddy_w[i][k].data_ptr() == addrs[i][k] for i in (1, 2) for k in range(4)
    )
    ok["other_layer"] = sync(types.SimpleNamespace(), None) == []
    results[rank] = ok
    dist.destroy_process_group()


def test_buddy_sync_through_placement():
    with tempfile.TemporaryDirectory() as d:
        results = mp.Manager().dict()
        mp.spawn(_rank_main, args=(f"file://{os.path.join(d, 'pg')}", results), nprocs=NPES, join=True)
        got = dict(results)
    assert sorted(got) == list(range(NPES))
    for rank, ok in got.items():
        assert all(ok.values()), (rank, ok)


def test_guard_raises_without_refresh(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_MONO_MUSE_K3_BUDDY", "1")
    monkeypatch.setattr(EP, "_amd_monokernel", lambda: True)
    monkeypatch.setattr(EP, "_POST_PLACEMENT", [])
    _, moe = _layer(0, 0)
    assert any("K3_BUDDY" in w for w in EP.stale_copy_reasons([moe], False))
    p = EP.ExpertPlacement([moe])  # (the buddy copies deferred: no refusal at load)
    assert [n for n, _ in p._late] == ["k3_buddy"]
    with pytest.raises(RuntimeError, match="K3_BUDDY"):
        p.on_forward_end(_fb(EP.ForwardMode.DECODE))  # the first forward: no refresh registered
    with pytest.raises(RuntimeError, match="K3_BUDDY"):
        p.rebalance()  # (raises before any collective)
    EP.register_post_placement(types.SimpleNamespace(refreshes=("k3_buddy",)))
    q = EP.ExpertPlacement([moe])
    q.on_forward_end(_fb(EP.ForwardMode.DECODE))
    assert not any("K3_BUDDY" in w for w in EP.stale_copy_reasons([moe], False))


def test_knob_off_defers_nothing(monkeypatch):
    monkeypatch.delenv("SGLANG_AMD_MONO_MUSE_K3_BUDDY", raising=False)
    monkeypatch.setattr(EP, "_amd_monokernel", lambda: True)
    monkeypatch.setattr(EP, "_POST_PLACEMENT", [])
    assert EP.refreshable_copies() == []
    _, moe = _layer(0, 0)
    assert EP.stale_copy_reasons([moe], False) == []
    p = EP.ExpertPlacement([moe])
    assert p._late == [] and not p._force_pending
    p.on_forward_end(_fb(EP.ForwardMode.DECODE))
