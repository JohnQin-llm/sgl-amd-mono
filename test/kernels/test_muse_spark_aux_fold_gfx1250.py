# SPDX-License-Identifier: Apache-2.0
"""The DFlash aux capture in the merged layer launch's FFN boundary (``LayerBuild.aux_ld``, ``ffn.store_aux``;
the runner's SGLANG_AMD_MONO_MUSE_AUX_FOLD) against the copy it replaces, on the merged chain of
``test_muse_spark_tpn_layer_gfx1250`` (its inputs, layers and launch arguments; ``MUSE_NPES=1 MUSE_PSHARD=0``: one
GPU). Two chains on the same inputs, each twice (the second step's tags differ):
- ``copy``: the served build (no aux), and after each capture layer's launch ``aux[:, slot].copy_(stream)``, as
  ``spec._backbone`` did;
- ``fold``: the aux build on every layer, a capture layer's slot address in ``arg_pad``, 0 on the others.
Checks, bit for bit: every chain output (stream, routing, expert input, next attention input, q / k / v / gate) of
``fold`` equals ``copy``'s; the aux equals the copies' (the slots no layer captures keep their fill); a CUDA graph
of ``fold`` replayed on new inputs equals ``fold`` and ``copy`` run eagerly on those inputs.

``MUSE_NPES=1 MUSE_PSHARD=0 [MUSE_KIND=sliding] python test/kernels/test_muse_spark_aux_fold_gfx1250.py [rows ...]``
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_muse_spark_tpn_layer_gfx1250 as T  # noqa: E402

CAPTURES = 5  # the aux slots (Muse Spark's DFlash captures 5 layers)
SLOT_OF = {0: 1, 2: 4}  # chain layer -> aux slot (layer 1 captures nothing: its arg_pad is 0)
# the build kind: the runner's split builds at 8-56 rows ("full" / "sliding", ``MuseMonoRunner._kind``) by default,
# MUSE_AUX_KIND="" the general one
BUILD_KIND = os.environ.get("MUSE_AUX_KIND", T.KIND)


def _builds(S, ql, pshard):
    from sgl_amd_mono.muse_spark.gfx1250.config import HIDDEN
    from sgl_amd_mono.muse_spark.gfx1250.layer import K1Build, LayerBuild, build_k1, build_layer

    def layer(aux_ld):
        return build_layer(
            LayerBuild(
                tokens=S, q_len=ql, npes=T.NP, next_k1=True, pshard=pshard, ug_dyn=T.UG_DYN,
                kind=BUILD_KIND, trace=T.TRACE, **T.SO, **T.SO_L,
                **({"aux_ld": aux_ld} if aux_ld else {}),
            )  # fmt: skip
        )

    return {"k1": build_k1(K1Build(tokens=S)), "copy": layer(0), "fold": layer(CAPTURES * HIDDEN)}


def _merged(K, C, li, epoch, stream, pshard, form, aux):
    from sgl_amd_mono.muse_spark.gfx1250.config import HIDDEN

    Lw, Ln = C.layers[li], C.layers[li + 1]
    k2 = list(T._k2_args(C, Lw, pshard))
    assert k2[7] == 0  # arg_pad
    slot = SLOT_OF.get(li, -1)
    if form == "fold" and slot >= 0:
        k2[7] = aux.data_ptr() + slot * HIDDEN * 2
    K[form](
        *T._attn_args(C, Lw), *k2, *T._k3_args(C, Lw), *T._k1_next_args(C, Ln),
        C.peers.local, C.peers.addresses.data_ptr(), C.rank, epoch.data_ptr(), T.LAYER0 + li, 0, stream=stream,
    )  # fmt: skip
    if form == "copy" and slot >= 0:
        aux[:, slot * HIDDEN : (slot + 1) * HIDDEN].copy_(C.res)


def _chain(K, C, epoch, stream, pshard, form, aux):
    C.res.copy_(C.res0)
    T._k1(K, C, C.x0, C.layers[0], epoch, T.LAYER0, stream)
    for li in range(T.LAYERS):
        _merged(K, C, li, epoch, stream, pshard, form, aux)
    epoch[0] += 1


def _same(a, b):
    """(equal bits, how many elements differ) of two tensors of one dtype."""
    w = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    a, b = a.contiguous().view(w), b.contiguous().view(w)
    return bool(torch.equal(a, b)), int((a != b).sum())


def _worker_body(rank, S, ctx, q):
    import time

    import torch.distributed as dist

    from sgl_amd_mono.muse_spark.gfx1250.config import HIDDEN

    dev = torch.device("cuda", rank)
    ql = 8
    pshard = os.environ.get("MUSE_PSHARD", "1") == "1"
    deadline = float(os.environ.get("MUSE_DEADLINE_S", "5"))
    t0 = time.time()
    C = T.Chain(rank, dev, S, ql, ctx)
    K = _builds(S, ql, pshard)
    res = {"rank": rank, "S": S, "ctx": ctx, "pshard": pshard, "setup_s": round(time.time() - t0, 1)}
    stream = torch.cuda.current_stream()
    epoch = T._epoch(dev, deadline)
    fill = torch.full((S, CAPTURES * HIDDEN), float("nan"), device=dev, dtype=torch.bfloat16)
    aux = {f: fill.clone() for f in ("copy", "fold")}
    try:

        def run_eager(form):
            for _ in range(2):  # the second step's tags differ from the first's
                torch.cuda.synchronize()
                dist.barrier()
                _chain(K, C, epoch, stream, pshard, form, aux[form])
            torch.cuda.synchronize()
            return T._outs(C), aux[form].clone()

        outs = {f: run_eager(f) for f in ("copy", "fold")}
        (oc, ac), (of, af) = outs["copy"], outs["fold"]
        checks = {n: _same(of[n], oc[n]) for n in oc}
        checks["aux"] = _same(af, ac)
        cap = [s for s in SLOT_OF.values()]
        free = [s for s in range(CAPTURES) if s not in cap]
        checks["aux_free_slots_untouched"] = (
            all(bool(af[:, s * HIDDEN : (s + 1) * HIDDEN].isnan().all()) for s in free),
            0,
        )
        checks["aux_slots_written"] = (all(bool(af[:, s * HIDDEN : (s + 1) * HIDDEN].isfinite().all()) for s in cap), 0)
        res["eager"] = checks
        res["digest"] = {"res": T._digest(of["res"]), "aux": T._digest(af), "attn_in": T._digest(of["attn_in"])}
        # graph: fold captured once, replayed on new inputs, against both chains run eagerly on those inputs
        torch.cuda.synchronize()
        dist.barrier()
        gr = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.cuda.graph(gr, stream=s):
                _chain(K, C, epoch, s, pshard, "fold", aux["fold"])
        torch.cuda.synchronize()
        T._new_inputs(C, 1234)
        aux["fold"].fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()
        gr.replay()
        torch.cuda.synchronize()
        og, ag = T._outs(C), aux["fold"].clone()
        dist.barrier()
        aux["fold"].fill_(float("nan"))
        _chain(K, C, epoch, stream, pshard, "fold", aux["fold"])
        torch.cuda.synchronize()
        oe, ae = T._outs(C), aux["fold"].clone()
        dist.barrier()
        aux["copy"].fill_(float("nan"))
        _chain(K, C, epoch, stream, pshard, "copy", aux["copy"])
        torch.cuda.synchronize()
        oc2, ac2 = T._outs(C), aux["copy"].clone()
        gchecks = {n: _same(og[n], oe[n]) for n in oe}
        gchecks["aux"] = _same(ag, ae)
        gchecks.update({f"copy_{n}": _same(og[n], oc2[n]) for n in oc2})
        gchecks["copy_aux"] = _same(ag, ac2)
        gchecks["aux_changed_with_inputs"] = (not bool(torch.equal(ag.view(torch.int16), af.view(torch.int16))), 0)
        res["graph"] = gchecks
        res["errs"] = T._errs(epoch)
        res["finite"] = bool(torch.isfinite(og["res"]).all())
        res["digest_graph"] = {"res": T._digest(og["res"]), "aux": T._digest(ag)}
        del gr
        q.put(res)
    finally:
        C.close()


def _worker(rank, S, ctx, port, q):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=T.NP)
    try:
        _worker_body(rank, S, ctx, q)
    except Exception as ex:  # report, do not hang the others' queue reads
        import traceback

        q.put({"rank": rank, "error": f"{ex}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


def run(S=8, ctx=32768):
    import torch.multiprocessing as mp

    ctx_ = mp.get_context("spawn")
    q = ctx_.Queue()
    port = 29500 + (os.getpid() % 2000)
    procs = [ctx_.Process(target=_worker, args=(r, S, ctx, port, q)) for r in range(T.NP)]
    for p in procs:
        p.start()
    res = [q.get(timeout=3000) for _ in range(T.NP)]
    for p in procs:
        p.join(timeout=120)
    return sorted(res, key=lambda d: d["rank"])


def _assert_ok(res):
    for d in res:
        assert "error" not in d, d.get("error")
        assert not any(d["errs"]), f"rank {d['rank']}: a wait failed {d['errs']}"
        assert d["finite"], f"rank {d['rank']}: NaN / inf"
        for part in ("eager", "graph"):
            for n, (ok, nbad) in d[part].items():
                assert ok, f"rank {d['rank']} {part} {n}: {nbad} elements differ"


tp_gpus = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.device_count() >= T.NP), reason=f"needs {T.NP} GPUs"
)


@tp_gpus
@pytest.mark.parametrize("S", [8, 64])
def test_aux_fold_equals_the_copy(S):
    _assert_ok(run(S))


if __name__ == "__main__":
    for S in [int(a) for a in sys.argv[1:]] or [8]:
        res = run(S)
        for d in res:
            if "error" in d:
                print(f"S={S} rank {d['rank']}: ERROR {d['error']}")
                continue
            bad = {p: {n: v for n, v in d[p].items() if not v[0]} for p in ("eager", "graph")}
            print(f"S={S} rank {d['rank']}: setup {d['setup_s']} s errs {d['errs']} finite {d['finite']} "
                  f"bad {bad} digest {d['digest']} graph {d['digest_graph']}")  # fmt: skip
        _assert_ok(res)
        print(f"PASS S={S}")
