# SPDX-License-Identifier: Apache-2.0
"""One rank of ``test_muse_spark_tpn_layer_gfx1250`` under torchrun (one node or several), for the
fabric peer memory (SGLANG_AMD_MONO_PEER_MEM=fabric) across the trays of a gfx1250 vPod.

``torchrun --nnodes N --node-rank I --nproc-per-node P --master-addr A --master-port Q \\
    tpn_dist.py layer|loop|moe chain|graph|bench|stress [rows] [ctx]``
``... tpn_dist.py tp8 k3|k2 [rows] [pshard]``: ``test_muse_spark_tp8_gfx1250``'s K3 / K2 against its fp32
reference of every rank's partials (the cross-rank sums), one rank a GPU the same way.

Env: RANK / LOCAL_RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT (torchrun), GLOO_SOCKET_IFNAME (the
front-end NIC across nodes), SGLANG_AMD_MONO_MUSE_TP (the kernels' TP, = WORLD_SIZE unless MUSE_NPES),
SGLANG_AMD_MONO_PEER_MEM (ipc | fabric), MUSE_GLOO_TIMEOUT_S (default 300). The test's own MUSE_* knobs
apply unchanged.

Every rank runs the test's worker on its node-local GPU (LOCAL_RANK) with its global rank (the seeds,
the experts, the peer slots); rank 0 prints the test's report, every rank's peer memory and host, and
``RESULT tpn_dist ... PASS|FAIL``. The ranks then give the fabric memory back together (barrier ->
unmap -> release). Exit 0 only on PASS.
"""

import json
import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def _ualink():
    """This GPU's UALink record (accel id, vPod), read-only sysfs; {} where there is none."""
    try:
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            try:
                if (card / "device").resolve().name.removeprefix("0000:") != bus.removeprefix("0000:"):
                    continue
            except OSError:
                continue
            out = {}
            for f in ("accel_id", "accel_state", "vpod_id", "vpod_size", "ppod_id"):
                try:
                    out[f] = (card / "device/ualink" / f).read_text().strip()
                except OSError:
                    out[f] = None
            return out
    except Exception:  # noqa: BLE001
        pass
    return {}


class _Q:
    def __init__(self):
        self.items = []

    def put(self, x):
        self.items.append(x)


def _tp8(rank, world, me, t0):
    """test_muse_spark_tp8_gfx1250's K3 / K2 worker on this rank; returns the exit code."""
    import test_muse_spark_tp8_gfx1250 as T8

    which = sys.argv[2] if len(sys.argv) > 2 else "k3"
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    pshard = "pshard" in sys.argv[4:]
    if T8.NP != world:
        raise SystemExit(f"world {world} but the test runs {T8.NP} ranks (SGLANG_AMD_MONO_MUSE_TP)")
    q = _Q()
    try:
        if which == "k3":
            T8._k3_worker(rank, rows, False, q)
        else:
            T8._k2_worker(rank, rows, pshard, False, q)
    except Exception as ex:  # report; the others' gathers still complete
        import traceback

        q.items.append({"rank": rank, "error": f"{ex}\n{traceback.format_exc()}"})
    res = q.items[-1] if q.items else {"rank": rank, "error": "no result"}
    res["where"], res["wall_s"] = me, round(time.time() - t0, 1)
    every = [None] * world
    dist.all_gather_object(every, res)
    ok, why = True, ""
    try:
        T8._assert_ok(every)
    except AssertionError as e:
        ok, why = False, str(e).splitlines()[0][:300]
    from sgl_amd_mono.common import peer

    released = peer.release_fabric(dist.group.WORLD) if peer._LIVE else None
    if rank == 0:
        T8.report(which, every)
        for d in every:
            print("RANK " + json.dumps({"rank": d["rank"], **d.get("where", {}), "wall_s": d.get("wall_s")}))
        print(
            f"RESULT tpn_dist tp8 which={which} rows={rows} pshard={pshard} world={world} peer_mem={me['peer_mem']} "
            f"hosts={sorted({d.get('where', {}).get('host') for d in every})} released={released} "
            f"{'PASS' if ok else 'FAIL ' + why}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    return 0 if ok else 1


def main():
    form = sys.argv[1] if len(sys.argv) > 1 else "layer"
    rank, local, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    os.environ["MUSE_LOCAL_RANK"] = str(local)
    torch.cuda.set_device(local)
    t0 = time.time()
    dist.init_process_group(
        "gloo", rank=rank, world_size=world,
        timeout=timedelta(seconds=float(os.environ.get("MUSE_GLOO_TIMEOUT_S", "300"))),
    )  # fmt: skip
    from sgl_amd_mono.common import peer

    me = {"rank": rank, "host": socket.gethostname(), "gpu": local, "peer_mem": peer.peer_mem_kind(), **_ualink()}
    if form == "tp8":
        return _tp8(rank, world, me, t0)
    which = sys.argv[2] if len(sys.argv) > 2 else "chain"
    S = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    ctx = int(sys.argv[4]) if len(sys.argv) > 4 else 32768
    import test_muse_spark_tpn_layer_gfx1250 as T

    if T.NP != world:
        raise SystemExit(f"world {world} but the test runs {T.NP} ranks (SGLANG_AMD_MONO_MUSE_TP / MUSE_NPES)")
    q = _Q()
    try:
        T._worker_body(rank, which, S, ctx, q, form)
    except Exception as ex:  # report; the others' gathers still complete
        import traceback

        q.items.append({"rank": rank, "error": f"{ex}\n{traceback.format_exc()}"})
    res = q.items[-1] if q.items else {"rank": rank, "error": "no result"}
    res["where"] = me
    res["wall_s"] = round(time.time() - t0, 1)
    every = [None] * world
    dist.all_gather_object(every, res)
    ok, why = True, ""
    try:
        T._assert_ok(every, exact=which != "chain" or form in ("moe", "loop"))
    except AssertionError as e:
        ok, why = False, str(e).splitlines()[0][:300]
    # give the fabric memory back on every rank before any rank leaves
    released = peer.release_fabric(dist.group.WORLD) if peer._LIVE else None
    if rank == 0:
        T.report(every)
        for d in every:
            print("RANK " + json.dumps({"rank": d["rank"], **d.get("where", {}), "wall_s": d.get("wall_s")}))
        dg = {d["rank"]: d.get("digest") for d in every}
        same = len({json.dumps(v, sort_keys=True) for v in dg.values()}) == 1
        bench = {k: v for k, v in every[0].items() if k.startswith("us_")}
        print(
            f"RESULT tpn_dist form={form} which={which} rows={S} ctx={ctx} world={world} "
            f"peer_mem={me['peer_mem']} hosts={sorted({d.get('where', {}).get('host') for d in every})} "
            f"digest={json.dumps(dg[0], sort_keys=True)} digests_equal={same} bench={json.dumps(bench)} "
            f"released={released} {'PASS' if ok else 'FAIL ' + why}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
