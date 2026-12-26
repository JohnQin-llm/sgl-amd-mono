# SPDX-License-Identifier: Apache-2.0
"""One rank of ``test_muse_spark_gfx1250_draft_tp`` as a process of a launcher's group (one node or several): the
draft's launches at the group's TP over fabric peer memory. RANK / LOCAL_RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT
as torchrun sets them, MUSE_DRAFT_NP = WORLD_SIZE.

``draft_dist.py bench|check|replay|stress|trace [rows] [n]``: the test's own function on every rank; ``bench`` also prints a
digest of the outputs of fixed inputs, equal on every rank (an arm's bits against another build's)."""

import hashlib
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main():
    which = sys.argv[1]
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    rank, local, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    torch.cuda.set_device(local)
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=300))
    import test_muse_spark_gfx1250_draft_tp as T

    assert T.NP == world, (T.NP, world)
    try:
        if which == "bench":
            res = T._bench(rank, rows, n, 2040)
            f = T._Group(rank, rows, 77, keep_whole=False, prefix=2040)
            f.run_fc()
            f.run(final=True)
            torch.cuda.synchronize()
            res["errs"] += f.errs()
            res["dg"] = [hashlib.sha1(x.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:10] for x in (f.out, f.res_out, f.fc_out)]
            dist.barrier()
            f.close()
        else:
            res = {"check": T._check, "replay": T._replay, "stress": lambda r, s: T._stress(r, s, n), "trace": lambda r, s: T._trace(r, s, min(n, 20), 2040)}[which](rank, rows)
    except Exception as ex:  # report; the others' gathers still complete
        import traceback

        res = {"rank": rank, "error": f"{ex}\n{traceback.format_exc()}", "checks": []}
    every = [None] * world
    dist.all_gather_object(every, res)
    ok = True
    if rank == 0:
        try:
            T._assert_ok(every)
        except AssertionError as e:
            ok = False
            print("ASSERT", str(e)[:1500])
        if which != "bench":
            T._report(every[:1])
        us = every[0].get("us", {})
        same = len({str(d.get("dg")) for d in every}) == 1
        print(f"DRAFT {which} rows={rows} world={world} " + " ".join(f"{k}={v:.2f}" for k, v in us.items() if "lead" not in k)
              + f" slowest={max((d.get('us', {}).get('D-draft', 0) for d in every)):.2f} dg={every[0].get('dg')} same={same} {'PASS' if ok else 'FAIL'}", flush=True)  # fmt: skip
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()