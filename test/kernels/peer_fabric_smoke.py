# SPDX-License-Identifier: Apache-2.0
"""Fabric peer memory smoke (``common.peer``, SGLANG_AMD_MONO_PEER_MEM=fabric): copies only, no
persistent kernel, every step bounded.

``python peer_fabric_smoke.py self``: every visible GPU alone: create + map + zero its uncached
FABRIC allocation, export the handle, import it back as a second mapping, write through one and
read through the other; the type the import reports. Then unmap + release.

``torchrun --nproc-per-node P [--nnodes ...] peer_fabric_smoke.py pair``: P ranks (any nodes):
``PeerBuffer`` as fabric, then as ipc (one node only, MUSE_SMOKE_IPC=1): every rank stores a
pattern into its slot of every peer's buffer (remote store), checks what its peers stored into its
own (local), reads every peer's own pattern (remote load); a gloo barrier between. Then the
collective release.

Refuses to run without HIP_VISIBLE_DEVICES (gpulock sets it).
"""

import os
import sys
import time
from datetime import timedelta

if not os.environ.get("HIP_VISIBLE_DEVICES"):
    sys.exit("refusing to touch a GPU outside gpulock (HIP_VISIBLE_DEVICES unset)")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from sgl_amd_mono.common import peer  # noqa: E402

SLOT = 1 << 18  # int32 words a writer's slot


def _view(addr, nbytes, dev):
    return torch.as_tensor(peer._DeviceBytes(addr, nbytes), device=dev).view(torch.int32)


def self_roundtrip():
    ok = True
    for i in range(torch.cuda.device_count()):
        dev = torch.device("cuda", i)
        torch.cuda.set_device(dev)
        t0 = time.time()
        fab = peer._FabricBuffer(dev)
        try:
            o = fab.create_own(4 * SLOT, 0)
            zero = int((_view(fab.va_of[0], 4 * SLOT, dev) != 0).sum())
            fab.import_peer(1, o["chunks"], o["handles"])
            a, b = _view(fab.va_of[0], 4 * SLOT, dev), _view(fab.va_of[1], 4 * SLOT, dev)
            pat = torch.arange(SLOT, dtype=torch.int32, device=dev) ^ 0x5A5A0000
            a.copy_(pat)
            torch.cuda.synchronize()
            bad1 = int((b != pat).sum())
            b.copy_(pat ^ 0x00FF00FF)
            torch.cuda.synchronize()
            bad2 = int((a != (pat ^ 0x00FF00FF)).sum())
            good = zero == 0 and bad1 == 0 and bad2 == 0
            ok &= good
            print(
                f"RESULT fabric_self gpu={i} size={fab.size} gran={fab.gran} chunks={len(fab.own_chunks)} "
                f"imported_types={sorted(set(fab.imported_types))} nonzero_after_create={zero} "
                f"bad_a2b={bad1} bad_b2a={bad2} s={time.time() - t0:.2f} {'PASS' if good else 'FAIL'}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"RESULT fabric_self gpu={i} FAIL {e!r}", flush=True)
        finally:
            torch.cuda.synchronize()
            fab.unmap_imports()
            fab.release_own()
    return ok


def _pair_once(kind, rank, world, dev):
    os.environ[peer.PEER_MEM_ENV] = kind
    t0 = time.time()
    pb = peer.PeerBuffer(4 * SLOT * (world + 1), dist.group.WORLD, rank, world, dev)
    t_make = time.time() - t0
    pb.bytes.zero_()
    torch.cuda.synchronize()
    dist.barrier()
    idx = torch.arange(SLOT, dtype=torch.int32, device=dev)

    def pat(w, o):
        return idx ^ ((w << 24) | (o << 16) | 0x5A00)

    addrs = pb.addresses.tolist()
    nb = 4 * SLOT * (world + 1)
    views = [_view(a, nb, dev) for a in addrs]
    views[rank][world * SLOT:].copy_(pat(rank, 0xFF))
    for p in range(world):  # remote store (p == rank: local)
        views[p][rank * SLOT:(rank + 1) * SLOT].copy_(pat(rank, p))
    torch.cuda.synchronize()
    dist.barrier()
    wr = [int((views[rank][w * SLOT:(w + 1) * SLOT] != pat(w, rank)).sum()) for w in range(world)]
    rd = [int((views[p][world * SLOT:] != pat(p, 0xFF)).sum()) for p in range(world)]  # remote load
    torch.cuda.synchronize()
    dist.barrier()
    good = not any(wr + rd)
    print(
        f"RESULT fabric_pair kind={kind} rank={rank}/{world} host={os.uname().nodename} gpu={dev.index} "
        f"info={pb.info} make_s={t_make:.2f} bad_written_by={wr} bad_read_from={rd} {'PASS' if good else 'FAIL'}",
        flush=True,
    )
    pb.close()
    return good


def pair():
    rank, local, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    dev = torch.device("cuda", local)
    torch.cuda.set_device(dev)
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=120))
    kinds = ["fabric"] + (["ipc"] if os.environ.get("MUSE_SMOKE_IPC") == "1" else [])
    ok = True
    for kind in kinds:
        try:
            ok &= _pair_once(kind, rank, world, dev)
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"RESULT fabric_pair kind={kind} rank={rank} FAIL {e!r}", flush=True)
    released = peer.release_fabric(dist.group.WORLD)
    flags = [None] * world
    dist.all_gather_object(flags, bool(ok))
    if rank == 0:
        print(f"RESULT fabric_pair_all world={world} released={released} {'PASS' if all(flags) else 'FAIL'}",
              flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return all(flags)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "self"
    sys.exit(0 if (self_roundtrip() if what == "self" else pair()) else 1)
