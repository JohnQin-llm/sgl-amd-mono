# SPDX-License-Identifier: Apache-2.0
"""The fabric ``PeerBuffer`` (SGLANG_AMD_MONO_PEER_MEM=fabric) on CPU: a fake HIP VMM
runtime and a fake process group of ranks on threads.

Checks: the default stays hipIpc; every rank maps every peer's allocation in rank
order; the own memory is zeroed on the own device before its handle leaves the rank;
the chunked create; a failure on one rank (create or import) refuses on every rank
and gives every mapping back; ``close`` keeps the memory; ``release_fabric`` releases
every import on every rank before any owner releases its own allocation.
"""

import contextlib
import ctypes
import threading
import types

import pytest
import torch

from sgl_amd_mono.common import peer

OOM = 2


class FakeVmm:
    """One fabric shared by every rank (thread): allocations, exported handles, maps."""

    def __init__(self, npes, max_chunk=None, fail_create_on=(), fail_import_on=()):
        self.lock = threading.Lock()
        self.npes = npes
        self.max_chunk = max_chunk
        self.fail_create_on, self.fail_import_on = set(fail_create_on), set(fail_import_on)
        self.next = 0x10
        self.allocs = {}  # alloc id -> {"owner": rank, "bytes": n, "released": bool}
        self.handles = {}  # handle -> (alloc id, rank holding the handle, imported)
        self.va = 0x7F0000000000
        self.reserved = {}  # va -> (rank, bytes)
        self.maps = {}  # address -> (handle, bytes, rank)
        self.events = []  # (what, rank, alloc id)
        self.memset = []  # (rank, address, bytes)
        self.exported_after_memset = []
        self.rank_of_thread = {}

    # the calling thread's rank
    @property
    def me(self):
        return self.rank_of_thread[threading.get_ident()]

    def _new(self):
        self.next += 1
        return self.next

    def hipGetLastError(self):
        return 0

    def hipDeviceSynchronize(self):
        return 0

    def hipGetErrorString(self, err):
        return f"fake hip error {err}".encode()

    def hipDeviceGetAttribute(self, out, attr, dev):
        assert attr == peer._ATTR_FABRIC_SUPPORTED
        out._obj.value = 1
        return 0

    def hipMemGetAllocationGranularity(self, out, prop, flag):
        out._obj.value = 2 << 20
        return 0

    def hipMemCreate(self, h, n, prop, flags):
        p = prop._obj
        assert p.type == peer._ALLOC_UNCACHED and p.requestedHandleTypes == peer._HANDLE_FABRIC
        with self.lock:
            if self.me in self.fail_create_on:
                return 1
            if self.max_chunk is not None and n > self.max_chunk:
                return OOM
            aid = self._new()
            self.allocs[aid] = {"owner": self.me, "bytes": n, "released": False}
            hd = self._new()
            self.handles[hd] = (aid, self.me, False)
            h._obj.value = hd
        return 0

    def hipMemExportToShareableHandle(self, out, h, kind, flags):
        assert kind == peer._HANDLE_FABRIC
        aid, _, _ = self.handles[h.value]
        owner = self.me
        own_vas = [a for a, (r, _) in self.reserved.items() if r == owner]
        self.exported_after_memset.append(any(r == owner and a in own_vas for r, a, _ in self.memset))
        fh = out._obj
        raw = aid.to_bytes(8, "little") + bytes(56)
        ctypes.memmove(ctypes.byref(fh), raw, 64)
        return 0

    def hipMemImportFromShareableHandle(self, h, fh_ptr, kind):
        raw = ctypes.string_at(fh_ptr, 64)
        aid = int.from_bytes(raw[:8], "little")
        with self.lock:
            if self.me in self.fail_import_on:
                return 1
            hd = self._new()
            self.handles[hd] = (aid, self.me, True)
            h._obj.value = hd
            self.events.append(("import", self.me, aid))
        return 0

    def hipMemGetAllocationPropertiesFromHandle(self, prop, h):
        prop._obj.type = peer._ALLOC_UNCACHED
        return 0

    def hipMemAddressReserve(self, out, size, align, addr, flags):
        with self.lock:
            va = self.va
            self.va += size + (64 << 20)
            self.reserved[va] = (self.me, size)
            out._obj.value = va
        return 0

    def hipMemMap(self, at, n, off, h, flags):
        with self.lock:
            self.maps[at.value] = (h.value, n, self.me)
        return 0

    def hipMemSetAccess(self, at, n, desc, count):
        d = desc._obj
        assert d.flags == peer._ACCESS_READ_WRITE and d.location.type == peer._LOCATION_DEVICE
        return 0

    def hipMemset(self, at, value, n):
        assert value == 0
        self.memset.append((self.me, at.value, n))
        return 0

    def hipMemUnmap(self, at, n):
        with self.lock:
            hd, _, _ = self.maps.pop(at.value)
            aid, _, imported = self.handles[hd]
            self.events.append(("unmap_import" if imported else "unmap_own", self.me, aid))
        return 0

    def hipMemAddressFree(self, va, n):
        with self.lock:
            del self.reserved[va.value]
        return 0

    def hipMemRelease(self, h):
        with self.lock:
            aid, _, imported = self.handles.pop(h.value)
            if not imported:
                self.allocs[aid]["released"] = True
            self.events.append(("release_import" if imported else "release_own", self.me, aid))
        return 0


class FakeDist:
    """all_gather_object / barriers of ``npes`` threads."""

    class Backend:
        GLOO = "gloo"

    def __init__(self, npes):
        self.npes = npes
        self.barrier_ = threading.Barrier(npes, timeout=20)
        self.slots = {}
        self.vmm = None

    def _rank(self):
        return self.vmm.me

    def all_gather_object(self, out, obj, group=None):
        r = self._rank()
        self.barrier_.wait()
        self.slots[r] = obj
        self.barrier_.wait()
        out[:] = [self.slots[i] for i in range(self.npes)]
        self.barrier_.wait()

    def get_backend(self, group=None):
        return "gloo"

    def monitored_barrier(self, group=None, timeout=None):
        self.barrier_.wait()

    def barrier(self, group=None):
        self.barrier_.wait()

    def get_rank(self, group=None):
        return self._rank()


class _View:
    def __init__(self, ptr, device):
        self.ptr, self.device = ptr, device

    def data_ptr(self):
        return self.ptr


def _fake_torch():
    t = types.SimpleNamespace(**{k: getattr(torch, k) for k in ("int64", "int32", "device")})
    t.as_tensor = lambda arr, device: _View(arr.__cuda_array_interface__["data"][0], device)
    t.tensor = lambda data, dtype, device=None: torch.tensor(data, dtype=dtype)
    t.cuda = types.SimpleNamespace(
        device=lambda index: contextlib.nullcontext(),
        synchronize=lambda index=None: None,
        current_device=lambda: 0,
    )
    return t


@pytest.fixture
def fabric(monkeypatch):
    def make(npes, **kw):
        vmm = FakeVmm(npes, **kw)
        fd = FakeDist(npes)
        fd.vmm = vmm
        monkeypatch.setenv(peer.PEER_MEM_ENV, "fabric")
        monkeypatch.setattr(peer, "_vmm", lambda: vmm)
        monkeypatch.setattr(peer, "hip_runtime", lambda: vmm)
        monkeypatch.setattr(peer, "dist", fd)
        monkeypatch.setattr(peer, "torch", _fake_torch())
        monkeypatch.setattr(peer, "_LIVE", [])
        monkeypatch.setattr(peer, "_RETIRED", [])
        return vmm

    return make


def _on_ranks(vmm, fn):
    """fn(rank) on one thread a rank; returns {rank: result or the exception}."""
    out = {}

    def body(r):
        vmm.rank_of_thread[threading.get_ident()] = r
        try:
            out[r] = fn(r)
        except Exception as e:  # noqa: BLE001
            out[r] = e

    ts = [threading.Thread(target=body, args=(r,)) for r in range(vmm.npes)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30)
        assert not t.is_alive(), "a rank hung"
    return out


def _owner_of(vmm, va, rank):
    """the rank that owns the allocation mapped at ``va`` in ``rank``'s address space"""
    hd, _, r = vmm.maps[va]
    assert r == rank
    return vmm.allocs[vmm.handles[hd][0]]["owner"]


def test_default_is_ipc(monkeypatch):
    monkeypatch.delenv(peer.PEER_MEM_ENV, raising=False)
    assert peer.peer_mem_kind() == "ipc"
    monkeypatch.setenv(peer.PEER_MEM_ENV, "FABRIC")
    assert peer.peer_mem_kind() == "fabric"
    monkeypatch.setenv(peer.PEER_MEM_ENV, "nvlink")
    with pytest.raises(ValueError):
        peer.peer_mem_kind()


@pytest.mark.parametrize("npes", [2, 4, 8])
def test_every_rank_maps_every_peer_in_rank_order(fabric, npes):
    vmm = fabric(npes)
    nbytes = (5 << 20) + 123
    out = _on_ranks(vmm, lambda r: peer.PeerBuffer(nbytes, None, r, npes, torch.device("cuda", 0)))
    for r, pb in out.items():
        assert isinstance(pb, peer.PeerBuffer), pb
        addrs = pb.addresses.tolist()
        assert len(addrs) == npes and len(set(addrs)) == npes
        assert addrs[r] == pb.local == pb.bytes.data_ptr()
        assert [_owner_of(vmm, a, r) for a in addrs] == list(range(npes))
        assert pb.info["mode"] == "fabric" and pb.info["size"] == 6 << 20
        assert pb.info["imported_types"] == [peer._ALLOC_UNCACHED]
    # every rank zeroed its own memory, whole, before it exported the handle
    assert sorted(r for r, _, n in vmm.memset if n == 6 << 20) == list(range(npes))
    assert all(vmm.exported_after_memset)


def test_chunked_create_maps_the_chunks_back_to_back(fabric):
    vmm = fabric(2, max_chunk=4 << 20)
    out = _on_ranks(vmm, lambda r: peer.PeerBuffer(10 << 20, None, r, 2, torch.device("cuda", 0)))
    for r, pb in out.items():
        assert pb.info["chunks"] == 3  # 10 MiB as 4 + 4 + 2 (2 MiB granules)
        for a in pb.addresses.tolist():
            at = [m for m, (_, _, rr) in vmm.maps.items() if rr == r and a <= m < a + (10 << 20)]
            assert sorted(at) == [a, a + (4 << 20), a + (8 << 20)]


@pytest.mark.parametrize("kind", ["create", "import"])
def test_a_failure_on_one_rank_refuses_on_every_rank_and_frees_everything(fabric, kind):
    vmm = fabric(4, **({"fail_create_on": [2]} if kind == "create" else {"fail_import_on": [1]}))
    out = _on_ranks(vmm, lambda r: peer.PeerBuffer(1 << 20, None, r, 4, torch.device("cuda", 0)))
    assert all(isinstance(e, peer.PeerMemoryError) for e in out.values()), out
    assert all(a["released"] for a in vmm.allocs.values())
    assert not vmm.maps and not vmm.reserved and not vmm.handles
    assert not peer._LIVE


def test_close_keeps_the_memory_and_release_drops_imports_before_owners(fabric):
    vmm = fabric(4)

    def life(r):
        a = peer.PeerBuffer(3 << 20, None, r, 4, torch.device("cuda", 0))
        b = peer.PeerBuffer(1 << 20, None, r, 4, torch.device("cuda", 0))
        a.close()
        a.close()
        assert not any(x["released"] for x in vmm.allocs.values() if x["owner"] == r)
        return peer.release_fabric(None)

    out = _on_ranks(vmm, life)
    assert all(v is True for v in out.values()), out
    assert all(a["released"] for a in vmm.allocs.values())
    assert not vmm.maps and not vmm.reserved and not vmm.handles
    # no owner releases an allocation before every importer unmapped and released it
    first_own = min(i for i, e in enumerate(vmm.events) if e[0] in ("unmap_own", "release_own"))
    last_import = max(i for i, e in enumerate(vmm.events) if e[0] in ("unmap_import", "release_import"))
    assert last_import < first_own


def test_one_rank_is_still_ipc(fabric, monkeypatch):
    """npes 1 (a rank's scratch) keeps the uncached hipExtMalloc buffer: nothing to share."""
    fabric(1)
    called = []
    monkeypatch.setattr(peer, "_alloc_uncached", lambda n: called.append(n) or 0x5000)
    pb = peer.PeerBuffer(4096, None, 0, 1, torch.device("cuda", 0))
    assert called == [4096] and pb.mode == "ipc" and pb.addresses.tolist() == [0x5000]


@pytest.mark.parametrize(
    "kinds",
    [("fabric", "ipc", "fabric", "fabric"), ("ipc", "fabric"), ("fabric", "bad"), ("bad", "bad"), ("ipc", "bad")],
)
def test_ranks_that_disagree_on_the_kind_all_refuse(fabric, monkeypatch, kinds):
    """A rank whose environment differs (or is not ipc / fabric) is refused by every
    rank after the first exchange, which both handshakes share: no rank hangs, and
    nothing stays mapped or allocated."""
    npes = len(kinds)
    vmm = fabric(npes)
    monkeypatch.setattr(peer, "_requested_kind", lambda: {"bad": "invalid (x)"}.get(kinds[vmm.me], kinds[vmm.me]))
    monkeypatch.setattr(peer, "_alloc_uncached", lambda n: 0x5000 + 0x1000 * vmm.me)
    monkeypatch.setattr(peer, "_handle", lambda ptr: b"h" * 64)
    out = _on_ranks(vmm, lambda r: peer.PeerBuffer(1 << 20, None, r, npes, torch.device("cuda", 0)))
    for r, e in out.items():
        assert isinstance(e, peer.PeerMemoryError) and "must agree" in str(e), (r, e)
        assert f"rank {npes - 1}: " in str(e)
    assert all(a["released"] for a in vmm.allocs.values())
    assert not vmm.maps and not vmm.reserved and not vmm.handles
    assert not peer._LIVE


def test_agreeing_ipc_ranks_still_share_ipc_buffers(fabric, monkeypatch):
    """The ipc handshake with the kind in its first exchange: every peer opened, in rank order."""
    vmm = fabric(3)
    monkeypatch.setattr(peer, "_requested_kind", lambda: "ipc")
    monkeypatch.setattr(peer, "_alloc_uncached", lambda n: 0x5000 + 0x1000 * vmm.me)
    monkeypatch.setattr(peer, "_handle", lambda ptr: ptr.to_bytes(64, "little"))
    monkeypatch.setattr(peer, "_open", lambda h: 0x90000 + int.from_bytes(h, "little"))

    def all_reduce(t, op=None, group=None):
        vmm_dist.barrier()

    vmm_dist = peer.dist
    monkeypatch.setattr(vmm_dist, "all_reduce", all_reduce, raising=False)
    monkeypatch.setattr(vmm_dist, "ReduceOp", types.SimpleNamespace(MIN="min"), raising=False)
    out = _on_ranks(vmm, lambda r: peer.PeerBuffer(4096, None, r, 3, torch.device("cuda", 0)))
    for r, pb in out.items():
        assert isinstance(pb, peer.PeerBuffer), pb
        want = [0x5000 + 0x1000 * p if p == r else 0x90000 + 0x5000 + 0x1000 * p for p in range(3)]
        assert pb.mode == "ipc" and pb.info == {"mode": "ipc"} and pb.addresses.tolist() == want
