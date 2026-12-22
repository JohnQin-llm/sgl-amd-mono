"""Symmetric peer memory for in-kernel TP collectives, through this process's HIP runtime.

``create_shared_buffer`` supports only CUDA. Construction is collective, and all
ranks refuse together.

Two kinds of peer memory, picked by SGLANG_AMD_MONO_PEER_MEM (every rank the same):
- ``ipc`` (default): an uncached ``hipExtMallocWithFlags`` buffer a rank, opened by
  its peers through hipIpc handles. One host only.
- ``fabric``: an uncached VMM allocation a rank (``hipMemCreate`` with FABRIC
  handles), imported and mapped by every peer. Spans the hosts of one gfx1250
  UALink / UALoE vPod. Both give the kernels the same int64 address table.

Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License,
Copyright (C) 2026, Advanced Micro Devices, Inc.): atom/mono/runtime/peer_memory.py.
The fabric path follows SGLang's ``hip_vmm_utils.HipSymmetricBuffer``.
"""

from __future__ import annotations

import ctypes
import functools
import os
from datetime import timedelta

import torch
import torch.distributed as dist

_IPC_HANDLE_BYTES = 64
_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1
_DEVICE_MALLOC_UNCACHED = 0x3
# a peer maps an IPC handle in 2 MiB granules, so a partial last granule faults there
_GRANULE = 2 << 20
# closed buffers and their peer mappings, kept until the process exits: on MI355X, pages
# a kernel had used uncached, once freed and reused by ordinary allocations, gave later
# kernels stale cache lines (64-byte runs of zeros or older values)
_RETIRED: list = []


class PeerMemoryError(RuntimeError):
    """The peer handshake failed on this or another rank."""


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * _IPC_HANDLE_BYTES)]


@functools.cache
def hip_runtime():
    """The HIP runtime this process loaded (torch's), not a second copy."""
    path = None
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64" in line:
                path = line.split()[-1]
                break
    lib = ctypes.CDLL(path or "libamdhip64.so", mode=ctypes.RTLD_GLOBAL)
    sig = {
        "hipExtMallocWithFlags": [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ],
        "hipMemset": [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t],
        "hipFree": [ctypes.c_void_p],
        "hipIpcGetMemHandle": [ctypes.POINTER(_IpcHandle), ctypes.c_void_p],
        "hipIpcOpenMemHandle": [
            ctypes.POINTER(ctypes.c_void_p),
            _IpcHandle,
            ctypes.c_uint,
        ],
        "hipIpcCloseMemHandle": [ctypes.c_void_p],
        "hipGetErrorString": [ctypes.c_int],
    }
    for name, args in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = ctypes.c_char_p if name == "hipGetErrorString" else ctypes.c_int
    return lib


def _check(err: int, what: str) -> None:
    if err:
        msg = hip_runtime().hipGetErrorString(err)
        raise RuntimeError(f"{what}: {msg.decode() if msg else err}")


def _alloc_uncached(nbytes: int) -> int:
    size = -(-nbytes // _GRANULE) * _GRANULE
    ptr = ctypes.c_void_p()
    _check(
        hip_runtime().hipExtMallocWithFlags(
            ctypes.byref(ptr), size, _DEVICE_MALLOC_UNCACHED
        ),
        "hipExtMallocWithFlags",
    )
    _check(hip_runtime().hipMemset(ptr, 0, size), "hipMemset")
    return int(ptr.value)


def _handle(ptr: int) -> bytes:
    h = _IpcHandle()
    _check(
        hip_runtime().hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(ptr)),
        "hipIpcGetMemHandle",
    )
    return bytes(ctypes.string_at(ctypes.byref(h), _IPC_HANDLE_BYTES))


def _open(handle: bytes) -> int:
    h = _IpcHandle()
    ctypes.memmove(ctypes.byref(h), handle, _IPC_HANDLE_BYTES)
    out = ctypes.c_void_p()
    _check(
        hip_runtime().hipIpcOpenMemHandle(
            ctypes.byref(out), h, _IPC_MEM_LAZY_ENABLE_PEER_ACCESS
        ),
        "hipIpcOpenMemHandle",
    )
    return int(out.value)


class _DeviceBytes:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


# ------------------------------------------------------------------ fabric (VMM)
PEER_MEM_ENV = "SGLANG_AMD_MONO_PEER_MEM"
# hip_runtime_api.h / driver_types.h
_ALLOC_UNCACHED = 0x40000000  # hipMemAllocationTypeUncached
_HANDLE_FABRIC = 0x8  # hipMemHandleTypeFabric
_ATTR_FABRIC_SUPPORTED = 95  # hipDeviceAttributeHandleTypeFabricSupported
_FABRIC_HANDLE_BYTES = 64
_LOCATION_DEVICE = 1
_ACCESS_READ_WRITE = 3
_GRANULARITY_RECOMMENDED = 0x1
_ERROR_OUT_OF_MEMORY = 2
_MIN_CHUNK = 2 << 20
_TEARDOWN_TIMEOUT_S = 60.0
# every fabric allocation this process made, in creation order (the same on every rank), until
# ``release_fabric`` gives it back
_LIVE: list = []


def peer_mem_kind() -> str:
    """``ipc`` (default) or ``fabric``, from SGLANG_AMD_MONO_PEER_MEM."""
    kind = os.environ.get(PEER_MEM_ENV, "ipc").strip().lower() or "ipc"
    if kind not in ("ipc", "fabric"):
        raise ValueError(f"{PEER_MEM_ENV}={kind!r}: expected ipc or fabric")
    return kind


def _requested_kind() -> str:
    """``peer_mem_kind()``, or the error of a bad setting: such a rank still joins the
    first exchange, so every rank refuses together instead of waiting on it."""
    try:
        return peer_mem_kind()
    except ValueError as err:
        return f"invalid ({err})"


def _kind_disagreement(kinds: list) -> str | None:
    """Why the ranks cannot share buffers of the kinds they asked for (None: they can).
    A rank whose environment differs would run the other handshake and hang the rest."""
    if len(set(kinds)) == 1 and kinds[0] in ("ipc", "fabric"):
        return None
    return f"{PEER_MEM_ENV}: the ranks must agree on ipc or fabric, they asked for " + ", ".join(
        f"rank {r}: {k}" for r, k in enumerate(kinds)
    )


class _MemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _MemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
    ]


class _MemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _MemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _MemAllocFlags),
    ]


class _MemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _MemLocation), ("flags", ctypes.c_int)]


class _FabricHandle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * _FABRIC_HANDLE_BYTES)]


@functools.cache
def _vmm():
    """``hip_runtime()`` with the VMM entry points typed."""
    lib = hip_runtime()
    vp, sz, ull = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulonglong
    sig = {
        "hipGetLastError": [],
        "hipDeviceSynchronize": [],
        "hipDeviceGetAttribute": [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int],
        "hipMemGetAllocationGranularity": [
            ctypes.POINTER(sz), ctypes.POINTER(_MemAllocationProp), ctypes.c_int
        ],
        "hipMemCreate": [ctypes.POINTER(vp), sz, ctypes.POINTER(_MemAllocationProp), ull],
        "hipMemExportToShareableHandle": [vp, vp, ctypes.c_int, ull],
        "hipMemImportFromShareableHandle": [ctypes.POINTER(vp), vp, ctypes.c_int],
        "hipMemGetAllocationPropertiesFromHandle": [ctypes.POINTER(_MemAllocationProp), vp],
        "hipMemAddressReserve": [ctypes.POINTER(vp), sz, sz, vp, ull],
        "hipMemMap": [vp, sz, sz, vp, ull],
        "hipMemSetAccess": [vp, sz, ctypes.POINTER(_MemAccessDesc), sz],
        "hipMemUnmap": [vp, sz],
        "hipMemAddressFree": [vp, sz],
        "hipMemRelease": [vp],
    }
    for name, args in sig.items():
        fn = getattr(lib, name, None)
        if fn is None and name in _VMM_OPTIONAL:
            continue
        if fn is None:
            raise RuntimeError(f"the HIP runtime has no {name}")
        fn.argtypes = args
        fn.restype = ctypes.c_int
    return lib


_VMM_OPTIONAL = ("hipMemGetAllocationPropertiesFromHandle",)  # (diagnostics only)


def fabric_supported(device_index: int) -> bool:
    """Whether the device can export FABRIC handles."""
    out = ctypes.c_int(0)
    if _vmm().hipDeviceGetAttribute(ctypes.byref(out), _ATTR_FABRIC_SUPPORTED, device_index):
        _vmm().hipGetLastError()
        return False
    return out.value != 0


class _FabricBuffer:
    """One rank's side of a fabric buffer: its own chunks (``hipMemCreate``), every
    rank's mapping in this process (``vas``, rank order) and the imported handles."""

    def __init__(self, device: torch.device):
        self.index = device.index if device.index is not None else torch.cuda.current_device()
        self.size = self.gran = 0
        self.own: list[tuple[int, int]] = []  # (handle, bytes) of this rank's chunks
        self.own_chunks: list[int] = []
        self.imported: list[int] = []  # handles
        self.imported_types: list[int] = []  # hipMemAllocationType each import reports (-1: unknown)
        self.rank = -1
        self.va_of: dict[int, int] = {}  # rank -> mapped address
        self._maps: dict[int, list[tuple[int, int]]] = {}  # rank -> [(address, bytes)]
        self.released = False

    @property
    def vas(self) -> list[int]:
        return [self.va_of[r] for r in range(len(self.va_of))]

    def _prop(self) -> _MemAllocationProp:
        prop = _MemAllocationProp()
        prop.type = _ALLOC_UNCACHED
        prop.requestedHandleTypes = _HANDLE_FABRIC
        prop.location.type = _LOCATION_DEVICE
        prop.location.id = self.index
        return prop

    def create_own(self, nbytes: int, rank: int) -> dict:
        lib = _vmm()
        self.rank = rank
        if not fabric_supported(self.index):
            raise RuntimeError(f"device {self.index} does not support FABRIC handles")
        prop = self._prop()
        gran = ctypes.c_size_t()
        _check(
            lib.hipMemGetAllocationGranularity(
                ctypes.byref(gran), ctypes.byref(prop), _GRANULARITY_RECOMMENDED
            ),
            "hipMemGetAllocationGranularity",
        )
        self.gran = max(int(gran.value), 1)
        self.size = -(-max(nbytes, 1) // self.gran) * self.gran
        self._create(prop)
        self.va_of[rank] = self._map(rank, [h for h, _ in self.own], self.own_chunks)
        # zero the own memory on the own device, done before any peer learns the handle
        with torch.cuda.device(self.index):
            _check(lib.hipMemset(ctypes.c_void_p(self.va_of[rank]), 0, self.size), "hipMemset")
            _check(lib.hipDeviceSynchronize(), "hipDeviceSynchronize")
        handles = []
        for h, _ in self.own:
            fh = _FabricHandle()
            _check(
                lib.hipMemExportToShareableHandle(
                    ctypes.byref(fh), ctypes.c_void_p(h), _HANDLE_FABRIC, 0
                ),
                "hipMemExportToShareableHandle(FABRIC)",
            )
            handles.append(bytes(fh.data))
        return {"nbytes": nbytes, "size": self.size, "chunks": list(self.own_chunks), "handles": handles}

    def _create(self, prop: _MemAllocationProp) -> None:
        """``self.size`` bytes as one handle, else as smaller chunks mapped back to back.

        Some amdgpu drivers check a VA-less VRAM allocation's ``[0, size)`` against
        the process's SVM ranges, so once SVM memory sits low in the address space
        every allocation reaching it fails as out of memory; smaller chunks stay
        under it (SGLang's ``HipSymmetricBuffer._create``)."""
        lib = _vmm()
        chunk = self.size
        while True:
            made: list[tuple[int, int]] = []
            err, done = 0, 0
            while done < self.size:
                n = min(chunk, self.size - done)
                h = ctypes.c_void_p()
                err = lib.hipMemCreate(ctypes.byref(h), n, ctypes.byref(prop), 0)
                if err:
                    break
                made.append((int(h.value), n))
                done += n
            if not err:
                self.own = made
                self.own_chunks = [n for _, n in made]
                return
            for h, _ in made:
                lib.hipMemRelease(ctypes.c_void_p(h))
            if err != _ERROR_OUT_OF_MEMORY or chunk <= _MIN_CHUNK:
                _check(err, f"hipMemCreate({chunk} of {self.size} bytes)")
            lib.hipGetLastError()  # torch's next launch check would report it as its own
            chunk = max(_MIN_CHUNK, chunk // 2 // self.gran * self.gran)

    def _map(self, rank: int, handles: list[int], sizes: list[int]) -> int:
        lib = _vmm()
        va = ctypes.c_void_p()
        _check(
            lib.hipMemAddressReserve(ctypes.byref(va), self.size, self.gran, None, 0),
            "hipMemAddressReserve",
        )
        base = int(va.value)
        mapped: list[tuple[int, int]] = []
        self._maps[rank] = mapped
        self.va_of.setdefault(rank, base)
        desc = _MemAccessDesc()
        desc.location.type = _LOCATION_DEVICE
        desc.location.id = self.index
        desc.flags = _ACCESS_READ_WRITE
        at = base
        for h, n in zip(handles, sizes):
            _check(lib.hipMemMap(ctypes.c_void_p(at), n, 0, ctypes.c_void_p(h), 0), "hipMemMap")
            mapped.append((at, n))
            _check(
                lib.hipMemSetAccess(ctypes.c_void_p(at), n, ctypes.byref(desc), 1),
                "hipMemSetAccess",
            )
            at += n
        return base

    def import_peer(self, peer: int, sizes: list[int], handles: list[bytes]) -> None:
        lib = _vmm()
        if len(sizes) != len(handles) or sum(sizes) != self.size:
            raise RuntimeError(f"rank {peer} offers chunks {sizes} for {self.size} bytes")
        got = []
        for raw in handles:
            fh = _FabricHandle.from_buffer_copy(raw)
            h = ctypes.c_void_p()
            _check(
                lib.hipMemImportFromShareableHandle(
                    ctypes.byref(h), ctypes.cast(ctypes.byref(fh), ctypes.c_void_p), _HANDLE_FABRIC
                ),
                f"hipMemImportFromShareableHandle(FABRIC, rank {peer})",
            )
            self.imported.append(int(h.value))
            got.append(int(h.value))
            prop = _MemAllocationProp()
            query = getattr(lib, "hipMemGetAllocationPropertiesFromHandle", None)
            if query is None or query(ctypes.byref(prop), h):
                lib.hipGetLastError()
                self.imported_types.append(-1)
            else:
                self.imported_types.append(int(prop.type))
        self._map(peer, got, sizes)

    def _unmap(self, ranks) -> None:
        lib = _vmm()
        for r in ranks:
            mapped = self._maps.pop(r, None)
            if mapped is None:
                continue
            for at, n in mapped:
                lib.hipMemUnmap(ctypes.c_void_p(at), n)
            lib.hipMemAddressFree(ctypes.c_void_p(self.va_of[r]), self.size)

    def unmap_imports(self) -> None:
        self._unmap([r for r in list(self._maps) if r != self.rank])
        lib = _vmm()
        for h in self.imported:
            lib.hipMemRelease(ctypes.c_void_p(h))
        self.imported = []

    def release_own(self) -> None:
        self._unmap(list(self._maps))
        lib = _vmm()
        for h, _ in self.own:
            lib.hipMemRelease(ctypes.c_void_p(h))
        self.own = []
        self.released = True

    def drop_unshared(self) -> None:
        """The handshake failed before any peer imported: give this rank's memory back."""
        self.unmap_imports()
        self.release_own()
        if self in _LIVE:
            _LIVE.remove(self)


def _teardown_barrier(group, timeout_s: float) -> bool:
    try:
        if dist.get_backend(group) == dist.Backend.GLOO:
            dist.monitored_barrier(group=group, timeout=timedelta(seconds=timeout_s))
        else:
            dist.barrier(group=group)
        return True
    except Exception:  # noqa: BLE001 - a peer that never arrives: leave the memory to process exit
        return False


def release_fabric(group, buffers=None, timeout_s: float = _TEARDOWN_TIMEOUT_S) -> bool:
    """Give back fabric peer memory (collective, every rank, the same buffers): the
    device drains, a barrier, every rank unmaps and releases its imports, a barrier,
    every rank unmaps and releases its own. Default: every fabric buffer this process
    made, live or closed. Call it only when no kernel will touch them again. A peer
    that does not reach a barrier within ``timeout_s`` leaves the rest mapped until
    process exit (returns False), so no exporter frees memory a peer still maps.

    Serving never calls it: like the ipc path's retired buffers, fabric buffers live
    as long as the process. The kernel tests that make fabric buffers (tpn_dist,
    peer_fabric_smoke, the TP8 and tpn spawn workers) call it before their process
    group goes away."""
    bufs = [b for b in (_LIVE if buffers is None else buffers) if not b.released]
    for index in sorted({b.index for b in bufs}):
        torch.cuda.synchronize(index)
    if not _teardown_barrier(group, timeout_s):
        return False
    for b in bufs:
        b.unmap_imports()
    if not _teardown_barrier(group, timeout_s):
        return False
    for b in bufs:
        b.release_own()
        if b in _LIVE:
            _LIVE.remove(b)
    return True


class PeerBuffer:
    """One uncached buffer a rank and every peer's address (``addresses``, int64
    on the device). ``group`` is a CPU (gloo) group of the ``npes`` ranks.

    ``local`` is this rank's own buffer, ``bytes`` a uint8 view of it on ``device``
    (zero it there: a host never touches peer memory)."""

    mode = "ipc"  # or "fabric"

    def __init__(self, nbytes: int, group, rank: int, npes: int, device: torch.device):
        self.rank = rank
        # every rank's kind travels in the first exchange of either handshake (the same
        # collective in both), so a rank that asked for another kind is refused by all
        kind = _requested_kind() if npes > 1 else "ipc"
        if kind == "fabric":
            self._init_fabric(nbytes, group, rank, npes, torch.device(device))
            return
        self.local = _alloc_uncached(nbytes)
        # a view, not an owner of the memory under it
        self.bytes = torch.as_tensor(_DeviceBytes(self.local, nbytes), device=device)
        self._opened: list[int] = []
        addresses = [self.local]
        if npes > 1:
            handles: list = [None] * npes
            dist.all_gather_object(handles, (kind, nbytes, _handle(self.local)), group=group)
            why = _kind_disagreement([h[0] for h in handles])
            if why:
                self.close()
                raise PeerMemoryError(why)
            addresses, failure = [], None
            try:
                for peer, (_, size, handle) in enumerate(handles):
                    if size != nbytes:
                        raise RuntimeError(
                            f"rank {peer} offers {size} bytes, this rank {nbytes}: "
                            "the ranks build their buffers in different orders"
                        )
                    if peer == rank:
                        addresses.append(self.local)
                    else:
                        base = _open(handle)
                        self._opened.append(base)
                        addresses.append(base)
            except RuntimeError as err:  # every rank must still reach the agreement
                failure = err
            ok = torch.tensor([int(failure is None)], dtype=torch.int32)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
            if not ok.item():
                self.close()
                raise PeerMemoryError(
                    f"peer memory handshake failed on {'this' if failure else 'another'} rank"
                ) from failure
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)
        self.info = {"mode": "ipc"}

    def close(self) -> None:
        """Drop the buffer, keeping its memory and peer mappings in ``_RETIRED``
        (idempotent). A fabric buffer's memory goes back only through the
        collective ``release_fabric``."""
        if self.local:
            if self.mode == "fabric":
                _RETIRED.append(self._fabric)
                self._fabric = None
                self.bytes, self.local, self._opened = None, 0, []
                return
            _RETIRED.append((self.local, self._opened))
            self.bytes, self.local, self._opened = None, 0, []

    # ------------------------------------------------------------ fabric
    def _init_fabric(self, nbytes: int, group, rank: int, npes: int, device: torch.device) -> None:
        """Every rank: create, map and zero its own allocation (on its own device),
        export it; exchange the handles; import and map every peer's. Every rank
        learns every rank's outcome after each phase, so all refuse together."""
        self.mode = "fabric"
        self._opened = []
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        fab = _FabricBuffer(device)
        self._fabric = fab
        _LIVE.append(fab)
        try:
            outcome: object = fab.create_own(nbytes, rank)
        except Exception as err:  # noqa: BLE001 - every rank must still reach the agreement
            outcome = f"rank {rank}: {err!r}"
        gathered: list = [None] * npes
        dist.all_gather_object(gathered, ("fabric", outcome), group=group)
        why = _kind_disagreement([g[0] for g in gathered])
        if why:
            fab.drop_unshared()
            raise PeerMemoryError(why)
        outcomes = [g[1] for g in gathered]
        errors = [o for o in outcomes if isinstance(o, str)]
        sizes = {(o["nbytes"], o["size"]) for o in outcomes if not isinstance(o, str)}
        if errors or len(sizes) != 1:
            fab.drop_unshared()
            raise PeerMemoryError(
                "fabric peer memory: "
                + ("; ".join(errors) if errors else f"the ranks offer different sizes {sorted(sizes)}: "
                   "they build their buffers in different orders")
            )
        failure = None
        try:
            for peer, o in enumerate(outcomes):
                if peer != rank:
                    fab.import_peer(peer, o["chunks"], o["handles"])
            self.local = fab.vas[rank]
            # a view, not an owner of the memory under it
            self.bytes = torch.as_tensor(_DeviceBytes(self.local, nbytes), device=device)
            if self.bytes.device != device or self.bytes.data_ptr() != self.local:
                raise RuntimeError(
                    f"the view landed on {self.bytes.device} @ {self.bytes.data_ptr():#x}, "
                    f"not {device} @ {self.local:#x}"
                )
        except Exception as err:  # noqa: BLE001 - every rank must still reach the agreement
            failure = f"rank {rank}: {err!r}"
            self.bytes, self.local = None, 0
        failures: list = [None] * npes
        dist.all_gather_object(failures, failure, group=group)
        failed = [f for f in failures if f is not None]
        if failed:
            # no kernel has run on these mappings yet: drop them collectively
            release_fabric(group, buffers=[fab])
            raise PeerMemoryError("fabric peer mapping failed: " + "; ".join(failed))
        self.addresses = torch.tensor(fab.vas, dtype=torch.int64, device=device)
        self.info = {
            "mode": "fabric",
            "size": fab.size,
            "granularity": fab.gran,
            "chunks": len(fab.own_chunks),
            "imported_types": sorted(set(fab.imported_types)),
        }
