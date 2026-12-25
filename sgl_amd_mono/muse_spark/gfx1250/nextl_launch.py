# SPDX-License-Identifier: Apache-2.0
"""NEXTL F-d: launch the consumer layer builds (``layer.NEXTL``, kernel symbols with ``_nx3``) with the AQL packet's
barrier bit clear (``hipExtAnyOrderLaunch``), in process.

FlyDSL 0.5.0 compiles each launcher's host side into an MLIR ExecutionEngine whose code calls the runtime symbol
``mgpuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra)`` (libfly_jit_runtime.so, which forwards the
same arguments to ``hipModuleLaunchKernel``: no launch flags). ``install()`` wraps FlyDSL's
``CompiledArtifact._ensure_engine``: an artifact whose compiled IR names an ``_nx3`` kernel gets an engine in which
``mgpuLaunchKernel`` is registered (before ``initialize``) as ``_launch`` below, which calls
``hipExtModuleLaunchKernel(..., flags=hipExtAnyOrderLaunch)`` with the same function, sizes, stream and kernel
arguments. HIP keeps the flag for graph-captured kernels (clr b91bd4bf7b2, in ROCm 10.1), so a graph replays the
launch any-order too. Every other artifact is untouched, and nothing is installed unless the knob asks for it.

Why this is safe for the consumer builds only: an ``_nx3`` launch's CTAs may start on the CUs the previous launch frees
before it ends. The previous launch is fully resident (one CTA a CU: 256 VGPR / 308 KB LDS), the consumer's only reads
of the previous launch's late outputs wait on its ``k1_done`` flags with device-scope loads, and the any-order probe
(analysis/nextl_tools/nextl_ao.cpp, node-a) found in-order dispatch at full occupancy and no stale reads.
"""

import ctypes
import os
import threading

ANYORDER = 0x01  # hipExtAnyOrderLaunch
PATTERN = "_nx3"  # layer.build_layer's name suffix of the NEXTL consumer builds

_lock = threading.Lock()
_state = {"installed": False, "launches": 0, "errors": 0, "kernels": []}
_hip = None
_ext = None
_cb = None


def _load_hip():
    global _hip, _ext
    if _ext is not None:
        return
    for name in ("libamdhip64.so", "libamdhip64.so.7"):
        try:
            _hip = ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            continue
    if _hip is None:
        raise RuntimeError("NEXTL: libamdhip64 not found")
    f = _hip.hipExtModuleLaunchKernel
    f.restype = ctypes.c_int
    f.argtypes = [
        ctypes.c_void_p,  # hipFunction_t
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,  # global work size (work-items)
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,  # block
        ctypes.c_size_t,  # dynamic LDS bytes
        ctypes.c_void_p,  # stream
        ctypes.c_void_p, ctypes.c_void_p,  # kernelParams, extra
        ctypes.c_void_p, ctypes.c_void_p,  # start / stop events
        ctypes.c_uint32,  # flags
    ]  # fmt: skip
    _ext = f


# mgpuLaunchKernel's C signature (libfly_jit_runtime.so: intptr_t sizes, int32 smem)
_PROTO = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ctypes.c_int32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
)  # fmt: skip


def _rank() -> str:
    return os.environ.get("RANK", os.environ.get("LOCAL_RANK", "?"))


def _launch(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
    if not f:
        return
    rc = _ext(f, gx * bx, gy * by, gz * bz, bx, by, bz, smem, stream, params, extra, None, None, ANYORDER)
    with _lock:
        _state["launches"] += 1
        n = _state["launches"]
        if rc:
            _state["errors"] += 1
        e = _state["errors"]
    if rc:
        # (mgpuLaunchKernel prints and returns too: the caller's next HIP call or the guard sees the failure)
        print(f"NEXTL: hipExtModuleLaunchKernel failed rc={rc}", flush=True)
    if n & (n - 1) == 0:
        # the proof a run took the any-order path (host launches: eager calls + graph captures; a replay calls nothing):
        # one line at launches 1, 2, 4, 8, ... a rank
        print(f"NEXTL_AO rank {_rank()} any-order launches {n} errors {e}", flush=True)


def _report():
    if _state["installed"]:
        print(f"NEXTL_AO rank {_rank()} exit: any-order launches {_state['launches']} errors {_state['errors']} "
              f"launchers {len(_state['kernels'])}", flush=True)


def stats() -> dict:
    with _lock:
        return dict(_state, kernels=list(_state["kernels"]))


def install() -> None:
    """Wrap FlyDSL's CompiledArtifact._ensure_engine once (idempotent)."""
    global _cb
    with _lock:
        if _state["installed"]:
            return
        _load_hip()
        _cb = _PROTO(_launch)  # (kept alive here: the engines hold its address)
        addr = ctypes.cast(_cb, ctypes.c_void_p)  # (raw_register_runtime reads ``.value``)
        from flydsl.compiler import jit_executor as je

        orig_ensure = je.CompiledArtifact._ensure_engine
        orig_engine = je.ExecutionEngine

        class _AnyOrderEngine(orig_engine):
            def initialize(self):
                # before the host code is materialized: its mgpuLaunchKernel resolves to ours
                self.raw_register_runtime("mgpuLaunchKernel", addr)
                return super().initialize()

        tls = threading.local()

        def ensure_engine(self):
            # (the AO switch is read when the engine is built, not at install: mb8 runs several arms in one process,
            # each under its own environment, and an ordered arm's _nx3 artifacts must keep the ordered launch)
            if (
                self._engine is not None
                or PATTERN not in self._ir_text
                or os.environ.get("SGLANG_AMD_MONO_MUSE_NEXTL_AO", "1") == "0"
            ):
                return orig_ensure(self)
            # (the artifact's _ensure_engine builds its engine with jit_executor.ExecutionEngine: this thread's
            # build of an _nx3 artifact takes the subclass; FlyDSL serializes the build under the artifact's lock)
            tls.on = True
            je.ExecutionEngine = _AnyOrderEngine
            try:
                orig_ensure(self)
            finally:
                je.ExecutionEngine = orig_engine
                tls.on = False
            with _lock:
                _state["kernels"].append(self._entry)
            print(f"NEXTL: rank {_rank()} any-order launcher for artifact entry {self._entry}", flush=True)

        je.CompiledArtifact._ensure_engine = ensure_engine
        _state["installed"] = True
        import atexit

        atexit.register(_report)


def maybe_install() -> bool:
    """Install when the knob asks for it: SGLANG_AMD_MONO_MUSE_NEXTL_FD=1 and SGLANG_AMD_MONO_MUSE_NEXTL_AO != 0."""
    if os.environ.get("SGLANG_AMD_MONO_MUSE_NEXTL_FD", "0") == "1" and os.environ.get(
        "SGLANG_AMD_MONO_MUSE_NEXTL_AO", "1"
    ) != "0":
        install()
        return True
    return False
