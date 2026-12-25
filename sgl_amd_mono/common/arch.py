# SPDX-License-Identifier: Apache-2.0
"""The target the kernels build for, read once at import: its name, wave size and
the resident grid (one CTA a compute unit).

``SGLANG_AMD_MONO_ARCH`` / ``SGLANG_AMD_MONO_BLOCKS`` override what the device reports
(a compile-only build on a host without the GPU); otherwise the arch comes from
FlyDSL's compile target or the current device, and the grid from the device's
compute unit count. gfx950 keeps its fixed grid of 256.
"""

import functools
import os

GFX950_BLOCKS = 256


@functools.cache
def _device():
    try:
        import torch

        if torch.cuda.is_available() and torch.version.hip:
            return torch.cuda.get_device_properties(torch.cuda.current_device())
    except Exception:  # no torch, no device: the overrides decide
        pass
    return None


def _arch() -> str:
    for var in ("SGLANG_AMD_MONO_ARCH", "FLYDSL_COMPILE_ARCH", "FLYDSL_GPU_ARCH"):
        v = os.environ.get(var)
        if v:
            return v.split(":")[0]
    d = _device()
    return d.gcnArchName.split(":")[0] if d is not None else "gfx950"


ARCH = _arch()
GFX1250 = ARCH.startswith("gfx125")
WAVE = 32 if GFX1250 else 64


NORETRY_PATH = "/sys/module/amdgpu/parameters/noretry"


def _noretry() -> str:
    """The amdgpu driver's ``noretry`` ("1": a page fault is fatal, never replayed), or why it is unreadable."""
    try:
        with open(NORETRY_PATH) as f:
            return f.read().strip()
    except OSError as e:
        return f"unreadable ({e})"


def xnack_recipe_errors(gfx1250: bool, no_xcnt: bool, noretry: str, env) -> list:
    """Why this process cannot build or run its XNACK codegen (``XNACK_CODEGEN``); empty when it can."""
    cg = env.get("LLVM_GFX1250_ANY_XNACK_CODEGEN")
    if not gfx1250:
        return []
    if not no_xcnt:
        return [f"LLVM_GFX1250_ANY_XNACK_CODEGEN={cg} without SGLANG_AMD_MONO_NO_XCNT=1"] if cg == "0" else []
    why = [f"{NORETRY_PATH} = {noretry!r} (need '1')"] if noretry != "1" else []
    if env.get("HSA_XNACK", "0") == "1":
        why.append("HSA_XNACK=1 (need unset or 0)")
    if cg not in (None, "0"):
        why.append(f"LLVM_GFX1250_ANY_XNACK_CODEGEN={cg} (need unset or 0)")
    return why


# SGLANG_AMD_MONO_NO_XCNT=1 (opt-in): build gfx1250 code without XNACK replay safety, i.e.
# no ``s_wait_xcnt`` before each register reuse. FlyDSL's LLVM reads LLVM_GFX1250_ANY_XNACK_CODEGEN
# when it builds the gfx1250 subtarget; the setting is process-wide (every FlyDSL kernel of the
# process). The recipe is explicit: the setting alone picks the codegen (``XNACK_CODEGEN``, in every
# build's cache key: ``plan.key_tuple``), and a process that asks for it where a fault could be
# replayed (the driver's retry on, HSA_XNACK=1), or sets the codegen variable apart from it, fails
# here, at build and at serve alike, instead of building the other codegen under this one's name.
NO_XCNT = GFX1250 and os.environ.get("SGLANG_AMD_MONO_NO_XCNT", "0") == "1"
XNACK_CODEGEN = "off" if NO_XCNT else "safe"
_why = xnack_recipe_errors(GFX1250, NO_XCNT, _noretry() if NO_XCNT else "", os.environ)
if _why:
    raise RuntimeError(f"gfx1250 XNACK codegen {XNACK_CODEGEN!r} (SGLANG_AMD_MONO_NO_XCNT): " + "; ".join(_why))
if NO_XCNT:
    os.environ["LLVM_GFX1250_ANY_XNACK_CODEGEN"] = "0"


def _blocks() -> int:
    v = os.environ.get("SGLANG_AMD_MONO_BLOCKS")
    if v:
        return int(v)
    if not GFX1250:
        return GFX950_BLOCKS
    d = _device()
    if d is None:
        raise RuntimeError(
            f"{ARCH}: no device to size the resident grid; set SGLANG_AMD_MONO_BLOCKS"
        )
    return d.multi_processor_count


BLOCKS = _blocks()
