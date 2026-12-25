# SPDX-License-Identifier: Apache-2.0
"""CPU-only compile + ISA gate of the fabric collectives (``common/xfab_kernels.py``): no GPU.

    COMPILE_ONLY=1 HIP_VISIBLE_DEVICES=-1 FLYDSL_COMPILE_ARCH=gfx1250 FLYDSL_GPU_ARCH=gfx1250 GPU_ARCHS=gfx1250 \\
    SGLANG_AMD_MONO_ARCH=gfx1250 SGLANG_AMD_MONO_BLOCKS=256 PYTHONHASHSEED=0 FLYDSL_RUNTIME_CACHE_DIR=<fresh dir> \\
    python3 -B test/kernels/xfab_cpuc.py [W ...]

Compiles every launch (W = 8 by default; stop on and off), then reads each cached object's
disassembly: scratch ops (must be 0), VGPRs / SGPRs, s_wait_xcnt, and the forms the design
forbids: whole-cache global_wb / global_inv, prefetches (s_prefetch_*, global_prefetch) other than
the compiler's one kernel-entry global_prefetch_b8 SCOPE_SE (the served form), TDM (tensor_load /
tensor_store), atomics. Counts the realtime reads (the guard's clock) and
SCOPE_SYS buffer loads (the polls). Prints one CPUC line a kernel and XF_CPUC PASS / FAIL.
"""

import glob
import hashlib
import os
import pickle
import re
import subprocess
import sys
import tempfile

LLVM = os.environ.get("XF_LLVM", "/opt/rocm/llvm/bin")


def _elf(ir: str) -> bytes | None:
    m = re.search(r'bin = "((?:[^"\\]|\\.)*)"', ir)
    if not m:
        return None
    raw, b, i = m.group(1), bytearray(), 0
    while i < len(raw):
        if raw[i] == "\\" and raw[i + 1] in '\\"':
            b += raw[i + 1].encode()
            i += 2
        elif raw[i] == "\\":
            b.append(int(raw[i + 1 : i + 3], 16))
            i += 3
        else:
            b += raw[i].encode()
            i += 1
    return bytes(b)


def scan(cache: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(os.path.join(cache, "launch", "*.pkl"))):
        o = pickle.load(open(f, "rb"))
        names = re.findall(r'kernel_metadata<"([^"]+)"', o.ir)
        elf = _elf(o.ir)
        if elf is None:
            continue
        with tempfile.NamedTemporaryFile(suffix=".elf", delete=False) as t:
            t.write(elf)
            path = t.name
        dis = subprocess.run([f"{LLVM}/llvm-objdump", "-d", "--mcpu=gfx1250", path], capture_output=True, text=True).stdout
        notes = subprocess.run([f"{LLVM}/llvm-readelf", "--notes", path], capture_output=True, text=True).stdout
        os.remove(path)
        dis = "\n".join(ln for ln in dis.splitlines() if not ln.startswith("/tmp/") and "file format" not in ln)
        meta = {k: ",".join(re.findall(r"\.%s:\s+(\d+)" % k, notes)) for k in ("private_segment_fixed_size", "vgpr_count", "sgpr_count")}
        rows.append(
            {
                "kernel": ",".join(n for n in names if n.startswith("xfab")) or ",".join(names)[:60],
                "scratch": len(re.findall(r"\bscratch_(load|store)", dis)),
                "priv": meta["private_segment_fixed_size"],
                "vgprs": meta["vgpr_count"],
                "sgprs": meta["sgpr_count"],
                "xcnt": len(re.findall(r"s_wait_xcnt", dis)),
                "wb_inv": len(re.findall(r"\bglobal_(wb|inv)\b", dis)),
                # the compiler's kernel-entry prefetch (global_prefetch_b8 ... scope:SCOPE_SE, as in every served
                # object) is allowed once; any other prefetch form is not
                "entry_pf": len(re.findall(r"global_prefetch_b8\b[^\n]*scope:SCOPE_SE", dis)),
                "prefetch": len(re.findall(r"s_prefetch_|global_prefetch|buffer_prefetch", dis))
                - len(re.findall(r"global_prefetch_b8\b[^\n]*scope:SCOPE_SE", dis)),
                "tdm": len(re.findall(r"tensor_(load|store)", dis)),
                "atomic": len(re.findall(r"_atomic_", dis)),
                "realtime": len(re.findall(r"s_sendmsg_rtn_b64", dis)),
                "sys_loads": len(re.findall(r"buffer_load\S*.*scope:SCOPE_SYS", dis)),
                "sys_stores": len(re.findall(r"buffer_store\S*.*scope:SCOPE_SYS", dis)),
                "lines": len(dis.splitlines()),
                "md5": hashlib.md5(dis.encode()).hexdigest()[:12],
            }
        )
    return rows


def main() -> int:
    os.environ["COMPILE_ONLY"] = "1"
    sys.path.insert(0, os.getcwd())
    from sgl_amd_mono.common import xfab_kernels as xk

    ws = [int(a) for a in sys.argv[1:]] or [8]
    for W in ws:
        for stop in (True, False):
            xk.compile_all(W, stop)
    rows = scan(os.environ["FLYDSL_RUNTIME_CACHE_DIR"])
    ok = len(rows) >= 6 * 2 * len(ws)
    for r in rows:
        bad = r["scratch"] or (r["priv"] not in ("0", "")) or r["wb_inv"] or r["prefetch"] or r["tdm"] or r["atomic"]
        bad = bad or r["entry_pf"] > 1
        bad = bad or not r["realtime"] or not r["sys_loads"]
        ok &= not bad
        print("CPUC", " ".join(f"{k}={v}" for k, v in r.items()), "BAD" if bad else "OK", flush=True)
    print(f"XF_CPUC {'PASS' if ok else 'FAIL'} kernels={len(rows)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
