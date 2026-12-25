"""cpuc_tg_srv.py (MONO-A4 12-24 23:5xZ) = MONO-A cpuc_tg.py dffb007bf35d + the 2 kind-less bf16 layer builds the served
runner also compiles (L0 / L61 general forms: served node-a0 srv8th1s_B 73a253a4951b / 10271e3b36c4), so a canon pre-build
covers all 9 served layer keys. MONO-A CPU gate: compile the served TEP8 c=1 build set (rows 8, q_len 8, npes 8) of the tree at CPUC_TREE with
FlyDSL COMPILE_ONLY (no GPU), into FLYDSL_RUNTIME_CACHE_DIR. Keys mirror gfx1250/runner.py layer_kernel /
k1_kernel / kattn_kernel and muse_spark/draft.py (kv_rows / swa_rows 0, kv5d off, no fold, no buddy: the served
kernel names carry none of those). CPUC_TRACE=1 compiles the trace-on twins instead.
usage: env -i <served.env> CPUC_TREE=<tree> FLYDSL_RUNTIME_CACHE_DIR=<dir> python cpuc_tg.py [target ...]"""

import inspect
import os
import sys
import time

tree = os.environ["CPUC_TREE"]
sys.path[:0] = [tree]
os.environ["COMPILE_ONLY"] = "1"
TRACE = os.environ.get("CPUC_TRACE", "0") == "1"

if os.environ.get("CPUC_ISA", "1") == "1":
    # The workstation has no ld.lld: emit the final ISA text (gpu-module-to-binary format=isa) where the served build
    # links a code object. Same LLVM codegen up to the assembler; the asm carries the kernel descriptor and metadata
    # (VGPR / SGPR / spill / scratch / LDS). Applied to base and arm alike, so their md5s compare like objects.
    from flydsl.compiler.backends import rocm as _RB

    _orig_parts = _RB.RocmBackend._pipeline_parts

    def _isa_parts(self, *, compile_hints):
        pre, binf = _orig_parts(self, compile_hints=compile_hints)
        assert "format=fatbin" in binf, binf
        return pre, binf.replace("format=fatbin", "format=isa")

    _RB.RocmBackend._pipeline_parts = _isa_parts

from sgl_amd_mono.muse_spark.gfx1250 import runner as R  # noqa: E402
from sgl_amd_mono.muse_spark.gfx1250.layer import (  # noqa: E402
    K1Build,
    KAttnBuild,
    LayerBuild,
    build_k1,
    build_kattn,
    build_layer,
)

ROWS, QL, NPES = 8, 8, 8
PS = R.PSHARD and ROWS <= 16  # runner._pshard


def lb(**kw):
    base = dict(
        tokens=ROWS, q_len=QL, npes=NPES, trace=TRACE, fp8_dense=False, tpx=False, defer_k1=R.DEFER_K1,
        xq_pre=R.XQ_PRE, ug_dyn=R.UG_DYN, pshard=PS, kv_rows=0, swa_rows=0, kv5d=False, pf=R.CODE_PREFETCH,
        plan_in=R.ATTN_PLAN, buddy=False, **R.k2_router_opts(ROWS), **R.merged_handoff_opts(),
        bfree=R.K2_BFREE and PS,
    )  # fmt: skip
    base.update(kw)
    return LayerBuild(**base)


def targets():
    from sgl_amd_mono.muse_spark.gfx1250 import draft_fc as DFC
    from sgl_amd_mono.muse_spark.gfx1250 import draft_layer as DL

    return {
        "layer_sliding": lambda: build_layer(lb(next_k1=True, kind="sliding")),
        "layer_full": lambda: build_layer(lb(next_k1=True, kind="full")),
        "layer_general": lambda: build_layer(lb(next_k1=True, kind="")),
        "layer_l0_bf16": lambda: build_layer(lb(next_k1=True, kind="sliding", bf16_exp=True)),
        "layer_l61_bf16": lambda: build_layer(lb(next_k1=False, kind="full", bf16_exp=True)),
        "layer_l0_bf16_general": lambda: build_layer(lb(next_k1=True, kind="", bf16_exp=True)),
        "layer_l61_bf16_general": lambda: build_layer(lb(next_k1=False, kind="", bf16_exp=True)),
        "layer_sliding_aux": lambda: build_layer(lb(next_k1=True, kind="sliding", aux_ld=5 * 8192)),
        "layer_full_aux": lambda: build_layer(lb(next_k1=True, kind="full", aux_ld=5 * 8192)),
        "k1": lambda: build_k1(K1Build(tokens=ROWS, trace=TRACE)),
        "kattn": lambda: build_kattn(KAttnBuild(tokens=ROWS, q_len=QL, trace=TRACE, plan_in=R.ATTN_PLAN)),
        "ddraft8": lambda: DL.build_ddraft(DL.DDraftBuild(tokens=8, npes=NPES, tp=8, trace=TRACE)),
        "ddraft16": lambda: DL.build_ddraft(DL.DDraftBuild(tokens=16, npes=NPES, tp=8, trace=TRACE)),
        "dfc8": lambda: DFC.build_dfc(DFC.DFCBuild(tokens=8, npes=NPES)),
        "dfc16": lambda: DFC.build_dfc(DFC.DFCBuild(tokens=16, npes=NPES)),
    }


def main():
    T = targets()
    want = sys.argv[1:] or list(T)
    rec = None
    if os.environ.get("CPUC_SITES"):
        # (arm trees with the task graph) record every traced hand-off site; written as TSV after the builds
        from sgl_amd_mono.muse_spark.gfx1250.taskgraph import SiteRecorder

        rec = SiteRecorder().install()
    for name in want:
        t0 = time.time()
        if rec is not None:
            rec.build = name
        launch = T[name]()
        names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
        launch(*([0] * len(names)))
        print(f"CPUC {name} compiled in {time.time() - t0:.1f} s", flush=True)
    if rec is not None:
        with open(os.environ["CPUC_SITES"], "w") as f:
            for k, n in rec.rows():
                f.write("\t".join(map(str, k)) + f"\t{n}\n")
        errs = rec.check()
        for e in errs:
            print("SITES", e)
        print(f"SITES {'PASS' if not errs else 'FAIL'} {len(rec.seen)} sites, {len(errs)} errors", flush=True)


if __name__ == "__main__":
    main()
