# t1chk.py (TP8K2 12-24): train1 knob-reach check, CPU only, no GPU, no compile. Run INSIDE the 12-15 container after the
# session preflight env is in place (kit copied over /sgl-workspace/sglang, S5_SGLENV + launch_tep8.sh envs exported),
# e.g.  GPU_ARCHS=gfx1250 PYTHONPATH=/k/pylib:/k/s5trees/tep8_rel1_6a64099 python3 -P t1chk.py t1|noe0|t1nolmh|base
# (-P, not -I: -I implies -E and drops PYTHONPATH, so the plugin and its entry point would not be found; TP8S 05:00Z)
# Prints T1CHK PASS|FAIL lines; rc 0 only if every check passes.
import importlib, importlib.metadata as md, os, sys, traceback

arm = sys.argv[1] if len(sys.argv) > 1 else "t1"
want = {
    "base": dict(e0="0", c1="0", ncfg=False, sub=False),
    "t1": dict(e0="1", c1="2", ncfg=True, sub=True),
    "noe0": dict(e0="0", c1="2", ncfg=True, sub=True),
    "t1nolmh": dict(e0="1", c1="2", ncfg=False, sub=False),  # fallback if the lm_head B gate fails (base overlay)
}[arm]
bad = []


def chk(name, ok, info=""):
    print(f"T1CHK {'PASS' if ok else 'FAIL'} {name} {info}")
    if not ok:
        bad.append(name)


eps = [e.value for e in md.entry_points(group="sglang.srt.plugins")]
chk("entry_point", "sgl_amd_mono:register_specs" in eps, eps)
for k in ("SGLANG_MUSE_LMHEAD_ARGMAX", "SGLANG_MUSE_DRAFT_PREP_ONE", "SGLANG_MUSE_DRAFT_FULL_EMBED", "SGLANG_MUSE_NO_DEAD_EVENTS"):
    chk("env " + k, os.environ.get(k, "0") == want["e0"], os.environ.get(k))
chk("env SGLANG_MUSE_COMPACT_REBUILD_FUSED", want["e0"] == "0" or os.environ.get("SGLANG_MUSE_COMPACT_REBUILD_FUSED") == "1",
    os.environ.get("SGLANG_MUSE_COMPACT_REBUILD_FUSED"))
chk("env SGLANG_AMD_MONO_MUSE_FDR_C1", os.environ.get("SGLANG_AMD_MONO_MUSE_FDR_C1", "0") == want["c1"],
    os.environ.get("SGLANG_AMD_MONO_MUSE_FDR_C1"))
chk("env SGLANG_AMD_MONO_MUSE_TP", os.environ.get("SGLANG_AMD_MONO_MUSE_TP") == "8", os.environ.get("SGLANG_AMD_MONO_MUSE_TP"))
try:
    L = importlib.import_module("sglang.kernels.ops.gemm.lmhead_splitk_fp32")
    chk("lmhead file", hasattr(L, "_NCFG") == (arm != "base") or hasattr(L, "_NCFG"), L.__file__)
    ncfg, sub = getattr(L, "_NCFG", False), getattr(L, "_ARGMAX_SUB", False)
    chk("lmhead _NCFG", ncfg == want["ncfg"], ncfg)
    chk("lmhead _ARGMAX_SUB", sub == want["sub"], sub)
    nc = getattr(L, "N_CONFIGS", {})
    chk("lmhead N_CONFIGS 25256", (25256 in nc) == want["ncfg"], sorted(nc))
    chk("lmhead TP4 N_CONFIGS kept", all(n in nc for n in getattr(L, "_TP4_KEYS", [])) if hasattr(L, "_TP4_KEYS") else True,
        "(per-N TP4 entries: %s)" % sorted(n for n in nc if n != 25256))
except Exception as e:
    chk("lmhead import", False, f"{type(e).__name__}: {str(e)[:200]}")
try:
    D = importlib.import_module("sgl_amd_mono.muse_spark.gfx1250.draft_mlp")
    chk("draft_mlp FDR_C1", str(D.FDR_C1) == want["c1"], (D.FDR_C1, D.__file__))
except Exception as e:
    tb = traceback.format_exc().strip().splitlines()
    chk("draft_mlp import", False, f"{type(e).__name__}: {str(e)[:200]} | {tb[-2][:160] if len(tb) > 1 else ''}")
print(f"T1CHK RESULT arm={arm} {'PASS' if not bad else 'FAIL ' + ','.join(bad)}")
sys.exit(1 if bad else 0)
