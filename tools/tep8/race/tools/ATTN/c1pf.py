"""ATTN CPU pre-check driver (c1pf: + pf=True): MONO-B's c1.py + TP8K's fkp.apply (KT_FKIND=full: the served full-kind build). usage: c1f.py <rows> <form>"""
import importlib.util, inspect, os, sys, time
os.environ["COMPILE_ONLY"] = "1"
spec = importlib.util.spec_from_file_location("fkp", "${WS}/tp4mono/campaign/lanes/TP8S/kit/b11/bundle/x/forge/tp8k/s4/fkp.py")
fkp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fkp)
fkp.apply("sgl_amd_mono.muse_spark.gfx1250")
sys.path.insert(0, os.environ["TREE"] + "/test/kernels")
import test_muse_spark_tpn_layer_gfx1250 as T
T.SO_L["pf"] = True  # (c1pf) the served merged build with the code prefetch on (cyc8 / mb8 / serving: CODE_PREFETCH=1)
S = int(sys.argv[1]); form = sys.argv[2]
t0 = time.time()
K = T._kernels(S, 8, os.environ.get("MUSE_PSHARD", "1") == "1", form)
for name, launch in K.items():
    t1 = time.time()
    try:
        names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
        launch(*([0] * len(names)))
        print(f"BUILT {name} {time.time() - t1:.1f}s", flush=True)
    except Exception as e:
        import traceback; print(f"FAIL {name}: {type(e).__name__}: {str(e)[:600]}\n" + traceback.format_exc()[-1800:], flush=True)
print(f"DONE {time.time() - t0:.1f}s")
