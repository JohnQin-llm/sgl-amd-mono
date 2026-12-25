"""ATTN CPU pre-check driver (c1d: the DUAL general build, pf on): MONO-B's c1.py, no fkp shim (kind "" stays the
general build: SPLIT_BUILDS=0 as the runner builds it), T.SO_L["pf"] = True. usage: c1d.py <rows> <form>"""
import inspect, os, sys, time
os.environ["COMPILE_ONLY"] = "1"
sys.path.insert(0, os.environ["TREE"] + "/test/kernels")
import test_muse_spark_tpn_layer_gfx1250 as T
T.SO_L["pf"] = True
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
