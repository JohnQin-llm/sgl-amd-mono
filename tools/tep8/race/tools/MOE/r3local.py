#!/usr/bin/env python3
"""r3local.py (MOE 12-24): is the R3 boundary local-bound (polls behind own pushes) or remote-bound (latest pusher)?
Per dump, over the 64 boundary CTAs (192..255, non-WTRACE): own o pushed (k2 2), every rank's o rows in (k2 8).
Reports: spread of k2 8 across the boundary CTAs (remote-bound -> small, all see the same last producer), slope of k2 8 on
own k2 2 (local-bound -> ~1), and the critical CTA's own lag (k2 8 - k2 2 on the max-k2 8 CTA) vs the min over CTAs.
usage: r3local.py <dump dir>..."""
import glob, os, statistics as st, sys
sys.path.insert(0, "${WS}/analysis/mono_audit_tools")
import crit_b2 as C
T = C.TICK_US
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
R = {k: [] for k in ("k8_spread", "k2_spread", "slope", "crit_lag", "min_lag", "crit_is_latest_own")}
for dd in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(dd, "**", "*.pt"), recursive=True)):
        if "L00_" in f:
            continue
        d = C.load_pt(f)
        if not C.trace_sanity(d, 8)[0]:
            continue
        sk = C.detect_wtrace(d)
        k2 = d["k2"]
        cs = [b for b in range(192, 256) if b not in sk and k2.get(b, 8) > 0 and k2.get(b, 2) > 0]
        if len(cs) < 48:
            continue
        x = [k2.get(b, 2) * T for b in cs]; y = [k2.get(b, 8) * T for b in cs]
        mx, my = st.mean(x), st.mean(y)
        vx = sum((a - mx) ** 2 for a in x)
        R["slope"].append(sum((a - mx) * (b - my) for a, b in zip(x, y)) / vx if vx > 0 else float("nan"))
        R["k8_spread"].append(max(y) - min(y)); R["k2_spread"].append(max(x) - min(x))
        i = max(range(len(cs)), key=lambda j: y[j])
        R["crit_lag"].append(y[i] - x[i]); R["min_lag"].append(min(b - a for a, b in zip(x, y)))
        R["crit_is_latest_own"].append(1.0 if x[i] >= q(x, 0.9) else 0.0)
for k, v in R.items():
    print(f"R3 {k:20s} n {len(v)} p10 {q(v, .1):.2f} p50 {q(v, .5):.2f} p90 {q(v, .9):.2f}" + (f" mean {st.mean(v):.2f}" if k == "crit_is_latest_own" else ""))
