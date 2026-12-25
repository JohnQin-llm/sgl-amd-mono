#!/usr/bin/env python3
"""fin_split.py (MOE 12-24): the fin task's local span on the 32 fin CTAs (8..39) from the twins: k3 15 (y rows + ss polled)
-> 27 (rinv barrier) -> 23 (first pushing wave: stores issued) -> 24 (performed) -> 16 (pushed) -> 17 (every rank's partials in)
-> 5 (fin done, flag). Per dump: per-CTA medians and the last-pushing CTA's steps; the rank's last push - first push.
usage: fin_split.py <dump dir>..."""
import glob, os, statistics as st, sys
sys.path.insert(0, "${WS}/analysis/mono_audit_tools")
import crit_b2 as C
T = C.TICK_US
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
steps = [(15, 27), (27, 23), (23, 24), (24, 16), (15, 16), (16, 17), (17, 5)]
R = {f"{a}->{b} med": [] for a, b in steps}
R.update({f"{a}->{b} lastpush": [] for a, b in steps})
R["push spread (16 max-min)"] = []; R["y spread (15 max-min)"] = []; R["dn end max -> 15 max"] = []
for dd in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(dd, "**", "*.pt"), recursive=True)):
        if "L00_" in f:
            continue
        d = C.load_pt(f)
        if not C.trace_sanity(d, 8)[0]:
            continue
        sk = C.detect_wtrace(d)
        k3 = d["k3"]
        cs = [b for b in range(8, 40) if b not in sk and all(k3.get(b, s) > 0 for s in (15, 27, 16, 17, 5))]
        if len(cs) < 24:
            continue
        g = lambda b, s: k3.get(b, s)
        for a, b in steps:
            v = [(g(x, b) - g(x, a)) * T for x in cs if g(x, a) > 0 and g(x, b) > 0]
            if v:
                R[f"{a}->{b} med"].append(st.median(v))
        last = max(cs, key=lambda x: g(x, 16))
        for a, b in steps:
            if g(last, a) > 0 and g(last, b) > 0:
                R[f"{a}->{b} lastpush"].append((g(last, b) - g(last, a)) * T)
        R["push spread (16 max-min)"].append((max(g(x, 16) for x in cs) - min(g(x, 16) for x in cs)) * T)
        R["y spread (15 max-min)"].append((max(g(x, 15) for x in cs) - min(g(x, 15) for x in cs)) * T)
        dn = [k3.get(b, 4) for b in range(256) if b not in sk and k3.get(b, 4) > 0]
        R["dn end max -> 15 max"].append((max(g(x, 15) for x in cs) - max(dn)) * T)
for k, v in R.items():
    if v:
        print(f"FIN {k:28s} n {len(v)} p50 {q(v, .5):+.2f} p90 {q(v, .9):+.2f}")
