#!/usr/bin/env python3
"""fy_premise.py (MOE2 12-24): MOE-L12 premise. Is the fin y hand-off round-bound (112 KB a CTA a round, 16 waves x 14
b128 specs) or visibility-bound? On the fin CTAs (8..39), one poll round whose producers are all long done is
k3 28 (fin poll about to start) -> 15 (wave 0's poll returned) / -> 27 (every wave's poll returned, barrier).
We take fin CTAs whose 28 is >= margin after the rank's last dn end (k3 4 max over all CTAs): their first round
sees every tag current, so 28 -> 15 is one round's cost. Compare with the late CTAs' 'dn end max -> 15'.
usage: fy_premise.py <dump dir>..."""
import glob, os, statistics as st, sys
sys.path.insert(0, "${WS}/analysis/mono_audit_tools")
import crit_b2 as C
T = C.TICK_US
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
R = {}
def add(k, v):
    R.setdefault(k, []).append(v)
nd = 0
for dd in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(dd, "**", "*.pt"), recursive=True)):
        if "L00_" in f:
            continue
        d = C.load_pt(f)
        if not C.trace_sanity(d, 8)[0]:
            continue
        sk = C.detect_wtrace(d)
        k3 = d["k3"]
        g = lambda b, s: k3.get(b, s)
        cs = [b for b in range(8, 40) if b not in sk and g(b, 15) > 0 and g(b, 27) > 0 and (g(b, 28) > 0 or g(b, 25) > 0)]
        if len(cs) < 24:
            continue
        nd += 1
        dn = [g(b, 4) for b in range(256) if b not in sk and g(b, 4) > 0]
        dnmax = max(dn)
        for x in cs:
            t0 = g(x, 28) if g(x, 28) > 0 else g(x, 25)
            lag = (t0 - dnmax) * T
            r15 = (g(x, 15) - t0) * T
            r27 = (g(x, 27) - t0) * T
            for m in (0.5, 1.0, 2.0):
                if lag >= m:
                    add(f"R1 28->15 (start >= dnmax+{m})", r15)
                    add(f"R1 28->27 (start >= dnmax+{m})", r27)
            if lag < 0:
                add("waiting CTAs 28->15", r15)
            add("own dn end(4) -> 28", (t0 - g(x, 4)) * T if g(x, 4) > 0 else float("nan"))
            add("15 -> 27 (wave spread + rinv)", (g(x, 27) - g(x, 15)) * T)
        last = max(cs, key=lambda x: g(x, 15))
        t0 = g(last, 28) if g(last, 28) > 0 else g(last, 25)
        add("last y-in CTA: dnmax -> 15", (g(last, 15) - dnmax) * T)
        add("last y-in CTA: its start - dnmax", (t0 - dnmax) * T)
        add("fin CTAs with start >= dnmax+1.0 (count)", sum(1 for x in cs if ((g(x, 28) if g(x, 28) > 0 else g(x, 25)) - dnmax) * T >= 1.0))
print("dumps", nd)
for k, v in R.items():
    v = [x for x in v if x == x]
    if v:
        print(f"FY {k:42s} n {len(v):5d} p10 {q(v, .1):+.2f} p50 {q(v, .5):+.2f} p90 {q(v, .9):+.2f}")
