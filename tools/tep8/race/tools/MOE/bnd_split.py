#!/usr/bin/env python3
"""bnd_split.py (MOE2 12-24): the bnd task on its S CTAs (BND_FIN: fin0 .. fin0 + S - 1 = 8..15 at 8 rows), per dump:
k3 6 (unpool done / bnd entry) -> 13 (every rank's unpooled rows in, thread 0's columns) -> 14 (post-norm sum) -> 29 (pre-attn
norm sum) -> 30 (x pairs + attn_out stores issued) -> 31 (stores acknowledged) -> 7 (end). Per-CTA medians and the last bnd CTA
(by 30). Also the next layer's K1 x arrival (k1 slot 6, max over CTAs) - last bnd 30, if the dump has the next layer's k1.
usage: bnd_split.py <dump dir>..."""
import glob, os, statistics as st, sys
sys.path.insert(0, "${WS}/analysis/mono_audit_tools")
import crit_b2 as C
T = C.TICK_US
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
steps = [(6, 13), (13, 14), (14, 29), (29, 30), (30, 31), (31, 7), (13, 30)]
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
        cs = [b for b in range(8, 16) if b not in sk and all(g(b, s) > 0 for s in (13, 14, 30))]
        if len(cs) < 6:
            continue
        nd += 1
        for a, b in steps:
            v = [(g(x, b) - g(x, a)) * T for x in cs if g(x, a) > 0 and g(x, b) > 0]
            if v:
                add(f"{a}->{b} med", st.median(v))
        last = max(cs, key=lambda x: g(x, 30))
        for a, b in steps:
            if g(last, a) > 0 and g(last, b) > 0:
                add(f"{a}->{b} last", (g(last, b) - g(last, a)) * T)
        add("13 spread (max-min)", (max(g(x, 13) for x in cs) - min(g(x, 13) for x in cs)) * T)
print("dumps", nd)
for k, v in R.items():
    print(f"BND {k:22s} n {len(v):4d} p10 {q(v, .1):+.2f} p50 {q(v, .5):+.2f} p90 {q(v, .9):+.2f}")
