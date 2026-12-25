#!/usr/bin/env python3
"""unp_split.py (MOE 12-24): the unpool CTAs' local span split from the twins: k3 8 (fin flags in) -> 9 (fbuf rows landed in LDS:
the 64 KB staging) -> 10 (WMMAs + reduce) -> 11 (rows pushed). Per dump: the last-ending CTA's steps and per-CTA medians.
usage: unp_split.py <dump dir>..."""
import glob, os, statistics as st, sys
sys.path.insert(0, "${WS}/analysis/mono_audit_tools")
import crit_b2 as C
T = C.TICK_US
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
R = {k: [] for k in ("stage_med", "stage_last", "wmma_med", "push_med", "chain_8_11_maxmax", "stage_maxmax")}
for dd in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(dd, "**", "*.pt"), recursive=True)):
        if "L00_" in f:
            continue
        d = C.load_pt(f)
        if not C.trace_sanity(d, 8)[0]:
            continue
        sk = C.detect_wtrace(d)
        k3 = d["k3"]
        cs = [b for b in list(range(0, 8)) + list(range(40, 96)) if b not in sk and all(k3.get(b, s) > 0 for s in (8, 9, 10, 11))]
        if len(cs) < 48:
            continue
        g = lambda b, s: k3.get(b, s)
        R["stage_med"].append(st.median((g(b, 9) - g(b, 8)) * T for b in cs))
        R["wmma_med"].append(st.median((g(b, 10) - g(b, 9)) * T for b in cs))
        R["push_med"].append(st.median((g(b, 11) - g(b, 10)) * T for b in cs))
        last = max(cs, key=lambda b: g(b, 11))
        R["stage_last"].append((g(last, 9) - g(last, 8)) * T)
        R["chain_8_11_maxmax"].append((max(g(b, 11) for b in cs) - max(g(b, 8) for b in cs)) * T)
        R["stage_maxmax"].append((max(g(b, 9) for b in cs) - max(g(b, 8) for b in cs)) * T)
for k, v in R.items():
    print(f"UNP {k:20s} n {len(v)} p50 {q(v, .5):.2f} p90 {q(v, .9):.2f}")
