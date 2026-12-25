#!/usr/bin/env python3
"""k3gate.py (MOE 12-24): is K3's start gated by the route chain (picks) or the xn chain (expert input)?
Per dump (one rank, one layer), max over non-WTRACE CTAs of: k2 23 route flag (route CTAs), k2 31 tagged picks stored,
k2 21 xn flag raised (xn CTAs), k3 19 picks arrived, k3 2 plan built, k3 18 x arrived (PFX), k3 3 ug done.
Reports per-dump deltas (us) and medians. usage: k3gate.py <dump dir>..."""
import glob, os, statistics as st, sys
sys.path.insert(0, "${WS}/analysis/mono_audit_tools")
import crit_b2 as C

def cmax(d, arr, slot, skip, rows=None):
    t = d.get(arr)
    if t is None or slot >= t.shape[1]:
        return None
    col = t.col(slot)
    v = [x for b, x in enumerate(col) if x > 0 and b not in skip and (rows is None or b in rows)]
    return max(v) if v else None

def cmed(d, arr, slot, skip):
    t = d.get(arr)
    col = t.col(slot)
    v = [x for b, x in enumerate(col) if x > 0 and b not in skip]
    return st.median(v) if v else None

rows = {}
for dd in sys.argv[1:]:
    files = sorted(glob.glob(os.path.join(dd, "**", "*.pt"), recursive=True))
    for f in files:
        if "L00_" in f:
            continue
        d = C.load_pt(f)
        ok, _ = C.trace_sanity(d, 8)
        if not ok:
            continue
        sk = C.detect_wtrace(d)
        p = {k: cmax(d, *k, sk) for k in [("k2", 23), ("k2", 31), ("k2", 21), ("k3", 19), ("k3", 2), ("k3", 18), ("k3", 3), ("k2", 22)]}
        p[("k3m", 18)] = cmed(d, "k3", 18, sk)
        p[("k3m", 2)] = cmed(d, "k3", 2, sk)
        if any(v is None for v in p.values()):
            continue
        u = lambda a, b: (p[a] - p[b]) * C.TICK_US
        rows.setdefault(dd, []).append({
            "lg_in->picks_st": u(("k2", 31), ("k2", 22)),
            "picks_st->route_flag": u(("k2", 23), ("k2", 31)),
            "xn_flag - picks_st": u(("k2", 21), ("k2", 31)),
            "k3 picks seen - picks_st": u(("k3", 19), ("k2", 31)),
            "plan max - picks seen max": u(("k3", 2), ("k3", 19)),
            "x in max - plan max": u(("k3", 18), ("k3", 2)),
            "x in med - plan med": u(("k3m", 18), ("k3m", 2)),
            "x in max - xn_flag": u(("k3", 18), ("k2", 21)),
            "ug done max - x in max": u(("k3", 3), ("k3", 18)),
        })
for dd, rs in rows.items():
    print(f"== {dd}  dumps {len(rs)}")
    for k in rs[0]:
        v = sorted(r[k] for r in rs)
        print(f"  {k:28s} p10 {v[len(v)//10]:+6.2f}  p50 {st.median(v):+6.2f}  p90 {v[(9*len(v))//10]:+6.2f}")
