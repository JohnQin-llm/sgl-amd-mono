#!/usr/bin/env python3
"""ATTN: K1 x arrival (k1 slot 6) and GEMV (slot 6 -> 2) per CTA class from base twins (CPU). Classes (TP8 S8): bnd 8..15,
unpool 0..7 + 40..95, fin 16..39 (8..39 minus bnd), other 96..255. Times relative to the earliest slot-6 CTA of the dump."""
import sys, glob, os, statistics as st
sys.path.insert(0, "${WS}/tp4mono/campaign/lanes/MONO-B/tools")
import crit_b as cb
SKIP = {100, 140, 180, 8, 40, 72}
def cls(b):
    if 8 <= b < 16: return "bnd"
    if b < 8 or 40 <= b < 96: return "unp"
    if b < 40: return "fin"
    return "oth"
def main(dirs):
    files = []
    for d in dirs: files += sorted(glob.glob(os.path.join(d, "**", "tr*_layer_*_r*.pt"), recursive=True))
    xa = {k: [] for k in ("bnd", "unp", "fin", "oth")}; gm = {k: [] for k in xa}; ent = {k: [] for k in xa}; lastc = []
    for f in files:
        bn = os.path.basename(f)
        if bn.startswith("trL00") or bn.startswith("trL15"): continue
        d = cb.load_pt(f); k1 = d["k1"]
        s6 = {b: k1.get(b, 6) for b in range(256) if k1.get(b, 6) > 0 and b not in SKIP}
        if len(s6) < 100: continue
        t0 = min(s6.values())
        for b, v in s6.items():
            c = cls(b); xa[c].append((v - t0) / 100.0)
            if k1.get(b, 2) > 0: gm[c].append((k1.get(b, 2) - v) / 100.0)
            if k1.get(b, 0) > 0: ent[c].append((k1.get(b, 0) - t0) / 100.0)
        last = max(s6, key=lambda b: s6[b]); lastc.append(cls(last))
    for c in xa:
        if xa[c]:
            print(f"{c}: x seen (rel first) p50 {st.median(xa[c]):.2f} p90 {sorted(xa[c])[int(.9*len(xa[c]))]:.2f} max {max(xa[c]):.2f} | K1 entry rel first-x p50 {st.median(ent[c]):.2f} | GEMV (6->2) p50 {st.median(gm[c]):.2f} p90 {sorted(gm[c])[int(.9*len(gm[c]))]:.2f}")
    from collections import Counter; print("last-x CTA class:", Counter(lastc))
main(sys.argv[1:])
