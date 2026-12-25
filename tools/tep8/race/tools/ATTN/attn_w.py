#!/usr/bin/env python3
"""ATTN lane: WTRACE per-wave attention values (bid 8 etc.): point 0 ring-wait ticks, 1 issue ticks, 2 loop-start clock, 3 loop-end clock."""
import sys, glob, os, statistics as st
sys.path.insert(0, "${WS}/tp4mono/campaign/lanes/MONO-B/tools")
import crit_b as cb
WT0, W = 32, 16
def main(dirs, bids=(8,)):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, "**", "tr*_layer_*_r*.pt"), recursive=True))
    rows = []
    for f in files[1:-1]:
        d = cb.load_pt(f)
        a = d["attn"]
        for b in bids:
            if a.get(b, 3) == 0:
                continue
            w = [[a.get(b, WT0 + p * W + wv) for wv in range(W)] for p in range(4)]
            e0 = a.get(b, 0)
            rows.append((os.path.basename(f), b, w, {s: (a.get(b, s) - e0) / 100.0 for s in (6, 7, 8, 3, 4, 5, 12, 9, 14, 1)}))
    for name, b, w, s in rows[:12]:
        print(name, b, "wait ticks", w[0], "iss", w[1][:4])
        print("   loopstart-lend (ticks):", [w[3][i] - w[2][i] for i in range(W)], "slots", s)
    allw = [x for _, _, w, _ in rows for x in w[0]]
    print("n", len(rows), "ring wait per wave p50", st.median_low(allw), "max", max(allw), "(units as stored)")
main(sys.argv[1:])
