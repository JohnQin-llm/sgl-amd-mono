#!/usr/bin/env python3
"""ATTN lane: per-slot attention stamps of traced twin dumps (CPU). Uses crit_b's torch-free loader."""
import sys, glob, os, statistics as st
sys.path.insert(0, "${WS}/tp4mono/campaign/lanes/MONO-B/tools")
import crit_b as cb

def main(dirs):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, "**", "tr*_layer_*_r*.pt"), recursive=True))
    print(len(files), "files")
    d = cb.load_pt(files[len(files)//2])
    for k, v in d.items():
        print(k, getattr(v, "shape", None))
    a = d["attn"]
    nz = {}
    for j in range(a.shape[1]):
        c = a.col(j)
        n = sum(1 for x in c if x > 0)
        if n:
            nz[j] = n
    print("attn nonzero slots (slot: nCTAs):", nz)
    e0 = a.col(0)
    for j in sorted(nz):
        c = a.col(j)
        bids = [b for b in range(a.shape[0]) if c[b] > 0]
        rel = [(c[b] - e0[b]) / 100.0 for b in bids if e0[b] > 0]
        if rel:
            print(f"slot {j:2d} n={len(bids):3d} bids {bids[:6]}..{bids[-3:]} rel-entry us p50 {st.median_low(rel):6.2f} max {max(rel):6.2f} min {min(rel):6.2f}")

main(sys.argv[1:])
