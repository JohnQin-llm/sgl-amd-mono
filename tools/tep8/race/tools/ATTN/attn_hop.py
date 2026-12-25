#!/usr/bin/env python3
"""ATTN lane: sliding partial -> merge hop per (head, row tile) group from traced twin dumps (CPU).
Roles are the stage roles (ROT=0: role R on XCD R & 7, die (R >> 2) & 1). Today's SL map: job = role, np parts a
(head, row tile), job = h*4*np + rt*np + p; merge role M: j2 = 255 - M, (h, rt, mq) = ((j2//2)//4 % 2, (j2//2) % 4, j2 % 2)."""
import sys, glob, os, statistics as st
sys.path.insert(0, "${WS}/tp4mono/campaign/lanes/MONO-B/tools")
import crit_b as cb
def die(r): return (r >> 2) & 1
def main(dirs):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, "**", "tr*_layer_*_r*.pt"), recursive=True))
    hop, mcomp, tasks_end, mdone, ent = [], [], [], [], []
    xd = {0: 0, 1: 0}
    for f in files:
        if "L00" in f or "L15" in f:
            continue
        d = cb.load_pt(f); a = d["attn"]
        tbids = [b for b in range(256) if a.get(b, 14) > 0 and b not in (8, 40, 72)]
        ntask = len([b for b in range(256) if a.get(b, 14) > 0])
        npp = ntask // 8
        if npp * 8 != ntask:
            continue
        for M in range(240, 256):
            j2 = 255 - M; j1 = j2 // 2; rt = j1 % 4; h = (j1 // 4) % 2
            prods = [h * 4 * npp + rt * npp + p for p in range(npp)]
            ps = [a.get(b, 14) for b in prods if b not in (8, 40, 72)]
            if not ps or a.get(M, 19) == 0:
                continue
            last = max(ps)
            hop.append((a.get(M, 19) - last) / 100.0)
            cross = any(die(b) != die(M) for b in prods)
            xd[int(cross)] += 1
    print("files", len(files), "groups", len(hop), "cross-die groups", xd)
    hop.sort()
    print("merge end - last producer partial stored (us): p10 %.2f p50 %.2f p90 %.2f max %.2f" % (hop[len(hop)//10], st.median_low(hop), hop[9*len(hop)//10], hop[-1]))
main(sys.argv[1:])
