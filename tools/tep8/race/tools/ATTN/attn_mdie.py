#!/usr/bin/env python3
"""ATTN lane per-cell die test on the sliding merge fan-ins (k2die.py's method, MC-L16), CPU only.
A cell = one (layer, gpu) dump. Roles under MUSE_ROT=0: role R on die (R & 7) >> 2. Merge CTA M (240..255) polls the
tagged partials of its (head, row tile)'s np producers (today's SL map: job = role = h*4*np + rt*np + p).
lag = merge end (attn slot 19) - max over its producers of slot 14 (partial stored); same / other = merge CTA's die vs
the LAST producer's die. Also: lag vs the last OTHER-die producer's slot 14, and the time gap between the last same-die
and the last other-die producer. WTRACE CTAs 8 / 40 / 72 skipped (their stamps are delayed)."""
import sys, glob, os, statistics as st
sys.path.insert(0, "${WS}/tp4mono/campaign/lanes/MONO-B/tools")
import crit_b as cb
SKIP = {8, 40, 72}
def die(r): return (r >> 2) & 1
def q(v, f): v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))] if v else float("nan")
def main(dirs):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, "**", "tr*_layer_*_r*.pt"), recursive=True))
    same, other, cells, eff, lag_x, gapd = [], [], 0, [], [], []
    by_gap = {"gap<0.2": ([], []), "gap>=0.5": ([], [])}
    for f in files:
        b = os.path.basename(f)
        if b.startswith("trL00") or b.startswith("trL15"):
            continue
        try:
            sane, _ = cb.trace_sanity(cb.load_pt(f))
        except Exception:
            sane = False
        if not sane:
            continue
        a = cb.load_pt(f)["attn"]
        ntask = sum(1 for r in range(256) if a.get(r, 14) > 0)
        npp = ntask // 8
        if npp * 8 != ntask:
            continue
        cs, co = [], []
        for M in range(240, 256):
            j2 = 255 - M; j1 = j2 // 2; rt = j1 % 4; h = (j1 // 4) % 2
            prods = [h * 4 * npp + rt * npp + p for p in range(npp)]
            if any(p in SKIP for p in prods) or a.get(M, 19) == 0:
                continue
            t = {p: a.get(p, 14) for p in prods}
            last = max(prods, key=lambda p: t[p])
            lag = (a.get(M, 19) - t[last]) / 100.0
            sd = [t[p] for p in prods if die(p) == die(M)]
            od = [t[p] for p in prods if die(p) != die(M)]
            g = abs((max(sd) if sd else 0) - (max(od) if od else 0)) / 100.0
            gapd.append(g)
            if od:
                lag_x.append((a.get(M, 19) - max(od)) / 100.0)
            (cs if die(last) == die(M) else co).append(lag)
            key = "gap<0.2" if g < 0.2 else ("gap>=0.5" if g >= 0.5 else None)
            if key:
                (by_gap[key][0] if die(last) == die(M) else by_gap[key][1]).append(lag)
        cells += 1
        same += cs; other += co
        if cs and co:
            eff.append(st.median(co) - st.median(cs))
    print(f"cells {cells} (TRACE_SANITY PASS), merge groups same {len(same)} other {len(other)}")
    print(f"lag (merge end - last partial) us: same-die-last p50 {st.median(same):.2f} (p10 {q(same,.1):.2f} p90 {q(same,.9):.2f}); other-die-last p50 {st.median(other):.2f} (p10 {q(other,.1):.2f} p90 {q(other,.9):.2f})")
    print(f"die_effect per cell (other - same p50): p50 {st.median(eff):.2f} mean {st.mean(eff):.2f} n {len(eff)}")
    print(f"die gap (|last same-die - last other-die producer|) p50 {st.median(gapd):.2f} p90 {q(gapd,.9):.2f}")
    for k, (s_, o_) in by_gap.items():
        if s_ and o_:
            print(f"  {k}: same p50 {st.median(s_):.2f} (n {len(s_)}) other p50 {st.median(o_):.2f} (n {len(o_)}) -> effect {st.median(o_) - st.median(s_):+.2f}")
    print(f"merge end - last OTHER-die producer: p50 {st.median(lag_x):.2f} p10 {q(lag_x,.1):.2f}")
main(sys.argv[1:])
