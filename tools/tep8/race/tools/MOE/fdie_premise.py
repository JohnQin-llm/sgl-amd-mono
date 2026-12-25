#!/usr/bin/env python3
"""fdie_premise.py (MOE 12-24): per-cell die test of the unpool CTAs' fin-flag fan-in (K3_FDIE's premise), k2die.py's form.
Cell = one (rank, layer) dump. Producers: fin CTAs (k3 5 = fin task done, after its flag put; bids 8..39 at S 8). Consumers:
unpool CTAs 0..7, 40..95 (k3 8 = every fin flag seen). lag_c = t8_c - t5_last. die(b) = (b & 7) >> 2 (ROT 0, k2die's rule).
die_effect = p50 lag of consumers off the last producer's die - p50 lag on its die. Controls: die entry offset (attn 0 medians
a die), the asymmetry control (cells split by the last producer's die), and the producers' die gap.
usage: fdie_premise.py <dump dir>..."""
import glob, os, statistics as st, sys
sys.path.insert(0, "${WS}/analysis/mono_audit_tools")
import crit_b2 as C
T = C.TICK_US
die = lambda b: (b & 7) >> 2
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
cells, offs, bylast = [], [], {0: [], 1: []}
for dd in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(dd, "**", "*.pt"), recursive=True)):
        if "L00_" in f:
            continue
        d = C.load_pt(f)
        ok, _ = C.trace_sanity(d, 8)
        if not ok:
            continue
        sk = C.detect_wtrace(d)
        k3, a = d["k3"], d["attn"]
        e = [[a.get(b, 0) for b in range(256) if die(b) == x and a.get(b, 0) > 0 and b not in sk] for x in (0, 1)]
        if e[0] and e[1]:
            offs.append(abs(st.median(e[1]) - st.median(e[0])) * T)
        t5 = {b: k3.get(b, 5) for b in range(8, 40) if k3.get(b, 5) > 0 and b not in sk}
        cons = [b for b in list(range(0, 8)) + list(range(40, 96)) if k3.get(b, 8) > 0 and b not in sk]
        if len(t5) < 24 or len(cons) < 48:
            continue
        last = max(t5, key=t5.get)
        lag = {c: (k3.get(c, 8) - t5[last]) * T for c in cons}
        same = [lag[c] for c in cons if die(c) == die(last)]
        other = [lag[c] for c in cons if die(c) != die(last)]
        ld = [max((v for b, v in t5.items() if die(b) == x), default=0) for x in (0, 1)]
        gap = abs(ld[0] - ld[1]) * T
        span = (max(k3.get(c, 8) for c in cons) - min(t5.values())) * T
        de = st.median(other) - st.median(same)
        cells.append((de, gap, st.median(same), st.median(other), max(lag.values()), span))
        bylast[die(last)].append(de)
print(f"FDIE cells {len(cells)} (TRACE_SANITY PASS, WTRACE dropped); die entry offset p50 {q(offs, .5):.2f} p90 {q(offs, .9):.2f} us")
for thr in (0.0, 0.5, 1.0):
    sel = [c for c in cells if c[1] >= thr]
    if not sel:
        continue
    print(f"FDIE gap>={thr}: n {len(sel)}  lag same-die p50 {q([c[2] for c in sel], .5):.2f}  other-die p50 {q([c[3] for c in sel], .5):.2f}  "
          f"die_effect p50 {q([c[0] for c in sel], .5):+.2f} p10 {q([c[0] for c in sel], .1):+.2f} p90 {q([c[0] for c in sel], .9):+.2f}  "
          f"max lag p50 {q([c[4] for c in sel], .5):.2f}  span first fin done -> last unpool sees all p50 {q([c[5] for c in sel], .5):.2f}")
m = (q(bylast[0], .5) + q(bylast[1], .5)) / 2 if bylast[0] and bylast[1] else float("nan")
print(f"FDIE by last-producer die (asymmetry control): die0 n {len(bylast[0])} de p50 {q(bylast[0], .5):+.2f}; die1 n {len(bylast[1])} de p50 {q(bylast[1], .5):+.2f}; mean {m:+.2f}")
