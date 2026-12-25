#!/usr/bin/env python3
"""mb8cmp.py <step log>... : mb8's D lines vs the cyc8 deltas they must reproduce (MBR1 / R3, P50 SEGT layers / 60)."""
import re
import sys

CYC8 = {  # arm id: cyc8 P50 layers delta vs its base, us/layer [M] (MBR1 m0 mean 4400.475; R3 base mean 4394.225)
    "B:j": (4379.745 - 4400.475) / 60, "B:f": (4773.255 - 4400.475) / 60, "B:os": (4469.365 - 4400.475) / 60,
    "B:jf2": (4718.15 - 4400.475) / 60, "B:jfo": (4816.54 - 4400.475) / 60, "A:s2": (4758.29 - 4394.225) / 60,
}
LEVEL = {"B:m0": 4400.475 / 60, "A:base": 4394.225 / 60}
rows, lv = [], {}
for p in sys.argv[1:]:
    for ln in open(p, errors="replace"):
        m = re.search(r"MB8 \S+ D (\S+) - (\S+) us_per_layer \| mix ([+-][0-9.]+) \(raw ([+-][0-9.]+)\) A-A (\S+) noise ([0-9.]+) (\w+)", ln)
        if m:
            mx = re.search(r"\| mxa ([+-][0-9.]+)", ln)
            sl = re.search(r"\| sl ([+-][0-9.]+)", ln)
            fu = re.search(r"\| fu ([+-][0-9.]+)", ln)
            rows.append((m[1], float(m[3]), float(m[4]), m[5], float(m[6]), sl and float(sl[1]), fu and float(fu[1]), mx and float(mx[1])))
        m = re.search(r"MB8 \S+ ARM (\S+) (mix|mxa|sl|fu) us_per_layer net ([0-9.]+) raw ([0-9.]+)", ln)
        if m:
            lv.setdefault(m[1], {})[m[2]] = (float(m[3]), float(m[4]))
print("arm      cyc8 D   mb8 mix net D  (raw D)  resid(net)  A-A    noise   sl D    fu D   mxa D")
for a, dn, dr, aa, nz, sl, fu, mx in rows:
    c = CYC8.get(a)
    print(f"{a:8s} {c:+7.2f}   {dn:+7.2f}        ({dr:+6.2f})  {dn - c:+6.2f}     {aa:>6s} {nz:6.2f}  {sl if sl is None else f'{sl:+.2f}':>6}  {fu if fu is None else f'{fu:+.2f}':>6}  {mx if mx is None else f'{mx:+.2f}':>6}"
          if c is not None else f"{a:8s} (no cyc8 ref) {dn:+.2f} ({dr:+.2f})")
for a, kk in sorted(lv.items()):
    if "mix" in kk:
        n, r = kk["mix"]
        ref = f" vs cyc8 {LEVEL[a]:.2f} (raw - cyc8 {r - LEVEL[a]:+.2f})" if a in LEVEL else ""
        alt = ""
        if "sl" in kk and "fu" in kk:
            w = 0.75 * kk["sl"][0] + 0.25 * kk["fu"][0]
            alt = f" | 3:1 sl/fu net {w:.2f} -> mix - 3:1 {n - w:+.2f}" + (f", mxa - 3:1 {kk['mxa'][0] - w:+.2f}, mix - mxa {n - kk['mxa'][0]:+.2f}" if "mxa" in kk else "")
        print(f"LEVEL {a}: mix raw {r:.2f} net {n:.2f}{ref}{alt}")
