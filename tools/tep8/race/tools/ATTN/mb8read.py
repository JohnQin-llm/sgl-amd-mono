#!/usr/bin/env python3
"""ATTN: per-arm mb8 graph table from an mb8 results file (MB8 ARM <arm> <graph> us_per_layer net X raw Y ...):
net and raw per graph, the 3:1 pure average ((3 sl + fu) / 4), and mix / mxa / alx minus it. usage: mb8read.py <results.txt>"""
import re
import sys

rows = {}
pat = re.compile(r"MB8 \S+ ARM (\S+) (\w+) us_per_layer net ([-\d.]+) raw ([-\d.]+)")
for line in open(sys.argv[1]):
    m = pat.search(line)
    if m:
        rows.setdefault(m.group(1), {})[m.group(2)] = (float(m.group(3)), float(m.group(4)))
graphs = ["mix", "mxa", "alx", "sl", "fu"]
for kind in (0, 1):
    print(("net" if kind == 0 else "raw") + " us/layer")
    print(f"{'arm':<12}" + "".join(f"{g:>8}" for g in graphs) + f"{'3:1':>8}{'mix-3:1':>9}{'mxa-3:1':>9}{'alx-3:1':>9}")
    for arm, g in rows.items():
        v = {k: g[k][kind] for k in g}
        pure = (3 * v["sl"] + v["fu"]) / 4 if "sl" in v and "fu" in v else float("nan")
        cells = "".join(f"{v.get(k, float('nan')):8.2f}" for k in graphs)
        d = "".join(f"{v.get(k, float('nan')) - pure:9.2f}" for k in ("mix", "mxa", "alx"))
        print(f"{arm:<12}{cells}{pure:8.2f}{d}")
for line in open(sys.argv[1]):
    if re.search(r"MB8 \S+ (D |AA |ARM_INVALID|ARM_NOOP|AUXEQ|RESULT)", line):
        print(line.rstrip()[:400])
