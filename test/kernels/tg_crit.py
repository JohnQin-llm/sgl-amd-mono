# SPDX-License-Identifier: Apache-2.0
"""tg_crit.py <dump dir> [<dump dir> ...] [--skip-first N] [--skip-last N] [--json out]: the task-graph readout of an np8
traced layer chain (MONO-A TG1 v0). Reads the per-layer stamp dumps of ``tpn_dist`` / ``tpn_ex`` (one dir per node,
``trLnn_layer_<kind>_r<local gpu>.pt``: {attn, k2, k3, k1, attn_next} [BLOCKS, 96] int64 100 MHz ticks, 0 = unstamped)
and evaluates ``gfx1250.taskgraph`` ROWS / ROUNDS on them, each (rank, layer) on its own clock. Prints:
- the rows (mean / p50 / p10 / p90 / max-rank mean over the cells), the same definitions as TP8L's rowsplit.py;
- per round: the latest arriver's wait (min over ranks), the absorbed skew (mean over ranks - min) and the node split;
- the critical chain of the layer, slowest rank first (rows in launch order, their share of the layer).
CPU only; torch for the dumps."""

import glob
import json
import os
import re
import statistics as st
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from sgl_amd_mono.muse_spark.gfx1250 import taskgraph as TG  # noqa: E402

CHAIN = ["row2_attn", "row3_o", "row9a_x", "row4_route", "row6_exp", "row7_fin", "row8_unp", "row9b_bnd", "k1_xwait",
         "next_entry"]  # fmt: skip


def stamp(d, ev):
    nxt, part, idx, agg = TG.event(ev)
    t = d["attn_next"] if nxt else d[part]
    v = t[:, idx].double()
    v = v[v > 0] / 100.0
    if not v.numel():
        return float("nan")
    return float(v.max() if agg == "max" else v.min())


def cell(d):
    r = {name: stamp(d, a) - stamp(d, b) for name, a, b in TG.ROWS}
    r.update({name: stamp(d, a) - stamp(d, b) for name, a, b in TG.ROUNDS + TG.SKEW_ROUNDS})
    return r


def q(v, p):
    v = sorted(x for x in v if x == x)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    sf, sl = int(opt.get("skip-first", "1")), int(opt.get("skip-last", "1"))
    cells = []
    for di, dd in enumerate(args):
        fs = sorted(glob.glob(os.path.join(dd, "*L[0-9][0-9]_layer_*_r[0-9].pt")))
        lays = sorted({int(re.search(r"L(\d\d)_layer", f)[1]) for f in fs})
        keep = set(lays[sf : len(lays) - sl if sl else None])
        for f in fs:
            ll, g = int(re.search(r"L(\d\d)_layer", f)[1]), int(re.search(r"_r(\d)\.pt$", f)[1])
            if ll in keep:
                c = cell(torch.load(f, weights_only=False))
                c["rank"], c["layer_i"] = di * 4 + g, ll
                cells.append(c)
    if not cells:
        sys.exit(f"no dumps in {args}")
    keys = [n for n, _, _ in TG.ROWS] + [n for n, _, _ in TG.ROUNDS]
    print(f"TG_CRIT cells {len(cells)} ranks {sorted({c['rank'] for c in cells})} layers {sorted({c['layer_i'] for c in cells})}")
    print(f"{'us':12s} {'mean':>7s} {'p50':>7s} {'p10':>7s} {'p90':>7s} {'max-rank mean':>14s}")
    out = {}
    for k in keys:
        v = [c[k] for c in cells if c[k] == c[k]]
        per_l = {}
        for c in cells:
            if c[k] == c[k]:
                per_l.setdefault(c["layer_i"], []).append(c[k])
        mr = st.mean(max(x) for x in per_l.values()) if per_l else float("nan")
        out[k] = {"mean": st.mean(v) if v else float("nan"), "p50": q(v, 0.5), "max_rank": mr}
        print(f"{k:12s} {out[k]['mean']:7.2f} {q(v, 0.5):7.2f} {q(v, 0.1):7.2f} {q(v, 0.9):7.2f} {mr:14.2f}")
    byl = {}
    for c in cells:
        byl.setdefault(c["layer_i"], []).append(c)
    tot = 0.0
    for name, _, _ in TG.SKEW_ROUNDS:
        lat, ab = [], []
        for cs in byl.values():
            v = [c[name] for c in cs if c[name] == c[name]]
            if len(v) >= 2:
                lat.append(min(v))
                ab.append(st.mean(v) - min(v))
        n = {nd: st.mean([c[name] for c in cells if c["rank"] // 4 == nd and c[name] == c[name]] or [float("nan")])
             for nd in sorted({c["rank"] // 4 for c in cells})}
        tot += st.mean(ab)
        out[f"{name}_absorbed"] = st.mean(ab)
        print(f"ROUND {name}: latest arriver {st.mean(lat):5.2f} (p50 {st.median(lat):5.2f}) | absorbed skew "
              f"{st.mean(ab):5.2f} | " + " | ".join(f"n{nd} {m:5.2f}" for nd, m in n.items()))
    print(f"ROUND absorbed skew a layer, 4 rounds: {tot:.2f} us")
    lay = st.mean(c["layer"] for c in cells)
    print(f"CHAIN (mean over cells; sums to the layer {lay:.2f}):")
    for k in CHAIN:
        print(f"  {k:12s} {out[k]['mean']:6.2f}  {100 * out[k]['mean'] / lay:5.1f}%")
    print(f"  sum         {sum(out[k]['mean'] for k in CHAIN):6.2f}")
    print(f"HOP LEDGER (mean over cells; floor = bytes / 16.5 TB/s, 2.0 us an XGMI push, ~1 us a device hop):")
    print(f"  {'segment':12s} {'measured':>8s} {'floor':>6s} {'gap':>6s}  kind / floor basis")
    tm = tf = 0.0
    for name, kind, floor, why in TG.LEDGER:
        m = out[name]["mean"]
        tm, tf = tm + m, tf + floor
        print(f"  {name:12s} {m:8.2f} {floor:6.2f} {m - floor:6.2f}  {kind}: {why}")
    print(f"  {'sum':12s} {tm:8.2f} {tf:6.2f} {tm - tf:6.2f}")
    if opt.get("json"):
        with open(opt["json"], "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
