#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""agx_req.py [--chips N] [--point c1|c8|c32] EXPORT_DIR [...]: an AgentX (aiperf) run's InferenceX metrics from
profile_export.jsonl, computed as InferenceX's processing does (InferenceX inferencex-e2e/infx/results/agentic,
d45916ce3):
- records (artifacts.load_records_with_accounting): profiling phase (or no phase), no "error";
- ITL / TTFT (request_metrics.compute_latency_stats): per-request inter_token_latency / time_to_first_token, in s,
  finite and > 0 only; P90 interactivity = 1 / P90 ITL (common.percentile: linear interpolation);
- throughput (request_metrics.compute_throughput_stats): sum input_sequence_length (the whole prompt, cached prefix
  included) and sum output_sequence_length over max(request_end_ns) - min(request_start_ns); per chip = / GPU_COUNT
  (__init__.build_result; ours 4, the MI355X / VR200 TP8 rows 8).
Plus the full-hour band (c=1 x0.94-1.04; c=8 x0.96-0.99; c=32 x0.96-1.01: full-hour over short-window ratios
measured on GB300), the ISL / OSL distributions, and ratios vs the InferenceX bars (MI355X SGLang TP8, VR200
Dynamo-TRT TP8) and a stock run of ours (--stock)."""

import argparse
import json
import math
import os

# point -> (MI355X row, VR200 row, stock row): (P90 interactivity, tput/chip total, output, input)
BARS = {
    "c1": {
        "MI355X c=1": (684.9, 3845, 23.0, 3822),
        "VR200 c=1": (1087.0, 4221, 27.1, 4194),
    },
    "c8": {"MI355X c=7": (724.6, 6507, 46.9, 6460)},
    "c32": {"MI355X c=32": (209.2, 25160, 149.7, 25010)},
}
HOUR = {"c1": (0.94, 1.04), "c8": (0.96, 0.99), "c32": (0.96, 1.01)}


def pct(v, p):  # infx results/agentic/common.percentile
    if not v:
        return 0.0
    s = sorted(v)
    k = (len(s) - 1) * (p / 100)
    f = int(k)
    c = f + 1
    return s[f] if c >= len(s) else s[f] + (k - f) * (s[c] - s[f])


def val(r, k):
    m = r.get("metrics", {}).get(k)
    return m.get("value") if isinstance(m, dict) else m


def analyze(d, chips):
    recs, warm, err = [], 0, 0
    for line in open(os.path.join(d, "profile_export.jsonl")):
        if not line.strip():
            continue
        r = json.loads(line)
        ph = r.get("metadata", {}).get("benchmark_phase")
        warm += ph is not None and ph != "profiling"
        err += bool(r.get("error"))
        if r.get("error") or (ph is not None and ph != "profiling"):
            continue
        recs.append(r)
    pos = lambda k: [
        float(val(r, k)) / 1000
        for r in recs
        if val(r, k) is not None
        and math.isfinite(float(val(r, k)))
        and float(val(r, k)) > 0
    ]
    itl, ttft = pos("inter_token_latency"), pos("time_to_first_token")
    isl = [
        int(val(r, "input_sequence_length"))
        for r in recs
        if val(r, "input_sequence_length") is not None
    ]
    osl = [
        int(val(r, "output_sequence_length"))
        for r in recs
        if val(r, "output_sequence_length") is not None
    ]
    st = [
        int(r["metadata"]["request_start_ns"])
        for r in recs
        if r.get("metadata", {}).get("request_start_ns")
    ]
    en = [
        int(r["metadata"]["request_end_ns"])
        for r in recs
        if r.get("metadata", {}).get("request_end_ns")
    ]
    dur = (max(en) - min(st)) / 1e9
    return {
        "records": len(recs),
        "warmup": warm,
        "errored": err,
        "with_itl": len(itl),
        "p90_itl_ms": pct(itl, 90) * 1e3,
        "p50_itl_ms": pct(itl, 50) * 1e3,
        "p99_itl_ms": pct(itl, 99) * 1e3,
        "p90_intvty": 1 / pct(itl, 90),
        "p50_intvty": 1 / pct(itl, 50),
        "p90_ttft_s": pct(ttft, 90),
        "p50_ttft_s": pct(ttft, 50),
        "duration_s": dur,
        "tput_chip": (sum(isl) + sum(osl)) / dur / chips,
        "out_chip": sum(osl) / dur / chips,
        "in_chip": sum(isl) / dur / chips,
        "isl": (min(isl), pct(isl, 50), pct(isl, 90), max(isl)),
        "osl": (min(osl), pct(osl, 50), pct(osl, 90), max(osl)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", type=int, default=4)
    ap.add_argument("--point", choices=sorted(BARS), default="c1")
    ap.add_argument(
        "--stock", help="our stock run's export dir in the same harness (ratios)"
    )
    ap.add_argument("dirs", nargs="+")
    a = ap.parse_args()
    stock = analyze(a.stock, a.chips) if a.stock else None
    lo, hi = HOUR[a.point]
    for d in a.dirs:
        m = analyze(d, a.chips)
        print(f"== {d} ({a.point}, {a.chips} chips)")
        print(
            f"records {m['records']} (ITL-bearing {m['with_itl']}), warm-up {m['warmup']}, errored {m['errored']}, "
            f"window {m['duration_s']:.1f} s"
        )
        print(
            f"P90 interactivity {m['p90_intvty']:.1f} tok/s/user (median {m['p50_intvty']:.1f}); full-hour est "
            f"{m['p90_intvty'] * lo:.0f}-{m['p90_intvty'] * hi:.0f}"
        )
        print(
            f"ITL median {m['p50_itl_ms']:.3f} / P90 {m['p90_itl_ms']:.3f} / P99 {m['p99_itl_ms']:.3f} ms "
            f"(P90/median {m['p90_itl_ms'] / m['p50_itl_ms']:.3f}); TTFT median {m['p50_ttft_s']:.2f} / P90 {m['p90_ttft_s']:.2f} s"
        )
        print(
            f"throughput/chip total {m['tput_chip']:,.0f} (output {m['out_chip']:.1f}, input {m['in_chip']:,.0f}) tok/s"
        )
        print(
            "ISL min/median/P90/max "
            + "/".join(f"{x / 1000:.0f}K" for x in m["isl"])
            + "; OSL "
            + "/".join(f"{x:.0f}" for x in m["osl"])
        )
        refs = dict(BARS[a.point])
        if stock is not None:
            refs["stock"] = (
                stock["p90_intvty"],
                stock["tput_chip"],
                stock["out_chip"],
                stock["in_chip"],
            )
        for k, (i, t, o, n) in refs.items():
            print(
                f"  x {k}: interactivity {m['p90_intvty'] / i:.3f} ({i:.1f}), tput/chip {m['tput_chip'] / t:.3f} "
                f"({t:,.0f}), output {m['out_chip'] / o:.3f} ({o:.1f})"
            )
        print(
            "json "
            + json.dumps(
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
            )
        )


if __name__ == "__main__":
    main()
