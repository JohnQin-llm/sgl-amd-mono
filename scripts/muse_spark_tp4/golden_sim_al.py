#!/usr/bin/env python3
"""The simulated acceptance length the InferenceX AgentX harness injects for a Muse Spark DFlash2 SGLang server: the
golden AL (thinking on) of the server's verifier, block with --speculative-use-block-verification and standard
otherwise, at k = speculative-num-draft-tokens - 1.

Usage: golden_sim_al.py --server-args "<the launch's sglang args>" [--explain]"""
import argparse
import shlex
import sys

# The harness's golden AL curves for muse-spark-open-816b-a42b-nvfp4 / dflash / muse-spark-open-dflash2, {k: AL}
GOLDEN = {
    "standard": {1: 1.85, 2: 2.54, 3: 3.06, 4: 3.44, 5: 3.70, 6: 3.93, 7: 4.05},
    "block": {2: 2.55, 3: 3.10, 4: 3.46, 5: 3.81, 6: 4.01, 7: 4.18},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-args", required=True)
    ap.add_argument("--explain", action="store_true")
    a = ap.parse_args()
    toks = [p for t in shlex.split(a.server_args) for p in (t.split("=", 1) if t.startswith("--") else [t])]
    val = {t.lstrip("-"): v for t, v in zip(toks, toks[1:] + [""]) if t.startswith("--")}
    if val.get("speculative-algorithm", "").lower() != "dflash":
        sys.exit("golden_sim_al: only the Muse DFlash2 curves are pinned here")
    width = val.get("speculative-num-draft-tokens", "")
    if not width.isdigit():
        sys.exit("golden_sim_al: --speculative-num-draft-tokens must be set (k = width - 1)")
    k = int(width) - 1
    verify = "block" if "--speculative-use-block-verification" in toks else "standard"
    if k not in GOLDEN[verify]:
        sys.exit(f"golden_sim_al: no golden AL for k={k} ({verify} verification)")
    if a.explain:
        print(f"golden_sim_al: verify={verify} k={k} AL={GOLDEN[verify][k]:g}", file=sys.stderr)
    print(f"{GOLDEN[verify][k]:g}")


if __name__ == "__main__":
    main()
