#!/usr/bin/env bash
# The measured c=1 bench, on node 0 once the server answers: tools/sbench.py with the measured arguments.
#   120 s of back-to-back requests on ONE 120720-token prompt (the AgentX median input length), resent (prefix-cached after
#   the first), OSL 4096 with ignore_eos, AgentX sampling (temperature 1.0, top_k 64, top_p 1.0); then one fresh 32K prefill.
#   Readout: P90 tok/s/user = 1000 / P90 of the per-request mean ITL (linear interpolation); output tok/s/chip over 8 GPUs;
#   ms/cycle from node 0's server log (TP0 "Decode batch" lines in the 115-135K context bucket).
#   SERVER_LOG=<node-0 server log (stdout+stderr of launch_node.sh)> bash bench_c1.sh
set -euo pipefail
REPRO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${SERVER_LOG:?node 0 server log (the TP0 Decode lines are read from it)}"
PORT=${PORT:-30300}
OUT=${OUT:-./sbench_out}
mkdir -p "$OUT"
python3 "$REPRO/tools/sbench.py" --url "http://127.0.0.1:$PORT" --log "$SERVER_LOG" --isl 120720 --osl 4096 --dur 120 \
  --pf-isl 32768 --pf-osl 8 --pf-n 1 --blo 115000 --bhi 135000 --tag c1 --label "$(. "$REPRO/repro.conf"; echo "$CONFIG_NAME")" \
  --sampling agentx --json-out "$OUT/sbench.json" ${ADMIN_KEY_FILE:+--admin-key-file "$ADMIN_KEY_FILE"} | tee "$OUT/sbench.txt"
