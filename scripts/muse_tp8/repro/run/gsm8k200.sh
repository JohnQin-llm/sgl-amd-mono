#!/usr/bin/env bash
# GSM8K-200 accuracy check, on node 0 of a server started with SIM=0 (simulated acceptance forces the accepted tokens,
# so a SIM=1 server's answers are void). As measured: sglang's few_shot_gsm8k, 200 questions, 5 shots (default), T 0.
#   GSM8K_DATA=<GSM8K test.jsonl> bash gsm8k200.sh
# Measured dataset: test.jsonl, 1319 lines, md5 6493e22fc90d491ae8da0b88ffcfebae (the GSM8K test split).
set -euo pipefail
PORT=${PORT:-30300}
: "${GSM8K_DATA:?path to GSM8K test.jsonl}"
echo "dataset $(md5sum < "$GSM8K_DATA" | cut -c1-12) ($(wc -l < "$GSM8K_DATA") lines)"
cd /tmp
python3 -m sglang.test.few_shot_gsm8k --host 127.0.0.1 --port "$PORT" --num-questions 200 --temperature 0 --data-path "$GSM8K_DATA"
