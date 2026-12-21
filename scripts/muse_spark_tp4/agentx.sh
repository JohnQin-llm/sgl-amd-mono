#!/bin/bash
# agentx.sh: one AgentX run (InferenceX agentic traces) against a running server, then its InferenceX metrics.
# The client is `aiperf profile --scenario agentx` with the scenario's own defaults (trajectory start 25-75%, 10 warm-up
# requests a lane, seed 42), as InferenceX's `agentx profile` runs it; only the window is ours.
# Environment:
#   AIPERF       the AgentX harness's aiperf binary (required)
#   URL          server URL (http://127.0.0.1:30000)
#   TOKENIZER    the target checkpoint directory (required)
#   MODEL_NAME   the served model name (amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4)
#   CONC         concurrency (1); POINT c1 | c8 | c32 picks the reference bars in agx_req.py (c1)
#   DURATION     benchmark window in s (900; InferenceX's official runs use 3600; below 900 needs --unsafe-override,
#                which this script adds)
#   OUT          artifact directory (./agentx_c<CONC>_<DURATION>s_<UTC time>)
#   CHIPS        GPUs serving the model, for throughput per chip (4)
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AIPERF=${AIPERF:?set AIPERF to the AgentX harness aiperf binary}
TOKENIZER=${TOKENIZER:?set TOKENIZER to the target checkpoint directory}
URL=${URL:-http://127.0.0.1:30000}
MODEL_NAME=${MODEL_NAME:-amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4}
CONC=${CONC:-1}; DURATION=${DURATION:-900}; CHIPS=${CHIPS:-4}; POINT=${POINT:-c1}
OUT=${OUT:-$PWD/agentx_c${CONC}_${DURATION}s_$(date -u +%Y%m%dT%H%M)}
UNSAFE=; [ "$DURATION" -lt 900 ] && UNSAFE=--unsafe-override
mkdir -p "$OUT"
curl -sf -m 30 "$URL/health" > /dev/null || { echo "server at $URL is not healthy" >&2; exit 1; }
"$AIPERF" profile --scenario agentx --url "$URL" --endpoint /v1/chat/completions \
  --model "$MODEL_NAME" --tokenizer "$TOKENIZER" --tokenizer-trust-remote-code \
  --concurrency "$CONC" --benchmark-duration "$DURATION" --record-processors 1 --server-metrics "$URL/metrics" \
  --public-dataset semianalysis_cc_traces_weka_062126 --output-artifact-dir "$OUT" $UNSAFE --ui none \
  2>&1 | tee "$OUT/aiperf.log"
python3 "$HERE/agx_req.py" --chips "$CHIPS" --point "$POINT" "$OUT" | tee "$OUT/inferencex_metrics.txt"
