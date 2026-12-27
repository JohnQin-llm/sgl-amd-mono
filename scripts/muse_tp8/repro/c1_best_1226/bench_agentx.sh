#!/usr/bin/env bash
# The measured bench: AgentX c=1 on node 0 of a SIM=1 server, after warmup.sh. The client is the AgentX harness's
# `aiperf profile --scenario agentx` with the scenario's own defaults; only the window (900 s) is set, as measured.
# Then the metric of record (scripts/muse_spark_tp4/agx_req.py over 8 chips: P90 interactivity = 1 / P90 of the
# per-request inter-token latency; throughput/chip = (ISL incl. cached + OSL) / window / chips) and the server's cycle
# time (STEPTIME: median of /get_server_info step_time_dict, SGLANG_RECORD_STEP_TIME=1).
#   AIPERF=<aiperf binary of the AgentX harness> bash bench_agentx.sh
# Optional: MODEL (tokenizer = the target checkpoint dir), PORT (30300), DURATION (900), OUT (./agentx_c1_<DURATION>s_<time>),
#           AIPERF_ENV (extra env for the client, e.g. its HF_HOME), ADMIN_KEY_FILE (only if the server runs with --admin-api-key)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=$(cd "$HERE/../../../.." && pwd)
AIPERF=${AIPERF:?set AIPERF to the AgentX harness aiperf binary}
MODEL=${MODEL:-/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4}
SM=${SERVED_NAME:-amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4}
PORT=${PORT:-30300}; U=http://127.0.0.1:$PORT
DURATION=${DURATION:-900}
OUT=${OUT:-$PWD/agentx_c1_${DURATION}s_$(date -u +%Y%m%dT%H%M)}
UNSAFE=; [ "$DURATION" -lt 900 ] && UNSAFE=--unsafe-override
mkdir -p "$OUT"
( export HF_HUB_OFFLINE= TRANSFORMERS_OFFLINE= HF_DATASETS_OFFLINE=1 AIPERF_DATASET_CONFIGURATION_TIMEOUT=10800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=10800 ${AIPERF_ENV:-}
  cd / && exec timeout --signal=INT $(( DURATION + 1200 )) "$AIPERF" profile \
    --scenario agentx --url "$U" --endpoint /v1/chat/completions \
    --model "$SM" --tokenizer "$MODEL" --tokenizer-trust-remote-code \
    --concurrency 1 --benchmark-duration "$DURATION" --record-processors 1 --server-metrics "$U/metrics" \
    --public-dataset semianalysis_cc_traces_weka_062126 --output-artifact-dir "$OUT" $UNSAFE --no-gpu-telemetry --ui none ) \
  > "$OUT/aiperf.log" 2>&1 || echo "aiperf rc $? (see $OUT/aiperf.log)"
python3 -P "$TREE/scripts/muse_spark_tp4/agx_req.py" --chips 8 --point c1 "$OUT" | tee "$OUT/agx_req.txt"
python3 - "$U/get_server_info" "${ADMIN_KEY_FILE:-}" "$OUT/server_info.json" <<'PY'
import json, statistics, sys, urllib.request
url, kf, out = sys.argv[1:4]
h = {"Authorization": "Bearer " + open(kf).read().strip()} if kf else {}
d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30).read())
json.dump(d, open(out, "w"))
def find(o):
    if isinstance(o, dict):
        if "step_time_dict" in o:
            return o["step_time_dict"]
        o = list(o.values())
    for v in o if isinstance(o, list) else []:
        r = find(v)
        if r is not None:
            return r
st = find(d) or {}
for k, v in st.items():
    xs = [float(x) for x in (v if isinstance(v, list) else [v]) if isinstance(x, (int, float))]
    if xs:
        print(f"STEPTIME {k}: n={len(xs)} median={statistics.median(xs) * 1000:.3f} ms")
PY
