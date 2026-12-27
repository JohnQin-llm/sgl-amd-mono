#!/usr/bin/env bash
# Short-request warm-up, on node 0 once the server answers, before EVERY timed window (as measured: twice before the
# AgentX window). 30 s with no request, then 6 short requests (~150-token prompts, sampled / greedy in turn, 1 s apart,
# max_tokens 64); each must answer. With SIM=1 it also compiles the draft attention Triton kernels that the server's
# own warm-up does not (the measured run wrote them here, before its timed window).
#   bash warmup.sh            (PORT 30300; SERVED_NAME amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4)
set -euo pipefail
PORT=${PORT:-30300}
SM=${SERVED_NAME:-amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4}
sleep 30
ok=0
for i in 1 2 3 4 5 6; do
  out=$(python3 - "http://127.0.0.1:$PORT" "$SM" "$i" 120 <<'PY' 2>&1
import json, sys, time, urllib.request
url, sm, i, to = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra "
         "tango uniform victor whiskey xray yankee zulu").split()
notes = " ".join(f"{words[(i * 7 + k) % 26]}-{(i * 131 + k * 17) % 997}" for k in range(60))
prompt = f"Request {i} of an idle-pause check. Here are some field notes: {notes}. Reply with one short sentence about them."
body = {"model": sm, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64}
body.update({"temperature": 1.0, "top_k": 64, "top_p": 1.0, "seed": 100 + i} if i % 2 else {"temperature": 0})
t = time.time()
r = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                      {"Content-Type": "application/json"}), timeout=to).read())
c = r["choices"][0]; u = r.get("usage") or {}
print(f"WARMUP req {i} {'sampled' if i % 2 else 'greedy'} s={time.time() - t:.2f} prompt_tokens={u.get('prompt_tokens')} "
      f"completion_tokens={u.get('completion_tokens')} finish={c.get('finish_reason')} ok={'message' in c}")
PY
) || true
  echo "$out"
  grep -q '^WARMUP req .* ok=True' <<< "$out" && ok=$((ok + 1))
  sleep 1
done
[ $ok = 6 ] && echo "WARMUP PASS (6/6 short requests answered after a 30 s idle)" || { echo "WARMUP FAIL ($ok/6)"; exit 1; }
