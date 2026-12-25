#!/bin/bash
# pwrsamp.sh <tag> <max_s>: read-only amd-smi power + gfx clock sampler (main 05:0xZ, M0 item (d)), host side, nice 19,
# our GPUs 0-3 only, every 2 s, local disk ~/tp4mono/tp8s/pwr/pwr_<tag>_<host>.log. Stops at <max_s> or when
# ~/tp4mono/tp8s/pwr/<tag>.stop exists. One line a sample:
#   PWR <host> <HH:MM:SS> g0 <W> <sclk MHz mean of gfx_*> g1 ... g3 ...
# Never touches GPU state (amd-smi metric is a read); no sudo.
set -u
TAG=${1:?tag}; MAX=${2:?max_s}
O=$HOME/tp4mono/tp8s/pwr; mkdir -p "$O"; H=$(hostname -s | sed 's/.*-pod-/pod-/'); L=$O/pwr_${TAG}_$H.log
SMI=$(command -v amd-smi || echo /usr/local/bin/amd-smi)
T0=$(date +%s); echo "PWRSTART $H $(date -u +%T) tag $TAG max ${MAX}s interval 2s gpus 0-3 pid $$" >> "$L"
while [ $(( $(date +%s) - T0 )) -lt "$MAX" ] && [ ! -e "$O/$TAG.stop" ]; do
  ts=$(date -u +%T)
  timeout 10 nice -n 19 "$SMI" metric -g 0 1 2 3 -p -c --json 2>/dev/null | nice -n 19 python3 -c '
import json, sys
h, ts = sys.argv[1], sys.argv[2]
try:
    d = json.load(sys.stdin)
except Exception as e:
    print(f"PWRERR {h} {ts} {type(e).__name__}"); sys.exit()
d = d.get("gpu_data", d) if isinstance(d, dict) else d
out = []
for g in d:
    p = (g.get("power") or {}).get("socket_power") or {}
    w = p.get("value") if isinstance(p, dict) else p
    cl = [v["clk"]["value"] for k, v in (g.get("clock") or {}).items() if k.startswith("gfx_") and isinstance(v, dict)
          and isinstance(v.get("clk"), dict) and isinstance(v["clk"].get("value"), (int, float))]
    gid = g.get("gpu"); sc = round(sum(cl) / len(cl)) if cl else "NA"
    out.append(f"g{gid} {w} {sc}")
print(f"PWR {h} {ts} " + " ".join(out))
' "$H" "$ts" >> "$L"
  sleep 2
done
echo "PWREND $H $(date -u +%T) tag $TAG" >> "$L"
