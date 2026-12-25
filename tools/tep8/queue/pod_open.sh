#!/bin/bash
# pod_open.sh: window-open prep for the xlock pod pair (run from the workstation, ONLY inside 02:30Z-14:05Z).
#   1. time guard  2. home shared between node-b0/12? (informational)  3. copy the c=1 lead's kit
#   (tp4mono/c1lead/xnode, without logs/specs/__pycache__) and the xlock bench dir to both nodes (no deletions)
#   4. standalone read-only VPod precheck on both nodes (xlock.sh --precheck-only).
# exit: 0 ok | 2 precheck abort | 3 copy/ssh failure | 6 outside the window
set -u
m=$((10#$(date -u +%H) * 60 + 10#$(date -u +%M)))
[ $m -ge 150 ] && [ $m -lt 845 ] || { echo "refusing: outside the pod window (02:30Z-14:05Z); now $(date -u +%H:%MZ)"; exit 6; }
D=$(cd "$(dirname "$0")" && pwd)
SSHO=(-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR)
for a in node-b0 node-b1; do
  h=${SSH_USER}@node-$a
  echo "== $a $(date -u +%T)"
  timeout 40 ssh "${SSHO[@]}" "$h" 'hostname -s; df -P ~ | tail -1; mkdir -p ~/tp4mono/c1lead/xnode ~/tp4mono/xnode/bench; ls ~/yyq_pod/tools/gpulock/gpulock 2>&1' || exit 3
  (cd "$D/../c1lead/xnode" && tar -cf - --exclude=logs --exclude=specs --exclude=__pycache__ .) |
    timeout 120 ssh "${SSHO[@]}" "$h" 'tar -xf - -C ~/tp4mono/c1lead/xnode && echo "c1lead kit: $(ls ~/tp4mono/c1lead/xnode | wc -l) files"' || exit 3
  (cd "$D/bench" && tar -cf - .) |
    timeout 60 ssh "${SSHO[@]}" "$h" 'tar -xf - -C ~/tp4mono/xnode/bench && echo "bench: $(ls ~/tp4mono/xnode/bench | tr "\n" " ")"' || exit 3
done
exec "$D/xlock.sh" --pair pod --precheck-only --step true --id podopen --label "pod window-open precheck"
