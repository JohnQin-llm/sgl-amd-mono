#!/bin/bash
# headline_b.sh <hold id> [step=s5ec]: pull node 0's S5 session headline lines + summary.json + agx_req.txt (read-only) into
# kit/b11/headline_<hold>.txt and print them.
set -u
H=${1:?hold}; ST=${2:-s5ec}
D=$(cd "$(dirname "$0")" && pwd); O=$D/headline_$H.txt
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
timeout 90 ssh $SSHO ${NODE_B0_SSH} "W=~/tp4mono/tp8s/b11/kf/logs/serve/${H}_$ST
  grep -E 'up after|KVCHK|KV PIN|launch->ready|STARTUP|CAPTURE|cache digest|CACHE|summary \(|STEPTIME|agx_req|decode log|RESULT|objchk|OBJ|prefill graph|REF|smoke' \$W/session_n0.log | cut -c1-2500
  echo '=== summary.json'; cat \$W/agentx/c1_*/summary.json 2>/dev/null | head -c 6000; echo
  echo '=== agx_req.txt'; cat \$W/agentx/c1_*/agx_req.txt 2>/dev/null | head -c 4000; echo
  echo '=== agentx dir'; ls -d \$W/agentx/c1_* 2>/dev/null" > "$O" 2>&1
cat "$O"
