#!/bin/bash
# push the session (procdump + rankenv, main 07:0xZ) after BP s5w's prof is over (main: no node work inside an AgentX window; prof
# also kept clean) and before chain9's Train-1 parity check. Trigger = exact end lines of the prof phase or node 0's RESULT.
K=${WS}/tp4mono/campaign/lanes/TP8S/kit/b11
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
L='~/tp4mono/tp8s/b11/kf/logs/serve/tp8s_s5base_BP1_1224_063445_s5w/session_n0.log'
for i in $(seq 1 120); do
  r=$(timeout 30 ssh $SSHO ${NODE_B0_SSH} "grep -E '\] (prof prefill rc=|WARN prof prefill skipped|RESULT s5 node0 )' $L | head -1" 2>/dev/null)
  [ -n "$r" ] && { echo "[pushwait2 $(date -u +%T)] trigger: $r" | cut -c1-220; break; }
  sleep 15
done
[ -n "$r" ] || { echo "[pushwait2 $(date -u +%T)] no trigger in 30 min: not pushing"; exit 1; }
cd $K && timeout 600 bash push11.sh forge/work/s5/tep8_s5_session.sh 2>&1 | tail -4
