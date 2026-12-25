#!/bin/bash
# push the session (census fix) once BP s5ec's AgentX is over (no ssh/tar/sha pass on the nodes during the timed window)
K=${WS}/tp4mono/campaign/lanes/TP8S/kit/b11
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
L='~/tp4mono/tp8s/b11/kf/logs/serve/tp8s_s5base_BP1_1224_063445_s5ec/session_n0.log'
for i in $(seq 1 80); do
  r=$(timeout 30 ssh $SSHO ${NODE_B0_SSH} "grep -E 'agentx C1 rc=|RESULT s5' $L | head -2" 2>/dev/null)
  [ -n "$r" ] && { echo "[pushwait $(date -u +%T)] $r" | cut -c1-200; break; }
  sleep 30
done
[ -n "$r" ] || { echo "[pushwait $(date -u +%T)] no AgentX end seen in 40 min: not pushing"; exit 1; }
cd $K && timeout 600 bash push11.sh forge/work/s5/tep8_s5_session.sh 2>&1 | tail -4
