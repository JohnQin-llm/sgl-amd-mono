#!/bin/bash
# k2cta_local.sh: FFD k2cta.py (82f18533c7f1) on the M0 np8 dumps of hold tp8s_b11_1224_043351, CPU only on this workstation.
# Copies only the *_r[0-9].pt layer dumps (n0 from node-b0's hold dir, n1 from the node-b0 rs copy), after BP s5ec's AgentX
# window ("agentx C1 rc=" in node 0's session log): no ssh/tar on the nodes during the timed window.
set -u
K=${WS}/tp4mono/campaign/lanes/TP8S/kit/b11
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; HID=tp8s_b11_1224_043351
KC=${WS}/tp4mono/campaign/lanes/FFD/kit/k2rows/k2cta.py
[ "$(md5sum < $KC | cut -c1-12)" = 82f18533c7f1 ] || { echo "K2CTA STOP: k2cta.py md5 $(md5sum < $KC | cut -c1-12)"; exit 3; }
L='~/tp4mono/tp8s/b11/kf/logs/serve/tp8s_s5base_BP1_1224_063445_s5ec/session_n0.log'
for i in $(seq 1 80); do
  r=$(timeout 30 ssh $SSHO $H11 "grep -E 'agentx C1 rc=|RESULT s5 node0|RESULT s5 agentx' $L | head -1" 2>/dev/null)
  [ -n "$r" ] && { echo "[k2cta $(date -u +%T)] window over: $r" | cut -c1-200; break; }
  sleep 30
done
[ -n "$r" ] || { echo "K2CTA STOP: AgentX end not seen in 40 min"; exit 1; }
D=$HOME/k2cta_$HID; mkdir -p $D/n0 $D/n1
timeout 600 ssh $SSHO $H11 "cd ~/tp4mono/tp8s/b11/h3/out/tp8l_tr/$HID/n0 && tar -cf - --no-recursion \$(ls | grep -E '_r[0-9]\.pt$')" | tar -xf - -C $D/n0 || { echo "K2CTA STOP: n0 copy"; exit 3; }
timeout 600 ssh $SSHO $H11 "cd ~/tp4mono/tp8s/rs/$HID/n1 && tar -cf - --no-recursion \$(ls | grep -E '_r[0-9]\.pt$')" | tar -xf - -C $D/n1 || { echo "K2CTA STOP: n1 copy"; exit 3; }
echo "[k2cta $(date -u +%T)] n0 $(ls $D/n0 | wc -l) files $(du -sh $D/n0 | cut -f1), n1 $(ls $D/n1 | wc -l) files $(du -sh $D/n1 | cut -f1)"
cd /tmp && echo "=== K2CTA CALL k2cta.py n0 n1" && nice -n 10 timeout 900 ~/.venvs/tcpu312/bin/python -I $KC $D/n0 $D/n1; echo "=== K2CTA rc $?"
