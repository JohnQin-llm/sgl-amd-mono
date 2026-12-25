#!/bin/bash
# q58watch.sh (TP8S3 12-24 20:2xZ): event lines for the pairA queue (Monitor stdout). Read-only. Every 60 s:
#  - runner log: START / REPORT / PAUSED / REJECTED / served-step / hold lines
#  - xlock step lines (go / done / failed / ABORT / HANG / END run) of the newest hold logs (b11 th1/th_hold_*.log, s2_Q*hold.log)
#  - served T-H holds: SREF / SBENCH / GSM8K / REF / tok/s lines of each step's session_n0.log on node-a0 (ssh, grep only)
set -u
X=${WS}/tp4mono/xnode; B=${WS}/tp4mono/campaign/lanes/TP8S/kit/b11
SEEN=$X/logs/.q58watch.seen; touch "$SEEN"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
emit() { while IFS= read -r ln; do k=$(printf '%s' "$ln" | md5sum | cut -c1-16); grep -q "^$k$" "$SEEN" || { echo "$k" >> "$SEEN"; echo "$ln" | cut -c1-300; }; done; }
while true; do
  grep -hE "START |REPORT |PAUSED|REJECTED|served .* step|hold .* -> |STOP_pairA|window closed" $X/logs/q58_runner.log 2>/dev/null | emit
  for f in $(ls -t $B/th1/th_hold_*.log $B/s2_Q*hold.log 2>/dev/null | head -2); do
    grep -hE "^\[xlock [0-9:]+\] (go step|step [0-9]+ .*(done|fail)|ABORT|HANG|END run|refus)" "$f" 2>/dev/null | sed -E 's/(go step [0-9]+ \([^)]*\), [^)]*\)).*/\1/' | sed "s|^|[$(basename $f)] |" | emit
  done
  hid=$(grep -ohE "tp8s_s5th_TH_[0-9]{4}_[0-9]{6}" $(ls -t $B/th1/th_hold_*.log 2>/dev/null | head -1) 2>/dev/null | head -1)
  if [ -n "$hid" ] && pgrep -f "bash \.th1run[0-9]\.sh" > /dev/null; then
    timeout 60 ssh $SSHO ${NODE_A0_SSH} "cd ~/tp4mono/tp8s/b11/kf/logs/serve 2>/dev/null && for d in ${hid}_*; do [ -f \$d/session_n0.log ] && grep -aoE '(SREF sha [0-9a-f]{16}|SBENCH (client|thru|cycle).*|GSM8K \[M\] accuracy=[0-9.]+|REF sha [0-9a-f]{16}.*|tok/s/user@p90itl=[0-9.]+.*|S5 STOP.*|PHASE [a-z0-9]+ (done|FAIL).*)' \$d/session_n0.log | sed \"s|^|[\${d#${hid}_}] |\"; done" < /dev/null 2>/dev/null | cut -c1-260 | emit
  fi
  sleep 60
done
