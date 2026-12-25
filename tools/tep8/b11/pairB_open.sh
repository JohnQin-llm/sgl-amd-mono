#!/bin/bash
# pairB_open.sh (HARN 12-24 23:xZ): window-open prep for the pairB queue pair (node-b0 + node-b1, b11 hold form), run ONCE from
# the workstation inside 02:30-14:05Z (q1112loop.sh calls it before its first job; marker b11/.pairB_open_<date>).
# Step 0 is the operator's, not this script's (standing user rule): at window open stop foreign GPU jobs and the ssh-disconnect
# script on 11/12 (an earlier 907 MB push at 23:00Z was cut by "Connection reset by peer" outside the window).
#   1  push11.sh of the whole bundle (forge -> kf, tp8s/h3 work + mono, cpuc.sh, xn1kit, m0, h3_cache_ref): b11_expect parity
#   2  cache11.sh install <every cache in HARN/caches11>: the 05/08-built caches, digest == node-a0's or FAIL (never overwrite)
#   3  soak11.sh until 14:30:00 (10 s, read-only lanes + ACA), SOAK_STOPF=b11/.s2stop11_live (s2_hold11.sh's live stop feed)
# Exit 0 = all three ok (marker written); else the failing step's rc (q1112loop pauses the pair with the reason).
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
m=$((10#$(date -u +%H) * 60 + 10#$(date -u +%M)))
[ $m -ge 150 ] && [ $m -lt 845 ] || { echo "refusing: outside 02:30Z-14:05Z; now $(date -u +%H:%MZ)"; exit 6; }
say() { echo "[pairB_open $(date -u +%T)] $*"; }
O=$D/pairB_open_$(date -u +%m%d_%H%M%S).log
say "push (log $O)"
bash push11.sh forge tp8s/h3/work tp8s/h3/mono tp8s/cpuc.sh tp8s/xn1kit tp8s/m0 tp8s/h3_cache_ref > "$O" 2>&1; r=$?
say "push rc=$r: $(grep -E 'PUSH OK|PUSH FAIL|PARITY' "$O" | tail -2 | tr '\n' ' ' | cut -c1-240)"
[ $r = 0 ] || { say "STOP: push failed (see $O)"; exit 3; }
S=$D/../../../HARN/caches11; CS=$(ls "$S" 2>/dev/null | grep -v '^\.' | tr '\n' ' ')
if [ -n "$CS" ]; then
  bash cache11.sh install $CS >> "$O" 2>&1; r=$?
  grep -E "^CACHE11" "$O" | sed 's/^/  /'
  [ $r = 0 ] || { say "STOP: cache install / digest check failed"; exit 4; }
fi
if ! pgrep -f "soak11.sh 14:30:00" > /dev/null; then
  : > "$D/.s2stop11_live"
  SOAK_STOPF=$D/.s2stop11_live nohup setsid bash soak11.sh 14:30:00 10 > "$D/soak11_q1112_$(date -u +%m%d).out" 2>&1 < /dev/null &
  sleep 30; say "soak11 started: $(ls -t soak_*.log | head -1) $(tail -2 "$(ls -t soak_*.log | head -1)" | tr '\n' ' ' | cut -c1-200)"
fi
touch "$D/.pairB_open_$(date -u +%m%d)"; say "OPEN OK"
