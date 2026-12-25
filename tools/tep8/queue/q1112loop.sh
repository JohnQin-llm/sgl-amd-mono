#!/bin/bash
# q1112loop.sh (HARN 12-24 23:xZ, for TP8S5): the pairB runner = q58loop.sh for node-b0 + node-b1 (b11 hold form): runs
# `xq.py next --pair pairB` back to back (serial: one job at a time, a build never overlaps a timed step). Before its first job
# of the day it runs b11/pairB_open.sh once (bundle push, 05/08 caches installed with digest proof, soak11 lane sampler);
# a failed open pauses the pair (queue/PAUSED_pairB with the reason). Ends at the 14:05Z submit close or when queue/STOP_pairB
# exists; while queue/PAUSED_pairB exists (HANG / GPU fault text / failed open) it starts nothing. Keeps soak11.sh alive.
# Log: logs/q1112_runner.log. Start it at or after 02:30Z (it waits until then if started earlier; nothing touches 11/12 before).
set -u; cd "$(dirname "$0")"; export PYTHONHASHSEED=0
L=logs/q1112_runner.log
B11=../campaign/lanes/TP8S/kit/b11
say() { echo "[q1112loop $(date -u +%T)] $*" >> $L; }
say "start pid $$"
while :; do m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); [ $m -ge 150 ] && [ $m -lt 845 ] && break
  [ -e queue/STOP_pairB ] && { say "STOP_pairB before the window: exit"; exit 0; }; sleep 30; done
if [ ! -e $B11/.pairB_open_$(date -u +%m%d) ]; then
  say "window open: pairB_open.sh"
  out=$(bash $B11/pairB_open.sh 2>&1); r=$?; echo "$out" >> $L
  [ $r = 0 ] || { echo "pairB_open.sh rc=$r at $(date -u +%FT%TZ): $(echo "$out" | grep -E 'STOP|FAIL' | tail -2 | tr '\n' ' ')" > queue/PAUSED_pairB; say "open failed rc=$r: PAUSED_pairB"; }
fi
while true; do
  [ -e queue/STOP_pairB ] && { say "STOP_pairB: exit"; exit 0; }
  m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))
  if [ $m -lt 150 ] || [ $m -ge 845 ]; then say "pairB submit window closed (14:05Z): exit"; exit 0; fi
  [ -e queue/PAUSED_pairB ] && { sleep 60; continue; }
  pgrep -f "soak11.sh 14:30:00" > /dev/null || { say "soak11 not running: restart"; ( cd $B11 && SOAK_STOPF=$PWD/.s2stop11_live nohup setsid bash soak11.sh 14:30:00 10 > soak11_q1112_$(date -u +%m%d).out 2>&1 < /dev/null & ); sleep 20; }
  out=$(python3 xq.py next --pair pairB 2>&1); rc=$?
  echo "$out" >> $L
  case $rc in
    0) echo "$out" | grep -qE "^REPORT " && sleep 5 || sleep 45 ;;
    9|10) sleep 30 ;;
    *) sleep 10 ;;
  esac
done
