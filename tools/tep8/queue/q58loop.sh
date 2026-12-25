#!/bin/bash
# q58loop.sh (TP8S3 12-24 20:1xZ): the pairA runner = `xq.py next --pair pairA` back to back (serial: one job at a time, so a
# queued build never overlaps a timed step). Ends at the 02:05Z submit close or when queue/STOP_pairA exists; while
# queue/PAUSED_pairA exists (HANG / GPU fault text) it starts nothing. Log: logs/q58_runner.log.
set -u; cd "$(dirname "$0")"; export PYTHONHASHSEED=0
L=logs/q58_runner.log
say() { echo "[q58loop $(date -u +%T)] $*" >> $L; }
say "start pid $$"
while true; do
  [ -e queue/STOP_pairA ] && { say "STOP_pairA: exit"; exit 0; }
  m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))
  if [ $m -ge 125 ] && [ $m -lt 870 ]; then say "pairA submit window closed (02:05Z): exit"; exit 0; fi
  [ -e queue/PAUSED_pairA ] && { sleep 60; continue; }
  out=$(python3 xq.py next --pair pairA 2>&1); rc=$?
  echo "$out" >> $L
  case $rc in
    0) echo "$out" | grep -qE "^REPORT " && sleep 5 || sleep 45 ;;
    9|10) sleep 30 ;;
    *) sleep 10 ;;
  esac
done
