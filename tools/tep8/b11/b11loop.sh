#!/bin/bash
# b11loop.sh: lane TP8S gap-fill np8 holds on node-b0 + node-b1 (main 04:3xZ) while TP8K builds the B kit. One xlock hold per
# item of LOOP_ITEMS (space-separated; an item is a B11_STEPS list with ',' for several steps, e.g. "tr8 c1p d8 s4abs,s4abf").
# Recover-and-retry per item (USER via main 03:4xZ "就是这八张卡了...必须要跑": lanes all-ones >= 120 s, archive the stop file,
# expect check, rerun the item; no cap; never kill; a hang is reported, not retried). B-base preempt (main 04:3xZ): before
# every hold, if $D/.b_ready exists, stop here (the B base goes next). Lane helpers are s5loop.sh's (sourced, functions only).
set -u
D=$(cd "$(dirname "$0")" && pwd)
ITEMS=${LOOP_ITEMS:?LOOP_ITEMS}; OKS=${LOOP_OK_S:-120}
SF=$(cat "$D/.cur_stopf"); LOG=$D/b11loop_$(date -u +%H%M%S).log
say() { echo "[b11loop $(date -u +%T)] $*" | tee -a "$LOG"; }
eval "$(sed -n '/^lanes_ok_since() {/,/^}/p; /^wait_lanes() {/,/^}/p' "$D/s5loop.sh")"
say "start items [$ITEMS] stopfile $SF ok-window ${OKS}s"
for item in $ITEMS; do
  steps=${item//,/ }; try=0
  while :; do
    [ -e "$D/.b_ready" ] && { say "B kit ready ($(head -c 120 "$D/.b_ready")): stop before item [$steps] (B base preempts)"; exit 0; }
    try=$((try + 1)); wait_lanes
    [ -e "$D/.b_ready" ] && { say "B kit ready: stop before item [$steps] (B base preempts)"; exit 0; }
    if [ -s "$SF" ]; then mv "$SF" "${SF%.txt}_arch_$(date -u +%H%M%S).txt"; say "lane events archived"; fi
    bash "$D/expchk11.sh" | tee -a "$LOG" | grep -q FAIL && { say "STOP: bundle expect check failed"; exit 7; }
    L=$D/b11_${steps// /_}_t${try}_$(date -u +%H%M).log; echo "$(basename "$L")" > "$D/.cur_b11log"
    say "item [$steps] try $try -> $(basename "$L")"
    XL_STOPFILE=$SF B11_STEPS="$steps" bash "$D/stage_b11.sh" > "$L" 2>&1; rc=$?
    nd=$(grep -cE 'step [0-9]+ \([a-z0-9]+\) done on all nodes' "$L"); nw=$(echo $steps | wc -w)
    endl=$(grep -E 'END run|refusing' "$L" | tail -1 | cut -c1-250)
    say "item [$steps] try $try rc=$rc steps done $nd/$nw: $endl"
    [ "$nd" = "$nw" ] && break
    if [ -s "$SF" ]; then say "LANE EVENT during item [$steps] try $try: $(head -c 160 "$SF") -> recover and retry"; continue; fi
    case $endl in *"possible hang"*|*"not done"*|*HANG*) say "STOP: hang reported (rc $rc), not retried; ranks left as they are"; exit 4 ;; esac
    say "item [$steps] failed without a lane event (rc $rc): skip to the next item, report"; break
  done
done
say "ALL ITEMS DONE"
