#!/bin/bash
# chain2.sh (main 03:4xZ reorder): wait for hold tp8s_s5base_b1 (xlock pid $1) to end after s5ec, then Train-1 E2E
# (s5ec seeded from the base cache) -> s5g -> s5w, then base s5g -> s5w; recover-and-retry via s5loop.sh
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[chain2 $(date -u +%T)] $*"; }
while kill -0 "$1" 2>/dev/null; do sleep 10; done
L=$D/s5base_b1_0343.log
say "hold A ended: $(grep -E 'END run' "$L" | tail -1 | cut -c1-250)"
grep -q 'step 1 (s5ec) done on all nodes' "$L" || { say "STOP: base s5ec did not complete; not starting Train-1"; exit 1; }
SF=$(cat "$D/.cur_stopf"); [ -s "$SF" ] && { mv "$SF" "${SF%.txt}_arch_$(date -u +%H%M%S).txt"; say "stop file archived (reorder marker + any lane lines)"; }
S5_ARM=train1 LOOP_STEPS="s5ec s5g s5w" LOOP_TAG=t bash "$D/s5loop.sh" > "$D/s5loop_train1.out" 2>&1; r=$?
say "train1 loop rc=$r"; [ $r = 0 ] || exit $r
S5_ARM=base LOOP_STEPS="s5g s5w" LOOP_TAG=bw bash "$D/s5loop.sh" > "$D/s5loop_basew.out" 2>&1; r=$?
say "base s5g/s5w loop rc=$r"; exit $r
