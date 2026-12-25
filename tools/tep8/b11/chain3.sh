#!/bin/bash
# chain3.sh (main 03:5xZ): after the failed base s5ec hold (xlock pid $1; TypeError from the hoist kernel), push
# tep8_s5.env with SGLANG_MUSE_NORM_RESIDUAL_HOIST=0 (parity both nodes), then
#   base s5ec (warm FlyDSL cache from the failed attempt) -> CE pause -> Train-1 [s5ec s5g s5w] -> base [s5g s5w]
# via s5loop.sh (recover-and-retry on lane events). CE pause (main 03:5xZ): before the next hold wait until there were no
# new ACA lines on any domain for 120 s, at most 300 s after the previous hold ended; then go anyway (corrected-only,
# user "must run"). UE / unknown STATUS are hard stops in the S1 precheck (CESTOP), not here.
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[chain3 $(date -u +%T)] $*"; }
ce_last() {  # epoch of the newest ACANEW sample over both soak logs (0 = none today)
  local t; t=$(grep -h 'ACANEW' "$D"/soak_1224_030958.log "$D"/soak_1224_032559.log 2>/dev/null | grep -oE '^SOAK node-b[12] [0-9:]{8}' | awk '{print $3}' | sort | tail -1)
  [ -n "$t" ] && date -u -d "$(date -u +%F) $t" +%s || echo 0
}
ce_pause() {  # $1 = label
  local t0 now last; t0=$(date +%s)
  while :; do
    now=$(date +%s); last=$(ce_last)
    if [ $((now - last)) -ge 120 ]; then say "CE quiet $((now - last)) s (last ACANEW $(date -u -d @"$last" +%T)) -> go $1"; return 0; fi
    if [ $((now - t0)) -ge 300 ]; then say "CE still active after 300 s (last ACANEW $(date -u -d @"$last" +%T)) -> go $1 anyway (main: corrected-only, must run)"; return 0; fi
    sleep 10
  done
}
while kill -0 "$1" 2>/dev/null; do sleep 5; done
say "hold A ended: $(grep -E 'END run|ABORT' "$D/s5base_b1_0343.log" | tail -1 | cut -c1-200)"
bash "$D/push11.sh" forge/work/s5/tep8_s5.env > "$D/push11_hoist0.out" 2>&1; r=$?
say "push HOIST=0 env rc=$r: $(grep -E 'PARITY|EXPCHK|parity|FAIL' "$D/push11_hoist0.out" | tail -2 | tr '\n' ' ')"
[ $r = 0 ] || { say "STOP: push/parity failed"; exit 7; }
ce_pause "base s5ec"
S5_ARM=base LOOP_STEPS="s5ec" LOOP_TAG=c bash "$D/s5loop.sh" > "$D/s5loop_base.out" 2>&1; r=$?
say "base s5ec loop rc=$r"; [ $r = 0 ] || exit $r
ce_pause "Train-1"
S5_ARM=train1 LOOP_STEPS="s5ec s5g s5w" LOOP_TAG=t bash "$D/s5loop.sh" > "$D/s5loop_train1.out" 2>&1; r=$?
say "train1 loop rc=$r"; [ $r = 0 ] || exit $r
S5_ARM=base LOOP_STEPS="s5g s5w" LOOP_TAG=bw bash "$D/s5loop.sh" > "$D/s5loop_basew.out" 2>&1; r=$?
say "base s5g/s5w loop rc=$r"; exit $r
