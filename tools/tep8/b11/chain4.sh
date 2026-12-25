#!/bin/bash
# chain4.sh (main 04:1xZ): after chain3 (pid $1) ends (base s5ec #3 died in the TEP8 breakable prefill graph capture:
# "Unsupported BCG output buffer pair: list vs Tensor"), push tep8_s5_session.sh with --cuda-graph-backend-prefill
# disabled (S5_PFGRAPH=0 default, every arm; label "prefill-graph off (BCG list/tensor at TEP8)"), then
#   base s5ec (warm caches) -> CE pause -> Train-1 [s5ec s5g s5w] -> base [s5g s5w]
# via s5loop.sh (recover-and-retry on lane events). CE pause as chain3: <= 300 s waiting for 120 s without new ACA lines.
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[chain4 $(date -u +%T)] $*"; }
ce_last() {
  local t; t=$(grep -h 'ACANEW' "$D"/soak_1224_030958.log "$D"/soak_1224_032559.log 2>/dev/null | grep -oE '^SOAK node-b[12] [0-9:]{8}' | awk '{print $3}' | sort | tail -1)
  [ -n "$t" ] && date -u -d "$(date -u +%F) $t" +%s || echo 0
}
ce_pause() {
  local t0 now last; t0=$(date +%s)
  while :; do
    now=$(date +%s); last=$(ce_last)
    if [ $((now - last)) -ge 120 ]; then say "CE quiet $((now - last)) s (last ACANEW $(date -u -d @"$last" +%T)) -> go $1"; return 0; fi
    if [ $((now - t0)) -ge 300 ]; then say "CE still active after 300 s (last ACANEW $(date -u -d @"$last" +%T)) -> go $1 anyway (main: corrected-only, must run)"; return 0; fi
    sleep 10
  done
}
while kill -0 "$1" 2>/dev/null; do sleep 3; done
say "chain3 ended: $(tail -1 "$D/chain3.out" | cut -c1-200)"
bash "$D/push11.sh" forge/work/s5/tep8_s5_session.sh > "$D/push11_pfg0.out" 2>&1; r=$?
say "push session (prefill graph off) rc=$r: $(grep -E 'PARITY|EXPCHK|parity|FAIL' "$D/push11_pfg0.out" | tail -2 | tr '\n' ' ')"
[ $r = 0 ] || { say "STOP: push/parity failed"; exit 7; }
ce_pause "base s5ec"
S5_ARM=base LOOP_STEPS="s5ec" LOOP_TAG=d bash "$D/s5loop.sh" > "$D/s5loop_base.out" 2>&1; r=$?
say "base s5ec loop rc=$r"; [ $r = 0 ] || exit $r
ce_pause "Train-1"
S5_ARM=train1 LOOP_STEPS="s5ec s5g s5w" LOOP_TAG=t bash "$D/s5loop.sh" > "$D/s5loop_train1.out" 2>&1; r=$?
say "train1 loop rc=$r"; [ $r = 0 ] || exit $r
S5_ARM=base LOOP_STEPS="s5g s5w" LOOP_TAG=bw bash "$D/s5loop.sh" > "$D/s5loop_basew.out" 2>&1; r=$?
say "base s5g/s5w loop rc=$r"; exit $r
