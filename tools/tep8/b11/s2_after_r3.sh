#!/bin/bash
# s2_after_r3.sh (TP8S2 12-24 19:0xZ): back-to-back holds after R3 on node-a0/08 (no build in between: their caches are built in
# the R1 -> R3 window). 1) wait for R3's driver (s2_R3.out "S2_HOLD DONE") 2) DRH T-H1 + T-H2a hold (chain_th1.sh frozen copy
# .th1run.sh, TH_PHASE=hold TH2=1; needs th1/PRE_OK from the window's pre phase) 3) L1 lr8 hold (s2_hold.sh PLAN=s2_L1.plan).
# Each hold starts only with no xlock coordinator here and no yyq_xl_ container on either node; a failed hold does not stop
# the next one (independent lanes); a HANG (rc 4) stops everything (report).
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[s2_after_r3 $(date -u +%T)] $*"; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
quiet() { local i h n; for i in $(seq 1 60); do pgrep -f "xlock_a0.sh" > /dev/null || { n=0; for h in 05 08; do n=$((n + $(timeout 60 ssh $SSHO ${SSH_USER}@node-pod-$h 'docker ps --format "{{.Names}}" | grep -c "^yyq_xl_"' || echo 9))); done; [ $n = 0 ] && return 0; }; sleep 15; done; return 1; }
for i in $(seq 1 480); do grep -q "S2_HOLD DONE" s2_R3.out 2>/dev/null && break; grep -qE "^\[s2_r1r3 [0-9:]+\] STOP" s2_r1r3.out 2>/dev/null && { say "STOP: the R1 -> R3 window stopped: $(grep -E "^\[s2_r1r3 [0-9:]+\] STOP" s2_r1r3.out | tail -1)"; exit 3; }; sleep 15; done
grep -q "S2_HOLD DONE" s2_R3.out || { say "STOP: R3 not done after 2 h"; exit 3; }
r3=$(grep -oE "S2_HOLD DONE rc=[0-9]+" s2_R3.out | tail -1); say "R3 ended: $r3"
case $r3 in *rc=4) say "STOP: R3 HANG (report to main)"; exit 4;; esac
if [ "${SKIP_TH:-0}" != 1 ]; then
  quiet || { say "STOP: nodes not quiet for T-H"; exit 3; }
  [ -s th1/PRE_OK ] || { say "T-H skipped: no th1/PRE_OK (pre phase failed / not run)"; }
  if [ -s th1/PRE_OK ]; then say "T-H1 + T-H2a hold start"
    TH_PHASE=hold TH2=${TH2:-1} bash .th1run.sh > th1/chain_th1_hold.out 2>&1; r=$?
    say "T-H hold rc=$r: $(tail -2 th1/chain_th1_hold.out | tr '\n' ' ' | cut -c1-200)"
    [ $r = 4 ] && { say "STOP: T-H HANG"; exit 4; }
  fi
fi
quiet || { say "STOP: nodes not quiet for L1"; exit 3; }
say "L1 hold start (plan $(md5sum < s2_L1.plan | cut -c1-12))"
cp s2_hold.sh .s2hL1.tmp && mv .s2hL1.tmp .s2hL1run.sh
HT=L1 PLAN=s2_L1.plan LANES="" FAB=0 bash .s2hL1run.sh > s2_L1.out 2>&1; r=$?
say "L1 rc=$r: $(tail -1 s2_L1.out)"
say "S2_AFTER_R3 DONE"
