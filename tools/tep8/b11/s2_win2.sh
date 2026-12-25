#!/bin/bash
# s2_win2.sh (TP8S2 12-24 19:2xZ; user 19:17Z via main: T-H1 FIRST): finishes the R1 -> R3 build window and runs the holds
# back to back on node-a0/08:
#  1. wait until no yyq_tp8s_ build container runs on either node; relation batches ($RBATCH); s2_cbmgate.sh $ALLG
#  2. wait for the T-H pre phase (pid $THPID) to end (CPU job: no timed hold may start under it)
#  3. T-H1 hold: waits (<= 20 min) for the go file s2_th1.go = ONE line "<frozen chain copy> <env words...>" (written by
#     TP8S2 when the fork's TH_ARMS version is ready), then runs: env <env words> TH_PHASE=hold bash <frozen copy>
#  4. R3 (s2_hold.sh PLAN=s2_R3.plan) if its gates ($R3NEED) PASS 05==08, else skipped (reported)
#  5. T-H2a hold: same go-file form, s2_th2.go (skipped if absent at that point)
#  6. L1 (s2_hold.sh PLAN=s2_L1.plan)
# Before every hold: no xlock coordinator here, no yyq_xl_ container on either node. A HANG (rc 4) stops everything.
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[s2_win2 $(date -u +%T)] $*"; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H5=${NODE_A0_SSH}; H8=${NODE_A1_SSH}
: "${RBATCH:?}" "${ALLG:?}" "${R3NEED:?}" "${THPID:?}"
cnt() { timeout 60 ssh $SSHO $1 "docker ps --format '{{.Names}}' | grep -cE '^$2'"; }
quiet() { local i a b; for i in $(seq 1 60); do pgrep -f "xlock_a0.sh" > /dev/null || { a=$(cnt $H5 yyq_xl_); b=$(cnt $H8 yyq_xl_); [ "${a:-9}" = 0 ] && [ "${b:-9}" = 0 ] && return 0; }; sleep 15; done; return 1; }
hang() { [ "$1" = 4 ] && { say "STOP: HANG in $2 (report to main; nothing killed)"; exit 4; }; return 0; }
# 1. builds -> relations -> gate
for i in $(seq 1 120); do a=$(cnt $H5 yyq_tp8s_); b=$(cnt $H8 yyq_tp8s_); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 10; done
say "builds ended (05=$a 08=$b running)"
for h in node-a0 node-a1; do bash s2_cbm.sh $h $RBATCH > s2_cbm_launch_w2rel_$h.out 2>&1; done; sleep 20
bash s2_cbmgate.sh $ALLG > s2_cbmgate_w2.out 2>&1; grep -E "S2GATE|\[05\]" s2_cbmgate_w2.out | cut -c1-230
r3ok=1; for g in $R3NEED; do grep -qE "S2GATE $g PASS( 05==08|$)" s2_cbmgate_w2.out || { r3ok=0; say "R3 needs $g: not PASS 05==08"; }; done
# 2. T-H pre must be over (no CPU job under a timed hold)
for i in $(seq 1 180); do kill -0 $THPID 2>/dev/null || break; sleep 10; done
kill -0 $THPID 2>/dev/null && { say "STOP: T-H pre (pid $THPID) still running after 30 min"; exit 5; }
say "T-H pre ended: PRE_OK=$([ -s th1/PRE_OK ] && echo yes || echo no) $(grep -E 'chain_th1 .*(STOP|PRE_OK|DONE)' th1/chain_th1_pre.out | tail -2 | tr '\n' ' ' | cut -c1-220)"
# 3. T-H1 (go file)
thold() {  # thold <go file> <label> [wait s]: runs it if the go file exists (waits <= [wait s], default 0)
  local g=$1 lb=$2 w=${3:-0} i fc ev r
  for i in $(seq 1 $((w / 15 + 1))); do [ -s "$g" ] && break; [ $w = 0 ] && break; sleep 15; done
  [ -s "$g" ] || { say "$lb not ready (no go file $g)"; return 0; }
  read -r fc ev < "$g"; [ -f "$fc" ] || { say "$lb skipped: frozen copy $fc missing"; return 0; }
  quiet || { say "STOP: nodes not quiet for $lb"; exit 3; }
  say "$lb hold start: env $ev TH_PHASE=hold bash $fc ($(md5sum < "$fc" | cut -c1-12))"
  env $ev TH_PHASE=hold bash "$fc" > "th1/chain_${lb}_hold.out" 2>&1; r=$?
  say "$lb hold rc=$r: $(tail -3 "th1/chain_${lb}_hold.out" | tr '\n' ' ' | cut -c1-260)"; hang $r "$lb"; mv "$g" "$g.done"
}
thold s2_th1.go TH1 0
# 4. R3
if [ $r3ok = 1 ]; then quiet || { say "STOP: nodes not quiet for R3"; exit 3; }
  say "R3 hold start"; cp s2_hold.sh .s2hR3.tmp && mv .s2hR3.tmp .s2hR3run.sh
  HT=R3 PLAN=s2_R3.plan LANES="A:base C:base" FAB=0 TWFETCH="${TWFETCH:-}" bash .s2hR3run.sh > s2_R3.out 2>&1; r=$?
  say "R3 rc=$r: $(tail -1 s2_R3.out)"; hang $r R3
else say "R3 SKIPPED (gates)"; fi
# 5. T-H1 if it was not ready before R3, then T-H2a (only what has a go file now: no idle wait)
[ -e s2_th1.go.done ] || thold s2_th1.go TH1 0
thold s2_th2.go TH2 0
# 6. L1
quiet || { say "STOP: nodes not quiet for L1"; exit 3; }
say "L1 hold start (plan $(md5sum < s2_L1.plan | cut -c1-12))"; cp s2_hold.sh .s2hL1.tmp && mv .s2hL1.tmp .s2hL1run.sh
HT=L1 PLAN=s2_L1.plan LANES="" FAB=0 bash .s2hL1run.sh > s2_L1.out 2>&1; r=$?
say "L1 rc=$r: $(tail -1 s2_L1.out)"; hang $r L1
# 7. what is still pending (waits <= 20 min each for its go file)
[ -e s2_th1.go.done ] || thold s2_th1.go TH1 1200
[ -e s2_th2.go.done ] || thold s2_th2.go TH2 1200
say "S2_WIN2 DONE"
