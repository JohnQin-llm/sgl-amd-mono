#!/bin/bash
# chain6.sh (main 04:4xZ "Train-1 goes right after the base number" + TP8K2 KIT_T1 04:5xZ + main 05:0xZ objchk at SERVER UP
# + TP8K2 05:01Z pre-declared lm_head-fail rule): B-stack Train-1 on node-b0 + node-b1.
# 1. wait for chain5 (B base) to end; only on "B BASE DONE" go on; train1 uses the SAME prefill-graph state as base ran.
# 2. push the train1 kit: kit/bst366d (366d67ef37 overlay, 47 files, 1 != base), work/s5/bstack_t1_lmh*.env, t1chk.py
#    (8bc4d650aa4b), objchk.py, FK12/lmh_gate_2081, session script (PREFLIGHT_ONLY + t1chk hook + objchk at server up).
# 3. per arm: exact session preflight on CPU (pfchk_b.sh, no devices, --network none) on both nodes + t1chk.py <arm>
#    (T1CHK RESULT arm=<arm> PASS, rc 0); objchk.py tool smoke on CPU once (no Traceback).
# 4. train1 hold via s5loop (recover-and-retry): lmhb (FK12 lm_head gate, 1 GPU node 0) -> s5ec (objchk at SERVER UP before
#    AgentX: ddraft s8 == c1p 5281c39f1de3 + every arm-only object != base, else no AgentX; AgentX c=1 600 s SIM 4.05,
#    STEPTIME) -> s5o (post-run confirm, both nodes) -> s5w (SIM 0 token-exact REF; after the number, never delays it).
#    RUN_MANIFEST before the go (mkmanifest_b.sh).
#    lmhb FAIL (TP8K2 pre-declared): report, then at once arm t1nolmh ("train1-nolmh"): base overlay bst2081 +
#    bstack_t1.env, cache srv8t1nolmh_B seeded from base, t1chk arm t1nolmh, steps s5ec s5o s5w. Any other failure: stop.
# 5. base hold: s5ec AgentX 900 s (same window as train1, main 05:2xZ) + s5w (SIM 0 REF) for the token-exact gate. The REF sha compare + t1noe0 decision is made by TP8S after.
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[chain6 $(date -u +%T)] $*"; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
IMGB=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
BASEC=cache/srv8base_B_tep8_rel1_6a64099
ce_last() {
  local t; t=$(grep -h 'ACANEW' $(ls -t "$D"/soak_1224_*.log | head -3) 2>/dev/null | grep -oE '^SOAK node-b[12] [0-9:]{8}' | awk '{print $3}' | sort | tail -1)
  [ -n "$t" ] && date -u -d "$(date -u +%F) $t" +%s || echo 0
}
ce_pause() {
  local t0 now last; t0=$(date +%s)
  while :; do
    now=$(date +%s); last=$(ce_last)
    if [ $((now - last)) -ge 120 ]; then say "CE quiet $((now - last)) s -> go $1"; return 0; fi
    if [ $((now - t0)) -ge 300 ]; then say "CE still active after 300 s -> go $1 anyway (main: corrected-only, must run)"; return 0; fi
    sleep 10
  done
}
pfchk() {  # pfchk <arm label> <t1chk arm> KEY=VAL...: exact session preflight + t1chk on both nodes; sets PFID
  local lab=$1 ta=$2; shift 2; local TA="$* S5_PFGRAPH=$PFG S5_PFCHK_PY=work/s5/t1chk.py S5_PFCHK_ARG=$ta" ok=1 n
  ( timeout 960 ssh $SSHO $H11 "PF_TAG=$lab bash ~/tp4mono/tp8s/pfchk_b.sh 0 $TA" > pfchk_${lab}_n0.out 2>&1 &
    timeout 960 ssh $SSHO $H12 "PF_TAG=$lab bash ~/tp4mono/tp8s/pfchk_b.sh 1 $TA" > pfchk_${lab}_n1.out 2>&1 & wait )
  for n in 0 1; do
    grep -E 'T1CHK|PREFLIGHT-ONLY|PFCHK END|pfchk ' pfchk_${lab}_n$n.out | cut -c1-260 | sed "s/^/  [$lab n$n] /"
    grep -q "T1CHK RESULT arm=$ta PASS" pfchk_${lab}_n$n.out && grep -q 'PFCHK END .* rc=0 ' pfchk_${lab}_n$n.out || ok=0
  done
  PFID=$(grep -oE "pfchk_B_${lab}_[0-9_]+" pfchk_${lab}_n0.out | head -1)/$(grep -oE "pfchk_B_${lab}_[0-9_]+" pfchk_${lab}_n1.out | head -1)
  [ $ok = 1 ]
}
manifest_bg() {  # manifest_bg <arm> <loop out> <t1chk arm> [MF_ vars]: RUN_MANIFEST as soon as stage_s5b prints the hold id
  local arm=$1 lo=$2 ta=$3; shift 3
  ( for i in $(seq 1 150); do
      sl=$(grep -oE "\-> s5${arm}_[A-Za-z0-9_]+\.log" "$lo" 2>/dev/null | tail -1 | cut -c4-)
      [ -n "$sl" ] && hid=$(grep -m1 -oE "tp8s_s5${arm}_[A-Za-z0-9]+_[0-9]{4}_[0-9]{6}" "$sl" 2>/dev/null) && [ -n "$hid" ] && break
      sleep 2
    done
    [ -n "${hid:-}" ] && env "$@" MF_PFCHK="PASS ($PFID; T1CHK RESULT arm=$ta PASS on both nodes)" bash mkmanifest_b.sh "$hid" "$D/$sl" "$arm" 2>&1 | tail -1 | sed 's/^/  [manifest] /' ) &
}
WC=${C6_WAIT:-chain7}  # 05:1xZ: the B base relaunch runs in chain7.sh (chain7.out)
while pgrep -f "bash .*$WC.sh" > /dev/null; do sleep 5; done
last=$(grep -E "^\[$WC " $WC.out | tail -1)
case "$last" in *"B BASE DONE"*) ;; *) say "STOP: B base not done ($last)"; exit 3 ;; esac
PFG=1; case "$last" in *"off (fallback)"*) PFG=0 ;; esac
say "base done ($last) -> train1 with S5_PFGRAPH=$PFG (same as base)"
[ -f "$D/.c6_skip_push" ] || {
  bash push11.sh forge/kit/bst366d forge/work/s5/bstack_t1_lmh.env forge/work/s5/bstack_t1_lmh_noe0.env forge/work/s5/t1chk.py \
    forge/work/s5/objchk.py forge/FK12/lmh_gate_2081 forge/work/s5/tep8_s5_session.sh forge/work/s5/kvchk.py \
    forge/FK12/r6sim_2081 forge/FK12/lmhog_2081 forge/FK12/ed2_2081 forge/FK12/n2l1_2081 forge/FK12/cyc8_fk12e > push_t1.out 2>&1
  r=$?; tail -3 push_t1.out | sed 's/^/  /'; [ $r = 0 ] || { say "STOP: push rc $r"; exit 3; }
}
for h in $H11 $H12; do timeout 60 scp $SSHO -q pfchk_b.sh "$h:tp4mono/tp8s/pfchk_b.sh" || { say "STOP: scp pfchk to $h"; exit 3; }; done
pfchk t1 t1 S5_KIT=bst366d S5_SGLENV=bstack_t1_lmh.env S5_CACHE_TAG=srv8train1_B S5_SEED=$BASEC ||
  { say "STOP: train1 preflight / T1CHK not PASS on both nodes (pfchk_t1_n0/1.out)"; exit 3; }
timeout 300 ssh $SSHO $H11 "timeout 240 nice -n 10 docker run --rm --name yyq_objsmoke_\$(date +%H%M%S) --network none --ulimit core=0 -v ~/tp4mono/tp8s/b11/kf:/kt8s -w /tmp $IMGB bash -c 'PYTHONPATH=/kt8s/pylib python3 -P /kt8s/work/s5/objchk.py /kt8s/cache/srv8base_tep8_bef2a79c6035_mn1 /kt8s/$BASEC \"\"'" > objsmoke.out 2>&1
grep -E 'OBJ |OBJCHK|Traceback|Error' objsmoke.out | head -12 | cut -c1-240 | sed 's/^/  [objsmoke] /'
grep -q 'Traceback' objsmoke.out && { say "STOP: objchk.py tool smoke raised (objsmoke.out)"; exit 3; }
grep -q 'OBJCHK ' objsmoke.out || { say "STOP: objchk.py tool smoke printed no verdict (objsmoke.out)"; exit 3; }
say "train1 preflight PASS ($PFID); objchk tool OK -> train1 hold"
# main 05:2xZ: the user's official TP4 launch page protocol = AgentX 900 s, no --unsafe-override -> every arm from train1 on
export S5_AGX_DUR=900
export IMG=$IMGB S5_TID=tep8_rel1_6a64099 S5_KITN=bst366d S5_ENVF=tep8_s5_b.env S5_STUPF=tep8_s5_b_startup.env \
  S5_MENVF=tep8_s5_b_mono.env S5_T1ENV=bstack_t1_lmh.env S5_STACK=B
OBJX="S5_OBJBASE=$BASEC S5_OBJWANT=5281c39f1de3"
ce_pause "train1 hold"
manifest_bg train1 "$D/s5loop_t1B.out" t1
S5_EXTRA="S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=$PFG S5_SEED=$BASEC $OBJX" \
  S5_ARM=train1 LOOP_STEPS="lmhb s5ec s5o s5w" LOOP_TAG=T1 bash "$D/s5loop.sh" > "$D/s5loop_t1B.out" 2>&1; r=$?
wait
say "train1 hold loop rc=$r"
if [ $r != 0 ]; then
  if grep -qE 'step 1 \(lmhb\) failed' "$D/s5loop_t1B.out" && ! grep -qE '\(lmhb\) done|done \[lmhb' "$D/s5loop_t1B.out"; then
    say "LMHB FAIL: lm_head B gate failed -> TP8K2 pre-declared fallback train1-nolmh (bst2081 + bstack_t1.env, own cache)"
    pfchk t1nolmh t1nolmh S5_KIT=bst2081 S5_SGLENV=bstack_t1.env S5_CACHE_TAG=srv8t1nolmh_B S5_SEED=$BASEC ||
      { say "STOP: train1-nolmh preflight / T1CHK not PASS (pfchk_t1nolmh_n0/1.out)"; exit 3; }
    say "train1-nolmh preflight PASS ($PFID) -> hold"
    export S5_KITN=bst2081 S5_T1ENV=bstack_t1.env
    ce_pause "train1-nolmh hold"
    manifest_bg t1nolmh "$D/s5loop_t1nB.out" t1nolmh MF_KIT=bst2081 MF_T1ENV=bstack_t1.env
    S5_EXTRA="S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=$PFG S5_SEED=$BASEC $OBJX" \
      S5_ARM=t1nolmh LOOP_STEPS="s5ec s5o s5w" LOOP_TAG=TN bash "$D/s5loop.sh" > "$D/s5loop_t1nB.out" 2>&1; r=$?
    wait
    say "train1-nolmh hold loop rc=$r"
    [ $r = 0 ] || { say "STOP: train1-nolmh hold failed (rc $r): report"; exit $r; }
  else
    say "STOP: train1 hold failed (rc $r), not an lmhb failure: report (no auto-fallback)"; exit $r
  fi
fi
say "TRAIN1 DONE -> base 900 s AgentX (same window as train1, main 05:2xZ) + base s5w (SIM 0 REF) for the token-exact gate"
export S5_KITN=bst2081
ce_pause "base s5w hold"
S5_EXTRA="S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=$PFG S5_SEED=cache/srv8base_tep8_bef2a79c6035_mn1" \
  S5_ARM=base LOOP_STEPS="s5ec s5w" LOOP_TAG=BR bash "$D/s5loop.sh" > "$D/s5loop_baseBR.out" 2>&1; r=$?
say "base s5w loop rc=$r"
[ $r = 0 ] && say "CHAIN6 DONE (compare REF sha: train1 s5w vs base s5w)"
exit $r
