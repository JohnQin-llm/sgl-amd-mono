#!/bin/bash
# chain10.sh (TP8S, main 07:1xZ/07:14Z): after Train-1 (chain9), ONE prof-only hold, two steps each <= ~15 min, warm caches, no AgentX:
#   pbase = BP stack + TP8K2 E1 follower supervisor (kit bstfsup = bst2081 + sglang-amd b0577775e9 engine.py, S5_FSUP=1,
#           node 1 waits 200 s (S5_N1_STOPN=100) before the RANKTERM backstop)
#   pt1   = Train-1 stack (bst366d + bstack_t1_lmh.env), no supervisor
# prof: decode ISL 120720 (BP AgentX median input) 25 steps + fresh 32K prefill 3 steps; per-step random admin key in the hold
# dir (session v7: --admin-api-key via EXTRA_ARGS, red() on logs, preflight grep, prof_client --admin-key-file, getj header).
# Nothing reaches the nodes before Train-1's END line (parity locked, its s5w bash reads the session file). CPU preflight of both
# steps' exact env (pfchk_b.sh, T1CHK + admin-key preflight line) before the submit.
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
S=$D/bundle/x/forge/work/s5
T1H=tp8s_s5train1_T11_1224_071341; T1L=$D/s5train1_T11_0713.log
say() { echo "[chain10 $(date -u +%T)] $*"; }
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
# 1. Train-1 END (exact xlock line) + chain9's own post-hold work
for i in $(seq 1 1080); do grep -q "END run $T1H " "$T1L" && break; sleep 5; done
grep -q "END run $T1H " "$T1L" || { say "STOP: no Train-1 END line after 90 min"; exit 3; }
say "T1: $(grep "END run $T1H " "$T1L" | head -1 | cut -c1-110)"
for i in $(seq 1 120); do grep -qE "CHAIN9 DONE|\[chain9 .*(STOP|LMHB FAIL)" chain9.out && break; sleep 5; done
say "chain9: $(grep -E 'CHAIN9 DONE|\[chain9 .*(STOP|LMHB FAIL)' chain9.out | tail -1 | cut -c1-160)"
grep -q "LMHB FAIL" chain9.out && { say "STOP: chain9 took the nolmh fallback (it submits its own hold): report"; exit 3; }
# 2. install + push the session v7 / prof_client v5 / kit bstfsup together (push11 regenerates b11_expect over the whole bundle)
[ "$(md5sum < .sess_v7_staged.sh | cut -c1-12)" = e97f4f47d918 ] && [ "$(md5sum < .prof_v5_staged.py | cut -c1-12)" = db1a21fb6e7c ] || { say "STOP: staged files changed"; exit 3; }
cp .sess_v7_staged.sh $S/.tep8_s5_session.sh.tmp && chmod --reference=$S/tep8_s5_session.sh $S/.tep8_s5_session.sh.tmp && mv $S/.tep8_s5_session.sh.tmp $S/tep8_s5_session.sh
cp .prof_v5_staged.py $S/.prof_client.py.tmp && chmod --reference=$S/prof_client.py $S/.prof_client.py.tmp && mv $S/.prof_client.py.tmp $S/prof_client.py
say "installed session $(md5sum < $S/tep8_s5_session.sh | cut -c1-12) prof_client $(md5sum < $S/prof_client.py | cut -c1-12)"
bash push11.sh forge/work/s5/tep8_s5_session.sh forge/work/s5/prof_client.py forge/kit/bstfsup > push_c10.out 2>&1; r=$?
say "PUSH rc=$r: $(tail -1 push_c10.out | cut -c1-200)"; [ $r = 0 ] || { say "STOP: push rc $r (push_c10.out)"; exit 3; }
# 3. CPU preflight of both steps' exact env (S5_AKDIR=/tmp: key file inside the --network none container only)
PROFP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,prof S5_SIM=1 S5_RUN_ONLY=0 S5_XCHK=0 S5_T_UP=1200 S5_N1_MAX=1500"
XP="S5_XPORT=fabric S5_NCHAN=unset S5_PFGRAPH=1 S5_PROF_ISL=120720 S5_AKDIR=/tmp S5_PFCHK_PY=work/s5/t1chk.py"
pf() {  # pf <label> <t1chk arm> KEY=VAL...
  local lab=$1 ta=$2 n; shift 2
  timeout 960 ssh $SSHO $H11 "PF_TAG=$lab bash ~/tp4mono/tp8s/pfchk_b.sh 0 $PROFP $XP S5_PFCHK_ARG=$ta $*" > pfchk_${lab}_n0.out 2>&1 &
  timeout 960 ssh $SSHO $H12 "PF_TAG=$lab bash ~/tp4mono/tp8s/pfchk_b.sh 1 $PROFP $XP S5_PFCHK_ARG=$ta $*" > pfchk_${lab}_n1.out 2>&1 &
}
pfv() {  # pfv <label> <t1chk arm>: verdict
  local lab=$1 ta=$2 ok=1 n
  for n in 0 1; do
    grep -E 'T1CHK RESULT|PREFLIGHT admin key|fsup:|PREFLIGHT-ONLY|PFCHK END' pfchk_${lab}_n$n.out | cut -c1-220 | sed "s/^/  [$lab n$n] /"
    grep -q "T1CHK RESULT arm=$ta PASS" pfchk_${lab}_n$n.out && grep -q 'PFCHK END .* rc=0 ' pfchk_${lab}_n$n.out || ok=0
  done
  grep -q "PREFLIGHT admin key: present" pfchk_${lab}_n0.out || { say "pfchk $lab: node 0 admin-key preflight line missing"; ok=0; }
  grep -qE -- '--admin-api-key [0-9a-f]{16,}' pfchk_${lab}_n0.out pfchk_${lab}_n1.out && { say "pfchk $lab: admin key visible in the pfchk output"; ok=0; }
  [ $ok = 1 ]
}
pf pbase base S5_KIT=bstfsup S5_FSUP=1 S5_N1_STOPN=100; sleep 3
pf pt1 t1 S5_KIT=bst366d S5_SGLENV=bstack_t1_lmh.env S5_CACHE_TAG=srv8train1_B; wait
pfv pbase base || { say "STOP: pfchk pbase not PASS"; exit 3; }
grep -q "fsup: " pfchk_pbase_n1.out || say "WARN pfchk pbase: no 'fsup:' line on node 1 (check)"
pfv pt1 t1 || { say "STOP: pfchk pt1 not PASS"; exit 3; }
say "pfchk pbase + pt1 PASS"
# 4. the prof-only hold (chain9's B-stack exports; no AgentX)
export IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 S5_TID=tep8_rel1_6a64099 S5_ENVF=tep8_s5_b.env S5_STUPF=tep8_s5_b_startup.env \
  S5_MENVF=tep8_s5_b_mono.env S5_STACK=B S5_KITN=bst2081 S5_T1ENV=bstack_t1_lmh.env
unset S5_AGX_DUR S5_PROF
ce_pause "prof-only hold (pbase + pt1)"
S5_EXTRA="S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_XPORT=fabric S5_NCHAN=unset S5_NCCL_DEBUG=INIT,NET S5_PROF_ISL=120720 S5_PROF_ISL_SRC=AgentX_BP_median_input_length_120720" \
  S5_ARM=base LOOP_STEPS="pbase pt1" LOOP_TAG=PP bash "$D/s5loop.sh" > "$D/s5loop_PP.out" 2>&1; r=$?
say "prof-only hold loop rc=$r"
sl=$(grep -oE "\-> s5base_PP[A-Za-z0-9_]+\.log" s5loop_PP.out | tail -1 | cut -c4-); hid=$(grep -m1 -oE "tp8s_s5base_PP[0-9]+_[0-9]{4}_[0-9]{6}" "$sl" | head -1)
say "hold $hid ($sl)"
[ -n "$hid" ] || { say "STOP: no hold id"; exit 3; }
# 5. traces + shutdown evidence -> traces/<hold>/<step>/{decode,prefill}/n0|n1, proc/
for st in pbase pt1; do
  for n in 0 1; do
    h=$H11; [ $n = 1 ] && h=$H12
    for pm in decode prefill; do mkdir -p traces/$hid/$st/$pm/n$n
      timeout 1200 scp $SSHO -q "$h:tp4mono/tp8s/b11/kf/logs/serve/${hid}_$st/traces/prof_${pm}_isl*/*" traces/$hid/$st/$pm/n$n/ 2>&1 | tail -1; done
    mkdir -p traces/$hid/$st/proc
    timeout 120 scp $SSHO -q "$h:tp4mono/tp8s/b11/kf/logs/serve/${hid}_$st/{procdump_*,rank_env_n$n.txt,xport_n$n.txt}" traces/$hid/$st/proc/ 2>&1 | tail -1
  done
  for pm in decode prefill; do say "TRACES $hid $st $pm: n0 $(ls traces/$hid/$st/$pm/n0 | grep -c trace.json.gz) n1 $(ls traces/$hid/$st/$pm/n1 | grep -c trace.json.gz) ($(du -sh traces/$hid/$st/$pm | cut -f1))"; done
done
say "CHAIN10 DONE rc=$r hold $hid"
