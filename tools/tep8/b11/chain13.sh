#!/bin/bash
# chain13.sh (TP8S fork 12-24 08:5xZ for TP8S; TP8K2 queue Q4 ~10:45Z): ONE hold on node-b0 + node-b1, three short serving arms on
# TP8K2's fsup3 T1 stack, session v8 phase sbench (c=1 bench of the resent ISL-120720 prompt, OSL 4096, 120 s + one fresh 32K
# prefill; SBENCH readout), E1 follower supervisor on both nodes (S5_FSUP=1, node 1 waits 100 x 2 s before RANKTERM), each step
# <= ~15 min incl. startup:
#   sbc control (kit bstt1f3 + bstack_t1_lmh.env, cache srv8train1_B) | sbs SP off + expert placement off (checkpoint order)
#   (+ SGLANG_ROCM_MUSE_PREFILL_SP=0, cache srv8t1spoff_B seeded from T1's) | sbm MQP (kit bstt1f3mqp + SGLANG_SCHED_MQ_PUSH=1)
# 1. wait for "CHAIN12 DONE" in chain12.out (or K/.q4_go), bounded at 13:00Z
# 2. install by temp+mv (staged md5s checked first): session v8 + sbench.py + 2 env files -> bundle forge/work/s5; kits bstt1f3 /
#    bstt1f3mqp -> forge/kit (each file == its md5 list); .stage_s5b_sb.tmp -> stage_s5b.sh (local driver)
# 3. push11 exactly those bundle paths (parity + full b11_expect check on both nodes)
# 4. CPU preflight (pfchk_b.sh, --network none, no GPU) of each step's exact env on both nodes: T1CHK PASS, KITCHK union PASS +
#    engine.py / environ.py from the kit, fsup line, the arm's env file + knob, no admin key anywhere (no prof in these steps).
#    sbs is preflighted with S5_SEED= (empty): its run cache stays empty, so the hold's own start seeds it
# 5. CE pause, then s5loop (recover-and-retry) S5_STEPS "sbc sbs sbm" LOOP_TAG=SB, chain10's B-stack exports + the hold's S5_EXTRA
# 6. collect per hold x step: both nodes' session + server logs (+ sbench.txt/json, kitchk, rank env, rankcal) -> sblogs/<hold>/<step>/
#    n0|n1; SBENCH / KITCHK / RANKTERM / FSUP / fsup3 teardown lines -> sb_results.txt
# 7. CHAIN13 DONE
# No node work outside 02:30-14:30Z (push11 refuses; s5loop stops at 13:50Z). Nothing is killed; a failed step stops the hold
# (stage_s5b failon) and is reported.
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
B=$D/bundle/x/forge; S=$B/work/s5; SN=$D/stage_next/sb/forge
say() { echo "[chain13 $(date -u +%T)] $*"; }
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
# 1. chain12 done (or a manual go)
until grep -q "CHAIN12 DONE" chain12.out 2> /dev/null || [ -e .q4_go ]; do
  [ "$(date -u +%H%M)" \> 1300 ] && { say "STOP: no CHAIN12 DONE / .q4_go by 13:00Z"; exit 3; }
  sleep 10
done
say "go: $(grep -h 'CHAIN12 DONE' chain12.out 2> /dev/null | tail -1 | cut -c1-160)$([ -e .q4_go ] && echo ' (.q4_go present)')"
# 2. install (staged md5s first: any drift since the fork's report stops here)
want() { [ "$(md5sum < "$1" | cut -c1-12)" = "$2" ] || { say "STOP: staged $1 md5 $(md5sum < "$1" | cut -c1-12) != $2"; exit 3; }; }
want .sess_v8_staged.sh 2cf7dfcd115d; want .stage_s5b_sb.tmp 1a46eec5d220
want "$SN/work/s5/sbench.py" d9a0ab2047ce; want "$SN/work/s5/bstack_t1_lmh_mqp.env" eabf1e3f9df9; want "$SN/work/s5/bstack_t1_lmh_spoff.env" be9e4ea1f210
want "$SN/kit/bstt1f3.files.md5" 0e315d967291; want "$SN/kit/bstt1f3mqp.files.md5" c7a35a30d896
inst() {  # inst <src> <dst>: temp + mv, mode of the file it replaces (644 for a new one)
  local t; t=$(dirname "$2")/.$(basename "$2").c13tmp
  cp "$1" "$t" && { if [ -e "$2" ]; then chmod --reference="$2" "$t"; else chmod 644 "$t"; fi; } && mv "$t" "$2" || { say "STOP: install $2"; exit 3; }
}
inst .sess_v8_staged.sh "$S/tep8_s5_session.sh"
for f in sbench.py bstack_t1_lmh_mqp.env bstack_t1_lmh_spoff.env; do inst "$SN/work/s5/$f" "$S/$f"; done
for k in bstt1f3 bstt1f3mqp; do
  if [ -d "$B/kit/$k" ]; then diff -rq "$SN/kit/$k" "$B/kit/$k" > /dev/null || { say "STOP: $B/kit/$k exists and differs from the staged kit"; exit 3; }
  else cp -a "$SN/kit/$k" "$B/kit/.$k.c13tmp" && mv "$B/kit/.$k.c13tmp" "$B/kit/$k" || { say "STOP: kit $k install"; exit 3; }; fi
  ( cd "$B/kit/$k" && sed 's|  sglang/python/|  python/|' "$SN/kit/$k.files.md5" | md5sum -c --quiet ) || { say "STOP: kit $k != its md5 list"; exit 3; }
  [ "$(cd "$B/kit/$k/python/sglang" && find . -type f | wc -l)" = "$(wc -l < "$SN/kit/$k.files.md5")" ] || { say "STOP: kit $k file count"; exit 3; }
done
inst .stage_s5b_sb.tmp stage_s5b.sh
say "installed: session $(md5sum < "$S/tep8_s5_session.sh" | cut -c1-12) sbench $(md5sum < "$S/sbench.py" | cut -c1-12) kits bstt1f3 ($(cd "$B/kit/bstt1f3/python/sglang" && find . -type f | wc -l)) bstt1f3mqp ($(cd "$B/kit/bstt1f3mqp/python/sglang" && find . -type f | wc -l)) stage_s5b $(md5sum < stage_s5b.sh | cut -c1-12)"
# 3. push exactly these paths
bash push11.sh forge/work/s5/tep8_s5_session.sh forge/work/s5/sbench.py forge/work/s5/bstack_t1_lmh_mqp.env forge/work/s5/bstack_t1_lmh_spoff.env \
  forge/kit/bstt1f3 forge/kit/bstt1f3mqp > push_c13.out 2>&1; r=$?
say "PUSH rc=$r: $(tail -1 push_c13.out | cut -c1-200)"; [ $r = 0 ] || { say "STOP: push rc $r (push_c13.out)"; exit 3; }
# 4. CPU preflight of the three steps' exact env, both nodes
SBP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,sbench S5_SIM=1 S5_XCHK=0 S5_RUN_ONLY=0 S5_SB_DUR=120 S5_FSUP=1 S5_N1_STOPN=100"
XP="S5_XPORT=fabric S5_NCHAN=unset S5_PFGRAPH=1 S5_PROF_ISL=120720 S5_AKDIR=/tmp S5_PFCHK_PY=work/s5/t1chk.py S5_PFCHK_ARG=t1"
pf() {  # pf <step> KEY=VAL...
  local lab=$1; shift
  timeout 960 ssh $SSHO $H11 "PF_TAG=$lab bash ~/tp4mono/tp8s/pfchk_b.sh 0 $SBP $XP $*" > pfchk_${lab}_n0.out 2>&1 &
  timeout 960 ssh $SSHO $H12 "PF_TAG=$lab bash ~/tp4mono/tp8s/pfchk_b.sh 1 $SBP $XP $*" > pfchk_${lab}_n1.out 2>&1 &
}
pfv() {  # pfv <step> <kit> <env file> <env md5> <knob line or ->
  local lab=$1 kit=$2 ef=$3 em=$4 kn=$5 ok=1 n
  for n in 0 1; do
    grep -E 'T1CHK RESULT|KITCHK (union|file|mismatch)|fsup:|sglenv|PREFLIGHT|PFCHK END|S5 STOP' pfchk_${lab}_n$n.out | cut -c1-230 | sed "s/^/  [$lab n$n] /"
    grep -q "T1CHK RESULT arm=t1 PASS" pfchk_${lab}_n$n.out && grep -q 'PFCHK END .* rc=0 ' pfchk_${lab}_n$n.out || { say "pfchk $lab n$n: T1CHK / rc not PASS"; ok=0; }
    grep -q "KITCHK union PASS n=$(wc -l < "$SN/kit/$kit.files.md5") kit=$(wc -l < "$SN/kit/$kit.files.md5") carry=0 " pfchk_${lab}_n$n.out || { say "pfchk $lab n$n: no KITCHK union PASS line for $kit"; ok=0; }
    [ "$(grep -cE 'KITCHK file srt/(entrypoints/engine|environ)\.py [0-9a-f]{12} \(kit\)' pfchk_${lab}_n$n.out)" = 2 ] || { say "pfchk $lab n$n: engine.py / environ.py not from the kit"; ok=0; }
    grep -q "fsup: SGLANG_FOLLOWER_SUPERVISOR=1" pfchk_${lab}_n$n.out || { say "pfchk $lab n$n: no fsup line"; ok=0; }
    grep -q "sglenv $ef md5 $em: " pfchk_${lab}_n$n.out || { say "pfchk $lab n$n: sglenv $ef $em line missing"; ok=0; }
    [ "$kn" = - ] || grep "sglenv $ef md5" pfchk_${lab}_n$n.out | grep -q -- "$kn" || { say "pfchk $lab n$n: knob $kn not in the sglenv line"; ok=0; }
  done
  # admin key handling: these steps run no prof -> the session creates no key; nothing key-like may appear
  grep -qE -- '--admin-api-key|PREFLIGHT admin key|s5_admin_key' pfchk_${lab}_n0.out pfchk_${lab}_n1.out && { say "pfchk $lab: admin-key text in the pfchk output (no prof step should have one)"; ok=0; }
  [ $ok = 1 ]
}
pf sbc S5_KIT=bstt1f3 S5_SGLENV=bstack_t1_lmh.env S5_CACHE_TAG=srv8train1_B S5_SEED= S5_SB_PROOF=control S5_T_UP=1200 S5_N1_MAX=1500; sleep 3
pf sbs S5_KIT=bstt1f3 S5_SGLENV=bstack_t1_lmh_spoff.env S5_CACHE_TAG=srv8t1spoff_B S5_SEED= S5_SB_PROOF=spoff S5_T_UP=1500 S5_N1_MAX=2000; sleep 3
pf sbm S5_KIT=bstt1f3mqp S5_SGLENV=bstack_t1_lmh_mqp.env S5_CACHE_TAG=srv8train1_B S5_SEED= S5_SB_PROOF=mqpush S5_T_UP=1200 S5_N1_MAX=1500; wait
T1M=$(md5sum < "$S/bstack_t1_lmh.env" | cut -c1-12)
pfv sbc bstt1f3 bstack_t1_lmh.env "$T1M" - || { say "STOP: pfchk sbc not PASS"; exit 3; }
pfv sbs bstt1f3 bstack_t1_lmh_spoff.env be9e4ea1f210 SGLANG_ROCM_MUSE_PREFILL_SP=0 || { say "STOP: pfchk sbs not PASS"; exit 3; }
pfv sbm bstt1f3mqp bstack_t1_lmh_mqp.env eabf1e3f9df9 SGLANG_SCHED_MQ_PUSH=1 || { say "STOP: pfchk sbm not PASS"; exit 3; }
say "pfchk sbc + sbs + sbm PASS (T1CHK, KITCHK union, fsup, arm env, no admin key)"
# 5. the hold (chain10's B-stack exports; no AgentX, no prof)
export IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 S5_TID=tep8_rel1_6a64099 S5_ENVF=tep8_s5_b.env S5_STUPF=tep8_s5_b_startup.env \
  S5_MENVF=tep8_s5_b_mono.env S5_STACK=B S5_KITN=bst2081 S5_T1ENV=bstack_t1_lmh.env
unset S5_AGX_DUR S5_PROF S5_SBKIT S5_SBMKIT
ce_pause "Q4 short serving arms (sbc sbs sbm)"
S5_EXTRA="S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_XPORT=fabric S5_NCHAN=unset S5_NCCL_DEBUG=INIT,NET S5_PROF_ISL=120720 S5_PROF_ISL_SRC=AgentX_BP_median_input_length_120720" \
  S5_ARM=base LOOP_STEPS="sbc sbs sbm" LOOP_TAG=SB bash "$D/s5loop.sh" > "$D/s5loop_SB.out" 2>&1; r=$?
say "Q4 hold loop rc=$r: $(grep -E 'ALL DONE|STOP' s5loop_SB.out | tail -1 | cut -c1-200)"
# 6. collect (every try's hold; a step that did not run leaves its files missing, reported)
HIDS=""
for sl in $(grep -oE "\-> s5base_SB[A-Za-z0-9_]+\.log" s5loop_SB.out | cut -c4- | sort -u); do
  h=$(grep -m1 -oE "tp8s_s5base_SB[0-9]+_[0-9]{4}_[0-9]{6}" "$sl" | head -1); [ -n "$h" ] && HIDS="$HIDS $h"
done
say "holds:${HIDS:- none}"
RT=$D/.sb_results.c13tmp; : > "$RT"
for hid in $HIDS; do
  for st in sbc sbs sbm; do
    for n in 0 1; do
      h=$H11; [ $n = 1 ] && h=$H12; o=sblogs/$hid/$st/n$n; mkdir -p "$o"
      timeout 900 scp $SSHO -q "$h:tp4mono/tp8s/b11/kf/logs/serve/${hid}_$st/{session_n$n.log,server_n$n.log,kitchk_n$n.txt,rank_env_n$n.txt}" "$o/" 2> /dev/null
      if [ $n = 0 ]; then timeout 300 scp $SSHO -q "$h:tp4mono/tp8s/b11/kf/logs/serve/${hid}_$st/{sbench.txt,sbench.json}" "$o/" 2> /dev/null
      else timeout 300 scp $SSHO -q "$h:tp4mono/tp8s/b11/kf/logs/serve/${hid}_$st/{rankcal_n1.txt,n1_end.txt}" "$o/" 2> /dev/null; fi
    done
    [ -s sblogs/$hid/$st/n0/session_n0.log ] || { echo "== $hid $st: no node-0 session log (step not run)" >> "$RT"; continue; }
    { echo "== $hid $st (n0 $(ls sblogs/$hid/$st/n0 | tr '\n' ' '); n1 $(ls sblogs/$hid/$st/n1 | tr '\n' ' '))"
      grep -hE 'SBENCH |RESULT s5|KITCHK|sglenv|fsup:|launch->ready|STARTUP split|post-start compiles|CACHE GREW|cache digest after' sblogs/$hid/$st/n0/session_n0.log | sed 's/^/  n0 /'
      grep -hE 'RESULT s5|KITCHK|fsup:|FSUP n1|RANKCAL|RANKTERM|own server pid|node 0 ended' sblogs/$hid/$st/n1/session_n1.log 2> /dev/null | sed 's/^/  n1 /'
      for n in 0 1; do  # TP8K2 fsup3: teardown step lines + any 8 s stack dump, both nodes
        f=sblogs/$hid/$st/n$n/server_n$n.log; [ -s "$f" ] || continue
        echo "  n$n teardown: $(grep -c 'Scheduler teardown' "$f") step lines, $(grep -c 'Timeout (0:00:08)' "$f") stack dumps, $(grep -c 'Schedulers still alive' "$f") 'still alive'"
        grep -hE 'Scheduler teardown|Timeout \(0:00:08\)|Schedulers still alive|SGLANG_FOLLOWER_SUPERVISOR|follower supervisor' "$f" | head -40 | cut -c1-260 | sed "s/^/    n$n | /"
      done; } >> "$RT"
  done
done
mv "$RT" sb_results.txt
say "sb_results.txt: $(grep -c 'SBENCH cycle' sb_results.txt) cycle lines, $(grep -c 'RESULT s5 sbench PASS' sb_results.txt) sbench PASS, $(grep -c 'SBENCH proof .* PASS' sb_results.txt) proofs PASS; logs in sblogs/"
say "CHAIN13 DONE rc=$r holds${HIDS:- none}"
