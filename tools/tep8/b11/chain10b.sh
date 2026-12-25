#!/bin/bash
# chain10b.sh (TP8S 08:1xZ, TP8K2 08:11Z/08:15Z): pt1 RERUN as its own hold = a fresh container (PP1's pt1 was VOID: pbase's fsup
# engine.py stayed in the container under bst366d's environ.py -> AttributeError on node 1's launcher). Same pt1 env as chain10
# (bst366d unchanged, no fsup: TP8K2's T1+fsup kit is not ready yet -> noted), session v7 as installed (pfchk PASS 07:56Z, bundle
# unchanged since). Steps: wait CHAIN10 DONE, CE pause, s5loop LOOP_STEPS=pt1 LOOP_TAG=PR, traces + proc -> traces/<hold>/pt1.
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
say() { echo "[chain10b $(date -u +%T)] $*"; }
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
for i in $(seq 1 360); do grep -q "CHAIN10 DONE" chain10.out && break; sleep 5; done
grep -q "CHAIN10 DONE" chain10.out || { say "STOP: no CHAIN10 DONE"; exit 3; }
say "chain10: $(grep 'CHAIN10 DONE' chain10.out | tail -1)"
# PP1's container is KEPT by xlock (hang marker: node 0's step was in its 150 s end beacon at abort; it ended, gpulock clients
# gone, only 'sleep infinity' left, like B11/B211). The rerun's hold gets its own new container, which is the fix; no PP1 gpulock
# client may be alive (else the lock would still be held).
for h in $H11 $H12; do a=$(timeout 60 ssh $SSHO $h 'for f in ~/tp4mono/xn1/run_tp8s_s5base_PP1_1224_075717/gl_pid_*; do kill -0 $(cat $f) 2>/dev/null && echo alive; done' ); [ -z "$a" ] || { say "STOP: PP1 gpulock client alive on $h"; exit 3; }; done
[ "$(md5sum < bundle/x/forge/work/s5/tep8_s5_session.sh | cut -c1-12)" = e97f4f47d918 ] || { say "STOP: installed session is not v7 e97f4f47d918"; exit 3; }
export IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 S5_TID=tep8_rel1_6a64099 S5_ENVF=tep8_s5_b.env S5_STUPF=tep8_s5_b_startup.env \
  S5_MENVF=tep8_s5_b_mono.env S5_STACK=B S5_KITN=bst2081 S5_T1ENV=bstack_t1_lmh.env
unset S5_AGX_DUR S5_PROF
ce_pause "pt1 rerun hold"
S5_EXTRA="S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_XPORT=fabric S5_NCHAN=unset S5_NCCL_DEBUG=INIT,NET S5_PROF_ISL=120720 S5_PROF_ISL_SRC=AgentX_BP_median_input_length_120720" \
  S5_ARM=base LOOP_STEPS="pt1" LOOP_TAG=PR bash "$D/s5loop.sh" > "$D/s5loop_PR.out" 2>&1; r=$?
say "pt1 rerun hold loop rc=$r"
sl=$(grep -oE "\-> s5base_PR[A-Za-z0-9_]+\.log" s5loop_PR.out | tail -1 | cut -c4-); hid=$(grep -m1 -oE "tp8s_s5base_PR[0-9]+_[0-9]{4}_[0-9]{6}" "$sl" | head -1)
say "hold $hid ($sl)"
[ -n "$hid" ] || { say "STOP: no hold id"; exit 3; }
st=pt1
for n in 0 1; do
  h=$H11; [ $n = 1 ] && h=$H12
  for pm in decode prefill; do mkdir -p traces/$hid/$st/$pm/n$n
    timeout 1200 scp $SSHO -q "$h:tp4mono/tp8s/b11/kf/logs/serve/${hid}_$st/traces/prof_${pm}_isl*/*" traces/$hid/$st/$pm/n$n/ 2>&1 | tail -1; done
  mkdir -p traces/$hid/$st/proc
  timeout 120 scp $SSHO -q "$h:tp4mono/tp8s/b11/kf/logs/serve/${hid}_$st/{procdump_*,rank_env_n$n.txt,xport_n$n.txt,kit_files_n$n.txt}" traces/$hid/$st/proc/ 2>&1 | tail -1
done
for pm in decode prefill; do say "TRACES $hid $st $pm: n0 $(ls traces/$hid/$st/$pm/n0 | grep -c trace.json.gz) n1 $(ls traces/$hid/$st/$pm/n1 | grep -c trace.json.gz) ($(du -sh traces/$hid/$st/$pm | cut -f1))"; done
say "CHAIN10B DONE rc=$r hold $hid"
