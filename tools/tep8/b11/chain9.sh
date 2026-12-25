#!/bin/bash
# chain9.sh (USER 06:1xZ "先跑4+4，通过后BP走fabric"; 4+4 fabric smoke tp8s_fab44_1224_062230 PASS at 06:25Z): chain8's BP + Train-1
# flow on the FABRIC transport: S5_XPORT=fabric (NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1 over engine.py's 0: RCCL P2P/CUMEMMNNVL
# across the nodes), NCCL_MIN_NCHANNELS unset (declared deviation; image 112), NCCL INFO INIT,NET; no IB env, no host-lib binds.
# SERVER UP check WARNs on NET/Socket or any cross-node channel not via P2P/CUMEMMNNVL; xport_n<NR>.txt counts go into the
# RUN_MANIFEST after each hold. Node 1's end applies the USER standing rule in-session (RANKTERM, main-approved 06:1xZ).
# No M0 build in this gap (M0 probe hold is queued after Train-1). Train-1 runs on the same transport as BP.
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[chain9 $(date -u +%T)] $*"; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
IMGB=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
BASEC=cache/srv8base_B_tep8_rel1_6a64099
LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh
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
pfchk() {  # pfchk <label> <t1chk arm> KEY=VAL...: exact session preflight + t1chk on both nodes; sets PFID_<label>
  local lab=$1 ta=$2; shift 2; local TA="$* S5_PFGRAPH=$PFG S5_PFCHK_PY=work/s5/t1chk.py S5_PFCHK_ARG=$ta" ok=1 n
  ( timeout 960 ssh $SSHO $H11 "PF_TAG=$lab bash ~/tp4mono/tp8s/pfchk_b.sh 0 $TA" > pfchk_${lab}_n0.out 2>&1 &
    timeout 960 ssh $SSHO $H12 "PF_TAG=$lab bash ~/tp4mono/tp8s/pfchk_b.sh 1 $TA" > pfchk_${lab}_n1.out 2>&1 & wait )
  for n in 0 1; do
    grep -E 'T1CHK|PREFLIGHT-ONLY|PFCHK END|pfchk ' pfchk_${lab}_n$n.out | cut -c1-260 | sed "s/^/  [$lab n$n] /"
    grep -q "T1CHK RESULT arm=$ta PASS" pfchk_${lab}_n$n.out && grep -q 'PFCHK END .* rc=0 ' pfchk_${lab}_n$n.out || ok=0
  done
  printf -v "PFID_$lab" '%s' "$(grep -oE "pfchk_B_${lab}_[0-9_]+" pfchk_${lab}_n0.out | head -1)/$(grep -oE "pfchk_B_${lab}_[0-9_]+" pfchk_${lab}_n1.out | head -1)"
  [ $ok = 1 ]
}
hold_id() {  # hold_id <arm> <loop out>: newest hold id of that loop
  local sl; sl=$(grep -oE "\-> s5${1}_[A-Za-z0-9_]+\.log" "$2" 2>/dev/null | tail -1 | cut -c4-)
  [ -n "$sl" ] && grep -m1 -oE "tp8s_s5${1}_[A-Za-z0-9]+_[0-9]{4}_[0-9]{6}" "$sl" 2>/dev/null
}
manifest_bg() {  # manifest_bg <arm> <loop out> <t1chk arm> <pfid> [MF_ vars]: RUN_MANIFEST once stage_s5b prints the hold id
  local arm=$1 lo=$2 ta=$3 pf=$4; shift 4
  ( for i in $(seq 1 150); do
      sl=$(grep -oE "\-> s5${arm}_[A-Za-z0-9_]+\.log" "$lo" 2>/dev/null | tail -1 | cut -c4-)
      [ -n "$sl" ] && hid=$(grep -m1 -oE "tp8s_s5${arm}_[A-Za-z0-9]+_[0-9]{4}_[0-9]{6}" "$sl" 2>/dev/null) && [ -n "$hid" ] && break
      sleep 2
    done
    [ -n "${hid:-}" ] && env "$@" MF_PFCHK="PASS ($pf; T1CHK RESULT arm=$ta PASS on both nodes)" bash mkmanifest_b.sh "$hid" "$D/$sl" "$arm" 2>&1 | tail -1 | sed 's/^/  [manifest] /' ) &
}
get_traces() {  # get_traces <hold id>: both nodes' s5ec trace dirs -> traces/<hold>/{decode,prefill}/n0|n1 (local disk)
  local hid=$1 dst="$D/traces/$1" n h pm
  for n in 0 1; do
    h=$H11; [ $n = 1 ] && h=$H12
    for pm in decode prefill; do
      mkdir -p "$dst/$pm/n$n"
      timeout 1200 scp $SSHO -q "$h:tp4mono/tp8s/b11/kf/logs/serve/${hid}_s5ec/traces/prof_${pm}_isl*/*" "$dst/$pm/n$n/" 2>&1 | tail -2 | sed "s/^/  [traces $pm n$n] /"
    done
  done
  for pm in decode prefill; do
    say "TRACES $hid $pm: n0 $(ls "$dst/$pm/n0" 2>/dev/null | grep -c 'trace.json.gz') files $(du -sh "$dst/$pm/n0" | cut -f1), n1 $(ls "$dst/$pm/n1" 2>/dev/null | grep -c 'trace.json.gz') files $(du -sh "$dst/$pm/n1" | cut -f1) -> $dst/$pm"
  done
}
# B211 (tp8s_s5base_B211_1224_051822) ran with S5_PFGRAPH=1 and passed on node 0 (chain7 was stopped by hand at 05:48, so no
# "B BASE DONE" line): BP reuses PFGRAPH=1 (C9_PFG overrides)
PFG=${C9_PFG:-1}; last="B211 tp8s_s5base_B211_1224_051822 node0 rc 0 (S5_PFGRAPH=1)"
say "base done ($last) -> BP fabric (base 900 + prof + s5w), then train1 900 + prof on fabric, S5_PFGRAPH=$PFG"
XP="S5_XPORT=fabric S5_NCHAN=unset"
xport_row() {  # xport_row <hold id>: append the SERVER UP transport census of both nodes (xport_n0/1.txt) to RUN_MANIFEST_<hold>.md
  local hid=$1 mf="$D/RUN_MANIFEST_$1.md" x0 x1
  x0=$(timeout 40 ssh $SSHO $H11 "cat ~/tp4mono/tp8s/b11/kf/logs/serve/${hid}_s5ec/xport_n0.txt 2>/dev/null" | head -1)
  x1=$(timeout 40 ssh $SSHO $H12 "cat ~/tp4mono/tp8s/b11/kf/logs/serve/${hid}_s5ec/xport_n1.txt 2>/dev/null" | head -1)
  [ -f "$mf" ] || { say "WARN no RUN_MANIFEST for $hid (transport row not added): n0 ${x0:-none} | n1 ${x1:-none}"; return 0; }
  { cat "$mf"; echo "| RCCL transport (SERVER UP, s5ec) n0 | ${x0:-not found} |"; echo "| RCCL transport (SERVER UP, s5ec) n1 | ${x1:-not found} |"; } > "$mf.new" && mv "$mf.new" "$mf"
  say "manifest $hid transport: n0 ${x0:-none} | n1 ${x1:-none}"
}
# 1. prof ISL from B211's AgentX export
PISL=32768; PSRC="default 32K (B211 export not read)"
pe=$(timeout 60 ssh $SSHO $H11 'ls -t ~/tp4mono/tp8s/b11/kf/logs/serve/tp8s_s5base_B21*_s5ec/agentx/c1_*/profile_export.jsonl 2>/dev/null | head -1')
if [ -n "$pe" ] && timeout 300 scp $SSHO -q "$H11:$pe" "$D/b211_profile_export.jsonl"; then
  st=$(python3 - "$D/b211_profile_export.jsonl" <<'PY'
import json, statistics, sys
xs = []
for l in open(sys.argv[1]):
    try:
        d = json.loads(l)
    except Exception:
        continue
    if (d.get("metadata") or {}).get("benchmark_phase") != "profiling":
        continue
    v = ((d.get("metrics") or {}).get("input_sequence_length") or {}).get("value")
    if v:
        xs.append(int(v))
print(f"{len(xs)} {int(statistics.median(xs)) if xs else 0} {min(xs) if xs else 0} {max(xs) if xs else 0}")
PY
)
  read -r pn pmed pmin pmax <<< "$st"
  if [ "${pmed:-0}" -gt 0 ]; then
    PISL=$pmed; [ $PISL -lt 32768 ] && PISL=32768; [ $PISL -gt 131072 ] && PISL=131072
    PSRC="AgentX B211 median input length $pmed over $pn profiling requests (min $pmin, max $pmax)$([ $PISL != $pmed ] && echo ", clamped to $PISL")"
  fi
fi
say "prof ISL $PISL: $PSRC"
# 2. push + preflights
[ -f "$D/.c8_skip_push" ] || {
  bash push11.sh forge/kit/bst366d forge/work/s5/bstack_t1_lmh.env forge/work/s5/bstack_t1_lmh_noe0.env forge/work/s5/t1chk.py \
    forge/work/s5/objchk.py forge/FK12/lmh_gate_2081 forge/work/s5/tep8_s5_session.sh forge/work/s5/kvchk.py forge/work/s5/prof_client.py \
    forge/FK12/r6sim_2081 forge/FK12/lmhog_2081 forge/FK12/ed2_2081 forge/FK12/n2l1_2081 forge/FK12/cyc8_fk12e > push_c8.out 2>&1
  r=$?; tail -3 push_c8.out | sed 's/^/  /'; [ $r = 0 ] || { say "STOP: push rc $r"; exit 3; }
}
for h in $H11 $H12; do timeout 60 scp $SSHO -q pfchk_b.sh "$h:tp4mono/tp8s/pfchk_b.sh" || { say "STOP: scp pfchk to $h"; exit 3; }; done
pfchk base base $XP || { say "STOP: base preflight / T1CHK base not PASS on both nodes (pfchk_base_n0/1.out)"; exit 3; }
pfchk t1 t1 $XP S5_KIT=bst366d S5_SGLENV=bstack_t1_lmh.env S5_CACHE_TAG=srv8train1_B S5_SEED=$BASEC ||
  { say "STOP: train1 preflight / T1CHK not PASS on both nodes (pfchk_t1_n0/1.out)"; exit 3; }
timeout 300 ssh $SSHO $H11 "timeout 240 nice -n 10 docker run --rm --name yyq_objsmoke_\$(date +%H%M%S) --network none --ulimit core=0 -v ~/tp4mono/tp8s/b11/kf:/kt8s -w /tmp $IMGB bash -c 'PYTHONPATH=/kt8s/pylib python3 -P /kt8s/work/s5/objchk.py /kt8s/cache/srv8base_tep8_bef2a79c6035_mn1 /kt8s/$BASEC \"\"'" > objsmoke.out 2>&1
grep -E 'OBJ |OBJCHK|Traceback|Error' objsmoke.out | head -12 | cut -c1-240 | sed 's/^/  [objsmoke] /'
grep -q 'Traceback' objsmoke.out && { say "STOP: objchk.py tool smoke raised (objsmoke.out)"; exit 3; }
grep -q 'OBJCHK ' objsmoke.out || { say "STOP: objchk.py tool smoke printed no verdict (objsmoke.out)"; exit 3; }
grep -q 'OBJCHK TOOL-ERROR' objsmoke.out && say "WARN: objchk tool smoke = TOOL-ERROR (server-up check becomes WARN; s5o re-checks)"
say "preflights PASS (base $PFID_base, train1 $PFID_t1); objchk tool OK"
export S5_AGX_DUR=900 S5_PROF=1
export IMG=$IMGB S5_TID=tep8_rel1_6a64099 S5_ENVF=tep8_s5_b.env S5_STUPF=tep8_s5_b_startup.env S5_MENVF=tep8_s5_b_mono.env S5_STACK=B
# TP8K2/main 05:4xZ: observe-only RCCL transport logging (NCCL_DEBUG=INFO, subsys INIT,NET) in every hold from BP on
PX="$XP S5_NCCL_DEBUG=INIT,NET S5_PROF_ISL=$PISL S5_PROF_ISL_SRC=$(printf %s "$PSRC" | tr -c 'A-Za-z0-9.,-' '_')"
NOTE="RCCL transport FABRIC (USER 06:1xZ; 4+4 smoke tp8s_fab44_1224_062230 PASS): S5_XPORT=fabric -> NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1 (cross-node P2P/CUMEMMNNVL; B211 was NET/Socket = void), NCCL_MIN_NCHANNELS unset = DECLARED DEVIATION (image 112), no IB env; RCCL DDA fabric scratch default 572 MB a rank a comm (KV pool pinned 14647408 of 39.5M possible: headroom); node 1 end = USER standing rule RANKTERM if its ranks wait for the ShutdownReq; observe-only NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET (log lines only; transport summary NCCLNET in the session logs at server up); PHASES smoke,agentx,prof: after AgentX a GPU-only /start_profile (cap 120 s, no CPU activities, no stacks): decode capture (25 steps) after the first token of a fresh random-token request of ISL $PISL ($PSRC), OSL 1200; prefill capture (3 steps) on a fresh 32K request; SIM 4.05; traces of all 8 ranks copied to lanes/TP8S/kit/b11/traces/<hold>/{decode,prefill}/n0|n1"
# 3. base 900 + prof + s5w
export S5_KITN=bst2081
ce_pause "base 900 + prof hold (fabric)"
manifest_bg base "$D/s5loop_baseBP.out" base "$PFID_base" MF_NOTE="$NOTE"
S5_EXTRA="S5_LAUNCH=$LAUNCH S5_PFGRAPH=$PFG S5_SEED=cache/srv8base_tep8_bef2a79c6035_mn1 $PX" \
  S5_ARM=base LOOP_STEPS="s5ec s5w" LOOP_TAG=BP bash "$D/s5loop.sh" > "$D/s5loop_baseBP.out" 2>&1; r=$?
wait
say "base 900 + prof hold loop rc=$r"
hb=$(hold_id base "$D/s5loop_baseBP.out"); [ -n "$hb" ] && { xport_row "$hb"; get_traces "$hb"; }
[ $r = 0 ] || { say "STOP: base 900 + prof hold failed (rc $r): report"; exit $r; }
say "BASE900 DONE ($hb) -> train1 900 + prof"
# 4. train1 (+ lmhb fallback)
export S5_KITN=bst366d S5_T1ENV=bstack_t1_lmh.env
OBJX="S5_OBJBASE=$BASEC S5_OBJWANT=5281c39f1de3"
ce_pause "train1 hold"
manifest_bg train1 "$D/s5loop_t1B.out" t1 "$PFID_t1" MF_NOTE="$NOTE"
S5_EXTRA="S5_LAUNCH=$LAUNCH S5_PFGRAPH=$PFG S5_SEED=$BASEC $OBJX $PX" \
  S5_ARM=train1 LOOP_STEPS="lmhb s5ec s5o s5w" LOOP_TAG=T1 bash "$D/s5loop.sh" > "$D/s5loop_t1B.out" 2>&1; r=$?
wait
say "train1 hold loop rc=$r"
ht=$(hold_id train1 "$D/s5loop_t1B.out"); [ -n "$ht" ] && { xport_row "$ht"; get_traces "$ht"; }
if [ $r != 0 ]; then
  if grep -qE 'step 1 \(lmhb\) failed' "$D/s5loop_t1B.out" && ! grep -qE '\(lmhb\) done|done \[lmhb' "$D/s5loop_t1B.out"; then
    say "LMHB FAIL: lm_head B gate failed -> TP8K2 pre-declared fallback train1-nolmh (bst2081 + bstack_t1.env, own cache)"
    pfchk t1nolmh t1nolmh S5_KIT=bst2081 S5_SGLENV=bstack_t1.env S5_CACHE_TAG=srv8t1nolmh_B S5_SEED=$BASEC ||
      { say "STOP: train1-nolmh preflight / T1CHK not PASS (pfchk_t1nolmh_n0/1.out)"; exit 3; }
    say "train1-nolmh preflight PASS ($PFID_t1nolmh) -> hold"
    export S5_KITN=bst2081 S5_T1ENV=bstack_t1.env
    ce_pause "train1-nolmh hold"
    manifest_bg t1nolmh "$D/s5loop_t1nB.out" t1nolmh "$PFID_t1nolmh" MF_KIT=bst2081 MF_T1ENV=bstack_t1.env MF_NOTE="$NOTE"
    S5_EXTRA="S5_LAUNCH=$LAUNCH S5_PFGRAPH=$PFG S5_SEED=$BASEC $OBJX $PX" \
      S5_ARM=t1nolmh LOOP_STEPS="s5ec s5o s5w" LOOP_TAG=TN bash "$D/s5loop.sh" > "$D/s5loop_t1nB.out" 2>&1; r=$?
    wait
    say "train1-nolmh hold loop rc=$r"
    hn=$(hold_id t1nolmh "$D/s5loop_t1nB.out"); [ -n "$hn" ] && { xport_row "$hn"; get_traces "$hn"; }
    [ $r = 0 ] || { say "STOP: train1-nolmh hold failed (rc $r): report"; exit $r; }
  else
    say "STOP: train1 hold failed (rc $r), not an lmhb failure: report (no auto-fallback)"; exit $r
  fi
fi
say "CHAIN9 DONE (compare REF sha: train1 s5w vs base s5w of $hb)"
exit 0
