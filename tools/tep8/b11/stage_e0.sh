#!/bin/bash
# stage_e0.sh v2 [--dry-print]: TP8S P1 = E0 serving hold (TP8S 15:05Z) on node-a0 (node 0, lead) + node-a1 (node 1), all 8 GPUs,
# one xlock_a0 hold, window 14:30-02:30Z (submit until 02:05Z, cap 02:25Z). Served TEP8 c=1 only, image lmsysorg 12-15
# (335bbec778cb, checked on both nodes before the hold), B stack (tree tep8_rel1_6a64099, tep8_s5_b.env + b_startup), MONO env
# d5 (tep8_s5_b_mono_d5.env d924f6c7f285: MUSE_DEADLINE_S=5), S5_XPORT=fabric (NCCL_CUMEM_ENABLE=1 + NCCL_MNNVL_ENABLE=1,
# MIN_NCHANNELS unset), SIM 4.05, fsup3 (S5_FSUP=1, node-1 RANKTERM after 100 x 2 s, KFD cu_occupancy rule), S5_XCHK=1 (one
# cache), admin key per step (S5_AKEY=1; key file in the hold dir only, redacted). Session v10.
# v2 (TP8S 15:45Z user "health checks too strict" + TP8K2 15:49Z reorder + E2EW 15:49Z): chain_e0 runs
# "fab0 fab3 e0aq e0a e0cq e0c e0dq e0d e0p" (fab0/fab3 only on the first try and after an RCCL/fabric failure); A1 (e0p) is
# LAST so a profiler-only failure cannot cost arm d (xlock ends the hold on any failed step; TP8K2 accepts A1 last); arm b
# (e0bq/e0b) and N0 are out of this hold (later hold).
# Steps:
#   fab0 / fab3  1+1 fabric probe: fsmoke GPU0 <-> GPU0 (F00), GPU3 <-> GPU3 (F33), pinned pp 1000 rounds (stage_b11 FAB form)
#   e0a  T1 control: kit bstt1f3 (sgl_t1_fsup3_46a2cdf380.tgz 86c31575fbe0) + bstack_t1_lmh.env; proof e0ctl (no fair / S1 line)
#   e0b  T1+fair: kit bstt1fair (sgl_t1_fsup3_fair_b13c132a46.tgz 0371af5ffc98) + bstack_t1_lmh.env; proof fair (every rank)
#   e0c  T1+fair+S1: kit bstt1fs1 (sgl_t1_fsup3_fair_s1_3a662b5fdc.tgz d8f33b580c9e) + bstack_t1_lmh_s1.env 651ee8f8264d; proof
#        s1 (TP0 startup line + dflash_sparse_verify_ct > 0; a fair line here is flagged, not a fail)
#   e0d  T1+fair+S1+ED2 (TP8S 15:33Z; control = arm c, same hold, one cache): kit bstt1fs1e2 (sgl_t1_fair_s1_ed2_89a14da857.tgz
#        04cc83eac74f, yyq/tep8-serve-fair-s1-ed2) + bstack_t1_s1_ed2.env 5e9cfe73356f, mono d5; proof ed2 (ED2 inbox / stamp /
#        side lines, S1 line + ct, poll-gate window + first sampled keys "deadline 5 s"); extra failon: poll ERR / guard stop
#   e0Xq (TP8S 15:27Z user requirement) = the arm's SIM 0 server: smoke, REF (8 prompts T 0, token-exact gate in chain_e0)
#        and GSM8K 200 questions (5 shots, T 0); then e0X = the arm's SIM 1 server (smoke, sbench). e0aq is the cold start
#        (compiles srv8train1_B).
#   e0p  A1, last: arm c's exact config (kit bstt1fs1 + s1 env), own warm start, phases smoke,prof; prof_client --sampling
#        agentx, decode ISL 120720 25 steps + 32K prefill, GPU-only, node-0 traces copied by chain_e0 (N1_MAX 2700 so both
#        captures fit after a slow warm start)
# Bench per serving arm (SIM 1 step): sbench c=1 120 s on ISL 120720 OSL 4096 with AgentX sampling (T 1.0, top_k 64,
# top_p 1.0) + one fresh 32K prefill. All arms share the cache tag (S5_E0CACHE, default srv8train1_B); RUN_ONLY=0.
# Gates (lean, v2): pre-go zero foreign gfx / processes on all 8 GPUs, image id, disk, model files, every bind source + the
# selected kits present; xlock_a0's own S1 precheck (NEW GPU-event kernel lines / UE; XN1_LEAN default 1); arm pins in the
# session (kit / env / object md5, XCHK one cache, proof lines); step timeouts + epoch deadlines + hang watchdog. REMOVED
# (TP8S 15:45Z): XN1_GATE FLAT gate (XN1_GATE unset), per-hold parity.sh, XN1_CACHE_EXPECT / b11_expect, lane stop file.
# Any failon / rc != 0 stops the hold; nothing is killed.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; IMGID=335bbec778cb
TID=${S5_TID:-tep8_rel1_6a64099}; MENV=${S5_MENVF:-tep8_s5_b_mono_d5.env}; CT=${S5_E0CACHE:-srv8train1_B}
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='RESULT s5 .*FAIL|OBJCHK FAIL|MANIFEST MISMATCH|MANIFEST mismatch|S5 STOP|S5 ISA FAIL|WARM_FAIL|HANG|refusing|not starting|server exited|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|Watchdog caught|Health check failed|CACHE CHANGED|XCHK .* (SPLIT|NOPEER)'
FAILF='torn=[1-9]|MISMATCH|Segmentation|Aborted|core dumped|\] exit [1-9]|RESULT .* FAIL|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|HANG|refusing|unknown step|deadline_hit=[1-9]|peer_stop=[1-9]|fault_word=[1-9]|ranks_with_fault_text=[1-9]|SLOW_LAUNCH'
PRE='[ ! -e /k ] || [ -L /k ] || { echo "S5 STOP: /k is a real path in this container"; exit 3; }; ln -sfn /kt8s /k && { bash /kt8s/tp8s/mres.sh /models/Muse-Spark-Open-816B-A42B-Quark-MXFP4 /kt8s/tp8s/m816_files.txt || true; } &&'
COMP="S5_TREE=s5trees/$TID S5_ENV=${S5_ENVF:-tep8_s5_b.env} S5_STARTUP=${S5_STUPF:-tep8_s5_b_startup.env} S5_MONO_ENV=$MENV S5_TP=8 S5_NNODES=2 S5_MTT=14647408 S5_KV_ASSERT=eq S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_XPORT=fabric S5_NCHAN=unset S5_NCCL_DEBUG=INIT,NET S5_PROF_ISL=120720 S5_PROF_ISL_SRC=AgentX_BP_median_input_length_120720 ${S5_EXTRA:-}"
SBP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,sbench S5_SIM=1 S5_XCHK=1 S5_RUN_ONLY=0 S5_SB_DUR=${S5_SB_DUR:-120} S5_SB_SAMPLING=agentx S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100"
# TP8S 15:18Z: P0 builds no serving cache -> e0a's first start compiles srv8train1_B (RUN_ONLY=0, XCHK=1: node 0's objects to node
# 1 before start; s5ec cold budget T_UP 2400); e0b / e0c reuse it warm (T_UP 1200). Digest before / at ready / after per arm.
COLD="S5_T_UP=2400 S5_N1_MAX=3900"; WARM="S5_T_UP=1200 S5_N1_MAX=1800"; WARMQ="S5_T_UP=1200 S5_N1_MAX=2400"
QP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,ref,gsm8k S5_SIM=0 S5_XCHK=1 S5_RUN_ONLY=0 S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100 S5_GSM_CAP=${S5_GSM_CAP:-600}"
SES="bash /kt8s/work/s5/tep8_s5_session.sh"
FAB() { echo "XN1_LOGD=/w/t8/xrun/ranks bash /x/xn1_launch.sh fab fsmoke $1 $1 --label F$1$1 --test pp --mem pinned --import seq --connect-s 120 --deadline-ms 200 --kernel-s 20 --rounds 1000"; }
names=(fab0 fab3 e0aq e0a e0bq e0b e0cq e0c e0dq e0d e0p); touts=(300 300 4200 2100 2700 2100 ${S5_E0CQ_T:-2700} 2100 2700 2100 3000)  # v2.2: e0cq cold when it runs first (user "只跑一组c")
cmds=("$(FAB 0)" "$(FAB 3)"
      "$PRE $COMP S5_KIT=bstt1f3 S5_SGLENV=bstack_t1_lmh.env S5_CACHE_TAG=$CT $QP ${S5_E0A_TUP:-$COLD} $SES"
      "$PRE $COMP S5_KIT=bstt1f3 S5_SGLENV=bstack_t1_lmh.env S5_CACHE_TAG=$CT $SBP $WARM S5_SB_PROOF=e0ctl $SES"
      "$PRE $COMP S5_KIT=bstt1fair S5_SGLENV=bstack_t1_lmh.env S5_CACHE_TAG=$CT $QP $WARMQ $SES"
      "$PRE $COMP S5_KIT=bstt1fair S5_SGLENV=bstack_t1_lmh.env S5_CACHE_TAG=$CT $SBP $WARM S5_SB_PROOF=fair $SES"
      "$PRE $COMP S5_KIT=bstt1fs1 S5_SGLENV=bstack_t1_lmh_s1.env S5_CACHE_TAG=$CT $QP ${S5_E0CQ_TUP:-$WARMQ} $SES"
      "$PRE $COMP S5_KIT=bstt1fs1 S5_SGLENV=bstack_t1_lmh_s1.env S5_CACHE_TAG=$CT $SBP $WARM S5_SB_PROOF=s1 $SES"
      "$PRE $COMP S5_KIT=bstt1fs1e2 S5_SGLENV=bstack_t1_s1_ed2.env S5_CACHE_TAG=$CT $QP $WARMQ $SES"
      "$PRE $COMP S5_KIT=bstt1fs1e2 S5_SGLENV=bstack_t1_s1_ed2.env S5_CACHE_TAG=$CT $SBP $WARM S5_SB_PROOF=ed2 $SES"
      "$PRE $COMP S5_KIT=bstt1fs1 S5_SGLENV=bstack_t1_lmh_s1.env S5_CACHE_TAG=$CT S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,prof S5_SIM=1 S5_XCHK=1 S5_RUN_ONLY=0 S5_PROF_SAMPLING=agentx S5_FSUP=1 S5_N1_STOPN=100 S5_T_UP=1200 S5_N1_MAX=2700 $SES")
S5_STEPS=${S5_STEPS:-fab0 fab3 e0aq e0a e0cq e0c e0dq e0d e0p}
n2=(); t2=(); c2=(); f2=()
for w in $S5_STEPS; do k=""; for i in "${!names[@]}"; do [ "${names[$i]}" = "$w" ] && k=$i; done
  [ -n "$k" ] || { echo "refusing: unknown step $w"; exit 5; }
  n2+=("${names[$k]}"); t2+=("${touts[$k]}"); c2+=("${cmds[$k]}"); case $w in fab*) f2+=("$(b64 "$FAILF")");; e0d*) f2+=("$(b64 "$FAIL|poll ERR|guard stop")");; *) f2+=("$(b64 "$FAIL")");; esac; done
names=("${n2[@]}"); touts=("${t2[@]}"); cmds=("${c2[@]}"); fails=("${f2[@]}")
[ ${#names[@]} -ge 1 ] || { echo "refusing: S5_STEPS selects nothing"; exit 5; }
# window: 14:30Z..02:30Z next day; submit until 02:05Z; the hold cap ends at 02:25Z
now=$(date +%s); m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))
if [ $m -ge 870 ]; then E0205=$(date -u -d "$(date -u -d @$((now + 86400)) +%F) 02:05:00" +%s); else E0205=$(date -u -d "$(date -u +%F) 02:05:00" +%s); fi
DL=""; for i in "${!names[@]}"; do DL="$DL ${names[$i]}=$((E0205 - touts[$i] - 120))"; done
R='~/tp4mono/tp8s/b11'
BINDS=("$R/kf:/kt8s" "$R/h3:/w/t8" "$R/xn1kit:/x:ro"
       "~/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro"
       "~/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2:/models/Muse-Spark-Open-DFlash2:ro")
KITS=$(printf '%s\n' "${cmds[@]}" | grep -oE 'S5_KIT=[a-z0-9]+' | cut -d= -f2 | sort -u | tr '\n' ' '); KITS=${KITS% }
# pre-go (host side, all 8 GPUs held, before the container): image id, disk, model, tree, kits, every bind source, ZERO foreign
# GPU activity / processes
PG='[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = '"$IMGID"' ] || { echo "pre-go: image '"$IMGID"' missing"; exit 1; }; fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); fh=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9); [ "$fr" -ge 30 ] && [ "$fh" -ge 30 ] || { echo "pre-go: disk < 30 GB"; exit 1; }; for p in ~/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4/config.json ~/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2/model.safetensors; do [ -s $p ] || { echo "pre-go: missing $p"; exit 1; }; done; for p in kf h3 h3/xrun xn1kit xn1kit/bin kf/s5trees/'"$TID"'/sgl_amd_mono'"$(for k in $KITS; do printf ' kf/kit/%s/python/sglang' "$k"; done)"'; do [ -d ~/tp4mono/tp8s/b11/$p ] || { echo "pre-go: missing dir b11/$p"; exit 1; }; done; python3 -c "
import json,subprocess,sys,time
def j(a):
    o=subprocess.run([\"timeout\",\"40\",\"amd-smi\"]+a+[\"--json\"],capture_output=True,text=True).stdout
    d=json.loads(o); return d.get(\"gpu_data\",d) if isinstance(d,dict) else d
gfx={}; vr={}
for s in range(5):
    for g in j([\"metric\",\"-u\",\"-m\"]):
        u=g.get(\"usage\",{}).get(\"gfx_activity\",0); u=u.get(\"value\",0) if isinstance(u,dict) else u
        m=g.get(\"mem_usage\",{}).get(\"used_vram\",{}).get(\"value\",0)
        k=g.get(\"gpu\"); gfx[k]=max(gfx.get(k,0),float(u or 0)); vr[k]=max(vr.get(k,0),float(m or 0))
    time.sleep(2)
pr=[]
for g in j([\"process\"]):
    for p in (g.get(\"process_list\") or []):
        pi=p.get(\"process_info\",p) if isinstance(p,dict) else {}
        if isinstance(pi,dict) and pi.get(\"pid\"): pr.append((g.get(\"gpu\"),pi.get(\"pid\"),pi.get(\"name\")))
print(\"pre-go S0 gpus=%d max gfx%% %s max used MB %s foreign procs %s\"%(len(gfx),gfx,vr,pr))
ok=len(gfx)==4 and max(gfx.values())==0 and max(vr.values())<=4096 and not pr
print(\"pre-go S0 \"+(\"CLEAN\" if ok else \"NOT CLEAN\")); sys.exit(0 if ok else 1)"'
if [ "${1:-}" = --dry-print ]; then
  echo "== E0 image $IMG ($IMGID) tree $TID menv $MENV cache ${CT}_$TID steps: ${names[*]} kits [$KITS] deadlines (UTC):$(for x in $DL; do printf ' %s=%s' "${x%%=*}" "$(date -u -d @"${x#*=}" +%m-%dT%H:%M:%S)"; done)"
  echo "== lean health policy (TP8S 15:45Z, user): XN1_GATE FLAT gate OFF (unset), XN1_CACHE_EXPECT unset (no b11_expect), no parity.sh, no lane stop file (XL_STOPFILE unset), XN1_LEAN default 1 (xlock), XN1_FABRIC_INFO / XN1_CEQ_WARN never set; fab probes = only the fab steps listed in S5_STEPS (chain_e0: first try + after an RCCL/fabric failure)"
  echo "== kept fatal: pre-go (zero foreign GPU procs/gfx, image $IMGID, disk, model, binds, kits), xlock S1 precheck (NEW GPU-event kernel lines / UE), session arm pins (kit/env/object md5, XCHK, proofs), step timeouts + deadlines + hang watchdog, failon below"
  printf '== bind %s\n' "${BINDS[@]}"; echo "== pre-go: $PG"
  for i in "${!names[@]}"; do echo "== ${names[$i]} T=${touts[$i]} failon $(printf '%s' "${fails[$i]}" | base64 -d | cut -c1-60)..."; echo "   ${cmds[$i]}"; done; exit 0
fi
{ [ $m -ge 870 ] || [ $m -lt 125 ]; } || { echo "refusing: node-a0/08 submit only 14:30Z-02:05Z; now $(date -u +%H:%MZ)"; exit 6; }
cap=$(( E0205 + 1200 - now )); [ $cap -gt 900 ] || { echo "refusing: less than 15 min to 02:25Z"; exit 6; }
[ "${S5_CAP:-0}" -gt 0 ] 2>/dev/null && [ "$S5_CAP" -lt $cap ] && cap=$S5_CAP
args=(--node node-a0:0-3 --node node-a1:0-3 --image "$IMG" ${S5_CUTOFF:+--env A0_CUTOFF_EPOCH=$S5_CUTOFF}
      --label "yyq tp8s E0 served TEP8 c=1 node-a0+node-a1: ${S5_STEPS// /+} arms (T1 / +fair+S1 / +ED2, A1 last), lean gates"
      --id tp8s_s5e0${S5_TAG:+_$S5_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 30050 --hold-cap "$cap"
      --names "$(IFS=,; echo "${names[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --pre-go "$(b64 "$PG")")
for b in "${BINDS[@]}"; do args+=(--bind "$b"); done
for c in "${cmds[@]}"; do args+=(--step "$c"); done
[ "${S5_PREONLY:-0}" = 1 ] && args+=(--precheck-only)
echo "[stage_e0 $(date -u +%T)] xlock_a0 ${#cmds[@]} steps: ${names[*]} hold-cap ${cap}s kits [$KITS] (lean: no XN1_GATE, no parity / expect)"
unset XN1_GATE XN1_GATE_RELEASE XN1_CACHE_EXPECT XL_STOPFILE XN1_FABRIC_INFO XN1_CEQ_WARN
XN1_PROC_ALLOW="" XN1_STEP_DEADLINES="${DL# }" exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
