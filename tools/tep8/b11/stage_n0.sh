#!/bin/bash
# stage_n0.sh [--dry-print] (Q3 fork for TP8S 12-24 15:4xZ): F1 N0 = TP8X F1_NUM_KIT.md (ce10e8a77390) step N0 on node-a0 (node 0) +
# node-a1 (node 1): the served TEP8 base = E0's T1 control (stage_e0.sh 033d63d9054e step e0a: kit bstt1f3, bstack_t1_lmh.env,
# cache tag srv8train1_B, B stack tree tep8_rel1_6a64099, mono env d5, fabric transport) in CHECK MODE: SGLANG_AMD_MONO_CHECK=1 +
# K2Ref layers 0,1,30,61, 8 steps a band, bands 0-4096 / 16384-65536, dumps to node-local h3/out/k2dump/<xlock id> (env file
# work/s5/bstack_t1_lmh_f1n0.env = bstack_t1_lmh.env + those 5 lines; chain58 installs + push58es it right before the hold).
# Check mode skips a capturing stream, so the server runs eager: S5_XARGS=--disable-cuda-graph, S5_PFGRAPH=0, S5_CGBS=0.
# Load (session v10 phases smoke,sbench on the SIM 0 server): smoke (short prompts: band 0-4096), sbench 30 s of one ISL 2048
# prompt resent (OSL 64; band 0-4096; readout bucket 0-4096) + 2 fresh 32K prefills with OSL 96 (band 16384-65536, >= 8 decode
# steps each); proof f1n0 (CHECK=1 on the ranks AND k2_l*.pt files on node 0), K2DUMP lines per node (session k2sum).
# Steps: fab0 / fab3 (1+1 probes F00 / F33, as stage_e0) then n0 (T 2700). Everything else (image + id check, pre-go, binds,
# parity of work/s5 + tree + kit, XN1_GATE ACA gate, b11_expect, window / cap) = stage_e0.sh. Exit lines "STAGE_N0 EXIT rc=N".
# --- stage_e0.sh header (kept for reference) ---
# stage_e0.sh [--dry-print]: TP8S P1 = E0 serving hold (TP8S 15:05Z) on node-a0 (node 0, lead) + node-a1 (node 1), all 8 GPUs,
# one xlock_a0 hold, window 14:30-02:30Z (submit until 02:05Z, cap 02:25Z). Served TEP8 c=1 only, image lmsysorg 12-15
# (335bbec778cb, checked on both nodes before the hold), B stack (tree tep8_rel1_6a64099, tep8_s5_b.env + b_startup), MONO env
# d5 (tep8_s5_b_mono_d5.env d924f6c7f285: MUSE_DEADLINE_S=5), S5_XPORT=fabric (NCCL_CUMEM_ENABLE=1 + NCCL_MNNVL_ENABLE=1,
# MIN_NCHANNELS unset), SIM 4.05, fsup3 (S5_FSUP=1, node-1 RANKTERM after 100 x 2 s, KFD cu_occupancy rule), S5_XCHK=1 (one
# cache), admin key per step (S5_AKEY=1; key file in the hold dir only, redacted). Session v10 (phases smoke,ref,sbench).
# Steps (S5_STEPS order; chain_e0 runs "fab0 fab3 e0aq e0a e0bq e0b e0cq e0c e0dq e0d e0p"; e0p is optional):
#   fab0 / fab3  1+1 fabric probe: fsmoke GPU0 <-> GPU0 (F00), GPU3 <-> GPU3 (F33), pinned pp 1000 rounds (stage_b11 FAB form)
#   e0a  T1 control: kit bstt1f3 (sgl_t1_fsup3_46a2cdf380.tgz 86c31575fbe0) + bstack_t1_lmh.env; proof e0ctl (no fair / S1 line)
#   e0b  T1+fair: kit bstt1fair (sgl_t1_fsup3_fair_b13c132a46.tgz 0371af5ffc98) + bstack_t1_lmh.env; proof fair (every rank)
#   e0c  T1+fair+S1: kit bstt1fs1 (sgl_t1_fsup3_fair_s1_3a662b5fdc.tgz d8f33b580c9e) + bstack_t1_lmh_s1.env 651ee8f8264d; proof
#        s1 (TP0 startup line + dflash_sparse_verify_ct > 0; a fair line here is flagged, not a fail)
#   e0d  T1+fair+S1+ED2 (TP8S 15:33Z, TP8K2 10 h plan; control = arm c, same hold, one cache): kit bstt1fs1e2
#        (sgl_t1_fair_s1_ed2_89a14da857.tgz 04cc83eac74f, yyq/tep8-serve-fair-s1-ed2) + bstack_t1_s1_ed2.env 5e9cfe73356f, mono d5;
#        proof ed2 (ED2 inbox / stamp / side lines, S1 line + ct, poll-gate window + first sampled keys "deadline 5 s");
#        extra failon: poll ERR / guard stop
#   e0Xq (TP8S 15:27Z user requirement) = the arm's SIM 0 server: smoke, REF (8 prompts T 0, token-exact gate in chain_e0)
#        and GSM8K 200 questions (5 shots, T 0; "GSM8K SKIPPED: no dataset" while /k/data/gsm8k/test.jsonl is absent); one
#        server start, then e0X = the arm's SIM 1 server (smoke, sbench). e0aq is the cold start (compiles srv8train1_B).
#   e0p  A1 (optional): arm c prof only, prof_client --sampling agentx, decode ISL 120720 25 steps + 32K prefill, GPU-only
# Bench per serving arm (SIM 1 step): sbench c=1 120 s on ISL 120720 OSL
# 4096 with AgentX sampling (T 1.0, top_k 64, top_p 1.0) + one fresh 32K prefill. All three arms share the cache tag
# (S5_E0CACHE, default srv8train1_B): fair / S1 change Python only, no FlyDSL key input; RUN_ONLY=0.
# Gates: pre-go zero foreign gfx / processes on all 8 GPUs + every bind source present (no docker -v of a missing path); S1
# precheck before + after every step; XN1_GATE ACA gate on all 8 domains (S5_XGATE overrides, "" = off); b11_expect; parity
# of the staged paths on both nodes == local bundle (rc 7). Any failon / rc != 0 stops the hold; nothing is killed.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; IMGID=335bbec778cb
TID=${S5_TID:-tep8_rel1_6a64099}; MENV=${S5_MENVF:-tep8_s5_b_mono_d5.env}; CT=${S5_E0CACHE:-srv8train1_B}
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='RESULT s5 .*FAIL|OBJCHK FAIL|MANIFEST MISMATCH|MANIFEST mismatch|S5 STOP|S5 ISA FAIL|WARM_FAIL|HANG|refusing|not starting|server exited|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|Watchdog caught|Health check failed|CACHE CHANGED|XCHK .* (SPLIT|NOPEER)'
FAILF='torn=[1-9]|MISMATCH|Segmentation|Aborted|core dumped|\] exit [1-9]|RESULT .* FAIL|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|HANG|refusing|unknown step|deadline_hit=[1-9]|peer_stop=[1-9]|fault_word=[1-9]|ranks_with_fault_text=[1-9]|SLOW_LAUNCH'
PRE='[ ! -e /k ] || [ -L /k ] || { echo "S5 STOP: /k is a real path in this container"; exit 3; }; ln -sfn /kt8s /k &&'
COMP="S5_TREE=s5trees/$TID S5_ENV=${S5_ENVF:-tep8_s5_b.env} S5_STARTUP=${S5_STUPF:-tep8_s5_b_startup.env} S5_MONO_ENV=$MENV S5_TP=8 S5_NNODES=2 S5_MTT=14647408 S5_KV_ASSERT=eq S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_XPORT=fabric S5_NCHAN=unset S5_NCCL_DEBUG=INIT,NET S5_PROF_ISL=120720 S5_PROF_ISL_SRC=AgentX_BP_median_input_length_120720 ${S5_EXTRA:-}"
SBP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,sbench S5_SIM=1 S5_XCHK=1 S5_RUN_ONLY=0 S5_SB_DUR=${S5_SB_DUR:-120} S5_SB_SAMPLING=agentx S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100"
# TP8S 15:18Z: P0 builds no serving cache -> e0a's first start compiles srv8train1_B (RUN_ONLY=0, XCHK=1: node 0's objects to node
# 1 before start; s5ec cold budget T_UP 2400); e0b / e0c reuse it warm (T_UP 1200). Digest before / at ready / after per arm.
COLD="S5_T_UP=2400 S5_N1_MAX=3900"; WARM="S5_T_UP=1200 S5_N1_MAX=1800"; WARMQ="S5_T_UP=1200 S5_N1_MAX=2400"
QP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,ref,gsm8k S5_SIM=0 S5_XCHK=1 S5_RUN_ONLY=0 S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100 S5_GSM_CAP=${S5_GSM_CAP:-600}"
SES="bash /kt8s/work/s5/tep8_s5_session.sh"
FAB() { echo "XN1_LOGD=/w/t8/xrun/ranks bash /x/xn1_launch.sh fab fsmoke $1 $1 --label F$1$1 --test pp --mem pinned --import seq --connect-s 120 --deadline-ms 200 --kernel-s 20 --rounds 1000"; }
names=(fab0 fab3 n0); touts=(300 300 2700)
N0P="S5_CGBS=0 S5_CGREF_STEP=none S5_PHASES=smoke,sbench S5_SIM=0 S5_XCHK=1 S5_RUN_ONLY=0 S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100 S5_PFGRAPH=0 S5_XARGS=--disable-cuda-graph S5_SB_DUR=${S5_N0_SBDUR:-30} S5_SB_ISL=2048 S5_SB_OSL=64 S5_SB_BLO=0 S5_SB_BHI=4096 S5_SB_PFISL=32768 S5_SB_PFOSL=96 S5_SB_PFN=2 S5_SB_SAMPLING=greedy S5_SB_PROOF=f1n0 S5_K2DUMP_ROOT=/w/t8/out/k2dump"
cmds=("$(FAB 0)" "$(FAB 3)"
      "$PRE $COMP S5_KIT=bstt1f3 S5_SGLENV=bstack_t1_lmh_f1n0.env S5_CACHE_TAG=$CT $N0P $WARM $SES")
S5_STEPS=${S5_STEPS:-fab0 fab3 n0}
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
       "/mnt/data/yyq_models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro"
       "/mnt/data/yyq_models/Muse-Spark-Open-DFlash2:/models/Muse-Spark-Open-DFlash2:ro")
KITS="bstt1f3"
# pre-go (host side, all 8 GPUs held, before the container): image id, disk, model, tree, kits, every bind source, ZERO foreign
# GPU activity / processes
PG='[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = '"$IMGID"' ] || { echo "pre-go: image '"$IMGID"' missing"; exit 1; }; fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); fh=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9); [ "$fr" -ge 30 ] && [ "$fh" -ge 30 ] || { echo "pre-go: disk < 30 GB"; exit 1; }; for p in /mnt/data/yyq_models/Muse-Spark-Open-816B-A42B-Quark-MXFP4/config.json /mnt/data/yyq_models/Muse-Spark-Open-DFlash2/model.safetensors; do [ -s $p ] || { echo "pre-go: missing $p"; exit 1; }; done; for p in kf h3 h3/xrun xn1kit xn1kit/bin kf/s5trees/'"$TID"'/sgl_amd_mono'"$(for k in $KITS; do printf ' kf/kit/%s/python/sglang' "$k"; done)"'; do [ -d ~/tp4mono/tp8s/b11/$p ] || { echo "pre-go: missing dir b11/$p"; exit 1; }; done; python3 -c "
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
XG=${S5_XGATE-node-a0:0001 node-a0:0002 node-a0:0003 node-a0:0004 node-a1:0001 node-a1:0002 node-a1:0003 node-a1:0004}
if [ "${1:-}" = --dry-print ]; then
  echo "== N0 image $IMG ($IMGID) tree $TID menv $MENV cache ${CT}_$TID steps: ${names[*]} xgate [${XG}] deadlines (UTC):$(for x in $DL; do printf ' %s=%s' "${x%%=*}" "$(date -u -d @"${x#*=}" +%m-%dT%H:%M:%S)"; done)"
  printf '== bind %s\n' "${BINDS[@]}"; echo "== pre-go: $PG"
  for i in "${!names[@]}"; do echo "== ${names[$i]} T=${touts[$i]} failon $(printf '%s' "${fails[$i]}" | base64 -d | cut -c1-60)..."; echo "   ${cmds[$i]}"; done; exit 0
fi
{ [ $m -ge 870 ] || [ $m -lt 125 ]; } || { echo "refusing: node-a0/08 submit only 14:30Z-02:05Z; now $(date -u +%H:%MZ)"; echo "STAGE_N0 EXIT rc=6 (window)"; exit 6; }
cap=$(( E0205 + 1200 - now )); [ $cap -gt 900 ] || { echo "refusing: less than 15 min to 02:25Z"; echo "STAGE_N0 EXIT rc=6 (window)"; exit 6; }
[ "${S5_CAP:-0}" -gt 0 ] 2>/dev/null && [ "$S5_CAP" -lt $cap ] && cap=$S5_CAP
PAR=("tp4mono/tp8s/b11/kf/work/s5/=$B/forge/work/s5/" "tp4mono/tp8s/b11/kf/s5trees/$TID/=$B/forge/s5trees/$TID/" "tp4mono/tp8s/b11/b11_expect=$D/b11_expect")
for k in $KITS; do PAR+=("tp4mono/tp8s/b11/kf/kit/$k/=$B/forge/kit/$k/"); done
bash "$A/parity.sh" node-a0,node-a1 "${PAR[@]}" || { echo "STAGE_N0 EXIT rc=7 (parity refused) $(date -u +%T)"; exit 7; }
args=(--node node-a0:0-3 --node node-a1:0-3 --image "$IMG" ${S5_CUTOFF:+--env A0_CUTOFF_EPOCH=$S5_CUTOFF}
      --label "yyq tp8s F1 N0 served TEP8 base (T1 control) check mode K2Ref dumps node-a0+node-a1: ${S5_STEPS// /+}, gated"
      --id tp8s_s5n0${S5_TAG:+_$S5_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 30050 --hold-cap "$cap"
      --names "$(IFS=,; echo "${names[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --pre-go "$(b64 "$PG")")
for b in "${BINDS[@]}"; do args+=(--bind "$b"); done
for c in "${cmds[@]}"; do args+=(--step "$c"); done
[ "${S5_PREONLY:-0}" = 1 ] && args+=(--precheck-only)
echo "[stage_n0 $(date -u +%T)] xlock_a0 ${#cmds[@]} steps: ${names[*]} hold-cap ${cap}s xgate [${XG}]"
XN1_PROC_ALLOW="" XN1_GATE="$XG" XN1_GATE_RELEASE=1 \
  XN1_STEP_DEADLINES="${DL# }" XN1_CACHE_EXPECT='~/tp4mono/tp8s/b11/b11_expect' exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
