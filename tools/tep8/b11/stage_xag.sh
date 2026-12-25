#!/bin/bash
# stage_xag.sh [--dry-print] (TP8S2 12-24 18:xZ, DRH H1 "xag", kit lanes/DRH/xfab_ag/KIT_XAG.txt 142d151b6fb2) = stage_e0.sh v2
# 445a07268201's E0 hold form (one xlock_a0 hold on node-a0 node 0 + node-a1 node 1, all 8 GPUs, image lmsysorg 12-15 335bbec778cb,
# binds kf:/kt8s + h3:/w/t8 + xn1kit:/x:ro + both model dirs :ro, the same pre-go, lean gates, session v10 b18d3ad54d68, B stack:
# tep8_s5_b.env + b_startup, S5_XPORT=fabric, SIM 4.05, fsup3, S5_XCHK=1 one cache, admin key per step) with arm c's stack and
# ONE change set (DRH): tree s5trees/drhxag_1811fb9 (rel1 6a64099 + 5 xfab files), kit bstxag (= bstt1fs1 rev 2 9bf031e77b1f +
# XFAB parallel_state.py 88d64687901c; 51 files), mono env tep8_s5_b_mono_d5_xag.env (= d5 + XFAB=1 MAX_KB=1024 OPS=ag), sglenv
# bstack_t1_lmh_s1.env 651ee8f8264d (arm c's), FlyDSL run cache srv8xag_B_drhxag_1811fb9 (fresh, seeded from arm c's
# srv8train1_B_tep8_rel1_6a64099 == 884dacafea84c7bf on each node: S5_SEED, copied only into an EMPTY run cache).
# Steps (S5_STEPS picks, in order):
#   fab0 / fab3   1+1 fabric probes (stage_e0's FAB form)
#   xagp8         XFAB 4+4 probe x8 (check graph skew time, XF_SIZES_KB 4,16,64,128, RCCL rows on the fabric), xag_probe.sh
#   xagp8dl       XFAB 4+4 probe x8dl (forced 0.5 s deadline: rank 0 skips, the others must flag within ~2.5 s)
#                 (probes: xag_pre.sh probe first; T=420 > the ranks' own 280 s watchdog; nothing signals a rank)
#   xagq          SIM 0 server (smoke, REF 8 prompts T 0, GSM8K 200): xag_pre.sh seed first (seed digest + fresh run cache)
#   xag           SIM 1 server (smoke, sbench c=1 120 s ISL 120720 OSL 4096 AgentX T 1.0 / top_k 64 / top_p 1.0): xag_pre.sh warm
#                 first = the xagq gates of THIS hold (xfab on line, no xfab off, REF == 1c7c6aaf0fab77e8, GSM8K >= 0.945, node-1
#                 deadline-5 lines, cache grew only outside arm c's launcher dirs) BEFORE the timed step
#   xagprof       (optional) A1-style decode profile (e0p's form): smoke,prof; xag_pre.sh warm first
# Any failon / rc != 0 stops the hold; nothing is killed (xlock's watchdog only reports HANG).
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; IMGID=335bbec778cb
TID=drhxag_1811fb9; MENV=tep8_s5_b_mono_d5_xag.env; CT=srv8xag_B; KIT=bstxag; SEEDD=cache/srv8train1_B_tep8_rel1_6a64099
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='RESULT s5 .*FAIL|OBJCHK FAIL|MANIFEST MISMATCH|MANIFEST mismatch|S5 STOP|S5 ISA FAIL|WARM_FAIL|HANG|refusing|not starting|server exited|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|Watchdog caught|Health check failed|CACHE CHANGED|XCHK .* (SPLIT|NOPEER)'
FAILF='torn=[1-9]|MISMATCH|Segmentation|Aborted|core dumped|\] exit [1-9]|RESULT .* FAIL|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|HANG|refusing|unknown step|deadline_hit=[1-9]|peer_stop=[1-9]|fault_word=[1-9]|ranks_with_fault_text=[1-9]|SLOW_LAUNCH'
FAILP='XF_FAIL|XF_STUCK|XAGP .*FAIL|RCCL_XNODE_(NET|OTHER)|S5 STOP|refusing|Traceback|Segmentation|Aborted|core dumped|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|HANG|ranks_with_fault_text=[1-9]'
COMP="S5_TREE=s5trees/$TID S5_ENV=${S5_ENVF:-tep8_s5_b.env} S5_STARTUP=${S5_STUPF:-tep8_s5_b_startup.env} S5_MONO_ENV=$MENV S5_TP=8 S5_NNODES=2 S5_MTT=14647408 S5_KV_ASSERT=eq S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_XPORT=fabric S5_NCHAN=unset S5_NCCL_DEBUG=INIT,NET S5_PROF_ISL=120720 S5_PROF_ISL_SRC=AgentX_BP_median_input_length_120720 S5_KIT=$KIT S5_SGLENV=bstack_t1_lmh_s1.env S5_CACHE_TAG=$CT"
SBP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,sbench S5_SIM=1 S5_XCHK=1 S5_RUN_ONLY=0 S5_SB_DUR=${S5_SB_DUR:-120} S5_SB_SAMPLING=agentx S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100"
QP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,ref,gsm8k S5_SIM=0 S5_XCHK=1 S5_RUN_ONLY=0 S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100 S5_GSM_CAP=${S5_GSM_CAP:-600}"
WARM="S5_T_UP=1200 S5_N1_MAX=1800"; WARMQ="S5_T_UP=1200 S5_N1_MAX=2400"
MRES='{ bash /kt8s/tp8s/mres.sh /models/Muse-Spark-Open-816B-A42B-Quark-MXFP4 /kt8s/tp8s/m816_files.txt || true; }'
SES="bash /kt8s/work/s5/tep8_s5_session.sh"
FAB() { echo "XN1_LOGD=/w/t8/xrun/ranks bash /x/xn1_launch.sh fab fsmoke $1 $1 --label F$1$1 --test pp --mem pinned --import seq --connect-s 120 --deadline-ms 200 --kernel-s 20 --rounds 1000"; }
names=(fab0 fab3 xagp8 xagp8dl xagq xag xagprof); touts=(300 300 420 420 2700 2100 3000)
cmds=("$(FAB 0)" "$(FAB 3)"
      "bash /kt8s/tp8s/xag_pre.sh probe && bash /kt8s/tp8s/xag_probe.sh x8"
      "bash /kt8s/tp8s/xag_pre.sh probe && bash /kt8s/tp8s/xag_probe.sh x8dl"
      "bash /kt8s/tp8s/xag_pre.sh seed && $MRES && $COMP S5_SEED=$SEEDD $QP $WARMQ $SES"
      "bash /kt8s/tp8s/xag_pre.sh warm && $MRES && $COMP $SBP $WARM S5_SB_PROOF=s1 $SES"
      "bash /kt8s/tp8s/xag_pre.sh warm && $MRES && $COMP S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,prof S5_SIM=1 S5_XCHK=1 S5_RUN_ONLY=0 S5_PROF_SAMPLING=agentx S5_FSUP=1 S5_N1_STOPN=100 S5_T_UP=1200 S5_N1_MAX=2700 $SES")
S5_STEPS=${S5_STEPS:-fab0 fab3 xagp8 xagp8dl}
n2=(); t2=(); c2=(); f2=()
for w in $S5_STEPS; do k=""; for i in "${!names[@]}"; do [ "${names[$i]}" = "$w" ] && k=$i; done
  [ -n "$k" ] || { echo "refusing: unknown step $w"; exit 5; }
  case " ${n2[*]:-} " in *" $w "*) echo "refusing: step $w twice"; exit 5;; esac
  n2+=("${names[$k]}"); t2+=("${touts[$k]}"); c2+=("${cmds[$k]}")
  case $w in fab*) f2+=("$(b64 "$FAILF")");; xagp8|xagp8dl) f2+=("$(b64 "$FAILP")");; *) f2+=("$(b64 "$FAIL")");; esac; done
names=("${n2[@]}"); touts=("${t2[@]}"); cmds=("${c2[@]}"); fails=("${f2[@]}")
[ ${#names[@]} -ge 1 ] || { echo "refusing: S5_STEPS selects nothing"; exit 5; }
# a probe step and a server step never share a hold (chain_xag: host health check between them)
case " ${names[*]} " in *" xagp8 "*|*" xagp8dl "*) case " ${names[*]} " in *" xagq "*|*" xag "*|*" xagprof "*) echo "refusing: probes (xagp8/xagp8dl) and servers (xagq/xag/xagprof) in one hold"; exit 5;; esac;; esac
# xag / xagprof need xagq earlier in the SAME hold (xag_pre.sh warm reads this hold's xagq logs)
case " ${names[*]} " in *" xag "*|*" xagprof "*) case " ${names[*]} " in *" xagq "*) ;; *) echo "refusing: xag / xagprof without xagq in the same hold"; exit 5;; esac;; esac
now=$(date +%s); m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))
if [ $m -ge 870 ]; then E0205=$(date -u -d "$(date -u -d @$((now + 86400)) +%F) 02:05:00" +%s); else E0205=$(date -u -d "$(date -u +%F) 02:05:00" +%s); fi
DL=""; for i in "${!names[@]}"; do DL="$DL ${names[$i]}=$((E0205 - touts[$i] - 120))"; done
R='~/tp4mono/tp8s/b11'
BINDS=("$R/kf:/kt8s" "$R/h3:/w/t8" "$R/xn1kit:/x:ro"
       "~/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro"
       "~/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2:/models/Muse-Spark-Open-DFlash2:ro")
PG='[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = '"$IMGID"' ] || { echo "pre-go: image '"$IMGID"' missing"; exit 1; }; fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); fh=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9); [ "$fr" -ge 30 ] && [ "$fh" -ge 30 ] || { echo "pre-go: disk < 30 GB"; exit 1; }; for p in ~/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4/config.json ~/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2/model.safetensors ~/tp4mono/tp8s/b11/kf/tp8s/xag_pre.sh ~/tp4mono/tp8s/b11/kf/tp8s/xag_probe.sh ~/tp4mono/tp8s/b11/kf/work/s5/'"$MENV"'; do [ -s $p ] || { echo "pre-go: missing $p"; exit 1; }; done; for p in kf h3 h3/xrun xn1kit xn1kit/bin kf/s5trees/'"$TID"'/sgl_amd_mono kf/kit/'"$KIT"'/python/sglang; do [ -d ~/tp4mono/tp8s/b11/$p ] || { echo "pre-go: missing dir b11/$p"; exit 1; }; done; python3 -c "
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
  echo "== XAG image $IMG ($IMGID) tree $TID kit $KIT menv $MENV sglenv bstack_t1_lmh_s1.env cache ${CT}_$TID (seed $SEEDD) steps: ${names[*]} deadlines (UTC):$(for x in $DL; do printf ' %s=%s' "${x%%=*}" "$(date -u -d @"${x#*=}" +%m-%dT%H:%M:%S)"; done)"
  echo "== lean health policy as stage_e0 v2 (XN1_GATE off, no XN1_CACHE_EXPECT / parity / lane stop file, XN1_LEAN default 1); kept fatal: pre-go, xlock S1 precheck, session arm pins, xag_pre gates, failon below"
  printf '== bind %s\n' "${BINDS[@]}"
  for i in "${!names[@]}"; do echo "== ${names[$i]} T=${touts[$i]} failon $(printf '%s' "${fails[$i]}" | base64 -d | cut -c1-70)..."; echo "   ${cmds[$i]}"; done; exit 0
fi
{ [ $m -ge 870 ] || [ $m -lt 125 ]; } || { echo "refusing: node-a0/08 submit only 14:30Z-02:05Z; now $(date -u +%H:%MZ)"; exit 6; }
cap=$(( E0205 + 1200 - now )); [ $cap -gt 900 ] || { echo "refusing: less than 15 min to 02:25Z"; exit 6; }
[ "${S5_CAP:-0}" -gt 0 ] 2>/dev/null && [ "$S5_CAP" -lt $cap ] && cap=$S5_CAP
args=(--node node-a0:0-3 --node node-a1:0-3 --image "$IMG" ${S5_CUTOFF:+--env A0_CUTOFF_EPOCH=$S5_CUTOFF}
      --label "yyq tp8s2 DRH H1 xag (XFAB all-gather on own fabric) node-a0+node-a1: ${S5_STEPS// /+}, lean gates"
      --id tp8s_s5xag${S5_TAG:+_$S5_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 30050 --hold-cap "$cap"
      --names "$(IFS=,; echo "${names[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --pre-go "$(b64 "$PG")")
for b in "${BINDS[@]}"; do args+=(--bind "$b"); done
for c in "${cmds[@]}"; do args+=(--step "$c"); done
[ "${S5_PREONLY:-0}" = 1 ] && args+=(--precheck-only)
echo "[stage_xag $(date -u +%T)] xlock_a0 ${#cmds[@]} steps: ${names[*]} hold-cap ${cap}s kit $KIT tree $TID (lean: no XN1_GATE, no parity / expect)"
unset XN1_GATE XN1_GATE_RELEASE XN1_CACHE_EXPECT XL_STOPFILE XN1_FABRIC_INFO XN1_CEQ_WARN
XN1_PROC_ALLOW="" XN1_STEP_DEADLINES="${DL# }" exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
