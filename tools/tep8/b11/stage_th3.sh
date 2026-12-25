#!/bin/bash
# stage_th3.sh [--dry-print] (T3CH 12-24 23:5xZ, Train-3 on node-b0 + node-b1; main 23:0xZ shape, MONO-A4 / DRH2 / TP8A2 hand-offs)
# = stage_th1c.sh 778b96195f49's E0 hold form (one xlock_a0 hold, image 12-15 335bbec778cb, binds kf:/kt8s + h3:/w/t8 + xn1kit:/x:ro +
# both model dirs :ro, pre-go ZERO foreign GPU process / gfx / VRAM, B stack tep8_s5_b.env + b_startup, mono env d5 (MUSE_DEADLINE_S=5),
# S5_XPORT=fabric, fsup, S5_XCHK=1 one-cache, admin key per step, session v12 tep8_s5_session_thr.sh = REF before SREF) with ONLY these
# changes: nodes node-b0:0-3 + node-b1:0-3 (xlock_a0's pod rule: submit 02:30-14:05Z, no step past 14:25Z), deadlines / hold cap from
# today's 14:05Z (E1405; XN1_GATE_RELEASE=1: a step past <14:05Z - timeout - 120 s> ends the hold there, rc 9; cap ends 14:20Z),
# id tp8s_t3_<TAG>, XL_STOPFILE kept (11/12 lane sampler: a LANEDROP line ends the hold before the next step, nothing killed), the
# Train-3 step catalog and hooks /kt8s/tp8s3t/th_pre3.sh + th_probe3.sh. Canon run caches come from the pre (srvbuild3.sh); every q
# step checks its cache digest == T3_DIG_<arm> (from PRE_OK, passed by .th3run1.sh); S5_RUN_ONLY=0, no S5_SEED.
# ONE hold, in order (S5_STEPS picks; default all):
#   fab0 fab3   1+1 fabric probes (F00, F33; GPU3 = the UALink flap GPU)
#   ctlq ctl    control: tree drhxag2_54476c8 + kit bstth1 + bstack_th1_noh1.env (T-H1s config, XFAB off), cache srv8t3c_B (canon)
#   md3q md3    md3-only: tree monoa_md3srv2_46c4ed3 (md3 word in its env/mono_tep8.env) + bstth1 + bstack_th1_noh1.env, srv8t3m_B
#   xagp8e      DRH2's eager proof (th_probe3.sh x8e on the md3 tree; the decision pass | fail is the host chain's, from rank 0's log)
#   md3xq md3x  md3+xfab: md3 tree + bstack_th1.env (XFAB on), srv8t3x_B; both skip (rc 0, no server) when the decision is not pass
#   q steps (SIM 0): th_pre3 fresh (canon digest pin), phases smoke,ref,sref,gsm8k, then th_pre3 objinfo (objinfo_n<k>.tsv)
#   bench steps (SIM 1): th_pre3 warm (the q step's arm pins G1 word / G2 attach / G3 objects + xfab + GSM: S5 STOP on a mismatch),
#               sbench (AgentX sampling, 120 s, proof s1), then th_pre3 cgchk (no cache growth over the timed step)
# Fatal = failon / rc != 0 (crash, fault text, HANG, S5 STOP = arm pin / GSM / missing input, deadline, timeout). Nothing is killed.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; IMGID=335bbec778cb
MENV=tep8_s5_b_mono_d5.env; TC=drhxag2_54476c8; TM=monoa_md3srv2_46c4ed3
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='RESULT s5 .*FAIL|OBJCHK FAIL|MANIFEST MISMATCH|MANIFEST mismatch|S5 STOP|S5 ISA FAIL|WARM_FAIL|HANG|refusing|not starting|server exited|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|Watchdog caught|Health check failed|CACHE CHANGED|XCHK .* (SPLIT|NOPEER)'
FAILF='torn=[1-9]|MISMATCH|Segmentation|Aborted|core dumped|\] exit [1-9]|RESULT .* FAIL|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|HANG|refusing|unknown step|deadline_hit=[1-9]|peer_stop=[1-9]|fault_word=[1-9]|ranks_with_fault_text=[1-9]|SLOW_LAUNCH'
FAILP='XAGP .* ERROR|XF_STUCK|S5 STOP|refusing|Segmentation|core dumped|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|hipError|HANG|ranks_with_fault_text=[1-9]'
COMPB() { echo "S5_TREE=s5trees/$1 S5_ENV=tep8_s5_b.env S5_STARTUP=tep8_s5_b_startup.env S5_MONO_ENV=$MENV S5_TP=8 S5_NNODES=2 S5_MTT=14647408 S5_KV_ASSERT=eq S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_XPORT=fabric S5_NCHAN=unset S5_NCCL_DEBUG=INIT,NET S5_PROF_ISL=120720 S5_PROF_ISL_SRC=AgentX_BP_median_input_length_120720"; }
SBP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,sbench S5_SIM=1 S5_XCHK=1 S5_RUN_ONLY=0 S5_SB_DUR=${S5_SB_DUR:-120} S5_SB_SAMPLING=agentx S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100"
QP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,ref,sref,gsm8k S5_SIM=0 S5_XCHK=1 S5_RUN_ONLY=0 S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100 S5_GSM_CAP=${S5_GSM_CAP:-600}"
WARM="S5_T_UP=1200 S5_N1_MAX=1800"; COLDQ="S5_T_UP=1800 S5_N1_MAX=2550"
MRES='{ bash /kt8s/tp8s/mres.sh /models/Muse-Spark-Open-816B-A42B-Quark-MXFP4 /kt8s/tp8s/m816_files.txt || true; }'
SES="bash /kt8s/work/s5/tep8_s5_session_thr.sh"
FAB() { echo "XN1_LOGD=/w/t8/xrun/ranks bash /x/xn1_launch.sh fab fsmoke $1 $1 --label F$1$1 --test pp --mem pinned --import seq --connect-s 120 --deadline-ms 200 --kernel-s 20 --rounds 1000"; }
TP=/kt8s/tp8s3t/th_pre3.sh
SV() { case $1 in ctl) echo "$MRES && $(COMPB $TC) S5_KIT=bstth1 S5_CACHE_TAG=srv8t3c_B S5_SGLENV=bstack_th1_noh1.env";;
  md3) echo "$MRES && $(COMPB $TM) S5_KIT=bstth1 S5_CACHE_TAG=srv8t3m_B S5_SGLENV=bstack_th1_noh1.env";;
  md3x) echo "$MRES && $(COMPB $TM) S5_KIT=bstth1 S5_CACHE_TAG=srv8t3x_B S5_SGLENV=bstack_th1.env";; esac; }
DC=${T3_DIG_ctl:-NODIG}; DM=${T3_DIG_md3:-NODIG}; DX=${T3_DIG_md3x:-NODIG}
SKIP() { echo "else r=\$?; [ \$r = 10 ] && echo 'T3 $1 SKIP: xagp8e decision not pass (no server started)'; [ \$r = 10 ]; fi"; }
names=(fab0 fab3 ctlq ctl md3q md3 xagp8e md3xq md3x)
touts=(300 300 2700 2100 2700 2100 420 2700 2100)
cmds=("$(FAB 0)" "$(FAB 3)"
      "bash $TP fresh ctl $DC && $(SV ctl) $QP $COLDQ $SES && bash $TP objinfo ctlq ctl"
      "bash $TP warm ctl ctlq && $(SV ctl) $SBP $WARM S5_SB_PROOF=s1 $SES && bash $TP cgchk ctl"
      "bash $TP fresh md3 $DM && $(SV md3) $QP $COLDQ $SES && bash $TP objinfo md3q md3"
      "bash $TP warm md3 md3q && $(SV md3) $SBP $WARM S5_SB_PROOF=s1 $SES && bash $TP cgchk md3"
      "bash $TP probe && bash /kt8s/tp8s3t/th_probe3.sh x8e"
      "if bash $TP xag; then bash $TP fresh md3x $DX && $(SV md3x) $QP $COLDQ $SES && bash $TP objinfo md3xq md3x; $(SKIP md3xq)"
      "if bash $TP xag; then bash $TP warm md3x md3xq && $(SV md3x) $SBP $WARM S5_SB_PROOF=s1 $SES && bash $TP cgchk md3x; $(SKIP md3x)")
S5_STEPS=${S5_STEPS:-fab0 fab3 ctlq ctl md3q md3 xagp8e md3xq md3x}
n2=(); t2=(); c2=(); f2=()
for w in $S5_STEPS; do k=""; for i in "${!names[@]}"; do [ "${names[$i]}" = "$w" ] && k=$i; done
  [ -n "$k" ] || { echo "refusing: unknown step $w"; exit 5; }
  case " ${n2[*]:-} " in *" $w "*) echo "refusing: step $w twice"; exit 5;; esac
  n2+=("${names[$k]}"); t2+=("${touts[$k]}"); c2+=("${cmds[$k]}")
  case $w in fab*) f2+=("$(b64 "$FAILF")");; xagp8e) f2+=("$(b64 "$FAILP")");; *) f2+=("$(b64 "$FAIL")");; esac; done
names=("${n2[@]}"); touts=("${t2[@]}"); cmds=("${c2[@]}"); fails=("${f2[@]}")
[ ${#names[@]} -ge 1 ] || { echo "refusing: S5_STEPS selects nothing"; exit 5; }
# order rules: a bench after its q step; md3xq after xagp8e; md3x after md3xq (all in the same hold)
pos() { local i; for i in "${!names[@]}"; do [ "${names[$i]}" = "$1" ] && { echo $i; return; }; done; echo -1; }
for p in ctl:ctlq md3:md3q md3xq:xagp8e md3x:md3xq; do a=${p%%:*}; b=${p#*:}; [ "$(pos $a)" -ge 0 ] || continue
  [ "$(pos $b)" -ge 0 ] && [ "$(pos $b)" -lt "$(pos $a)" ] || { echo "refusing: $a without $b earlier in the same hold"; exit 5; }; done
for p in ctlq:$DC md3q:$DM md3xq:$DX; do [ "$(pos ${p%%:*})" -ge 0 ] || continue
  [[ ${p#*:} =~ ^[0-9a-f]{16}$ ]] || [ "${1:-}" = --dry-print ] || { echo "refusing: ${p%%:*} without its canon digest (T3_DIG_<arm> from PRE_OK)"; exit 5; }; done
m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))
E1405=$(date -u -d "$(date -u +%F) 14:05:00 UTC" +%s)
DL=""; for i in "${!names[@]}"; do DL="$DL ${names[$i]}=$((E1405 - touts[$i] - 120))"; done
R='~/tp4mono/tp8s/b11'
BINDS=("$R/kf:/kt8s" "$R/h3:/w/t8" "$R/xn1kit:/x:ro"
       "~/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro"
       "~/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2:/models/Muse-Spark-Open-DFlash2:ro")
PG='[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = '"$IMGID"' ] || { echo "pre-go: image '"$IMGID"' missing"; exit 1; }; fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); fh=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9); [ "$fr" -ge 30 ] && [ "$fh" -ge 30 ] || { echo "pre-go: disk < 30 GB"; exit 1; }; for p in ~/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4/config.json ~/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2/model.safetensors ~/tp4mono/tp8s/b11/kf/tp8s3t/th_pre3.sh ~/tp4mono/tp8s/b11/kf/tp8s3t/th_probe3.sh ~/tp4mono/tp8s/b11/kf/work/s5/tep8_s5_session_thr.sh ~/tp4mono/tp8s/b11/kf/work/s5/bstack_th1.env ~/tp4mono/tp8s/b11/kf/work/s5/bstack_th1_noh1.env ~/tp4mono/tp8s/b11/h3/t3canon/canon_ctl.dig; do [ -s $p ] || { echo "pre-go: missing $p"; exit 1; }; done; for p in kf h3 h3/xrun h3/thdec xn1kit xn1kit/bin kf/s5trees/'"$TC"'/sgl_amd_mono kf/s5trees/'"$TM"'/sgl_amd_mono kf/kit/bstth1/python/sglang; do [ -d ~/tp4mono/tp8s/b11/$p ] || { echo "pre-go: missing dir b11/$p"; exit 1; }; done; python3 -c "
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
  echo "== Train-3 image $IMG ($IMGID) trees ctl $TC / md3 $TM, kit bstth1, menv $MENV, session v12 thr, caches srv8t3c_B / srv8t3m_B / srv8t3x_B (canon digests ctl $DC md3 $DM md3x $DX) steps: ${names[*]} deadlines (UTC, from 14:05Z of the run day):$(for x in $DL; do printf ' %s=%s' "${x%%=*}" "$(date -u -d @"${x#*=}" +%H:%M:%S)"; done)"
  echo "== lean policy (XN1_GATE off, XN1_LEAN 1); kept fatal: pre-go (zero foreign GPU process / gfx / VRAM), xlock S1 precheck (new GPU-event kernel lines, UE, SMU), arm pins (th_pre3), failon below; XL_STOPFILE=${XL_STOPFILE:-unset}"
  printf '== bind %s\n' "${BINDS[@]}"
  for i in "${!names[@]}"; do echo "== ${names[$i]} T=${touts[$i]} failon $(printf '%s' "${fails[$i]}" | base64 -d | cut -c1-70)..."; echo "   ${cmds[$i]}"; done; exit 0
fi
{ [ $m -ge 150 ] && [ $m -lt 845 ]; } || { echo "refusing: node-b0/12 submit only 02:30Z-14:05Z; now $(date -u +%H:%MZ)"; exit 6; }
now=$(date +%s); cap=$(( E1405 + 900 - now )); [ $cap -gt 900 ] || { echo "refusing: less than 15 min to 14:20Z"; exit 6; }
[ "${S5_CAP:-0}" -gt 0 ] 2>/dev/null && [ "$S5_CAP" -lt $cap ] && cap=$S5_CAP
args=(--node node-b0:0-3 --node node-b1:0-3 --image "$IMG" ${S5_CUTOFF:+--env A0_CUTOFF_EPOCH=$S5_CUTOFF}
      --label "yyq tp8s5 Train-3 ctl + md3 + md3xfab node-b0+node-b1: ${S5_STEPS// /+}, lean gates"
      --id tp8s_t3${S5_TAG:+_$S5_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 30050 --hold-cap "$cap"
      --names "$(IFS=,; echo "${names[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --pre-go "$(b64 "$PG")")
for b in "${BINDS[@]}"; do args+=(--bind "$b"); done
for c in "${cmds[@]}"; do args+=(--step "$c"); done
[ "${S5_PREONLY:-0}" = 1 ] && args+=(--precheck-only)
echo "[stage_th3 $(date -u +%T)] xlock_a0 ${#cmds[@]} steps: ${names[*]} hold-cap ${cap}s (lean; XL_STOPFILE=${XL_STOPFILE:-unset})"
export XN1_GATE_RELEASE=${S5_GATE_RELEASE:-1}; unset XN1_GATE XN1_CACHE_EXPECT XN1_FABRIC_INFO XN1_CEQ_WARN
XN1_LEAN=1 XN1_PROC_ALLOW="" XN1_STEP_DEADLINES="${DL# }" exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
