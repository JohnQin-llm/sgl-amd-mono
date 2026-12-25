#!/bin/bash
# stage_th1c.sh (TP8S4 12-24 21:0xZ) = stage_th1b.sh ecdf95982836 for Train-2 (main 20:4xZ; DRH2 20:5xZ: xfab out of the timed
#   arms). Train-2 order: fab0 fab3 th1sr ctl1 th1sb th2q th2 ctl2 lprof [xagp8 xagp8dl th1pd]. Changes:
#   (1) every prelude uses th_pre2.sh (host-decision hooks: gate fam/pa, TH_H1 static, th_ref = ctl1's REF, cgchk);
#   (2) th1sb = T-H1s SIM 1 bench warm on th1sr (same-hold base, METHOD 5); th2q / th2 / ctl2 = T-H2a on bstack_th2a_noh1.env
#       (TH_H1=off), th2q only after the host's th_fam_<id> = go (th1sr REF + SREF == ctl1's, pack 4/4 both nodes);
#   (3) TIMED steps (th1sb th2 lprof) end with 'th_pre2.sh cgchk <step>': cache grown over the step = S5 STOP (main 20:4xZ);
#   (4) lprof = A1 profile of the landed arm from th_pa_<id> (th2 | th1s); th1pd = A1 xfab profile on srv8th1_B, diagnostic only
#       (DRH2: never gated; skipped when the probe verdict is not on), after its own xagp8 / xagp8dl;
#   (5) th2q cold tout 2700 (S5_T_UP 1800, N1_MAX 2550), lprof 1800, th1pd 1500, so the LATE gates are 01:18 / 01:33 / 01:38Z;
#   (6) XN1_GATE_RELEASE=1: a step past its deadline (02:05Z - timeout - 120 s) ends the hold there (rc 9), so the hold ends
#       <= 02:05Z; the order drops th1pd, then lprof, then th2.
# stage_th1b.sh (TP8S4 12-24 20:5xZ) = stage_th1.sh f1cf21e60007 + (1) session v12 tep8_s5_session_thr.sh 026cadb5b467 (REF before
#   SREF); (2) every SIM 0 q / ctl step runs smoke,ref,sref[,gsm8k] (REF on arm c's e0 basis; SREF after the same history in arm and
#   control); (3) new steps th1sr (th1s env + bstth1 + run cache srv8th1s_B, smoke,ref,sref: the REF basis check, main / DRH2
#   20:3xZ) and th1qr (th1q on an EXISTING run cache srv8th1_B: th_pre ctl check, no seed); th1 / th1prof warm on th1qr when it is
#   in S5_STEPS, else th1q; ctl1 no longer needs th1q in the same hold (its prelude checks the run cache).
# stage_th1.sh [--dry-print] (TP8S2 12-24 18:4xZ, DRH T-H1 KIT_TH1.txt e90cb353b94d [+ T-H2a KIT_TH2.txt 3b62e27035b4], main 18:3xZ /
# 18:4xZ) = stage_xag.sh's E0 hold form (stage_e0 v2 445a07268201: one xlock_a0 hold on node-a0 node 0 + node-a1 node 1, image 12-15
# 335bbec778cb, binds kf:/kt8s + h3:/w/t8 + xn1kit:/x:ro + both model dirs :ro, the pre-go, lean gates, B stack tep8_s5_b.env +
# b_startup, mono env d5 (MUSE_DEADLINE_S=5), S5_XPORT=fabric, fsup3, S5_XCHK=1, admin key per step) with session v11
# tep8_s5_session_th.sh (= v10 b18d3ad54d68 + phase sref FIRST after ready) and mono tree s5trees/drhxag_1811fb9.
# ONE hold, in order (S5_STEPS picks; default T-H1 only):
#   fab0 fab3     1+1 fabric probes
#   xagp8 xagp8dl XFAB 4+4 probe (th_probe.sh, XF_RCCL=0): an agreed FAIL is NOT a hold failure: H1 OFF for this hold (the H1 verdict
#                 file /w/t8/xrun/th_h1_<id>), the other members go on; a fault / stuck rank / ERROR stops the hold. xlock's S1 precheck
#                 before every step = the in-hold health check (NEW GPU-event kernel lines, UE, SMU alive): any fault stops the hold.
#   th1q          SIM 0: kit bstth1 (54), S5_SGLENV bstack_th1.env (H1 on) | bstack_th1_noh1.env (H1 off), fresh cache srv8th1_B seeded
#                 from arm c's 884dacafea84c7bf; phases sref (FIRST), smoke, ref (T 0), gsm8k
#   th1           SIM 1 sbench (AgentX sampling), proof s1; th_pre warm first = th1q's gates BEFORE the timed step
#   ctl1          control SREF: kit bstth1 + arm c's bstack_t1_lmh_s1.env (the 5 DRH lines off), SIM 0, phases sref only
#   th1prof       A1 config profile (e0p form), th_pre warm first
#   th2q th2 ctl2 [th2prof]   T-H2a (kit bstth2 65, bstack_th2a.env | _noh1, cache srv8th2_B fresh + seeded; proof ed2; failon also
#                 poll ERR / guard stop); ctl2 = bstth2 + bstack_t1_lmh_s1.env, sref only
# Any failon / rc != 0 stops the hold; nothing is killed (xlock's watchdog only reports HANG).
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; IMGID=335bbec778cb
TID=drhxag_1811fb9; MENV=tep8_s5_b_mono_d5.env; SEEDD=cache/srv8train1_B_tep8_rel1_6a64099
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='RESULT s5 .*FAIL|OBJCHK FAIL|MANIFEST MISMATCH|MANIFEST mismatch|S5 STOP|S5 ISA FAIL|WARM_FAIL|HANG|refusing|not starting|server exited|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|Watchdog caught|Health check failed|CACHE CHANGED|XCHK .* (SPLIT|NOPEER)'
FAILF='torn=[1-9]|MISMATCH|Segmentation|Aborted|core dumped|\] exit [1-9]|RESULT .* FAIL|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|HANG|refusing|unknown step|deadline_hit=[1-9]|peer_stop=[1-9]|fault_word=[1-9]|ranks_with_fault_text=[1-9]|SLOW_LAUNCH'
FAILP='XAGP .* ERROR|XF_STUCK|S5 STOP|refusing|Segmentation|core dumped|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|hipError|HANG|ranks_with_fault_text=[1-9]'
COMPB="S5_TREE=s5trees/$TID S5_ENV=${S5_ENVF:-tep8_s5_b.env} S5_STARTUP=${S5_STUPF:-tep8_s5_b_startup.env} S5_MONO_ENV=$MENV S5_TP=8 S5_NNODES=2 S5_MTT=14647408 S5_KV_ASSERT=eq S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_XPORT=fabric S5_NCHAN=unset S5_NCCL_DEBUG=INIT,NET S5_PROF_ISL=120720 S5_PROF_ISL_SRC=AgentX_BP_median_input_length_120720"
SBP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,sbench S5_SIM=1 S5_XCHK=1 S5_RUN_ONLY=0 S5_SB_DUR=${S5_SB_DUR:-120} S5_SB_SAMPLING=agentx S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100"
QP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,ref,sref,gsm8k S5_SIM=0 S5_XCHK=1 S5_RUN_ONLY=0 S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100 S5_GSM_CAP=${S5_GSM_CAP:-600}"
CP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,ref,sref S5_SIM=0 S5_XCHK=1 S5_RUN_ONLY=0 S5_AKEY=1 S5_FSUP=1 S5_N1_STOPN=100"
PP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,prof S5_SIM=1 S5_XCHK=1 S5_RUN_ONLY=0 S5_PROF_SAMPLING=agentx S5_FSUP=1 S5_N1_STOPN=100 S5_T_UP=1200 S5_N1_MAX=2700"
WARM="S5_T_UP=1200 S5_N1_MAX=1800"; COLDQ2="S5_T_UP=1800 S5_N1_MAX=2550"; PPL="${PP/S5_T_UP=1200 S5_N1_MAX=2700/S5_T_UP=900 S5_N1_MAX=1680}"; PPD="${PP/S5_T_UP=1200 S5_N1_MAX=2700/S5_T_UP=900 S5_N1_MAX=1380}"; WARMQ="S5_T_UP=1200 S5_N1_MAX=2400"; COLDQ="S5_T_UP=2400 S5_N1_MAX=3900"
MRES='{ bash /kt8s/tp8s/mres.sh /models/Muse-Spark-Open-816B-A42B-Quark-MXFP4 /kt8s/tp8s/m816_files.txt || true; }'
SES="bash /kt8s/work/s5/tep8_s5_session_thr.sh"
FAB() { echo "XN1_LOGD=/w/t8/xrun/ranks bash /x/xn1_launch.sh fab fsmoke $1 $1 --label F$1$1 --test pp --mem pinned --import seq --connect-s 120 --deadline-ms 200 --kernel-s 20 --rounds 1000"; }
TP=/kt8s/tp8s/th_pre2.sh; C1S=/kt8s/cache/srv8th1s_B_drhxag_1811fb9  # (th1s = DRH bstack_th1s: T-H1 minus H1; its SGLANG lines == bstack_th1_noh1.env)
AK() { echo "S5_KIT=bst$1 S5_CACHE_TAG=srv8$1_B"; }  # (arm th1 / th2)
SV() { echo "SGL=\$(bash $TP envname $1 ${2:-}) && $MRES && $COMPB $(AK $1) S5_SGLENV=\$SGL"; }
Q1=th1q; case " ${S5_STEPS:-} " in *" th1qr "*) Q1=th1qr;; esac  # (v-b) the q step th1 / th1prof warm on
names=(fab0 fab3 xagp8 xagp8dl th1q th1 ctl1 th1prof th2q th2 ctl2 th2prof th1sq th1s ctl1s th1qr th1sr th1sb lprof th1pd)
touts=(300 300 420 420 2700 2100 2400 3000 2700 2100 2400 3000 2700 2100 2400 2700 2400 2100 1800 1500)
cmds=("$(FAB 0)" "$(FAB 3)"
      "bash $TP probe th1 && bash /kt8s/tp8s/th_probe.sh x8"
      "bash $TP probe th1 && bash /kt8s/tp8s/th_probe.sh x8dl"
      "bash $TP seed th1 && $(SV th1) S5_SEED=$SEEDD $QP $WARMQ $SES"
      "bash $TP warm th1 $Q1 && $(SV th1) $SBP $WARM S5_SB_PROOF=s1 $SES"
      "bash $TP ctl th1 && $(SV th1 ctl) $CP $WARMQ $SES"
      "bash $TP warm th1 $Q1 && $(SV th1) $PP $SES"
      "bash $TP gate fam go && TH_H1=off bash $TP seed th2 && SGL=\$(TH_H1=off bash $TP envname th2) && $MRES && $COMPB $(AK th2) S5_SGLENV=\$SGL S5_SEED=$SEEDD $QP $COLDQ2 $SES"
      "TH_H1=off bash $TP warm th2 th2q && SGL=\$(TH_H1=off bash $TP envname th2) && $MRES && $COMPB $(AK th2) S5_SGLENV=\$SGL $SBP $WARM S5_SB_PROOF=ed2 $SES && bash $TP cgchk th2"
      "bash $TP ctl th2 && $(SV th2 ctl) $CP $WARMQ $SES"
      "bash $TP warm th2 th2q && $(SV th2) $PP $SES"
      "bash $TP probe th1 && { { d=\$(cd /kt8s/cache/srv8train1_B_tep8_rel1_6a64099 && find . -type f ! -name '*.lock' -print0 | LC_ALL=C sort -z | xargs -0 -r md5sum | md5sum | cut -c1-16) && echo \"TH1S n\$XLOCK_NODE seed digest \$d\" && [ \"\$d\" = 884dacafea84c7bf ] && { [ ! -d $C1S ] || [ -z \"\$(ls -A $C1S)\" ]; } && echo \"TH1S n\$XLOCK_NODE run cache $C1S fresh\"; } || { echo 'S5 STOP: TH1S seed digest / fresh run cache'; false; }; } && $MRES && $COMPB S5_KIT=bstth1 S5_CACHE_TAG=srv8th1s_B S5_SGLENV=bstack_th1_noh1.env S5_SEED=$SEEDD $QP $WARMQ $SES"
      "bash $TP probe th1 && { { [ -n \"\$(ls -A $C1S 2> /dev/null)\" ] && [ -s /kt8s/logs/serve/\${XLOCK_ID}_th1sq/server_n\${XLOCK_NODE}.log ] && ! grep -aqF '[AR] xfab' /kt8s/logs/serve/\${XLOCK_ID}_th1sq/server_n\${XLOCK_NODE}.log && echo \"TH1S n\$XLOCK_NODE warm: run cache present, th1sq log has no [AR] xfab line\"; } || { echo 'S5 STOP: TH1S warm (no run cache / no th1sq log / an [AR] xfab line)'; false; }; } && $MRES && $COMPB S5_KIT=bstth1 S5_CACHE_TAG=srv8th1s_B S5_SGLENV=bstack_th1_noh1.env $SBP $WARM S5_SB_PROOF=s1 $SES"
      "bash $TP probe th1 && { [ -n \"\$(ls -A $C1S 2> /dev/null)\" ] || { echo 'S5 STOP: TH1S ctl: no run cache'; false; }; } && $MRES && $COMPB S5_KIT=bstth1 S5_CACHE_TAG=srv8th1s_B S5_SGLENV=bstack_t1_lmh_s1.env $CP $WARMQ $SES"
      "bash $TP ctl th1 && $(SV th1) $QP $WARMQ $SES"
      "bash $TP probe th1 && { [ -n \"\$(ls -A $C1S 2> /dev/null)\" ] || { echo 'S5 STOP: TH1SR: no th1s run cache $C1S'; false; }; } && $MRES && $COMPB S5_KIT=bstth1 S5_CACHE_TAG=srv8th1s_B S5_SGLENV=bstack_th1_noh1.env $CP $WARMQ $SES"
      "bash $TP probe th1 && { { [ -n \"\$(ls -A $C1S 2> /dev/null)\" ] && [ -s /kt8s/logs/serve/\${XLOCK_ID}_th1sr/server_n\${XLOCK_NODE}.log ] && ! grep -aqF '[AR] xfab' /kt8s/logs/serve/\${XLOCK_ID}_th1sr/server_n\${XLOCK_NODE}.log && echo \"TH1S n\$XLOCK_NODE warm: run cache present, th1sr log has no [AR] xfab line\"; } || { echo 'S5 STOP: TH1S warm (no run cache / no th1sr log / an [AR] xfab line)'; false; }; } && $MRES && $COMPB S5_KIT=bstth1 S5_CACHE_TAG=srv8th1s_B S5_SGLENV=bstack_th1_noh1.env $SBP $WARM S5_SB_PROOF=s1 $SES && bash $TP cgchk th1sb"
      "bash $TP gate pa && PA=\$(head -1 /w/t8/thdec/th_pa_\$XLOCK_ID | cut -d' ' -f1) && echo \"LPROF n\$XLOCK_NODE arm \$PA\" && case \$PA in th2) TH_H1=off bash $TP warm th2 th2q && SGL=\$(TH_H1=off bash $TP envname th2) && $MRES && $COMPB $(AK th2) S5_SGLENV=\$SGL $PPL $SES && bash $TP cgchk lprof;; th1s) bash $TP probe th1 && { { [ -n \"\$(ls -A $C1S 2> /dev/null)\" ] && [ -s /kt8s/logs/serve/\${XLOCK_ID}_th1sr/server_n\${XLOCK_NODE}.log ] && ! grep -aqF '[AR] xfab' /kt8s/logs/serve/\${XLOCK_ID}_th1sr/server_n\${XLOCK_NODE}.log && echo \"TH1S n\$XLOCK_NODE warm: run cache present, th1sr log has no [AR] xfab line\"; } || { echo 'S5 STOP: TH1S warm (no run cache / no th1sr log / an [AR] xfab line)'; false; }; } && $MRES && $COMPB S5_KIT=bstth1 S5_CACHE_TAG=srv8th1s_B S5_SGLENV=bstack_th1_noh1.env $PPL $SES && bash $TP cgchk lprof;; *) echo \"S5 STOP: LPROF arm \$PA\"; false;; esac"
      "bash $TP probe th1 && { H=\$(cat /w/t8/xrun/th_h1_\$XLOCK_ID 2> /dev/null); if [ \"\$H\" != on ]; then echo \"TH1PD n\$XLOCK_NODE skipped: H1 verdict \${H:-none} (diagnostic only)\"; else bash $TP ctl th1 && SGL=\$(bash $TP envname th1) && $MRES && $COMPB $(AK th1) S5_SGLENV=\$SGL $PPD $SES; fi; }")
S5_STEPS=${S5_STEPS:-fab0 fab3 xagp8 xagp8dl th1q th1 ctl1 th1prof}
n2=(); t2=(); c2=(); f2=()
for w in $S5_STEPS; do k=""; for i in "${!names[@]}"; do [ "${names[$i]}" = "$w" ] && k=$i; done
  [ -n "$k" ] || { echo "refusing: unknown step $w"; exit 5; }
  case " ${n2[*]:-} " in *" $w "*) echo "refusing: step $w twice"; exit 5;; esac
  n2+=("${names[$k]}"); t2+=("${touts[$k]}"); c2+=("${cmds[$k]}")
  case $w in fab*) f2+=("$(b64 "$FAILF")");; xagp8|xagp8dl) f2+=("$(b64 "$FAILP")");; th2*|ctl2) f2+=("$(b64 "$FAIL|poll ERR|guard stop")");; *) f2+=("$(b64 "$FAIL")");; esac; done
names=("${n2[@]}"); touts=("${t2[@]}"); cmds=("${c2[@]}"); fails=("${f2[@]}")
[ ${#names[@]} -ge 1 ] || { echo "refusing: S5_STEPS selects nothing"; exit 5; }
# order rules: every server step after both probes (the H1 verdict); th1 / ctl1 / th1prof after th1q; th2 / ctl2 / th2prof after th2q
pos() { local i; for i in "${!names[@]}"; do [ "${names[$i]}" = "$1" ] && { echo $i; return; }; done; echo -1; }
for w in th1q th1qr th1 ctl1 th1prof th2q th2 ctl2 th2prof th1sq th1sr th1s ctl1s th1sb lprof th1pd; do p=$(pos $w); [ $p -ge 0 ] || continue
  case $w in th1sq|th1sr|th1s|ctl1s|th1sb|lprof|ctl1|th2q|th2|ctl2|th2prof) ;; *) [ "$(pos xagp8)" -ge 0 ] && [ "$(pos xagp8)" -lt $p ] && [ "$(pos xagp8dl)" -ge 0 ] && [ "$(pos xagp8dl)" -lt $p ] || { echo "refusing: $w without xagp8 + xagp8dl earlier in the same hold (H1 verdict)"; exit 5; };; esac
  case $w in th1|th1prof) q=$Q1;; th1q|th1qr|ctl1|th1sr|lprof|th1pd) q=$w;; th1sb) q=th1sr;; th2q|th2|ctl2|th2prof) q=th2q;; th1sq|th1s|ctl1s) q=th1sq;; esac
  [ $w = $q ] || { [ "$(pos $q)" -ge 0 ] && [ "$(pos $q)" -lt $p ]; } || { echo "refusing: $w without $q earlier in the same hold"; exit 5; }; done
now=$(date +%s); m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))
if [ $m -ge 870 ]; then E0205=$(date -u -d "$(date -u -d @$((now + 86400)) +%F) 02:05:00" +%s); else E0205=$(date -u -d "$(date -u +%F) 02:05:00" +%s); fi
DL=""; for i in "${!names[@]}"; do DL="$DL ${names[$i]}=$((E0205 - touts[$i] - 120))"; done
R='~/tp4mono/tp8s/b11'
BINDS=("$R/kf:/kt8s" "$R/h3:/w/t8" "$R/xn1kit:/x:ro"
       "~/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro"
       "~/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2:/models/Muse-Spark-Open-DFlash2:ro")
PG='[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = '"$IMGID"' ] || { echo "pre-go: image '"$IMGID"' missing"; exit 1; }; fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); fh=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9); [ "$fr" -ge 30 ] && [ "$fh" -ge 30 ] || { echo "pre-go: disk < 30 GB"; exit 1; }; for p in ~/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4/config.json ~/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2/model.safetensors ~/tp4mono/tp8s/b11/kf/tp8s/th_pre2.sh ~/tp4mono/tp8s/b11/kf/tp8s/th_probe.sh ~/tp4mono/tp8s/b11/kf/work/s5/tep8_s5_session_thr.sh ~/tp4mono/tp8s/b11/kf/work/s5/bstack_th1.env ~/tp4mono/tp8s/b11/kf/work/s5/bstack_th1_noh1.env; do [ -s $p ] || { echo "pre-go: missing $p"; exit 1; }; done; for p in kf h3 h3/xrun xn1kit xn1kit/bin kf/s5trees/'"$TID"'/sgl_amd_mono kf/kit/bstth1/python/sglang'"$(case " ${names[*]} " in *" th2"*) printf ' kf/kit/bstth2/python/sglang';; esac)"'; do [ -d ~/tp4mono/tp8s/b11/$p ] || { echo "pre-go: missing dir b11/$p"; exit 1; }; done; python3 -c "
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
  echo "== T-H image $IMG ($IMGID) tree $TID kits bstth1 [bstth2] menv $MENV session v12 tep8_s5_session_thr.sh caches srv8th1_B / srv8th2_B _$TID (seed $SEEDD) steps: ${names[*]} deadlines (UTC):$(for x in $DL; do printf ' %s=%s' "${x%%=*}" "$(date -u -d @"${x#*=}" +%m-%dT%H:%M:%S)"; done)"
  echo "== lean health policy as stage_e0 v2 (XN1_GATE off, no XN1_CACHE_EXPECT / parity / lane stop file, XN1_LEAN default 1); kept fatal: pre-go, xlock S1 precheck, session arm pins, th_pre gates + probe verdict, failon below"
  printf '== bind %s\n' "${BINDS[@]}"
  for i in "${!names[@]}"; do echo "== ${names[$i]} T=${touts[$i]} failon $(printf '%s' "${fails[$i]}" | base64 -d | cut -c1-70)..."; echo "   ${cmds[$i]}"; done; exit 0
fi
{ [ $m -ge 870 ] || [ $m -lt 125 ]; } || { echo "refusing: node-a0/08 submit only 14:30Z-02:05Z; now $(date -u +%H:%MZ)"; exit 6; }
cap=$(( E0205 + 1200 - now )); [ $cap -gt 900 ] || { echo "refusing: less than 15 min to 02:25Z"; exit 6; }
[ "${S5_CAP:-0}" -gt 0 ] 2>/dev/null && [ "$S5_CAP" -lt $cap ] && cap=$S5_CAP
args=(--node node-a0:0-3 --node node-a1:0-3 --image "$IMG" ${S5_CUTOFF:+--env A0_CUTOFF_EPOCH=$S5_CUTOFF}
      --label "yyq tp8s4 Train-2 T-H1s+T-H2a (xfab AG + E-S2 v3 + PA1 v2) [+T-H2a] node-a0+node-a1: ${S5_STEPS// /+}, lean gates"
      --id tp8s_s5th${S5_TAG:+_$S5_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 30050 --hold-cap "$cap"
      --names "$(IFS=,; echo "${names[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --pre-go "$(b64 "$PG")")
for b in "${BINDS[@]}"; do args+=(--bind "$b"); done
for c in "${cmds[@]}"; do args+=(--step "$c"); done
[ "${S5_PREONLY:-0}" = 1 ] && args+=(--precheck-only)
echo "[stage_th1 $(date -u +%T)] xlock_a0 ${#cmds[@]} steps: ${names[*]} hold-cap ${cap}s tree $TID (lean: no XN1_GATE, no parity / expect)"
export XN1_GATE_RELEASE=${S5_GATE_RELEASE:-1}; unset XN1_GATE XN1_CACHE_EXPECT XL_STOPFILE XN1_FABRIC_INFO XN1_CEQ_WARN
XN1_PROC_ALLOW="" XN1_STEP_DEADLINES="${DL# }" exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
