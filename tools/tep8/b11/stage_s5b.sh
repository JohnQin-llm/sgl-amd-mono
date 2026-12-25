#!/bin/bash
# stage_s5b.sh [--dry-print]: lane TP8S S5 on node-b0 (node 0, lead, AgentX client) + node-b1 (node 1), all 8 GPUs, one xlock_a0
# hold: served TEP8 (TP8/EP8, 2 nodes) Muse Spark Open, c=1 only (user via main 02:4xZ "注意只做tp8ep8，只做c1": no TP4 control,
# no c>1). Image rocm/sgl-dev 12-21 (ca0185b57f5a), SGLang overlay ce02l (FK12 tgz 9f801d34c7d9), mono tree bef2a79 with a
# plugin dist-info (kf/s5trees), FlyDSL 0.5.0 from /k/pylib, session kf/work/s5/tep8_s5_session.sh (/k -> /kt8s = b11/kf).
# TP8K startup cut in every arm: tep8_s5_startup.env (persistent Triton / Inductor caches under /k/cache, both steps); s5w runs
# the OLD CUDA graph flags (reference, captured lists logged), s5e S5_CGBS=1 (c=1 lists when the flag exists; the prefill list
# only when s5w captured prefill graphs: main guard).
# S5_ARM=base (default): tep8_s5.env as staged + tep8_s5_mono_base.env | train1: + knobs_train1.env (E0 + lm_head knobs) +
# tep8_s5_mono_t1.env, FlyDSL seeded from the base cache, compiles only missing (draft) keys in its s5w | t1noe0: train1
# without the 4 E0 lines. Each arm has its own cache dir (srv8<arm>).
# Steps:
#   s5w  producer (untimed): cold start + every served FlyDSL key compiled at start, KV pin assert, smoke 17*23 = 391 (SIM 0),
#        3 sanity prompts, ref = token-exact reference (8 prompts, temperature 0, full replies + sha), AR log grep, startup
#        split, own stop
#   s5g  served-cache ISA gate on both nodes: wchk gate (VGPR <= 256, LDS) + 0 VGPR spill on every TEP8 layer-family kernel
#        (layer / kattn / k1 / k2 / k3; TP8K: the served ATTN_LV 4676415325247 is new at TP8)
#   s5e  consumer (timed): node 0's cache copied to node 1 + XCHK one cache, RUN_ONLY start, KV pin, smoke (SIM 1 reply),
#        AgentX c=1 S5_AGX_DUR s (SIM 4.05), STEPTIME, prof = one bounded GPU-only trace (25 steps, cap 120 s), AR log grep,
#        CACHE CHANGED check
# Gates: pre-go zero foreign gfx / processes on all 8 GPUs; S1 precheck before + after every step; 5-min ACA FLAT gate on all
# 8 domains (XN1_GATE_RELEASE=1); expect file b11_expect; staged-file parity both nodes == local bundle (rc 7). Any failon /
# rc != 0 stops the hold, no retry, nothing killed (servers are left for inspection on failure; report).
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=${IMG:-rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221}
ARM=${S5_ARM:-base}
TID=${S5_TID:-tep8_bef2a79c6035_mn1}  # mn1 = bef2a79 + muse_spark SPEC accepts MULTI_NODE_TP (03:2xZ: SGLang refused nnodes 2)
SEEDW=""
case $ARM in
  base)   MENV=${S5_MENVF:-tep8_s5_mono_base.env}; KN="" ;;
  train1) MENV=${S5_MENVF:-tep8_s5_mono_t1.env};   KN="S5_SGLENV=${S5_T1ENV:-tep8_s5_t1_sgl_lmh.env}" ;;  # TP8K 04:2xZ: FDR_C1 is not in the FlyDSL key -> own cold cache, never seeded from / into base  # TP8K FINAL 03:1xZ: lmh PASS -> lmh variant 03693ce8e031
  t1noe0) MENV=${S5_MENVF:-tep8_s5_mono_t1.env}; KN="S5_SGLENV=${S5_T1NOE0ENV:-$([ "${S5_STACK:-}" = B ] && echo bstack_t1_lmh_noe0.env || echo tep8_s5_t1_sgl_lmh_noe0.env)}" ;;  # reviewer 05:2xZ: B files on B
  t1nolmh) MENV=${S5_MENVF:-tep8_s5_mono_t1.env}; KN="S5_SGLENV=${S5_T1ENV:-bstack_t1.env}" ;;  # TP8K2 05:0xZ: B fallback if lmhb fails (base overlay bst2081 + bstack_t1.env), own cache srv8t1nolmh_B
  *) echo "S5_ARM=$ARM: base | train1 | t1noe0 | t1nolmh"; exit 5 ;;
esac
CT=srv8$ARM${S5_STACK:+_$S5_STACK}  # S5_STACK (e.g. B) keeps each stack's FlyDSL cache apart (main 04:2xZ: B stack = 12-15 image + tp4-serving + tep8-rel1)
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='RESULT s5 .*FAIL|lmh_gate rc [1-9]|OBJCHK FAIL|R6S_[A-Z_]+ .*FAIL|r6sim rc [1-9]|LOG_[A-Z_]+ .*FAIL|lmhog rc [1-9]|LMH_[A-Z0-9_]+ FAIL|MANIFEST MISMATCH|MANIFEST mismatch|_LOOPBACK.* FAIL|ED_SMOKE.* FAIL|_loop rc [1-9]|S5 STOP|S5 ISA FAIL|WARM_FAIL|HANG|refusing|not starting|server exited|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|Watchdog caught|Health check failed|CACHE CHANGED|XCHK .* (SPLIT|NOPEER)'
PRE='[ ! -e /k ] || [ -L /k ] || { echo "S5 STOP: /k is a real path in this container"; exit 3; }; ln -sfn /kt8s /k &&'
COM="S5_TREE=s5trees/$TID S5_KIT=${S5_KITN:-ce02l} S5_ENV=${S5_ENVF:-tep8_s5.env} S5_STARTUP=${S5_STUPF:-tep8_s5_startup.env} S5_MONO_ENV=$MENV $KN S5_CACHE_TAG=$CT S5_TP=8 S5_NNODES=2 S5_MTT=14647408 S5_KV_ASSERT=eq ${S5_EXTRA:-}"
GATE="$PRE PYTHONPATH=/k/pylib python3 /k/tp8k/s4/wchk.py gate s5$ARM /k/cache/${CT}_$TID > /tmp/s5g.txt 2>&1; g=\$?; cat /tmp/s5g.txt; [ \$g = 0 ] || exit 1; sp=\$(grep -E '^ISA .*(muse_spark_layer|muse_spark_kattn|muse_spark_k[123]_)' /tmp/s5g.txt | grep -E 'vspill [1-9]|priv [1-9]'); [ -z \"\$sp\" ] && echo \"S5 ISA PASS node \$XLOCK_NODE: layer-family kernels 0 spill (\$(grep -cE '^ISA ' /tmp/s5g.txt) kernels)\" || { echo \"S5 ISA FAIL spill: \$sp\"; exit 1; }"
LMH='if [ "$XLOCK_NODE" = 0 ]; then HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES%%,*} bash /kt8s/FK12/lmh_gate_1221/run_lmh_gate.sh; else echo "lmh: node $XLOCK_NODE idle (1-GPU gate runs on node 0 GPU 0)"; fi'
N2L1='if [ "$XLOCK_NODE" = 0 ]; then HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES%%,*} bash /kt8s/FK12/n2l1_1221/run_n2l1.sh; else echo "n2l1: node $XLOCK_NODE idle (1-GPU gate runs on node 0 GPU 0)"; fi'
# s5ec (main 03:02Z "快点跑端到端": the base E2E first): cold timed consumer, new c=1 decode graph flag only (no s5w log yet ->
# no prefill flag), no RUN_ONLY / XCHK (each node compiles its own canon cache at start), smoke + AgentX, no p32 trace
# r6s = FK12 R6-SIM 1-GPU gate (kit r6sim1.tgz 809dc1f0, main approved 03:0xZ), node 0 GPU 0, <= 240 s
R6S='if [ "$XLOCK_NODE" = 0 ]; then HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES%%,*} bash /kt8s/FK12/r6sim1/r6sim/run_r6sim.sh; else echo "r6s: node $XLOCK_NODE idle (1-GPU gate runs on node 0 GPU 0)"; fi'
# lmhog = FK12 LMH-OG 1-GPU gate (kit lmhog1.tgz 4f63ed63, 03:3xZ), node 0 GPU 0, <= 240 s
LMHOG='if [ "$XLOCK_NODE" = 0 ]; then HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES%%,*} bash /kt8s/FK12/lmhog1/lmhog/run_lmhog.sh; else echo "lmhog: node $XLOCK_NODE idle (1-GPU gate runs on node 0 GPU 0)"; fi'
# lmhb = FK12 lm_head B-stack gate (lmh_gate_2081.tgz 251f075a3b4e, TP8K2 04:5xZ): 366d67ef37 vs 2081e76766, 12-15 image, node 0 GPU 0,
# <= 230 s; PASS = LMH_BITWISE PASS 144/144 + LMH_MD5_OFF PASS + LMH_GRAPH PASS, rc 0. Head of the train1 hold.
LMHB='if [ "$XLOCK_NODE" = 0 ]; then HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES%%,*} bash /kt8s/FK12/lmh_gate_2081/run_lmh_gate.sh; else echo "lmhb: node $XLOCK_NODE idle (1-GPU gate runs on node 0 GPU 0)"; fi'
# s5o = served-object check (main 04:4xZ): CPU, both nodes, the arm's cache vs the base cache of this stack: every arm-only
# object != base, and S5_OBJWANT (default ddraft s8 c1p 5281c39f1de3) among them; else NO-OP / stale arm -> OBJCHK FAIL stops
OBJ="$PRE PYTHONPATH=/k/pylib python3 /k/work/s5/objchk.py /k/cache/srv8base${S5_STACK:+_$S5_STACK}_$TID /k/cache/${CT}_$TID ${S5_OBJWANT:-5281c39f1de3}"
names=(s5w s5g s5e s5ec lmh n2l1 r6s lmhog lmhb s5o)
touts=(3300 300 2700 4200 300 600 300 300 300 300)
cmds=("$PRE $COM $SEEDW S5_CGBS=0 S5_PHASES=smoke,sanity,ref S5_SIM=0 S5_T_UP=2400 S5_N1_MAX=3150 bash /kt8s/work/s5/tep8_s5_session.sh"
      "$GATE"
      "$PRE $COM S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,agentx S5_SIM=1 S5_AGX_DUR=${S5_AGX_DUR:-600} S5_RUN_ONLY=1 S5_XCHK=1 S5_T_UP=1200 S5_N1_MAX=2600 bash /kt8s/work/s5/tep8_s5_session.sh"
      "$PRE $COM $SEEDW S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,agentx${S5_PROF:+,prof} S5_SIM=1 S5_AGX_DUR=${S5_AGX_DUR:-600} S5_RUN_ONLY=0 S5_XCHK=0 S5_T_UP=2400 S5_N1_MAX=3900 bash /kt8s/work/s5/tep8_s5_session.sh"
      "$LMH" "$N2L1" "$R6S" "$LMHOG" "$LMHB" "$OBJ")
# prof-only steps (main 07:1xZ/07:14Z: the user's base profile + T1's, after T1; <= 15 min each, warm cache, no AgentX):
#   pbase = BP's stack with the E1 follower supervisor overlay (kit bstfsup = bst2081 + engine.py, TP8K2 b0577775e9, S5_FSUP=1,
#           node-1 wait 100 x 2 s before RANKTERM so the supervisor acts first); pt1 = T1's stack (bst366d + bstack_t1_lmh.env)
# Each step carries its own arm (kit / SGLang env / cache tag) inline, so one hold serves both; prof = decode at S5_PROF_ISL +
# fresh 32K prefill, admin key per step (session), SIM 1 as in s5ec.
PROFP="S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,prof S5_SIM=1 S5_RUN_ONLY=0 S5_XCHK=0 S5_T_UP=1200 S5_N1_MAX=1500"
COMP="S5_TREE=s5trees/$TID S5_ENV=${S5_ENVF:-tep8_s5.env} S5_STARTUP=${S5_STUPF:-tep8_s5_startup.env} S5_MONO_ENV=$MENV S5_TP=8 S5_NNODES=2 S5_MTT=14647408 S5_KV_ASSERT=eq ${S5_EXTRA:-}"
names+=(pbase pt1); touts+=(1200 1200)
cmds+=("$PRE $COMP S5_KIT=bstfsup S5_CACHE_TAG=srv8base${S5_STACK:+_$S5_STACK} $PROFP S5_FSUP=1 S5_N1_STOPN=100 bash /kt8s/work/s5/tep8_s5_session.sh"
       "$PRE $COMP S5_KIT=bst366d S5_SGLENV=${S5_T1ENV:-bstack_t1_lmh.env} S5_CACHE_TAG=srv8train1${S5_STACK:+_$S5_STACK} $PROFP bash /kt8s/work/s5/tep8_s5_session.sh")
S5_STEPS=${S5_STEPS:-s5w s5g s5e lmh n2l1}  # n2l1 = FK12 ED2 loopback gates (1 GPU, ~5 min, main 02:5xZ) right after lmh; lmh = FK12 lm_head 12-21 1-GPU gate (main order item 4, after S5 base), node 0 GPU 0
n2=(); t2=(); c2=(); for w in $S5_STEPS; do for i in "${!names[@]}"; do [ "${names[$i]}" = "$w" ] && { n2+=("${names[$i]}"); t2+=("${touts[$i]}"); c2+=("${cmds[$i]}"); }; done; done  # S5_STEPS order
names=("${n2[@]}"); touts=("${t2[@]}"); cmds=("${c2[@]}")
[ ${#names[@]} -ge 1 ] || { echo "refusing: S5_STEPS selects nothing"; exit 5; }
fails=(); for c in "${cmds[@]}"; do fails+=("$(b64 "$FAIL")"); done
E1405=$(date -u -d "$(date -u +%F) 14:05:00" +%s)
DL=""; for i in "${!names[@]}"; do DL="$DL ${names[$i]}=$((E1405 - touts[$i] - 120))"; done
R='~/tp4mono/tp8s/b11'
BINDS=("$R/kf:/kt8s"
       "/mnt/data/yyq_models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro"
       "/mnt/data/yyq_models/Muse-Spark-Open-DFlash2:/models/Muse-Spark-Open-DFlash2:ro"
       "~/tp4mono/tp8s/agx:/data/agentx1112")
# pre-go (host side, all 8 GPUs held): disk, model, tree, AgentX on node 0 (node-b0), ZERO foreign GPU activity / processes
PG='fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); fh=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9); [ "$fr" -ge 30 ] && [ "$fh" -ge 30 ] && [ -s /mnt/data/yyq_models/Muse-Spark-Open-816B-A42B-Quark-MXFP4/config.json ] && [ -s /mnt/data/yyq_models/Muse-Spark-Open-DFlash2/model.safetensors ] && [ -d ~/tp4mono/tp8s/b11/kf/s5trees/'"$TID"'/sgl_amd_mono ] && [ -d ~/tp4mono/tp8s/b11/kf/kit/'"${S5_KITN:-ce02l}"'/python/sglang ] && [ -d ~/tp4mono/tp8s/agx/ ] && { [ "$(hostname -s | sed "s/.*-//")" != 11 ] || [ -x ~/tp4mono/tp8s/agx/aiperf-venv/bin/aiperf ]; } && python3 -c "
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
  echo "== arm $ARM image $IMG tree $TID cache ${CT}_$TID steps: ${names[*]} deadlines (UTC):$(for x in $DL; do printf ' %s=%s' "${x%%=*}" "$(date -u -d @"${x#*=}" +%H:%M:%S)"; done)"
  printf '== bind %s\n' "${BINDS[@]}"; echo "== pre-go: $PG"
  for i in "${!names[@]}"; do echo "== ${names[$i]} T=${touts[$i]}"; echo "   ${cmds[$i]}"; done; echo "== failon: $FAIL"; exit 0
fi
cap=$(( E1405 + 1200 - $(date +%s) )); [ $cap -gt 900 ] || { echo "refusing: less than 15 min to 14:25Z"; exit 6; }
[ "${S5_CAP:-0}" -gt 0 ] 2>/dev/null && [ "$S5_CAP" -lt $cap ] && cap=$S5_CAP
PAR=("tp4mono/tp8s/b11/kf/work/s5/=$B/forge/work/s5/" "tp4mono/tp8s/b11/kf/kit/${S5_KITN:-ce02l}/=$B/forge/kit/${S5_KITN:-ce02l}/"
     "tp4mono/tp8s/b11/kf/s5trees/$TID/=$B/forge/s5trees/$TID/" "tp4mono/tp8s/b11/kf/FK12/lmh_gate_1221/=$B/forge/FK12/lmh_gate_1221/" "tp4mono/tp8s/b11/kf/FK12/n2l1_1221/=$B/forge/FK12/n2l1_1221/" "tp4mono/tp8s/b11/kf/FK12/r6sim1/=$B/forge/FK12/r6sim1/" "tp4mono/tp8s/b11/kf/FK12/lmhog1/=$B/forge/FK12/lmhog1/" "tp4mono/tp8s/b11/kf/FK12/lmh_gate_2081/=$B/forge/FK12/lmh_gate_2081/" "tp4mono/tp8s/b11/kf/tp8k/s4/wchk.py=$B/forge/tp8k/s4/wchk.py"
     "tp4mono/tp8s/b11/b11_expect=$D/b11_expect")
# the 1-GPU kits leave __pycache__ in their dirs once run (lmh / n2l1 ran 03:00-03:04Z): checked only when they are steps
[[ " ${names[*]} " == *" pbase "* ]] && PAR+=("tp4mono/tp8s/b11/kf/kit/bstfsup/=$B/forge/kit/bstfsup/")
[[ " ${names[*]} " == *" pt1 "* ]] && PAR+=("tp4mono/tp8s/b11/kf/kit/bst366d/=$B/forge/kit/bst366d/")
P2=(); for x in "${PAR[@]}"; do case $x in *FK12/lmh_gate_1221/*) [[ " ${names[*]} " == *" lmh "* ]] || continue ;; *FK12/n2l1_1221/*) [[ " ${names[*]} " == *" n2l1 "* ]] || continue ;; *FK12/r6sim1/*) [[ " ${names[*]} " == *" r6s "* ]] || continue ;; *FK12/lmhog1/*) [[ " ${names[*]} " == *" lmhog "* ]] || continue ;; *FK12/lmh_gate_2081/*) [[ " ${names[*]} " == *" lmhb "* ]] || continue ;; esac; P2+=("$x"); done; PAR=("${P2[@]}")
bash "$A/parity.sh" node-b0,node-b1 "${PAR[@]}" || { echo "STAGE_S5B EXIT rc=7 (parity refused) $(date -u +%T)"; exit 7; }
args=(--node node-b0:0-3 --node node-b1:0-3 --image "$IMG" ${S5_CUTOFF:+--env A0_CUTOFF_EPOCH=$S5_CUTOFF}
      --label "yyq tp8s S5 served TEP8 c=1 ($ARM) node-b0+node-b1: ${S5_STEPS// /+} AgentX c=1 ${S5_AGX_DUR:-600}s, gated"
      --id tp8s_s5$ARM${S5_TAG:+_$S5_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 30050 --hold-cap "$cap"
      --names "$(IFS=,; echo "${names[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --pre-go "$(b64 "$PG")")
for b in "${BINDS[@]}"; do args+=(--bind "$b"); done
for c in "${cmds[@]}"; do args+=(--step "$c"); done
[ "${S5_PREONLY:-0}" = 1 ] && args+=(--precheck-only)
echo "[stage_s5b $(date -u +%T)] xlock_a0 ${#cmds[@]} steps: ${names[*]} arm $ARM hold-cap ${cap}s"
XN1_PROC_ALLOW="" XN1_GATE="node-b0:0001 node-b0:0002 node-b0:0003 node-b0:0004 node-b1:0001 node-b1:0002 node-b1:0003 node-b1:0004" XN1_GATE_RELEASE=1 \
  XN1_STEP_DEADLINES="${DL# }" XN1_CACHE_EXPECT='~/tp4mono/tp8s/b11/b11_expect' exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
