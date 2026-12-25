#!/bin/bash
# th_probe.sh <x8 | x8dl> (TP8S2 12-24 18:4xZ, DRH T-H1 step 1; DRH confirmed 18:4xZ: equivalent to XFAB's run_xfab_xnode.sh
# 24aed6592504 x8 / x8dl; main: XF_RCCL=0): XFAB's 4+4 own-fabric probe, one xlock step INSIDE the T-H hold container on both nodes
# (after /kt8s/tp8s/th_pre.sh probe). Env and phases as run_xfab_xnode.sh, RCCL rows off:
#   x8    SGLANG_AMD_MONO_XFAB_STOP=0 XF_MAX_MB=16 XF_RCCL=0 XF_SIZES_KB=4,16,64,128   phases check graph skew time
#   x8dl  SGLANG_AMD_MONO_XFAB_STOP=0 SGLANG_AMD_MONO_XFAB_DEADLINE_S=0.5               phase  deadline (needs STOP=0)
# (OPS unset = the full 4-op self-test, DRH-intended; PYTHONHASHSEED=0, PYTHONPATH += tree, SGLANG_AMD_MONO_PEER_MEM=fabric, cwd = tree)
# Launch: one process a GPU (RANK / LOCAL_RANK / WORLD_SIZE / MASTER_* set here); NO torchrun, NO timeout wrapper, NO pipe into head:
# nothing here signals a rank. Bounds: every kernel wait guarded (5 s; 0.5 s in x8dl). STOP=0 (XFAB's probe setting, required by the
# deadline phase): a timed-out wait sets its error word and FLAGS EVERY PEER (all-rank flag); each peer's next wait check (<= 64 polls)
# sees the flag and returns, so every rank's launch ends within ~one deadline WITHOUT the null-page GPU fault that STOP=1 uses to
# stop a launch (STOP=1 = deliberate GPU fault; no fault-free all-rank stop exists in this code). Each rank's own XF_TIMEOUT_S=280
# watchdog (in-process os._exit) ends a stuck rank; the gloo group times out at 120 s. Wall-clock cap TH_PROBE_CAP_S (300 s): REPORT
# ONLY (a rank still running then is named, never signalled; the script keeps waiting; xlock's step timeout reports HANG).
# Verdict (ranks agree on pass / fail: every phase all-reduces its result, so all 8 exit 0 or all exit 1): node PASS = its 4 ranks rc 0,
# FAIL = its 4 ranks rc 1 (exit 0: the hold goes on without H1), anything else = "XAGP <step> ERROR" (exit 3, in the failon).
# H1 verdict file for the later steps: /w/t8/xrun/th_h1_<xlock id> = on (x8 PASS and x8dl PASS) | off (either FAIL; x8dl is skipped
# once x8 set off). Rank logs /w/t8/logs/xagp_<xlock id>_<step>/r<rank>.log; FlyDSL cache /w/t8/cache/xagprobe_<xlock id> (fresh a hold).
set -u
STEP=${1:?x8|x8dl}
T=/kt8s/s5trees/drhxag_1811fb9
NR=${XLOCK_NODE:?not an xlock step}; RB=${XLOCK_RANK_BASE:?}; LN=${XLOCK_LOCAL_N:?}; WD=${XLOCK_WORLD:?}; MA=${MASTER_ADDR:?}; MP=${MASTER_PORT:?}
XID=${XLOCK_ID:-manual}; HM=/w/t8/xrun/th_h1_$XID
[ "$WD" = 8 ] && [ "$LN" = 4 ] || { echo "refusing: XAGP not a 2x4 step (world $WD, local $LN)"; exit 3; }
[ -L /k ] || { echo "refusing: XAGP /k link missing (run th_pre.sh probe first)"; exit 3; }
cd "$T" || { echo "refusing: XAGP tree $T missing"; exit 3; }
for kv in sgl_amd_mono/common/xfab.py=29db0e5ea468 sgl_amd_mono/common/xfab_kernels.py=40e4409dc790 sgl_amd_mono/common/xfab_layout.py=645cef059ad8 test/kernels/xfab_probe.py=ca057959d9d1; do
  f=${kv%%=*}; g=$(md5sum < "$f" 2> /dev/null | cut -c1-12); [ "$g" = "${kv#*=}" ] || { echo "refusing: XAGP $f md5 ${g:-missing} != ${kv#*=}"; exit 3; }; done
echo "XAGP files xfab.py 29db0e5ea468 xfab_kernels.py 40e4409dc790 xfab_layout.py 645cef059ad8 xfab_probe.py ca057959d9d1 (DRH tgz 442facedff17)"
if [ "$STEP" = x8dl ] && [ "$(cat "$HM" 2> /dev/null)" = off ]; then echo "XAGP x8dl SKIP node $NR: H1 already off after x8 ($HM)"; exit 0; fi
for v in $(env | sed -n -E 's/^((SGLANG_AMD_MONO_|SGLANG_SIMULATE_|SGLANG_MUSE_|FLYDSL_|MUSE_|TPN_|XF_|COMPILE_)[A-Za-z0-9_]*)=.*/\1/p'); do unset "$v"; done
unset PYTHONPATH
LOGD=/w/t8/logs/xagp_${XID}_$STEP; mkdir -p "$LOGD" /w/t8/xrun || { echo "refusing: XAGP log dir"; exit 3; }
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 PYTHONPATH=/kt8s/pylib:$T
export FLYDSL_RUNTIME_CACHE_DIR=/w/t8/cache/xagprobe_$XID SGLANG_AMD_MONO_PEER_MEM=fabric XF_TIMEOUT_S=280
mkdir -p "$FLYDSL_RUNTIME_CACHE_DIR"
case $STEP in
  x8)   export SGLANG_AMD_MONO_XFAB_STOP=0 XF_MAX_MB=16 XF_RCCL=0 XF_SIZES_KB=${XAG_SIZES_KB:-4,16,64,128}; PH="check graph skew time"; port=$((MP + 1)) ;;
  x8dl) export SGLANG_AMD_MONO_XFAB_STOP=0 SGLANG_AMD_MONO_XFAB_DEADLINE_S=0.5 XF_RCCL=0; PH="deadline"; port=$((MP + 2)) ;;
  *) echo "refusing: XAGP step $STEP"; exit 3 ;;
esac
CAP=${TH_PROBE_CAP_S:-300}; T0=$(date +%s)
echo "XAGP $STEP node $NR $(date -u +%T) start ranks $RB..$((RB + 3))/8 gpus ${HIP_VISIBLE_DEVICES:-?} master $MA:$port phases [$PH] STOP=0 deadline_s=${SGLANG_AMD_MONO_XFAB_DEADLINE_S:-5 (default)} XF_RCCL=0 cap ${CAP}s (report only)"
pids=(); for i in 0 1 2 3; do r=$((RB + i))
  RANK=$r LOCAL_RANK=$i WORLD_SIZE=8 LOCAL_WORLD_SIZE=4 MASTER_ADDR=$MA MASTER_PORT=$port \
    python3 -B test/kernels/xfab_probe.py $PH > "$LOGD/r$r.log" 2>&1 &
  pids+=($!); done
capped=0
while :; do alive=""; for i in 0 1 2 3; do kill -0 "${pids[$i]}" 2> /dev/null && alive="$alive r$((RB + i))"; done
  [ -z "$alive" ] && break
  if [ $capped = 0 ] && [ $(( $(date +%s) - T0 )) -ge "$CAP" ]; then capped=1
    echo "XAGP CAP $STEP node $NR $(date -u +%T): ranks still running after ${CAP}s:$alive (NOT signalled; waiting; xlock's step timeout reports HANG)"; fi
  sleep 2; done
rcs=(); for p in "${pids[@]}"; do wait "$p"; rcs+=($?); done
for i in 0 1 2 3; do r=$((RB + i)); f=$LOGD/r$r.log
  if [ "$r" = 0 ]; then grep -aE '^(RESULT|XF_)' "$f" | head -300 | sed "s/^/r$r: /"
  else grep -aE '^RESULT (build|deadline|diag)|XF_' "$f" | head -40 | sed "s/^/r$r: /"; fi
  grep -aE 'Traceback|Error|XF_STUCK|Memory access fault|illegal instruction|HSA_STATUS_ERROR|page fault' "$f" | head -12 | sed "s/^/r$r: /"
done
ft=$(grep -alE "Memory access fault|illegal instruction|HSA_STATUS_ERROR" "$LOGD"/r*.log 2> /dev/null | wc -l)
case " ${rcs[*]} " in
  " 0 0 0 0 ") V=PASS ;;
  " 1 1 1 1 ") V=FAIL ;;
  *) V=ERROR ;;
esac
[ "$ft" -gt 0 ] && V=ERROR
case $V in
  PASS) [ "$STEP" = x8 ] && echo on > "$HM"; echo "XAGP $STEP PASS node $NR (ranks rc ${rcs[*]}) H1 $(cat "$HM")" ;;
  FAIL) echo off > "$HM"; echo "XAGP $STEP FAILVERDICT node $NR (ranks rc ${rcs[*]}, agreed): H1 OFF for this hold; the members without H1 go on" ;;
  ERROR) echo off > "$HM"; echo "XAGP $STEP ERROR node $NR (ranks rc ${rcs[*]}, fault text in $ft rank log(s)): stop the hold" ;;
esac
echo "XAGP $STEP node $NR $(date -u +%T) end verdict $V ranks_with_fault_text=$ft logs $LOGD"
[ $V = ERROR ] && exit 3
exit 0
