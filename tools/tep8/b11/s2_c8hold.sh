#!/bin/bash
# s2_c8hold.sh (TP8S2 12-24 18:0xZ): ONE stage58x hold of a lane's cyc8 np8 kit ABBA on node-a0/08 (lean gates, the
# c8early58.sh form; xlock_a0 via stage58x.sh, id tp8s_b58_<HT>). Steps (one xlock step a line, <= 600 s, per the kit
# RUNPLAN): [fab2] smoke <base> l0 l61 lmh draft edges | smoke <base> layers | smoke <arm> layers (each arm) | run <base>
# <base>_1 | run <a> <a>_1 <base>_1 (ARMS order, STRICT ref) | run <a> <a>_2 <a>_1 (reverse order) | run <base> <base>_2
# <base>_1 | [traced twin: lr8.sh <TWKEYS> mono <TWLABEL> <arm>:trace ...]. Every cyc8 step goes through
# /k/tp8s2/c8step.sh (KITCHK arms.env md5, homes, per-RID out/log dirs, DLCHK 5 s deadline).
# env: HT (hold tag), KD (kit dir on /k), CH (cyc8 home on /k), KM (arms.env md5 12), RID (node out/log dir name), ARMS_RUN
# ("<base> <arm>..."), FAB (1: fab2 first), SMOKES (1), TW ("trm0 trj ..." traced arms; empty = no twin), TWKEYS, TWLABEL,
# SKIP ("names" of x steps to leave out: a continuation hold), DRY=1 (stage58x --dry-print only).
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
: "${HT:?}" "${KD:?}" "${CH:?}" "${KM:?}" "${RID:?}" "${ARMS_RUN:?}"
FAB=${FAB:-1}; SMOKES=${SMOKES:-1}; TW=${TW:-}; TWKEYS=${TWKEYS:-}; TWLABEL=${TWLABEL:-TW}; SKIP=${SKIP:-}
say() { echo "[s2_c8hold $HT $(date -u +%T)] $*"; }
LK=bundle/x/forge/${KD#/k/}
[ "$(md5sum < "$LK/arms.env" 2>/dev/null | cut -c1-12)" = "$KM" ] || { say "STOP: local bundle $LK/arms.env md5 != $KM"; exit 3; }
set -- $ARMS_RUN; BASE=$1; shift; ARMS=("$@")
X=$D/.s2x_$HT.steps; : > "$X.tmp"; n=0
S="bash /k/tp8s2/c8step.sh $KD $CH $KM $RID"
add() { local nm=$1 t=$2 fc=$3; shift 3; n=$((n + 1)); local name; name=$(printf 'x%02d_%s' $n "$nm")
  case " $SKIP " in *" $nm "*) return ;; esac; echo "$name $t $fc $*" >> "$X.tmp"; }
if [ "$SMOKES" = 1 ]; then
  add s${BASE}e 600 c8 $S smoke $BASE l0 l61 lmh draft edges
  add s${BASE}l 600 c8 $S smoke $BASE layers
  for a in "${ARMS[@]}"; do add s${a}l 600 c8 $S smoke $a layers; done
fi
add r${BASE}_1 600 c8 $S run $BASE ${BASE}_1
for a in "${ARMS[@]}"; do add r${a}_1 600 c8 $S run $a ${a}_1 ${BASE}_1; done
for ((i = ${#ARMS[@]} - 1; i >= 0; i--)); do a=${ARMS[$i]}; add r${a}_2 600 c8 $S run $a ${a}_2 ${a}_1; done
add r${BASE}_2 600 c8 $S run $BASE ${BASE}_2 ${BASE}_1
if [ -n "$TW" ]; then tws=""; for a in $TW; do tws="$tws $a:trace"; done; add tw 1500 gen bash /k/tp8s/lr8.sh $TWKEYS mono $TWLABEL$tws; fi
mv "$X.tmp" "$X"
ST=""; [ "$FAB" = 1 ] && ST="fab2"; ST="$ST $(cut -d' ' -f1 "$X" | tr '\n' ' ')"
say "kit $KD (arms.env $KM) cyc8 $CH rid $RID base $BASE arms ${ARMS[*]:-none} steps: $ST"
if [ "${DRY:-0}" = 1 ]; then B11_XFILE=$X B11_STEPS="$ST" B11_ORDER=steps B11_TAG=$HT bash stage58x.sh --dry-print; exit $?; fi
pgrep -f "xlock_a0.sh" > /dev/null && { say "STOP: another xlock coordinator runs"; exit 3; }
HL=$D/s2_${HT}hold.log
B11_XFILE=$X B11_STEPS="$ST" B11_ORDER=steps B11_TAG=$HT bash stage58x.sh > "$HL" 2>&1; r=$?
say "hold rc=$r: $(grep -E 'END run|EXIT' "$HL" | tail -1 | cut -c1-220)"
LD=$(grep -oE 'logs /[^ ]+' "$HL" | tail -1 | cut -c6-)
if [ -n "$LD" ]; then
  echo "$LD" > "$D/s2_${HT}.logdir"
  grep -rhE "FSMOKE VERDICT|POINT cyc8|MATCH cyc8|SEGT cyc8 \S+ layers|pf real|RESULT cyc8|CYC8NP8|DIGEST|DLCHK|DEADLINE_BAD|KITCHK|KEYS_REFUSED|CACHE CHANGED|RCCL_XNODE|Traceback|FAIL|LR |TRX|RESULT" "$LD"/step* 2>/dev/null | cut -c1-400 | awk '!s[$0]++' > "$D/s2_${HT}_results.txt"
  grep -E "pf real" "$D/s2_${HT}_results.txt" | grep -vq "59/59" && say "PF LOW: a pf real line is not 59/59"
  PYTHONHASHSEED=0 python3 -I s2_c8tab.py "$LD" "$BASE" "$(echo $ST | tr ' ' ,)" ${PREV_LD:-} | tee "$D/s2_${HT}_table.txt"
fi
if [ -n "$TW" ] && [ -n "${LD:-}" ]; then
  SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
  x=$(basename "$LD" | sed 's/^xlock_//'); TD=$D/s2_tw_$x
  for a in $TW; do for nn in 0 1; do h=${NODE_A0_SSH}; [ $nn = 1 ] && h=${NODE_A1_SSH}
      dst=$TD/$a/n$nn; mkdir -p "$dst"
      timeout 1200 scp -O $SSHO -q -r "$h:tp4mono/tp8s/b11/h3/out/lr8tr/$x/${TWLABEL}_*_${a}/n$nn/*" "$dst/" 2>&1 | tail -1
    done
    echo "TWDUMP $x $a n0 $(find $TD/$a/n0 -type f | wc -l) files $(du -sh $TD/$a/n0 | cut -f1) n1 $(find $TD/$a/n1 -type f | wc -l) files $(du -sh $TD/$a/n1 | cut -f1)" | tee -a "$D/s2_${HT}_results.txt"
  done
  ( cd ${WS} && timeout 1200 python3 -I tp4mono/campaign/lanes/MONO-B/tools/crit_b.py --npes=8 $(for a in $TW; do echo $TD/$a; done) ) > "$D/s2_${HT}_critb.txt" 2>&1
  say "crit_b rc=$? -> s2_${HT}_critb.txt ($(wc -l < "$D/s2_${HT}_critb.txt") lines); dumps $TD"
fi
say "S2_C8HOLD DONE rc=$r"
exit $r
