#!/bin/bash
# hc4tr58.sh (TP8S 15:5xZ, main priority call): standalone HC4TR traced-twin hold on node-a0/08 BEFORE E0 (skew readouts early).
# Waits until C8E's coordinator and the cb58b CPU builds are gone, then ONE stage58 hold (lean gates: XN1_LEAN=1 default):
#   fab2 (F00+F33, once) + lane "/k/TP8L/np8/hc48_keys.sh mono HC4TR trhc48off:trace trhc48:trace" (keys 2208bd8b7253, caches
#   built in P0, GATE hc48 PASS), lmsysorg 12-15. Then the dumps -> ~/np8tr_<xid>/<arm>/{n0,n1} (n0 = node-a0, n1 = node-a1) +
#   TRACE_SANITY v1 (xcdfix 96a255875ed7, --npes 8) per arm, and NP8TR lines.
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H05=${NODE_A0_SSH}; H08=${NODE_A1_SSH}
say() { echo "[hc4tr58 $(date -u +%T)] $*"; }
[ "$(md5sum < bundle/x/forge/TP8L/np8/hc48_keys.sh | cut -c1-12)" = 2208bd8b7253 ] && grep -q "^GATE hc48 PASS" q58_gates.txt || { say "STOP: hc48 pin / gate"; exit 3; }
for i in $(seq 1 120); do pgrep -f "xlock_a0.sh" > /dev/null || pgrep -f "bash .cb58brun.sh" > /dev/null || break; sleep 10; done
pgrep -f "xlock_a0.sh" > /dev/null || pgrep -f "bash .cb58brun.sh" > /dev/null && { say "STOP: C8E or cb58b still running after 20 min"; exit 3; }
st() { timeout 60 ssh $SSHO $1 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_"'; }
a=$(st $H05); b=$(st $H08); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] || { say "STOP: our containers still up (05=$a 08=$b)"; exit 3; }
L="/k/TP8L/np8/hc48_keys.sh mono HC4TR trhc48off:trace trhc48:trace"
say "HC4TR hold: fab2 + lane '$L' (lean gates)"
B11_LANE="$L" B11_LANE_T=1500 B11_ORDER=steps B11_STEPS="fab2 lane" B11_TAG=HC4TR bash stage58.sh > hc4tr58hold.log 2>&1; r=$?
say "HC4TR hold rc=$r: $(grep -E 'END run|EXIT' hc4tr58hold.log | tail -1 | cut -c1-200)"
LD=$(grep -oE 'logs /[^ ]+' hc4tr58hold.log | tail -1 | cut -c6-); x=$(basename "${LD:-x}" | sed 's/^xlock_//')
[ -n "$LD" ] && grep -rhE "RESULT|digests_equal|routing differs|Traceback|NaN|FAIL|LDO|us_per_layer|TRX" "$LD"/step* 2>/dev/null | cut -c1-300 | awk '!s[$0]++' > hc4tr58_results.txt
for a in trhc48off trhc48; do
  for n in 0 1; do h=$H05; [ $n = 1 ] && h=$H08; dst=$HOME/np8tr_$x/$a/n$n; mkdir -p "$dst"
    timeout 1200 scp $SSHO -q -r "$h:tp4mono/tp8s/b11/h3/out/lr8tr/$x/HC4TR_*_${a}/n$n/*" "$dst/" 2>&1 | tail -1
    timeout 300 scp $SSHO -q "$h:tp4mono/tp8s/b11/h3/logs/ranks/$x.HC4TR_*_${a}_trace_r*.log" "$dst/" 2>&1 | tail -1; done
  san=$(cd ${WS}/tp4mono/campaign/lanes/TP8X/kit_r1 && for n in 0 1; do timeout 600 ${HOME}/.venvs/tcpu312/bin/python3 xcdfix.py --sanity --npes 8 $HOME/np8tr_$x/$a/n$n 2>&1 | tail -2 | tr '\n' ' '; done)
  echo "NP8TR $x $a $HOME/np8tr_$x/$a n0 $(ls $HOME/np8tr_$x/$a/n0 2>/dev/null | wc -l) files $(du -sh $HOME/np8tr_$x/$a/n0 2>/dev/null | cut -f1) n1 $(ls $HOME/np8tr_$x/$a/n1 2>/dev/null | wc -l) files $(du -sh $HOME/np8tr_$x/$a/n1 2>/dev/null | cut -f1) | SANITY $san" | tee -a hc4tr58_results.txt
done
say "HC4TR58 DONE"
