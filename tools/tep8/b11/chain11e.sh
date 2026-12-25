#!/bin/bash
# chain11e.sh (TP8S 09:5xZ). Launch ONLY as a frozen copy (cp chain11e.sh .c11erun.sh && nohup setsid bash .c11erun.sh).
# Gap hold retry. GAP_094359 aborted at the S1 presub precheck: only [V] missed (lane bitmaps 0 on all 8 stations since
# the 09:36:45 LANEDROP). main 09:5xZ: the gap probe uses no fabric (npes 1, gloo 127.0.0.1) -> run it with only the
# per-GPU health checks fatal (UE/fault/CESTOP/ii/ii-delta, foreign KFD process, gpulock); lane + CE-quiet items WARN for
# THIS hold only: XN1_FABRIC_INFO=1 (V/i/F-link/F-diff = info) + XN1_CEQ_WARN=1 (iii-aca ACAOVER = WARN). No XL_STOPFILE.
# node-b0 GPU3 stays excluded (main 09:4xZ) -> node-b0:0-2 + node-b1:0-2. gap1.sh 0f4a1c46b3d3 = 6a65845eb58e + loops over
# "${!GL[@]}" (6a65 looped 0..3: set -u abort on GL[3] with 3 GPUs).
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
say() { echo "[chain11b $(date -u +%T)] $*"; }
m12() { md5sum < "$1" | cut -c1-12; }
pws() { for h in $H11 $H12; do timeout 60 scp $SSHO -q pwrsamp.sh "$h:tp4mono/tp8s/pwrsamp.sh" &&
  timeout 30 ssh $SSHO $h "nohup setsid bash ~/tp4mono/tp8s/pwrsamp.sh $1 $2 > /dev/null 2>&1 < /dev/null & echo started \$!" | sed "s/^/  [pwr ${h#*pod-} $1] /"; done; }
[ "$(m12 stage_gap.sh)" = bb2faa475834 ] && [ "$(m12 bundle/x/forge/TP8X/gap/gap1.sh)" = 0f4a1c46b3d3 ] || { say "STOP: stage_gap/gap1 md5"; exit 3; }
[ "$(m12 ../a0/xl/xnode_precheck.sh)" = 7b4db4badc6b ] && [ "$(m12 ../a0/xl/xlock_a0.sh)" = 4fb58c351b2f ] || { say "STOP: precheck/xlock md5"; exit 3; }
grep -q "^GATE gap PASS" c11_gates.txt || { say "STOP: GATE gap not PASS"; exit 3; }
bash push11.sh forge/TP8X/gap > push_gap4.out 2>&1; pr=$?; say "PUSH gap1 0f4a1c46b3d3 rc=$pr: $(tail -1 push_gap4.out | cut -c1-120)"
[ $pr = 0 ] || { say "STOP: push failed"; exit 3; }
say "gap hold (retry, lane/CE-quiet WARN): node-b0 GPUs 0-2 + node-b1 GPUs 0-2"
TAG=gapw_$(date -u +%H%M%S); pws $TAG 900
XN1_FABRIC_INFO=1 XN1_CEQ_WARN=1 B11_N11=node-b0:0-2 B11_N12=node-b1:0-2 B11_STEPS="gap" B11_TAG=GAPW bash stage_gap.sh > gaphold2.log 2>&1; r=$?
say "gap hold rc=$r: $(grep -E 'END run|EXIT|refus' gaphold2.log | tail -1 | cut -c1-200)"
LD=$(grep -oE 'logs /[^ ]+' gaphold2.log | tail -1 | cut -c6-); hid=$(basename "${LD:-x}" | sed 's/^xlock_//')
pwe $TAG gapout/$hid
[ -n "$LD" ] && grep -rhE "GPU[0-9] (PASS|FAIL)|us_per_layer_call|GAPNODE|GAPSTAT|gapstat|merged|K1|rocprofv3|RESULT|CTLGAP|CTLNODE|refus|KEYS_REFUSED|WARN \[|info \[(V|i|F-link|F-diff)\]" $LD 2>/dev/null | cut -c1-300 > gap_results2.txt
for n in 11 12; do HH=$H11; [ $n = 12 ] && HH=$H12; timeout 300 scp $SSHO -q -r "$HH:tp4mono/tp8s/b11/h3/logs/gap1" gapout/$hid/pod-${n}_gap1 2>&1 | tail -1; done
say "gap results: $(grep -cE 'GAPNODE' gap_results2.txt) GAPNODE, $(grep -c CTLNODE gap_results2.txt) CTLNODE (gap_results2.txt, gapout/$hid)"
grep -E "GAPNODE|CTLNODE|GPU[0-9] (PASS|FAIL)" gap_results2.txt | head -16 | sed 's/^/  /'
say "CHAIN11E DONE"
