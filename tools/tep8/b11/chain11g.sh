#!/bin/bash
# chain11g.sh (TP8S 10:0xZ). Launch ONLY as a frozen copy (cp chain11g.sh .c11grun.sh && nohup setsid bash .c11grun.sh).
# Fabric-down single-node work (main 10:0xZ: fabric-down time = single-GPU work), after chain11f (fair) ends:
#  1. push forge/FK12/s1_kit (s1_kit.tgz d88015e3dee5, MANIFEST ok) + forge/tp8s (ctlgap CTLGAP_MODE)
#  2. stage_s1k.sh: FK12 E-S1 1-GPU screen, node-b1 GPU0, served 12-15 image -> s1_results.txt
#  3. ONLY if the soak still shows a LANEDROP on either node (fabric down): gap hold retry in PLAIN mode (GAPP), 3+3 GPUs,
#     lane/CE-quiet WARN (main 09:5xZ, this probe only), B11_GAPMODE=plain: rocprofv3 1.4.1 aborts under torch 2.12
#     (LLVM 'spirv-expand-step' registered twice; both images; GAPW 09:59Z). Readout: us_per_layer_call per GPU + ctlgap
#     event us per tiny kernel, per node. Fabric up -> gap deferred (cross-node holds first).
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
say() { echo "[chain11g $(date -u +%T)] $*"; }
m12() { md5sum < "$1" | cut -c1-12; }
[ "$(m12 stage_s1k.sh)" = 7fb251989d45 ] && [ "$(m12 stage_gap.sh)" = 30b5f78ae19a ] && [ "$(m12 bundle/x/forge/tp8s/ctlgap.sh)" = 906cac5a11c5 ] && [ "$(m12 bundle/x/forge/TP8X/gap/gap1.sh)" = 0f4a1c46b3d3 ] || { say "STOP: md5"; exit 3; }
(cd bundle/x/forge/FK12/s1_kit/s1 && md5sum -c MANIFEST.md5 --quiet) || { say "STOP: s1 kit MANIFEST"; exit 3; }
for i in $(seq 1 90); do grep -q "CHAIN11F DONE" chain11b.out && break; pgrep -f "bash .c11frun.sh" > /dev/null || break; sleep 10; done
grep -q "CHAIN11F DONE" chain11b.out || { say "STOP: chain11f did not finish"; exit 3; }
bash push11.sh forge/FK12/s1_kit forge/tp8s > push_s1.out 2>&1; pr=$?; say "PUSH s1_kit + tp8s rc=$pr: $(tail -1 push_s1.out | cut -c1-120)"
[ $pr = 0 ] || { say "STOP: push failed"; exit 3; }
bash stage_s1k.sh > s1hold.log 2>&1; r=$?
say "s1 hold rc=$r: $(grep -E 'END run|EXIT|refus' s1hold.log | tail -1 | cut -c1-200)"
LD=$(grep -oE 'logs /[^ ]+' s1hold.log | tail -1 | cut -c6-)
[ -n "$LD" ] && grep -rhE "S1_|1G s1|s1 rc|MANIFEST mismatch|Traceback" "$LD" 2>/dev/null | grep -vE "S1 (OK|MISS) node-x|^\s+\[" | cut -c1-400 | awk '!s[$0]++' > s1_results.txt
sed 's/^/  /' s1_results.txt | head -24
SF=$(cat .cur_stopf 2>/dev/null); SK=$(ls -t soak_*.log | head -1)
down=$(grep -E "^SOAK node-b[12] " "$SK" | tail -2 | grep -c LANEDROP)
if [ "$down" -ge 1 ]; then
  say "fabric still down ($(grep -E '^SOAK pod' "$SK" | tail -1 | cut -c1-60)): gap hold PLAIN (GAPP) node-b0:0-2 + node-b1:0-2, lane/CE-quiet WARN"
  XN1_FABRIC_INFO=1 XN1_CEQ_WARN=1 B11_GAPMODE=plain B11_N11=node-b0:0-2 B11_N12=node-b1:0-2 B11_STEPS="gap" B11_TAG=GAPP bash stage_gap.sh > gaphold3.log 2>&1; r=$?
  say "gap hold rc=$r: $(grep -E 'END run|EXIT|refus' gaphold3.log | tail -1 | cut -c1-200)"
  LD=$(grep -oE 'logs /[^ ]+' gaphold3.log | tail -1 | cut -c6-)
  [ -n "$LD" ] && grep -rhE "^GAP |GPU[0-9] (PASS|FAIL)|us_per_layer_call|CTLGPU|CTLGAP (replays|FAIL|END)|refus|KEYS_REFUSED|Traceback|CommandLine" $LD/step1_* 2>/dev/null | cut -c1-300 > gap_results3.txt
  sed 's/^/  /' gap_results3.txt | head -30
else say "fabric up at $(date -u +%T): gap hold deferred (cross-node holds first)"; fi
say "CHAIN11G DONE"
