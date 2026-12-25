#!/bin/bash
# chain11d.sh (TP8S 09:4xZ). Launch ONLY as a frozen copy (cp chain11d.sh .c11drun.sh && nohup setsid bash .c11drun.sh).
# Continuation of chain11c (stopped by TP8S in its compile wait at 09:40:58; cb11 gap fk3a fk3b + fk3d_side's fk3d were
# already running). main 09:4xZ after the node-b0 0004 CE burst (09:36:28-09:38:46, 4 CEs, known signature): the gap hold
# EXCLUDES node-b0 GPU3; xlock needs the same GPU count a node -> stage_gap.sh with node-b0:0-2 + node-b1:0-2 (gap1.sh
# 6a65845eb58e accepts 3 GPUs; pushed here, after the compiles). Readout = per-node medians over the GPUs that ran.
#   compile wait -> gates -> c11_gates.txt -> push forge/TP8X/gap -> gap hold (no fabric) -> CHAIN11B DONE
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
say() { echo "[chain11b $(date -u +%T)] $*"; }
m12() { md5sum < "$1" | cut -c1-12; }
[ "$(m12 stage_gap.sh)" = bb2faa475834 ] && [ "$(m12 bundle/x/forge/TP8X/gap/gap1.sh)" = 6a65845eb58e ] || { say "STOP: stage_gap/gap1 md5"; exit 3; }
pws() { for h in $H11 $H12; do timeout 60 scp $SSHO -q pwrsamp.sh "$h:tp4mono/tp8s/pwrsamp.sh" &&
  timeout 30 ssh $SSHO $h "nohup setsid bash ~/tp4mono/tp8s/pwrsamp.sh $1 $2 > /dev/null 2>&1 < /dev/null & echo started \$!" | sed "s/^/  [pwr ${h#*pod-} $1] /"; done; }
pwe() { for h in $H11 $H12; do timeout 30 ssh $SSHO $h "touch ~/tp4mono/tp8s/pwr/$1.stop"; done; sleep 4; mkdir -p "$2"; for h in $H11 $H12; do timeout 60 scp $SSHO -q "$h:tp4mono/tp8s/pwr/pwr_$1_*.log" "$2/"; done; }
TG=$(date -u +%s); sleep 20
st() { timeout 60 ssh $SSHO $1 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_"'; }
a=1; b=1; for i in $(seq 1 50); do a=$(st $H11); b=$(st $H12); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 30; done
say "compiles ended ($(( $(date -u +%s) - TG )) s): running 11=$a 12=$b"
[ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] || { say "STOP: compile containers still running after 25 min (no hold may start)"; exit 3; }
for h in 11 12; do HH=$H11; [ $h = 12 ] && HH=$H12
  timeout 90 ssh $SSHO $HH 'for b in gap fk3a fk3b; do f=$(ls -t ~/tp4mono/tp8s/wcl/${b}_*/${b}_*.out 2>/dev/null | head -1); [ -n "$f" ] && sed "s/^/$b| /" $f; done' > c11bcc_$h.out; done
grep -hE "^[a-z0-9]+\| (KC .*(COMPILED|DIG)|WARM_FAIL|KEYS_REFUSED|ISA .*|GATE .*|.*Error.*|RC=)" c11bcc_11.out | cut -c1-200 | sed 's/^/  [11] /'
GT=.c11_gates_b.tmp; grep -vE "^GATE (fk3|fk3j1|gap) " c11_gates.txt > $GT
digs() { grep -hE "^($2)\| KC .* DIG " c11bcc_$1.out | sed -E 's/^[a-z0-9]+\| KC [0-9:]+ DIG //' | sort -u; }
fam() {  # fam <gate> <batch re> <n batches> <min digests> [info]: info = digest 11 == 12 is reported, not gated
  local ok=1 why="" h d11 d12 dn
  for h in 11 12; do [ "$(grep -cE "^($2)\| RC=0" c11bcc_$h.out)" = "$3" ] || { ok=0; why="$why RC!=0@$h"; }; done
  for h in 11 12; do grep -qE "^($2)\| ISA .* vspill [1-9]" c11bcc_$h.out && { ok=0; why="$why SPILL@$h"; }; done
  d11=$(digs 11 "$2"); d12=$(digs 12 "$2"); dn="digests 11 == 12"
  [ "$(echo "$d11" | grep -c .)" -ge "$4" ] || { ok=0; why="$why DIG<$4"; }
  if [ "$d11" != "$d12" ]; then dn="digests 11 != 12"; diff <(echo "$d11") <(echo "$d12") | head -6 | sed 's/^/  /'
    [ "${5:-}" = info ] || { ok=0; why="$why DIG(11!=12)"; }; fi
  if [ $ok = 1 ]; then echo "GATE $1 PASS $3 batches RC=0 x2, 0 spill, $(echo "$d11" | grep -c .) digests, $dn (c11b)" >> $GT; else echo "GATE $1 FAIL$why (c11b)" >> $GT; fi
  say "$(tail -1 $GT)"
}
fam fk3 "fk3a|fk3b" 2 6
echo "GATE fk3j1 SKIP (c11c: main 09:2xZ no gb8sm in Q3; J1' gb8sm2 -> Q9 unless FK3 clears it)" >> $GT
fam gap "gap" 1 1 info
mv $GT c11_gates.txt; say "c11_gates.txt: $(tr '\n' ';' < c11_gates.txt | cut -c1-400)"
grep -hE "^(fk3a|fk3b|fk3c)\| ISA (b8sm|b8smk|trb8m|trb8mk|gb8sm|trgb8m) md5 .*muse_spark_layer" c11bcc_11.out | cut -c1-140 | sed 's/^/[11] /' > fk3_isa_pod.txt
grep -hE "^(fk3a|fk3b|fk3c)\| ISA (b8sm|b8smk|trb8m|trb8mk|gb8sm|trgb8m) md5 .*muse_spark_layer" c11bcc_12.out | cut -c1-140 | sed 's/^/[12] /' >> fk3_isa_pod.txt
# 3 gap hold
if grep -q "^GATE gap PASS" c11_gates.txt; then
  say "gap hold: node-b0 GPUs 0-2 + node-b1 GPUs 0-2 (node-b0 GPU3 excluded, main 09:4xZ CE burst)"
  TAG=gap_$(date -u +%H%M%S); pws $TAG 900
  bash push11.sh forge/TP8X/gap > push_gap3.out 2>&1; pr=$?; say "PUSH gap1 (3-GPU) rc=$pr: $(tail -1 push_gap3.out | cut -c1-120)"
  if [ $pr = 0 ]; then B11_N11=node-b0:0-2 B11_N12=node-b1:0-2 B11_STEPS="gap" B11_TAG=GAP bash stage_gap.sh > gaphold.log 2>&1; r=$?; else r=7; fi
  say "gap hold rc=$r: $(grep -E 'END run|EXIT|refus' gaphold.log | tail -1 | cut -c1-200)"
  LD=$(grep -oE 'logs /[^ ]+' gaphold.log | tail -1 | cut -c6-); hid=$(basename "${LD:-x}" | sed 's/^xlock_//')
  pwe $TAG gapout/$hid
  [ -n "$LD" ] && grep -rhE "GPU[0-9] (PASS|FAIL)|us_per_layer_call|GAPNODE|GAPSTAT|gapstat|merged|K1|rocprofv3|RESULT|CTLGAP|CTLNODE|refus|KEYS_REFUSED" $LD 2>/dev/null | cut -c1-300 > gap_results.txt
  for n in 11 12; do HH=$H11; [ $n = 12 ] && HH=$H12; timeout 300 scp $SSHO -q -r "$HH:tp4mono/tp8s/b11/h3/logs/gap1" gapout/$hid/pod-${n}_gap1 2>&1 | tail -1; done
  say "gap results: $(grep -cE 'GAPNODE' gap_results.txt) GAPNODE, $(grep -c CTLNODE gap_results.txt) CTLNODE (gap_results.txt, gapout/$hid)"
  grep -E "GAPNODE|CTLNODE|GPU[0-9] (PASS|FAIL)" gap_results.txt | head -16 | sed 's/^/  /'
else say "gap hold skipped: GATE gap not PASS"; fi
say "CHAIN11B DONE"
