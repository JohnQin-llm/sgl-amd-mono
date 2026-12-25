#!/bin/bash
# chain11c.sh (TP8S 09:3xZ). Launch ONLY as a frozen copy: cp chain11c.sh .c11crun.sh && nohup setsid bash .c11crun.sh
# Continuation of chain11b v2 (its frozen copy stopped by TP8S at 09:29Z while it waited on the C8B hold; the C8B hold
# (fab GPU0 PASS, c8s1d PASS) ends after c8r1 via a manual stop-file line: reviewer S4 / main 09:2xZ, train1's Triton cache
# is cold, so c8r2 could blow cyc8's P50 wall cap (~251 s) and lose P90 + c8r3/c8r4; warm it with c8s4 (smoke train1 all)).
#   a wait for the C8B hold END; collect c8r1 (base_1) lines + pwr logs
#   b lane gate (>= 120 s all-ones), archive the stop file, C8C hold: c8s4 c8r2 c8r3 c8r4 (XL_STOPFILE set)
#   c CPU compile: cb11 gap fk3a fk3b (NO fk3c: main 09:2xZ, gb8sm is known slower; J1' -> Q9 unless FK3 clears it before Q3)
#      gates -> c11_gates.txt; fk3j1 = SKIP line
#   d gap hold (no fabric); CHAIN11B DONE (chain12 = Q3 starts on it; the marker name is kept)
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
say() { echo "[chain11b $(date -u +%T)] $*"; }
m12() { md5sum < "$1" | cut -c1-12; }
[ "$(m12 stage_b11.sh)" = 0568f9c8a811 ] || { say "STOP: stage_b11.sh is $(m12 stage_b11.sh)"; exit 3; }
# a
for i in $(seq 1 120); do grep -q "END run" c8hold2.log && ! pgrep -f "xlock_a0.sh" > /dev/null && break; sleep 10; done
grep -q "END run" c8hold2.log && ! pgrep -f "xlock_a0.sh" > /dev/null || { say "STOP: C8B hold has no END after 20 min"; exit 3; }
say "C8B hold: $(grep -E 'END run' c8hold2.log | tail -1 | cut -c1-220)"
grep -E "go step|done on all" c8hold2.log | sed -E 's/: \[.*//; s/(T=[0-9]+s\)).*/\1/' | cut -c1-120 | sed 's/^/  /'
LD=$(grep -oE 'logs /[^ ]+' c8hold2.log | tail -1 | cut -c6-); hid=$(basename "${LD:-x}" | sed 's/^xlock_//')
mkdir -p c8out/$hid; for h in $H11 $H12; do timeout 30 ssh $SSHO $h "touch ~/tp4mono/tp8s/pwr/c8b_092128.stop"; done; sleep 4
for h in $H11 $H12; do timeout 60 scp $SSHO -q "$h:tp4mono/tp8s/pwr/pwr_c8b_092128_*.log" c8out/$hid/; done
C8RE="FSMOKE|fsmoke .*(PASS|FAIL|ok)|RESULT fsmoke|POINT|MATCH|SEGT|RESULT cyc8|DIGEST_|EAGER_REPLAY|RCCL_XNODE|CACHE CHANGED|CYC8NP8 .*(ok|FAIL)"
{ echo "## C8B $hid (fab GPU0, c8s1d, c8r1)"; [ -n "$LD" ] && grep -rhE "$C8RE" $LD 2>/dev/null | cut -c1-400; } > c8_results.txt
grep -E "POINT|MATCH|RESULT cyc8|DIGEST_" c8_results.txt | head -20 | sed 's/^/  /'
pws() { for h in $H11 $H12; do timeout 60 scp $SSHO -q pwrsamp.sh "$h:tp4mono/tp8s/pwrsamp.sh" &&
  timeout 30 ssh $SSHO $h "nohup setsid bash ~/tp4mono/tp8s/pwrsamp.sh $1 $2 > /dev/null 2>&1 < /dev/null & echo started \$!" | sed "s/^/  [pwr ${h#*pod-} $1] /"; done; }
pwe() { for h in $H11 $H12; do timeout 30 ssh $SSHO $h "touch ~/tp4mono/tp8s/pwr/$1.stop"; done; sleep 4; mkdir -p "$2"; for h in $H11 $H12; do timeout 60 scp $SSHO -q "$h:tp4mono/tp8s/pwr/pwr_$1_*.log" "$2/"; done; }
# 4 lane gate: soak11 samples of BOTH nodes all-ones for >= 120 s, newest sample < 40 s old
SOAK=$(ls -t soak_*.log | head -1)
lanes_ok() { python3 - "$SOAK" <<'EOF'
import sys, time, datetime as dt
now = dt.datetime.now(dt.timezone.utc); day = now.date()
last = {}; bad = {}
for l in open(sys.argv[1], errors="replace"):
    p = l.split()
    if len(p) < 4 or p[0] != "SOAK" or p[1] not in ("node-b0", "node-b1"): continue
    try: t = dt.datetime.combine(day, dt.time.fromisoformat(p[2]), dt.timezone.utc)
    except ValueError: continue
    last[p[1]] = t
    if p[3] != "OK": bad[p[1]] = t
ok = True; out = []
for h in ("node-b0", "node-b1"):
    if h not in last: ok = False; out.append(f"{h}:nosample"); continue
    age = (now - last[h]).total_seconds(); clean = (now - bad[h]).total_seconds() if h in bad else 1e9
    out.append(f"{h}:age{age:.0f}s,clean{min(clean, 99999):.0f}s")
    if age > 40 or clean < 120: ok = False
print(("LANES_OK " if ok else "LANES_WAIT ") + " ".join(out)); sys.exit(0 if ok else 1)
EOF
}
L=""; for i in $(seq 1 180); do L=$(lanes_ok); r=$?; [ $r = 0 ] && break; [ $((i % 8)) = 1 ] && say "$L"; sleep 15; done
say "$L"
C8GO=1; case $L in LANES_OK*) ;; *) C8GO=0; say "lanes not all-ones for 120 s within 45 min: cyc8 rerun NOT started (gap compile + gap hold go on)";; esac
# b C8C hold: warm train1 (c8s4 smoke train1 all), then the rest of the ABBA (c8r1 base_1 is on the nodes in h3/out/cyc8)
if [ $C8GO = 1 ]; then
  SF=$(cat .cur_stopf); if [ -s "$SF" ]; then mv "$SF" "${SF%.txt}_arch_$(date -u +%H%M%S).txt"; say "stop file archived (lanes OK >= 120 s)"; fi
  TAG=c8c_$(date -u +%H%M%S); pws $TAG 2700
  XL_STOPFILE=$SF IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 B11_STEPS="c8s4 c8r2 c8r3 c8r4" B11_TAG=C8C bash stage_b11.sh > c8hold3.log 2>&1; r=$?
  say "C8C hold rc=$r: $(grep -E 'END run|EXIT|refus' c8hold3.log | tail -1 | cut -c1-200)"
  grep -E "go step|done on all|LANE SAMPLER" c8hold3.log | sed -E 's/: \[.*//; s/(T=[0-9]+s\)).*/\1/' | cut -c1-140 | sed 's/^/  /'
  LD=$(grep -oE 'logs /[^ ]+' c8hold3.log | tail -1 | cut -c6-); hid=$(basename "${LD:-x}" | sed 's/^xlock_//')
  pwe $TAG c8out/$hid
  { echo "## C8C $hid (c8s4, c8r2, c8r3, c8r4)"; [ -n "$LD" ] && grep -rhE "$C8RE" $LD 2>/dev/null | cut -c1-400; } >> c8_results.txt
  timeout 120 scp $SSHO -q "$H11:tp4mono/tp8s/b11/h3/out/cyc8/*.json" c8out/$hid/ 2>&1 | tail -1
  grep -E "POINT|MATCH|RESULT cyc8|DIGEST_" c8_results.txt | tail -24 | sed 's/^/  /'; say "cyc8 json: $(ls c8out/$hid | tr '\n' ' ')"
else say "C8C skipped: lanes not clean"; fi
# 2 CPU gap 2
for h in 11 12; do bash cb11.sh pod-$h gap fk3a fk3b > cb11_c11b_$h.out 2>&1; say "cb11 pod-$h rc=$?: $(tail -2 cb11_c11b_$h.out | tr '\n' ' ' | cut -c1-200)"; done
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
  TAG=gap_$(date -u +%H%M%S); pws $TAG 900
  B11_STEPS="gap" B11_TAG=GAP bash stage_b11.sh > gaphold.log 2>&1; r=$?
  say "gap hold rc=$r: $(grep -E 'END run|EXIT|refus' gaphold.log | tail -1 | cut -c1-200)"
  LD=$(grep -oE 'logs /[^ ]+' gaphold.log | tail -1 | cut -c6-); hid=$(basename "${LD:-x}" | sed 's/^xlock_//')
  pwe $TAG gapout/$hid
  [ -n "$LD" ] && grep -rhE "GPU[0-9] (PASS|FAIL)|us_per_layer_call|GAPNODE|GAPSTAT|gapstat|merged|K1|rocprofv3|RESULT|CTLGAP|CTLNODE|refus|KEYS_REFUSED" $LD 2>/dev/null | cut -c1-300 > gap_results.txt
  for n in 11 12; do HH=$H11; [ $n = 12 ] && HH=$H12; timeout 300 scp $SSHO -q -r "$HH:tp4mono/tp8s/b11/h3/logs/gap1" gapout/$hid/pod-${n}_gap1 2>&1 | tail -1; done
  say "gap results: $(grep -cE 'GAPNODE' gap_results.txt) GAPNODE, $(grep -c CTLNODE gap_results.txt) CTLNODE (gap_results.txt, gapout/$hid)"
  grep -E "GAPNODE|CTLNODE|GPU[0-9] (PASS|FAIL)" gap_results.txt | head -16 | sed 's/^/  /'
else say "gap hold skipped: GATE gap not PASS"; fi
say "CHAIN11B DONE"
