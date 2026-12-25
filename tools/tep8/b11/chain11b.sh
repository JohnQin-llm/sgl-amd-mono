#!/bin/bash
# chain11b.sh v2 (TP8S 09:2xZ). Launch ONLY as a frozen copy: cp chain11b.sh .c11brun.sh && nohup setsid bash .c11brun.sh
# (reviewer M3: a running bash reads its file incrementally). chain11 is DONE (cyc8 c8s1 ABORT on the cyc8_draft `if errs:` bug).
#   1 install + ONE push: FK3 np8 tpnpf.py / fkp.py (buddy imports), TP8S ctlgap.{sh,py} + ctlgapstat.py, lr8.sh 946441de1d77
#     (rowsplit Traceback -> ROWSPLIT_PYERR, reviewer S2), TP8K2 cyc8 fix trio (cyc8.py 23ea8f4bfa69 per-rank digests,
#     cyc8_draft.py 6c1932ee768e any(errs), arms.env c3eea6a79483 pinning both)
#   ORDER (09:2xZ, lanes all-ones since 09:12Z): 1 push -> 4 lane gate -> 5 cyc8 rerun (fabric work while lanes are good) ->
#   2 CPU compile -> 3 gap hold (needs no fabric). Sections keep their numbers.
#   2 CPU gap 2 (both hosts): cb11 gap fk3a fk3b fk3c; gates -> c11_gates.txt (temp+mv). gap gate = RC=0 x2 + 0 spill; digest
#     11 == 12 is recorded as INFO only (per-host codegen differs on 11/12, main 09:1xZ host-diff; the probe still runs)
#   3 gap hold (12-21, ONE step, 4 GPUs a node, npes 1 a GPU, NO cross-node traffic; main 09:2xZ: allowed while lanes flap)
#   4 lane gate (main 09:0xZ recover-and-retry): both nodes all-ones in soak11 for >= 120 s (wait <= 45 min), then
#   5 cyc8 rerun hold (B image 12-15): fab 1+1 on GPU0 <-> GPU0 (station 0001, first affected 09:05:56Z) -> c8s1d (draft +
#     edges smoke) -> c8r1..c8r4 calibration ABBA (base_1 | train1_1 base_1 warn | train1_2 train1_1 | base_2 base_1)
#   CHAIN11B DONE (chain12 = Q3 starts on it)
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
B=$D/bundle/x; N=$D/stage_next/fk3; CB=$D/stage_next/c11b/forge/tp8s; C8S=$D/stage_next/cyc8
say() { echo "[chain11b $(date -u +%T)] $*"; }
m12() { md5sum < "$1" | cut -c1-12; }
grep -q "CHAIN11 DONE" chain11.out || { say "STOP: chain11 has no DONE line"; exit 3; }
pgrep -f "xlock_a0.sh" > /dev/null && { say "STOP: a local xlock coordinator still runs"; exit 3; }
ck() { [ "$(m12 "$1")" = "$2" ] || { say "STOP: $1 is $(m12 "$1"), want $2"; exit 3; }; }
ck $N/tpnpf.py afc3c83cfe06; ck $N/fkp.py abd97ab5d106; ck $CB/ctlgap.py 680e8472d73a; ck $CB/ctlgap.sh aef00e0e4701; ck $CB/ctlgapstat.py 69ed283c5ed0
ck $C8S/tp8s/h3/work/cyc8/cyc8.py 23ea8f4bfa69; ck $C8S/tp8s/h3/work/cyc8/mods/cyc8_draft.py 6c1932ee768e; ck $C8S/forge/tp8k/cyc8/arms.env c3eea6a79483
ck $B/forge/tp8s/lr8.sh 946441de1d77; ck stage_b11.sh 0568f9c8a811
inst() { cp "$1" "$2.c11btmp" && { [ -e "$2" ] && chmod --reference="$2" "$2.c11btmp" || chmod 644 "$2.c11btmp"; } && mv "$2.c11btmp" "$2"; }
inst $N/tpnpf.py $B/forge/FK3/np8/tpnpf.py; inst $N/fkp.py $B/forge/FK3/np8/fkp.py
for f in ctlgap.py ctlgap.sh ctlgapstat.py; do inst $CB/$f $B/forge/tp8s/$f; done; chmod 755 $B/forge/tp8s/ctlgap.sh
inst $C8S/tp8s/h3/work/cyc8/cyc8.py $B/tp8s/h3/work/cyc8/cyc8.py
inst $C8S/tp8s/h3/work/cyc8/mods/cyc8_draft.py $B/tp8s/h3/work/cyc8/mods/cyc8_draft.py
inst $C8S/forge/tp8k/cyc8/arms.env $B/forge/tp8k/cyc8/arms.env
say "installed: cyc8.py $(m12 $B/tp8s/h3/work/cyc8/cyc8.py) cyc8_draft.py $(m12 $B/tp8s/h3/work/cyc8/mods/cyc8_draft.py) arms.env $(m12 $B/forge/tp8k/cyc8/arms.env)"
bash push11.sh forge/FK3/np8 forge/tp8s forge/tp8k/cyc8 tp8s/h3/work/cyc8 > push_c11c.out 2>&1; r=$?
say "PUSH c rc=$r: $(tail -1 push_c11c.out | cut -c1-160)"; [ $r = 0 ] || { say "STOP: push c (push_c11c.out)"; exit 3; }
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
# 5 cyc8 rerun: fab 1+1 GPU0 first (any fab failure aborts the hold before cyc8), then draft+edges smoke and the ABBA
if [ $C8GO = 1 ] && grep -q "^GATE c8 PASS" c11_gates.txt; then
  SF=$(cat .cur_stopf); if [ -s "$SF" ]; then mv "$SF" "${SF%.txt}_arch_$(date -u +%H%M%S).txt"; say "lane events archived (lanes OK >= 120 s)"; fi
  TAG=c8b_$(date -u +%H%M%S); pws $TAG 2700
  XL_STOPFILE=$SF IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 B11_FABG=0 B11_STEPS="fab c8s1d c8r1 c8r2 c8r3 c8r4" B11_TAG=C8B bash stage_b11.sh > c8hold2.log 2>&1; r=$?
  say "cyc8 rerun hold rc=$r: $(grep -E 'END run|EXIT|refus' c8hold2.log | tail -1 | cut -c1-200)"
  grep -E "go step|done on all" c8hold2.log | sed -E 's/: \[.*//' | cut -c1-120 | sed 's/^/  /'
  LD=$(grep -oE 'logs /[^ ]+' c8hold2.log | tail -1 | cut -c6-); hid=$(basename "${LD:-x}" | sed 's/^xlock_//')
  pwe $TAG c8out/$hid
  [ -n "$LD" ] && grep -rhE "FSMOKE|fsmoke .*(PASS|FAIL|ok)|RESULT fsmoke|POINT|MATCH|SEGT|RESULT cyc8|DIGEST_|EAGER_REPLAY|RCCL_XNODE|CACHE CHANGED|CYC8NP8 .*(ok|FAIL)" $LD 2>/dev/null | cut -c1-400 > c8_results.txt
  mkdir -p c8out/$hid; timeout 120 scp $SSHO -q "$H11:tp4mono/tp8s/b11/h3/out/cyc8/*.json" c8out/$hid/ 2>&1 | tail -1
  grep -E "POINT|MATCH|RESULT cyc8|DIGEST_" c8_results.txt | head -30 | sed 's/^/  /'; say "cyc8 json: $(ls c8out/$hid | tr '\n' ' ')"
else say "cyc8 rerun skipped (C8GO=$C8GO, $(grep "^GATE c8 " c11_gates.txt | cut -c1-40))"; fi
# 2 CPU gap 2
for h in 11 12; do bash cb11.sh pod-$h gap fk3a fk3b fk3c > cb11_c11b_$h.out 2>&1; say "cb11 pod-$h rc=$?: $(tail -2 cb11_c11b_$h.out | tr '\n' ' ' | cut -c1-200)"; done
TG=$(date -u +%s); sleep 20
st() { timeout 60 ssh $SSHO $1 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_"'; }
a=1; b=1; for i in $(seq 1 50); do a=$(st $H11); b=$(st $H12); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 30; done
say "compiles ended ($(( $(date -u +%s) - TG )) s): running 11=$a 12=$b"
[ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] || { say "STOP: compile containers still running after 25 min (no hold may start)"; exit 3; }
for h in 11 12; do HH=$H11; [ $h = 12 ] && HH=$H12
  timeout 90 ssh $SSHO $HH 'for b in gap fk3a fk3b fk3c; do f=$(ls -t ~/tp4mono/tp8s/wcl/${b}_*/${b}_*.out 2>/dev/null | head -1); [ -n "$f" ] && sed "s/^/$b| /" $f; done' > c11bcc_$h.out; done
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
fam fk3j1 "fk3c" 1 2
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
