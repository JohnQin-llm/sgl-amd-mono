#!/bin/bash
# chain11.sh v4 (TP8S 08:4xZ; TP8K2 queue of record §1a, main 07:4xZ/08:3xZ): after the pt1 rerun hold (chain10b), ONE CPU gap on
# 11/12 (no hold runs in it), then Q2 as two back-to-back holds (the kits differ in image: gap + M0 = 12-21 np8 image, cyc8 = B
# image 12-15), the M0 amd-smi power/sclk sampler beside both.
#   install + ONE push: FK3 np8 (+ J1 j1_keys 27e9ad17d747), lr8 v4 (R1 rotation), kc KC_TO, c8split + c8pc (cyc8 <= 600 s pieces),
#     TP8X R1 + SP kit and trees, TP8X gap kit (gap1.sh with GAP_TREE, gapw_keys.sh), cyc8 kit + B tree copy, fob2 launcher
#   CPU gap (both hosts, detached cpuc containers, cb11): fk3a fk3b fk3c c8l c8f r1a r1b r1t sp gap (+ cb12 fdrcp/fdroff pre-warm),
#     M0 build on node-b1 (12-21); c8l_b over 600 s -> ONE resume c8lr (TP8K2 08:15Z OK); then r1pf + sppf
#   gates -> c11_gates.txt (read by chain12): fk3, fk3j1, c8, r1, r1pf_a8s1s, sp, gap, m0
#   Q2a hold (12-21): gap + m0 ; Q2b hold (12-15): c8s1..c8r4 ; results -> q2_results.txt / c8_results.txt, CHAIN11 DONE
# Nothing compiles during a hold; no retry of a failed hold; nothing killed.
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
B=$D/bundle/x; M=$D/stage_next/m0; N=$D/stage_next/fk3; C=$D/stage_next/cyc8; R1=$D/stage_next/r1; C11=$D/stage_next/c11
say() { echo "[chain11 $(date -u +%T)] $*"; }
GT=$D/.c11_gates.tmp; : > "$GT"
gate() { echo "GATE $1 $2 ${3:-}" >> "$GT"; say "GATE $1 $2 ${3:-}"; }
m12() { md5sum < "$1" | cut -c1-12; }
# 0. the pt1 rerun hold (chain10b) must be over
for i in $(seq 1 720); do grep -qE "CHAIN10B DONE|\[chain10b .*STOP" chain10b.out && break; sleep 5; done
say "chain10b: $(grep -E 'CHAIN10B DONE|\[chain10b .*STOP' chain10b.out | tail -1 | cut -c1-160)"
pgrep -f "xlock_a0.sh" > /dev/null && { say "STOP: a local xlock coordinator still runs"; exit 3; }
# 1. staged sources (md5) -> bundle (temp+mv), ONE push
ck() { [ "$(m12 "$1")" = "$2" ] || { say "STOP: staged $1 is $(m12 "$1"), want $2"; exit 3; }; }
ck $N/fk3np8_keys.sh 0a9b5aabe8dc; ck $N/j1_keys.sh 27e9ad17d747; ck $N/kc.sh 3e5692585616; ck $R1/forge/tp8s/lr8.sh 8b5abb679274
ck $R1/forge/tp8s/r1l4_keys.sh d8fcdb95c811; ck $R1/forge/tp8s/spl4_keys.sh dad61d859904; ck $C11/forge/tp8s/c8pc.py 66b19eeca227
ck $C11/forge/tp8s/c8split_keys.sh fb27327946df; ck $C11/forge/TP8X/gap/gap1.sh b3a9515b546f; ck $C11/forge/TP8X/gap/gap_keys.sh a9a584c871c6
ck $C11/forge/TP8X/gap/gapstat.py 6ba93b79102a; ck $C/forge/tp8k/cyc8/arms.env 3807abb018de
inst() { cp "$1" "$2.c11tmp" && { [ -e "$2" ] && chmod --reference="$2" "$2.c11tmp" || chmod 644 "$2.c11tmp"; } && mv "$2.c11tmp" "$2"; }
for f in tpnbud_ex.py fk3np8_keys.sh precompile_tpn.py j1_keys.sh; do inst $N/$f $B/forge/FK3/np8/$f; done
inst $N/kc.sh $B/forge/tp8s/kc.sh; inst $M/xn1_launch.sh $B/tp8s/xn1kit/xn1_launch.sh
for f in lr8.sh r1l4_keys.sh spl4_keys.sh; do inst $R1/forge/tp8s/$f $B/forge/tp8s/$f; done
for f in c8pc.py c8split_keys.sh gapw_keys.sh; do inst $C11/forge/tp8s/$f $B/forge/tp8s/$f; done
mkdir -p $B/forge/TP8X/gap; for f in gap1.sh gap_keys.sh gapstat.py; do inst $C11/forge/TP8X/gap/$f $B/forge/TP8X/gap/$f; done; chmod 755 $B/forge/TP8X/gap/gap1.sh
mkdir -p $B/forge/TP8X $B/forge/trees/TP8X; cp -a $R1/forge/TP8X/. $B/forge/TP8X/; cp -a $R1/forge/trees/TP8X/. $B/forge/trees/TP8X/
for p in forge/tp8k/cyc8 forge/trees/TP8K/tep8_rel1_6a64099 tp8s/h3/work/cyc8; do mkdir -p "$B/$p"; cp -a "$C/$p/." "$B/$p/"; done
inst $C/tp8s/h3/work/bstack_t1_lmh.env $B/tp8s/h3/work/bstack_t1_lmh.env
for p in forge/tp8k/cyc8 tp8s/h3/work/cyc8 forge/trees/TP8K/tep8_rel1_6a64099; do diff -rq "$C/$p" "$B/$p" > /dev/null || { say "STOP: bundle $p differs from stage_next/cyc8"; exit 3; }; done
for p in TP8X/r1 trees/TP8X/tep8xr1_accf162 trees/TP8X/tep8xtr_b654850 trees/TP8X/tep8xn_9a888f5 TP8X/tep8xntr_ff79782; do
  diff -rq "$R1/forge/$p" "$B/forge/$p" > /dev/null || { say "STOP: bundle forge/$p differs from stage_next/r1"; exit 3; }; done
say "installed: FK3 np8 + J1, kc 3e5692585616, lr8 v4 8b5abb679274, r1l4/spl4 keys, c8split/c8pc, TP8X r1/sp/gap kit + 4 trees, cyc8 kit + B tree"
bash push11.sh forge/FK3/np8 forge/tp8s forge/TP8X forge/trees/TP8X forge/tp8k/cyc8 forge/trees/TP8K/tep8_rel1_6a64099 tp8s/h3/work/cyc8 \
  tp8s/h3/work/bstack_t1_lmh.env tp8s/xn1kit/xn1_launch.sh > push_c11a.out 2>&1; r=$?
say "PUSH a rc=$r: $(tail -1 push_c11a.out | cut -c1-160)"; [ $r = 0 ] || { say "STOP: push a (push_c11a.out)"; exit 3; }
# 2. the CPU gap
BAT="fk3a fk3b fk3c c8l c8f r1a r1b r1t sp gap"
for h in 11 12; do bash cb11.sh pod-$h $BAT > cb11_c11_$h.out 2>&1; say "cb11 pod-$h rc=$?: $(tail -3 cb11_c11_$h.out | tr '\n' ' ' | cut -c1-200)"; done
for h in 11 12; do bash cb12.sh pod-$h fdrcp > cb12_c11_$h.out 2>&1; say "cb12 pod-$h (fdrcp pre-warm) rc=$?: $(grep -E 'CACHE' cb12_c11_$h.out | tr '\n' ' ' | cut -c1-160)"; done
TG=$(date -u +%s)
bash build_m0_pod.sh > m0build.out 2>&1; rb=$?
grep -E '^\[m0build|^G[0-9]|BUILD_' m0build.out | cut -c1-200 | sed 's/^/  /'
if grep -q '^BUILD_OK' m0build.out && grep -q 'G2 kernels with VGPR spill or scratch: 0' m0build.out && grep -q 'G3 TDM ops (tensor_\*): 0' m0build.out &&
   grep -q 'G4 prefetch ops: 17 (kernel-entry SCOPE_SE form: 17; other / repeated: 0; DEV or SYS scope: 0)' m0build.out && grep -q '^G4 PASS' m0build.out && [ -s $M/bin/xnode_probe_fob2 ]; then
  gate m0 PASS "binary $(m12 $M/bin/xnode_probe_fob2) (node-c record 6cd05d73ea9b)"
  mkdir -p $B/tp8s/xn1kit/bin; inst $M/bin/xnode_probe_fob2 $B/tp8s/xn1kit/bin/xnode_probe_fob2; chmod 755 $B/tp8s/xn1kit/bin/xnode_probe_fob2
else gate m0 FAIL "build rc $rb, gates not as TP8A's record (m0build.out)"; fi
# wait for every compile container on both hosts (<= 45 min); c8l_b over 600 s -> one resume per host
st() { timeout 60 ssh $SSHO $1 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_(fk3|c8|r1|sp|gap|fdr)"; for b in c8l c8lr; do f=$(ls -t ~/tp4mono/tp8s/wcl/${b}_*/${b}_*.out 2>/dev/null | head -1); [ -n "$f" ] && echo "$b $(grep -cE "^WARM_FAIL c8l_b rc=124" $f) $(tail -1 $f)"; done'; }
declare -A RESUMED=([11]=0 [12]=0)
n11=1; n12=1
for i in $(seq 1 90); do
  a=$(st $H11); b=$(st $H12); n11=$(echo "$a" | head -1); n12=$(echo "$b" | head -1)
  for h in 11 12; do s=$a; [ $h = 12 ] && s=$b
    if [ "${RESUMED[$h]}" = 0 ] && echo "$s" | grep -qE "^c8l 1 RC=[1-9]"; then
      RESUMED[$h]=1; say "c8l_b hit 600 s on pod-$h -> ONE resume (c8lr, same cache; TP8K2 08:15Z)"; bash cb11.sh pod-$h c8lr > cb11_c8lr_$h.out 2>&1; sleep 5; n11=1; fi; done
  [ "${n11:-1}" = 0 ] && [ "${n12:-1}" = 0 ] && break; sleep 30
done
say "compiles ended ($(( ($(date -u +%s) - TG) / 60 )) min): 11 running=$n11 12 running=$n12"
[ "${n11:-1}" = 0 ] && [ "${n12:-1}" = 0 ] || { say "STOP: compile containers still running after 45 min (no hold may start)"; exit 3; }
# r1pf + sppf (CPU checks on the built caches), both hosts
for h in 11 12; do bash cb11.sh pod-$h r1pf sppf > cb11_pf_$h.out 2>&1; done
sleep 10; for i in $(seq 1 30); do a=$(st $H11 | head -1); b=$(st $H12 | head -1); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 20; done
# 3. gates (DIG lines equal 11 vs 12, RC=0 a batch)
for h in 11 12; do HH=$H11; [ $h = 12 ] && HH=$H12
  timeout 90 ssh $SSHO $HH 'for b in fk3a fk3b fk3c c8l c8lr c8f r1a r1b r1t sp gap r1pf sppf fdrcp fdroff; do f=$(ls -t ~/tp4mono/tp8s/wcl/${b}_*/${b}_*.out 2>/dev/null | head -1); [ -n "$f" ] && sed "s/^/$b| /" $f; done' > c11cc_$h.out; done
digs() { grep -hE "^($2)\| KC .* DIG " c11cc_$1.out | sed -E 's/^[a-z0-9]+\| KC [0-9:]+ DIG //' | sort -u; }
fam() {  # fam <gate> <batch ERE> <n batches> <min distinct DIG lines>
  local ok=1 why="" h d11 d12
  for h in 11 12; do [ "$(grep -cE "^($2)\| RC=0" c11cc_$h.out)" = "$3" ] || { ok=0; why="$why RC!=0@$h"; }; done
  d11=$(digs 11 "$2"); d12=$(digs 12 "$2")
  [ "$(echo "$d11" | grep -c .)" -ge "$4" ] && [ "$d11" = "$d12" ] || { ok=0; why="$why DIG(11!=12 or <$4)"; diff <(echo "$d11") <(echo "$d12") | head -6 | sed 's/^/  /'; }
  if [ $ok = 1 ]; then gate "$1" PASS "$3 batches RC=0 x2, $(echo "$d11" | grep -c .) digests 11 == 12"; else gate "$1" FAIL "$why"; fi
}
grep -hE "^[a-z0-9]+\| (KC .*(COMPILED|DIG)|WARM_FAIL|KEYS_REFUSED|.*SAME|.*DIFF|G0OBJ|PF_GATE|NOOP|SPOBJ|SPPF|ISA_SPILL|RC=)" c11cc_11.out | cut -c1-220 | sed 's/^/  [11] /'
fam fk3 "fk3a|fk3b" 2 6
fam fk3j1 "fk3c" 1 2
if [ "${RESUMED[11]}${RESUMED[12]}" = 00 ]; then fam c8 "c8l|c8f" 2 3; else
  ok=1; for h in 11 12; do { grep -qE "^c8l\| RC=0" c11cc_$h.out || grep -qE "^c8lr\| RC=0" c11cc_$h.out; } && grep -qE "^c8f\| RC=0" c11cc_$h.out || ok=0; done
  l11=$(grep -hE "^(c8l|c8lr)\| KC .* DIG cyc8_l_b6a64099" c11cc_11.out | tail -1 | sed -E 's/.* DIG //'); l12=$(grep -hE "^(c8l|c8lr)\| KC .* DIG cyc8_l_b6a64099" c11cc_12.out | tail -1 | sed -E 's/.* DIG //')
  if [ $ok = 1 ] && [ -n "$l11" ] && [ "$l11" = "$l12" ] && [ "$(digs 11 c8f)" = "$(digs 12 c8f)" ]; then gate c8 PASS "with resume; final cyc8_l digests 11 == 12"; else gate c8 FAIL "resume path: RC/DIG"; fi
fi
fam r1 "r1a|r1b|r1t" 3 5
for h in 11 12; do grep -qE "^r1pf\| .*G0OBJ base_s SAME" c11cc_$h.out && grep -qE "^r1pf\| .*G0OBJ trace SAME" c11cc_$h.out || { sed -i "s/^GATE r1 PASS.*/GATE r1 FAIL G0OBJ not SAME on $h/" "$GT"; say "GATE r1 -> FAIL (G0OBJ on $h)"; }; done
p=1; for h in 11 12; do grep -qE "^r1pf\| .*PF_GATE a8s1s_vs_r1b0s PASS" c11cc_$h.out && grep -qE "^r1pf\| .*PF_GATE a8s1s_vs_a8r1s PASS" c11cc_$h.out || p=0; done
if [ $p = 1 ]; then gate r1pf_a8s1s PASS "pf_gate x2 on 11 and 12"; else gate r1pf_a8s1s FAIL "pf_gate not PASS (a8s1s dropped)"; fi
fam sp "sp" 1 2
for h in 11 12; do grep -qE "^sppf\| .*SPPF rc=0" c11cc_$h.out || { sed -i "s/^GATE sp PASS.*/GATE sp FAIL sppf not rc=0 on $h/" "$GT"; say "GATE sp -> FAIL (sppf on $h)"; }; done
fam gap "gap" 1 1
mv "$GT" c11_gates.txt; say "c11_gates.txt: $(tr '\n' ';' < c11_gates.txt | cut -c1-300)"
# 4. Q2a hold (12-21): gap + m0, sampler on both hosts
S2=""; grep -q "^GATE gap PASS" c11_gates.txt && S2="gap"; grep -q "^GATE m0 PASS" c11_gates.txt && S2="$S2 m0"
pws() { for h in $H11 $H12; do timeout 60 scp $SSHO -q pwrsamp.sh "$h:tp4mono/tp8s/pwrsamp.sh" &&
  timeout 30 ssh $SSHO $h "nohup setsid bash ~/tp4mono/tp8s/pwrsamp.sh $1 $2 > /dev/null 2>&1 < /dev/null & echo started \$!" | sed "s/^/  [pwr ${h#*pod-} $1] /"; done; }
pwe() { for h in $H11 $H12; do timeout 30 ssh $SSHO $h "touch ~/tp4mono/tp8s/pwr/$1.stop"; done; sleep 4; mkdir -p q2out; for h in $H11 $H12; do timeout 60 scp $SSHO -q "$h:tp4mono/tp8s/pwr/pwr_$1_*.log" q2out/; done; }
: > q2_results.txt
if grep -q "^GATE m0 PASS" c11_gates.txt; then
  bash push11.sh tp8s/xn1kit/bin/xnode_probe_fob2 > push_c11b.out 2>&1; r=$?
  say "PUSH b (M0 binary) rc=$r: $(tail -1 push_c11b.out | cut -c1-120)"; [ $r = 0 ] || S2=${S2/m0/}
fi
S2=$(echo $S2)
if [ -n "$S2" ]; then
  TAG=q2a_$(date -u +%H%M%S); pws $TAG 1200
  B11_STEPS="$S2" B11_TAG=Q2A bash stage_b11.sh > q2a_hold.log 2>&1; r=$?
  say "Q2a hold [$S2] rc=$r: $(grep -E 'END run|EXIT|refus' q2a_hold.log | tail -1 | cut -c1-200)"; pwe $TAG
  LD=$(grep -oE 'logs /[^ ]+' q2a_hold.log | tail -1 | cut -c6-)
  [ -n "$LD" ] && grep -rhE "GPU[0-9] (PASS|FAIL)|GAPNODE|GAPSTAT|gapstat|merged|rocprofv3|RESULT|m0_verdict|m0_same_cta|INVALID|TIMEOUT|torn|HANG" $LD 2>/dev/null | cut -c1-300 >> q2_results.txt
  say "Q2a: $(grep -c GAPNODE q2_results.txt) GAPNODE, $(grep -c 'RESULT m0' q2_results.txt) RESULT m0 lines; pwr q2out/pwr_${TAG}_*"
  grep -E "GAPNODE|m0_verdict|INVALID" q2_results.txt | head -8 | sed 's/^/  /'
else say "Q2a skipped: gap and m0 gates not PASS"; fi
# 5. Q2b hold (B image 12-15): cyc8 4 smokes then ABBA
if grep -q "^GATE c8 PASS" c11_gates.txt; then
  TAG=q2b_$(date -u +%H%M%S); pws $TAG 2400
  IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 B11_STEPS="c8s1 c8s2 c8s3 c8s4 c8r1 c8r2 c8r3 c8r4" B11_TAG=C8 bash stage_b11.sh > c8hold.log 2>&1; r=$?
  say "cyc8 hold rc=$r: $(grep -E 'END run|EXIT|refus' c8hold.log | tail -1 | cut -c1-200)"; pwe $TAG
  grep -E "go step|done on all" c8hold.log | sed -E 's/: \[.*//' | cut -c1-120 | sed 's/^/  /'
  LD=$(grep -oE 'logs /[^ ]+' c8hold.log | tail -1 | cut -c6-)
  [ -n "$LD" ] && grep -rhE "POINT|MATCH|SEGT|RESULT cyc8|DIGEST_|EAGER_REPLAY|RCCL_XNODE|CACHE CHANGED|CYC8NP8 .*(ok|FAIL)" $LD 2>/dev/null | cut -c1-400 > c8_results.txt
  mkdir -p c8out; timeout 120 scp $SSHO -q "$H11:tp4mono/tp8s/b11/h3/out/cyc8/*.json" c8out/ 2>&1 | tail -1
  grep -E "POINT|MATCH|RESULT cyc8" c8_results.txt | head -30 | sed 's/^/  /'; say "cyc8 json: $(ls c8out | tr '\n' ' ')"
else say "cyc8 hold skipped: GATE c8 not PASS"; fi
say "CHAIN11 DONE"
