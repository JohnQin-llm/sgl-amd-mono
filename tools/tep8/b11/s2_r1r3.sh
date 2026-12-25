#!/bin/bash
# s2_r1r3.sh (TP8S2 12-24 18:5xZ): the R1 -> R3 build window on node-a0/08, back to back (user "8卡不要闲着").
#  1. wait for R1's driver (s2_MBR1.out "S2_C8HOLD DONE") and no xlock coordinator / yyq_xl_ container
#  2. install the staged lane payload (lanes/TP8S2/stage_r3/x/forge/*) into bundle/x (cp -a; an existing DIFFERENT file = STOP)
#     and push58 exactly those top paths
#  3. one build batch on BOTH nodes (s2_cbm.sh $BATCH), then the relation batches ($RBATCH), then s2_cbmgate.sh on all
#  4. R3: only if every batch R3 needs ($R3NEED) is S2GATE PASS with 05 == 08 -> s2_hold.sh HT=R3 PLAN=s2_R3.plan (FAB=0)
#     else STOP (report; nothing else starts)
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[s2_r1r3 $(date -u +%T)] $*"; }
SX=${WS}/tp4mono/campaign/lanes/TP8S2/stage_r3/x/forge; B=$D/bundle/x/forge
BATCH=${BATCH:?}; RBATCH=${RBATCH:-}; R3NEED=${R3NEED:?}; ALLG=${ALLG:?}
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
# (the xlock hold's END line, not the driver's DONE: the twin dump copy + crit_b run on the workstation meanwhile)
for i in $(seq 1 360); do grep -qE "END run tp8s_b58_MBR1_" s2_MBR1hold.log 2>/dev/null && ! pgrep -f "xlock_a0.sh" > /dev/null && break; sleep 10; done
grep -qE "END run tp8s_b58_MBR1_" s2_MBR1hold.log || { say "STOP: R1 not done after 60 min"; exit 3; }
pgrep -f "xlock_a0.sh" > /dev/null && { say "STOP: an xlock coordinator still runs"; exit 3; }
for h in 05 08; do n=$(timeout 60 ssh $SSHO ${SSH_USER}@node-pod-$h 'docker ps --format "{{.Names}}" | grep -c "^yyq_xl_"'); [ "${n:-1}" = 0 ] || { say "STOP: yyq_xl_ container still up on $h ($n)"; exit 3; }; done
say "R1 done: $(grep -E 'END run' s2_MBR1hold.log | tail -1 | cut -c1-160)"
# 2. install + push (file-level: a staged file whose bundle copy exists and differs = STOP)
cf=$(cd "$SX" && find . -type f | while read -r f; do [ -e "$B/$f" ] && ! cmp -s "$SX/$f" "$B/$f" && echo "$f"; done | head -5)
[ -z "$cf" ] || { say "STOP: staged files differ from existing bundle copies: $cf"; exit 3; }
for t in DRH MONO-A MONO-B MONOC s5trees tp8s2 trees; do mkdir -p "$B/$t"; cp -a "$SX/$t/." "$B/$t/"; done
PP=(forge/DRH forge/MONO-A forge/MONO-B forge/MONOC forge/s5trees/monoc_4657ba072e20 forge/tp8s2 forge/trees/DRH forge/trees/MONO-A forge/trees/MONO-B)
say "installed; push ${PP[*]}"
bash push58.sh "${PP[@]}" > s2_push_r3.out 2>&1; r=$?; say "PUSH rc=$r: $(tail -1 s2_push_r3.out | cut -c1-150)"; [ $r = 0 ] || { say "STOP: push"; exit 3; }
# 2b. (TH_PRE=1) DRH T-H1 [+T-H2a] pre phase (chain_th1.sh TH_PHASE=pre: install + push of the T-H paths, CPU gates, pfchk),
#     CPU only, in THIS build window alongside the builds; R3 starts only after it ended (no CPU job under a timed hold)
if [ "${TH_PRE:-0}" = 1 ]; then cp chain_th1.sh .th1tmp && mv .th1tmp .th1run.sh && mkdir -p th1
  TH_PHASE=pre TH2=${TH2:-0} nohup setsid bash .th1run.sh > th1/chain_th1_pre.out 2>&1 < /dev/null & thp=$!; say "T-H pre started pid $thp (TH2=${TH2:-0})"; sleep 90; fi
# 3. builds
for h in node-a0 node-a1; do bash s2_cbm.sh $h $BATCH > s2_cbm_launch_r3_$h.out 2>&1; say "build $h rc=$?: $(grep -c . s2_cbm_launch_r3_$h.out) lines $(grep FRESH_REFUSED s2_cbm_launch_r3_$h.out | tr '\n' ' ')"; done
st() { timeout 60 ssh $SSHO $1 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_"'; }
for i in $(seq 1 120); do a=$(st ${NODE_A0_SSH}); b=$(st ${NODE_A1_SSH}); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 10; done
say "builds ended (05=$a 08=$b running)"
if [ -n "$RBATCH" ]; then for h in node-a0 node-a1; do bash s2_cbm.sh $h $RBATCH > s2_cbm_launch_r3rel_$h.out 2>&1; done; sleep 15; fi
bash s2_cbmgate.sh $ALLG > s2_cbmgate_r3.out 2>&1; cat s2_cbmgate_r3.out | cut -c1-260
ok=1; for g in $R3NEED; do grep -qE "S2GATE $g PASS 05==08" s2_cbmgate_r3.out || grep -qE "S2GATE $g PASS$" s2_cbmgate_r3.out || { ok=0; say "R3 needs $g: not PASS 05==08"; }; done
[ $ok = 1 ] || { say "STOP: R3 gates (fix: one-cache copy / drop the arm), R3 not started"; exit 4; }
if [ -n "${thp:-}" ]; then for i in $(seq 1 180); do kill -0 $thp 2>/dev/null || break; sleep 10; done
  kill -0 $thp 2>/dev/null && { say "STOP: T-H pre still running after 30 min (R3 not started: no CPU job under a timed hold)"; exit 5; }
  say "T-H pre ended: $(tail -2 th1/chain_th1_pre.out | tr '\n' ' ' | cut -c1-200) PRE_OK=$([ -s th1/PRE_OK ] && echo yes || echo no)"; fi
say "R3 gates PASS -> R3 hold"
cp s2_hold.sh .s2hR3.tmp && mv .s2hR3.tmp .s2hR3run.sh
HT=R3 PLAN=s2_R3.plan LANES="A:base C:base" FAB=0 bash .s2hR3run.sh > s2_R3.out 2>&1; r=$?
say "R3 rc=$r: $(tail -1 s2_R3.out)"
exit $r
