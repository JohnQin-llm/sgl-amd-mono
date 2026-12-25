#!/bin/bash
# cb13.sh (TP8S 10:4xZ). Launch ONLY as a frozen copy (cp cb13.sh .cb13run.sh && nohup setsid bash .cb13run.sh >> cb13.out).
# Q9 cache builds on node-b0 + node-b1 in the fabric-down CPU gap (main/TP8K2 10:36Z Q9 order: HC first, then F1; l2f dropped):
#   push trees/TP8L/tep8r3lv_e134caf04a90 (git archive e134caf, .rev e134caf04a90) + TP8L/np8/hc8_keys.sh 70a27e22f55f
#        trees/TP8X/tep8f1r1_50c8f97 (.rev 50c8f97a...) + TP8X/r1/{f1_keys.sh 6596c5c5ef33, f1q9_keys.sh 45f0b1e71413}
#   cb11 (e5ef95e7cc2f) batches hc8 f1q9 on both hosts (cpuc: --rm no-GPU container, nice 19, build flock), wait, gate:
#   RC=0 x2, 0 vspill, DIG 11 == 12 (F1: if != -> info, run both nodes from one node's cache), F1 same:g0ref:f1b0s all SAME
#   -> q9_gates.txt (GATE hc8 / GATE f1q9). No GPU. Refuses while an xlock coordinator runs (no compile during a timed hold).
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
B=$D/bundle/x/forge
say() { echo "[cb13 $(date -u +%T)] $*"; }
m12() { md5sum < "$1" | cut -c1-12; }
pgrep -f "xlock_a0.sh" > /dev/null && { say "STOP: an xlock coordinator runs (no compile during a timed hold)"; exit 3; }
[ "$(m12 cb11.sh)" = e5ef95e7cc2f ] && [ "$(m12 $B/TP8L/np8/hc8_keys.sh)" = 70a27e22f55f ] && [ "$(m12 $B/TP8X/r1/f1q9_keys.sh)" = 45f0b1e71413 ] && [ "$(m12 $B/TP8X/r1/f1_keys.sh)" = 6596c5c5ef33 ] || { say "STOP: md5"; exit 3; }
[ "$(cat $B/trees/TP8L/tep8r3lv_e134caf04a90/.rev)" = e134caf04a90 ] && [ "$(cut -c1-7 $B/trees/TP8X/tep8f1r1_50c8f97/.rev)" = 50c8f97 ] || { say "STOP: tree .rev"; exit 3; }
bash push11.sh forge/trees/TP8L/tep8r3lv_e134caf04a90 forge/TP8L/np8 forge/trees/TP8X/tep8f1r1_50c8f97 forge/TP8X/r1 > push_q9.out 2>&1; r=$?
say "PUSH rc=$r: $(tail -1 push_q9.out | cut -c1-140)"; [ $r = 0 ] || { say "STOP: push (push_q9.out)"; exit 3; }
T0=$(date -u +%s)
for h in 11 12; do bash cb11.sh pod-$h hc8 f1q9 > cb11_q9_$h.out 2>&1; say "cb11 hc8 f1q9 pod-$h rc=$?: $(tail -1 cb11_q9_$h.out | cut -c1-120)"; done
sleep 30
st() { timeout 60 ssh $SSHO $1 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_"'; }
a=1; b=1; for i in $(seq 1 60); do a=$(st $H11); b=$(st $H12); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 30; done
say "compiles ended ($(( $(date -u +%s) - T0 )) s): running 11=$a 12=$b"
[ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] || { say "STOP: compile containers still running after 30 min"; exit 3; }
for h in 11 12; do HH=$H11; [ $h = 12 ] && HH=$H12
  timeout 90 ssh $SSHO $HH 'for b in hc8 f1q9; do f=$(ls -t ~/tp4mono/tp8s/wcl/${b}_*/${b}_*.out 2>/dev/null | head -1); [ -n "$f" ] && sed "s/^/$b| /" $f; done' > q9cc_$h.out; done
digs() { grep -hE "^($2)\| KC .* DIG " q9cc_$1.out | sed -E 's/^[a-z0-9]+\| KC [0-9:]+ DIG //' | sort -u; }
: > .q9_gates.tmp
for g in hc8 f1q9; do ok=1; why=""; note=""
  for h in 11 12; do grep -q "^$g| RC=0" q9cc_$h.out || { ok=0; why="$why RC!=0@$h"; }; grep -qE "^$g\| ISA .* vspill [1-9]" q9cc_$h.out && { ok=0; why="$why VSPILL@$h"; }
    grep -qE "^$g\| (KEYS_REFUSED|WARM_FAIL|.*Traceback)" q9cc_$h.out && { ok=0; why="$why REFUSED/FAIL@$h"; }; done
  for h in 11 12; do grep -qE "^$g\| .*SAME diff-expected" q9cc_$h.out && { ok=0; why="$why ARM_NOOP@$h"; }; grep -qE "^$g\| .*DIFF diff-expected" q9cc_$h.out || { ok=0; why="$why NO_ARM_DIFF@$h"; }; done
  d11=$(digs 11 $g); d12=$(digs 12 $g); [ -n "$d11" ] || { ok=0; why="$why NODIG"; }
  if [ "$d11" != "$d12" ]; then if [ $g = f1q9 ]; then note=" DIG 11!=12 (info: run both nodes from one node's cache)"; else ok=0; why="$why DIG(11!=12)"; fi; else note=" $(echo "$d11" | grep -c .) digests 11 == 12"; fi
  if [ $g = f1q9 ]; then for h in 11 12; do grep -qE "^f1q9\| .*DIFF same-expected" q9cc_$h.out && { ok=0; why="$why G0_DIFF@$h"; }; grep -qE "^f1q9\| .*SAME same-expected f1b0s vs g0ref OK" q9cc_$h.out || { ok=0; why="$why NO_G0_SAME@$h"; }; done; fi
  if [ $ok = 1 ]; then echo "GATE $g PASS RC=0 x2, 0 vspill,$note (cb13)" >> .q9_gates.tmp; else echo "GATE $g FAIL$why (cb13)" >> .q9_gates.tmp; fi
  say "$(tail -1 .q9_gates.tmp)"
done
mv .q9_gates.tmp q9_gates.txt
grep -hE "^(hc8|f1q9)\| (KC .* DIG|ISA .*muse_spark_layer|SAME |DIFF )" q9cc_11.out | cut -c1-170 | sed 's/^/  [11] /' | head -30
say "CB13 DONE"
