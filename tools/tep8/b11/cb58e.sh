#!/bin/bash
# cb58e.sh (TP8S 17:5xZ): R7-on-F1 (FK3 r7f1_keys 9860fa1d2a67 via tp8s/r7f1w_keys.sh, tree trees/FK3/r7f1_d4bfa7a) one-cache CPU build on 05/08 after R2 (no xlock), node-c objects f1l08 8a3a47498cf8 f1l0b8 19b80e24c3aa f1l618 e21fa6f6c443 f1l61b8 163c04ec05a8 (info).
# 512745813499, tree tep8f1rt_321b5c8: a8f1xs f1rtoff f1rt) one-cache builds on 05/08 in the CPU gap after C8E and before E0.
# Waits for no xlock coordinator, push58, cb58 (65f069f0e050) batches r7 + f1rt, gates -> q58_gates.txt (GATE r7 / GATE f1rt).
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H05=${NODE_A0_SSH}; H08=${NODE_A1_SSH}
say() { echo "[cb58e $(date -u +%T)] $*"; }
[ "$(md5sum < cb58.sh | cut -c1-12)" = 65f069f0e050 ] || { say "STOP: cb58 md5"; exit 3; }
for i in $(seq 1 720); do pgrep -f "xlock_a0.sh|\.c58run\.sh|\.e0run\.sh" > /dev/null || break; sleep 10; done
pgrep -f "xlock_a0.sh|\.c58run\.sh|\.e0run\.sh" > /dev/null && { say "STOP: a hold chain still runs after 2 h"; exit 3; }
bash push58.sh forge/trees/FK3/r7f1_d4bfa7a forge/FK3/np8/r7f1_keys.sh forge/tp8s/r7f1w_keys.sh > push58_r7f1.out 2>&1; r=$?; say "PUSH rc=$r: $(tail -1 push58_r7f1.out | cut -c1-100)"; [ $r = 0 ] || { say "STOP: push"; exit 3; }
for h in 05 08; do bash cb58.sh pod-$h r7f1 > cb58e_$h.out 2>&1; say "cb58 pod-$h rc=$?: $(tail -1 cb58e_$h.out | cut -c1-100)"; done
sleep 30; st() { timeout 60 ssh $SSHO $1 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_"'; }
for i in $(seq 1 60); do a=$(st $H05); b=$(st $H08); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 15; done
say "builds ended: running 05=$a 08=$b"
for h in 05 08; do HH=$H05; [ $h = 08 ] && HH=$H08; timeout 90 ssh $SSHO $HH 'for b in r7f1; do f=$(ls -t ~/tp4mono/tp8s/wcl/${b}_*/${b}_*.out 2>/dev/null | head -1); [ -n "$f" ] && sed "s/^/$b| /" $f; done' > q58ce_$h.out; done
for g in r7f1; do ok=1; why=""
  for h in 05 08; do grep -q "^$g| RC=0" q58ce_$h.out || { ok=0; why="$why RC@$h"; }; grep -qE "^$g\| ISA .* vspill [1-9]" q58ce_$h.out && { ok=0; why="$why VSPILL@$h"; }
    grep -qE "^$g\| (KEYS_REFUSED|WARM_FAIL|.*Traceback)" q58ce_$h.out && { ok=0; why="$why FAIL@$h"; }
    grep -qE "^$g\| .*SAME diff-expected" q58ce_$h.out && { ok=0; why="$why ARM_NOOP@$h"; }; grep -qE "^$g\| .*DIFF same-expected" q58ce_$h.out && { ok=0; why="$why SAME_BROKEN@$h"; }; done
  d5=$(grep -hE "^$g\| KC .* DIG " q58ce_05.out | sed -E 's/^[a-z0-9]+\| KC [0-9:]+ DIG //' | sort -u); d8=$(grep -hE "^$g\| KC .* DIG " q58ce_08.out | sed -E 's/^[a-z0-9]+\| KC [0-9:]+ DIG //' | sort -u)
  [ -n "$d5" ] || { ok=0; why="$why NODIG"; }; if [ "$d5" = "$d8" ]; then note=" $(echo "$d5" | grep -c .) digests 05 == 08"; else note=" DIGDIFF(05!=08)"; ok=0; why="$why DIGDIFF"; fi
  L="GATE $g $([ $ok = 1 ] && echo PASS || echo "FAIL$why")$note (cb58e, r7f1_keys 9860fa1d2a67; R7-on-F1, numerics dev #3)"; { cat q58_gates.txt; echo "$L"; } > .q58g.tmp && mv .q58g.tmp q58_gates.txt; say "$L"; done
grep -hE "^(r7f1)\| (ISA .* md5|SAME |DIFF )" q58ce_05.out | cut -c1-160 | sed 's/^/  [05] /' | head -24
say "CB58E DONE"
