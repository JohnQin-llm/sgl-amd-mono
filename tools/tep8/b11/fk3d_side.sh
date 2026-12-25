#!/bin/bash
# fk3d_side.sh (TP8S 09:3xZ, beside chain11c; launch as a frozen copy): FK3 J1' (gb8sm2) CPU build in chain11c's compile
# window + the Q8 d5 mono env push. Waits for chain11c's "C8C hold rc=" (no push during a timed hold), installs FK3
# j1_keys.sh 74a42771bb2d + fk3np8_keys.sh 5bc91e312487 (buddy list + gb8sm2), pushes forge/FK3/np8 + forge/work/s5
# (tep8_s5_b_mono_d5.env d924f6c7f285), runs cb11 fk3d (gb8sm2) on both hosts (chain11c's compile wait counts every
# yyq_tp8s_ container, so its gap hold waits for this build too), then after chain11c's "c11_gates.txt:" line replaces
# the "GATE fk3j1 SKIP" line with the gb8sm2 gate (RC=0 x2, 0 spill, digest 11 == 12) via temp+mv.
# Q3 use of gb8sm2 additionally needs K/.q3_j1prime_ok (main 09:2xZ: FK3's node-c abba3 base vs J1' not slower before Q3).
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
B=$D/bundle/x; S=$D/stage_next/fk3d
say() { echo "[fk3d $(date -u +%T)] $*"; }
m12() { md5sum < "$1" | cut -c1-12; }
for i in $(seq 1 240); do grep -qE "C8C hold rc=|C8C skipped" chain11b.out && break; sleep 10; done
grep -qE "C8C hold rc=|C8C skipped" chain11b.out || { say "STOP: no C8C end in 40 min"; exit 3; }
sleep 5; pgrep -f "xlock_a0.sh" > /dev/null && { say "STOP: an xlock coordinator runs (no push under a hold)"; exit 3; }
[ "$(m12 $S/j1_keys.sh)" = 74a42771bb2d ] && [ "$(m12 $S/fk3np8_keys.sh)" = 5bc91e312487 ] && [ "$(m12 $B/forge/work/s5/tep8_s5_b_mono_d5.env)" = d924f6c7f285 ] || { say "STOP: staged md5"; exit 3; }
for f in j1_keys.sh fk3np8_keys.sh; do cp $S/$f $B/forge/FK3/np8/.$f.tmp && chmod --reference=$B/forge/FK3/np8/$f $B/forge/FK3/np8/.$f.tmp && mv $B/forge/FK3/np8/.$f.tmp $B/forge/FK3/np8/$f; done
bash push11.sh forge/FK3/np8 forge/work/s5 > push_fk3d.out 2>&1; r=$?
say "PUSH rc=$r: $(tail -1 push_fk3d.out | cut -c1-140)"; [ $r = 0 ] || { say "STOP: push (push_fk3d.out)"; exit 3; }
for h in 11 12; do bash cb11.sh pod-$h fk3d > cb11_fk3d_$h.out 2>&1; say "cb11 fk3d pod-$h rc=$?: $(tail -1 cb11_fk3d_$h.out | cut -c1-120)"; done
# results once chain11c has written its gates (after every compile container ended)
for i in $(seq 1 240); do sed -n '/C8C hold rc=\|C8C skipped/,$p' chain11b.out | grep -q "c11_gates.txt:" && break; sleep 10; done
for h in 11 12; do HH=$H11; [ $h = 12 ] && HH=$H12
  timeout 90 ssh $SSHO $HH 'f=$(ls -t ~/tp4mono/tp8s/wcl/fk3d_*/fk3d_*.out 2>/dev/null | head -1); [ -n "$f" ] && sed "s/^/fk3d| /" $f' > fk3dcc_$h.out; done
ok=1; why=""
for h in 11 12; do grep -q "^fk3d| RC=0" fk3dcc_$h.out || { ok=0; why="$why RC!=0@$h"; }; grep -qE "^fk3d\| ISA .* vspill [1-9]" fk3dcc_$h.out && { ok=0; why="$why SPILL@$h"; }; done
d11=$(grep -hE "^fk3d\| KC .* DIG " fk3dcc_11.out | sed -E 's/^fk3d\| KC [0-9:]+ DIG //' | sort -u); d12=$(grep -hE "^fk3d\| KC .* DIG " fk3dcc_12.out | sed -E 's/^fk3d\| KC [0-9:]+ DIG //' | sort -u)
[ -n "$d11" ] && [ "$d11" = "$d12" ] || { ok=0; why="$why DIG(11!=12 or none)"; }
if [ $ok = 1 ]; then L="GATE fk3j1 PASS gb8sm2 (J1') RC=0 x2, 0 spill, $(echo "$d11" | grep -c .) digests 11 == 12 (fk3d); Q3 use needs .q3_j1prime_ok"; else L="GATE fk3j1 FAIL gb8sm2$why (fk3d)"; fi
grep -vE "^GATE fk3j1 " c11_gates.txt > .c11_gates_d.tmp && echo "$L" >> .c11_gates_d.tmp && mv .c11_gates_d.tmp c11_gates.txt
say "$L"
grep -hE "^fk3d\| ISA gb8sm2 md5 .*muse_spark_layer" fk3dcc_11.out fk3dcc_12.out | cut -c1-140 | sed 's/^/  /' | tee -a fk3_isa_pod.txt
say "FK3D DONE"
