#!/bin/bash
# c8early58.sh (TP8S 15:3xZ): P2 cyc8 base calibration run early, in the idle gap between P0 (done 15:30Z) and E0 (chain_e0
# due ~16:05Z): ONE stage58 hold, steps fab2 (F00+F33) c8s1d c8r1, fixed cyc8 kit (cyc8_layers e1461bb3c061, arms.env
# 41fdd7426c25), lmsysorg 12-15 335bbec778cb. Calibration vs E0 arm a happens after E0. Strict xlock precheck (lanes + CE items).
set -u; cd "$(dirname "$0")"
say() { echo "[c8early58 $(date -u +%T)] $*"; }
pgrep -f "xlock_a0.sh" > /dev/null && { say "STOP: another xlock coordinator runs"; exit 3; }
[ "$(md5sum < bundle/x/tp8s/h3/work/cyc8/cyc8_layers.py | cut -c1-12)" = e1461bb3c061 ] && [ "$(md5sum < bundle/x/forge/tp8k/cyc8/arms.env | cut -c1-12)" = 41fdd7426c25 ] || { say "STOP: cyc8 kit md5"; exit 3; }
say "C8 hold: fab2 c8s1d c8r1 (kit cyc8_layers e1461bb3c061 arms.env 41fdd7426c25, image 335bbec778cb)"
B11_STEPS="fab2 c8s1d c8r1" B11_ORDER=steps B11_TAG=C8E bash stage58.sh > c8e58hold.log 2>&1; r=$?
say "C8 hold rc=$r: $(grep -E 'END run|EXIT' c8e58hold.log | tail -1 | cut -c1-200)"
LD=$(grep -oE 'logs /[^ ]+' c8e58hold.log | tail -1 | cut -c6-)
[ -n "$LD" ] && grep -rhE "FSMOKE VERDICT|POINT cyc8|MATCH cyc8|pf real|RESULT cyc8|CYC8NP8|DIGEST|Traceback|FAIL" "$LD"/step* 2>/dev/null | cut -c1-400 | awk '!s[$0]++' > c8e58_results.txt
grep -E "FSMOKE VERDICT|POINT cyc8|pf real" c8e58_results.txt | cut -c1-260 | sed 's/^/  /'
grep -E "pf real" c8e58_results.txt | grep -vq "59/59" && say "PF LOW: a pf real line is not 59/59 (see c8e58_results.txt)"
say "C8EARLY DONE"
