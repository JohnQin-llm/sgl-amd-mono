#!/bin/bash
# chain11f.sh (TP8S 10:0xZ). Launch ONLY as a frozen copy (cp chain11f.sh .c11frun.sh && nohup setsid bash .c11frun.sh).
# After chain11e (GAPW) ends: push forge/FK12/fair_kit (fair_kit.tgz 3f57d924a482 extracted, MANIFEST ok) -> stage_fair.sh
# (node-b1 GPU0, 1 GPU, served 12-15 image, no fabric) -> FAIR lines to fair_results.txt -> CHAIN11F DONE.
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[chain11f $(date -u +%T)] $*"; }
m12() { md5sum < "$1" | cut -c1-12; }
[ "$(m12 stage_fair.sh)" = 0da90d8bcb8e ] || { say "STOP: stage_fair md5"; exit 3; }
(cd bundle/x/forge/FK12/fair_kit/fair && md5sum -c MANIFEST.md5 --quiet) || { say "STOP: fair kit MANIFEST"; exit 3; }
for i in $(seq 1 60); do grep -q "CHAIN11E DONE" chain11b.out && break; pgrep -f "bash .c11erun.sh" > /dev/null || break; sleep 10; done
grep -q "CHAIN11E DONE" chain11b.out || { say "STOP: chain11e did not finish (no CHAIN11E DONE)"; exit 3; }
bash push11.sh forge/FK12/fair_kit > push_fair.out 2>&1; pr=$?; say "PUSH fair_kit rc=$pr: $(tail -1 push_fair.out | cut -c1-120)"
[ $pr = 0 ] || { say "STOP: push failed"; exit 3; }
bash stage_fair.sh > fairhold.log 2>&1; r=$?
say "fair hold rc=$r: $(grep -E 'END run|EXIT|refus' fairhold.log | tail -1 | cut -c1-200)"
LD=$(grep -oE 'logs /[^ ]+' fairhold.log | tail -1 | cut -c6-)
[ -n "$LD" ] && grep -rhE "FAIR_|1G fair|fair rc|MANIFEST mismatch|Traceback" "$LD" 2>/dev/null | cut -c1-400 | awk '!s[$0]++' > fair_results.txt
sed 's/^/  /' fair_results.txt | head -24
say "CHAIN11F DONE"
