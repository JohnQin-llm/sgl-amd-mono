#!/bin/bash
# gmap58.sh (TP8S 15:2xZ): after "CB58 DONE", append chain58's gate names to q58_gates.txt from cb58's GATE58 lines.
set -u; cd "$(dirname "$0")"
for i in $(seq 1 120); do grep -q "CB58 DONE" cb58drv.out && break; grep -q "STOP:" <(sed -n '/phase A: /,$p' cb58drv.out) && { echo "[gmap58 $(date -u +%T)] STOP seen in cb58drv.out: no mapping"; exit 3; }; sleep 15; done
grep -q "CB58 DONE" cb58drv.out || { echo "[gmap58 $(date -u +%T)] no CB58 DONE in 30 min"; exit 3; }
p() { grep -qE "^GATE58 $1 PASS" q58_gates.txt; }
k2() { grep -qE "^GATE58 k2x2b==a8x2s@05 PASS" q58_gates.txt && grep -qE "^GATE58 k2x2b==a8x2s@08 PASS" q58_gates.txt; }
tr_built() { for h in 05 08; do grep -qE "^fdrcp\| KC .* DIG fdr_n8_c1p_d8_cp_tr " q58cc_$h.out || return 1; done; }
add=()
p c8l && p c8f && add+=("GATE c8 PASS (c8l+c8f, cb58)")
p hc48 && add+=("GATE hc48 PASS (cb58)")
p hc8 && add+=("GATE hc8 PASS (cb58)")
p k2rt && p r1a && k2 && add+=("GATE k2rt8 PASS (k2rt+r1a, k2x2b==a8x2s on 05 and 08, cb58)")
p fdr && p fdrcp && add+=("GATE fdrcp PASS (fdr+fdrcp, cb58)")
p fdrcp && tr_built && add+=("GATE fdrtr PASS (cp_tr built in fdrcp on 05 and 08, cb58)")
p fk3a && p s4v2 && add+=("GATE fk3 PASS (fk3a+s4v2, cb58)")
{ cat q58_gates.txt; printf '%s\n' "${add[@]}"; } > .q58g.tmp && mv .q58g.tmp q58_gates.txt
echo "[gmap58 $(date -u +%T)] appended: $(printf '%s; ' "${add[@]}")"
grep -E "^GATE58 .* FAIL" q58_gates.txt | sed "s/^/[gmap58] /"
