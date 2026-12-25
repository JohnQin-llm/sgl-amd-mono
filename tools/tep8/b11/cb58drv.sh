#!/bin/bash
# cb58drv.sh (TP8S 15:1xZ). Launch ONLY as a frozen copy (.cb58drv_run.sh). P0 one-cache build on node-a0 + node-a1, all in
# lmsysorg 12-15 (335bbec778cb, main decision c). Waits for relay58 "RELAY OK", pushes forge/FDR (fdr8_keys 0938dfd9f61a +
# fdr8r ec35d5c4c96d: + the cp tr arm), then three phases of cb58 (cb58.sh 703465962ff0) batches on both nodes, each phase waited:
#   A: s4v2 t1v3 c8l c8f      B: fdr r1a fk3a hc48 hc8 k2rt f1q9      C: fdrcp fk3b r1t k2rt2 r1pf
# Gates -> q58_gates.txt: RC=0 x2, 0 vspill, no KEYS_REFUSED/WARM_FAIL/Traceback, every diff-expected = DIFF (no no-op),
# every same-expected = SAME, DIG 05 == 08 (else DIGDIFF: one-cache copy decided by TP8S), k2x2b ISA == a8x2s ISA (same node).
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H05=${NODE_A0_SSH}; H08=${NODE_A1_SSH}
say() { echo "[cb58 $(date -u +%T)] $*"; }
[ "$(md5sum < cb58.sh | cut -c1-12)" = 703465962ff0 ] || { say "STOP: cb58 md5"; exit 3; }
# relay58 15:03 ended "RELAY FAIL: parity" only because forge/FDR changed locally mid-relay; push58_p0 (forge/FDR +
# forge/TP8L/np8) then gave PARITY OK + "all 14860 b11_expect files match" on both nodes = the full bundle is in place.
grep -q "PUSH OK" push58_p0.out && grep -q "node-a0: all .* b11_expect files match" push58_p0.out && grep -q "node-a1: all .* b11_expect files match" push58_p0.out || { say "STOP: no full-bundle parity (push58_p0.out)"; exit 3; }
say "bundle on 05/08: $(grep -E 'b11_expect files match|PUSH OK' push58_p0.out | tr '\n' ' ' | cut -c1-200)"
st() { timeout 60 ssh $SSHO $1 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_"'; }
phase() { local P=$1; shift; say "phase $P: $*"
  for h in 05 08; do bash cb58.sh pod-$h "$@" > cb58_${P}_$h.out 2>&1; say "  cb58 pod-$h rc=$?: $(tail -1 cb58_${P}_$h.out | cut -c1-100)"; done
  sleep 30; local a=1 b=1 T0=$(date -u +%s); for i in $(seq 1 90); do a=$(st $H05); b=$(st $H08); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 20; done
  say "phase $P ended ($(( $(date -u +%s) - T0 + 30 )) s): running 05=$a 08=$b"; [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] || { say "STOP: phase $P containers still running after 30 min"; exit 3; }; }
phase A s4v2 t1v3 c8l c8f
phase B fdr r1a fk3a hc48 hc8 k2rt f1q9
phase C fdrcp fk3b r1t k2rt2 r1pf
ALL="s4v2 t1v3 c8l c8f fdr r1a fk3a hc48 hc8 k2rt f1q9 fdrcp fk3b r1t k2rt2 r1pf"
for h in 05 08; do HH=$H05; [ $h = 08 ] && HH=$H08
  timeout 120 ssh $SSHO $HH "for b in $ALL; do f=\$(ls -t ~/tp4mono/tp8s/wcl/\${b}_*/\${b}_*.out 2>/dev/null | head -1); [ -n \"\$f\" ] && sed \"s/^/\$b| /\" \$f; done" > q58cc_$h.out; done
python3 - <<'PY'
import re
B="s4v2 t1v3 c8l c8f fdr r1a fk3a hc48 hc8 k2rt f1q9 fdrcp fk3b r1t k2rt2 r1pf".split()
L={h:open(f"q58cc_{h}.out",errors="replace").read().splitlines() for h in ("05","08")}
def rows(h,b): return [l[len(b)+2:] for l in L[h] if l.startswith(b+"| ")]
out=[]
for b in B:
    why=[]; dig={}
    for h in ("05","08"):
        r=rows(h,b)
        if not r: why.append(f"NOOUT@{h}"); continue
        if not any(re.match(r"RC=0\b",x) or "done rc=0" in x for x in r): why.append(f"RC@{h}")
        if any(re.search(r"ISA .* vspill [1-9]",x) for x in r): why.append(f"VSPILL@{h}")
        if any(re.search(r"KEYS_REFUSED|WARM_FAIL|Traceback|IMAGE MISSING",x) for x in r): why.append(f"FAIL@{h}")
        if any(re.search(r"SAME diff-expected",x) for x in r): why.append(f"ARM_NOOP@{h}")
        if any(re.search(r"DIFF same-expected",x) for x in r): why.append(f"SAME_BROKEN@{h}")
        dig[h]=sorted(set(re.sub(r"^KC [0-9:]+ DIG ","",x) for x in r if re.match(r"KC [0-9:]+ DIG ",x)))
    note=""
    if dig.get("05") and dig.get("08") is not None:
        note=f" {len(dig['05'])} digests 05 == 08" if dig["05"]==dig["08"] else " DIGDIFF(05!=08: one-cache copy needed)"
    out.append(f"GATE58 {b} {'PASS' if not why else 'FAIL '+' '.join(why)}{note}")
for h in ("05","08"):
    isa=lambda arm:{re.split(r"\s+",x)[-1][:60]:x.split()[3] for b in ("r1a","k2rt") for x in rows(h,b) if x.startswith(f"ISA {arm} md5 ")}
    a,k=isa("a8x2s"),isa("k2x2b")
    out.append(f"GATE58 k2x2b==a8x2s@{h} {'PASS' if a and a==k else 'FAIL'} kernels a8x2s={len(a)} k2x2b={len(k)}")
open(".q58_gates.tmp","w").write("\n".join(out)+"\n")
PY
mv .q58_gates.tmp q58_gates.txt; cat q58_gates.txt | sed 's/^/  /'
say "CB58 DONE"
