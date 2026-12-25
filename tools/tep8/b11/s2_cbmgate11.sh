#!/bin/bash
# s2_cbmgate11.sh (HARN 12-24: s2_cbmgate.sh for node-b0 / node-b1) <batch>...: read-only gate of builds on node-b0 AND node-b1: per batch RC=0, no
# KEYS_REFUSED / WARM_FAIL / Traceback / FRESH_REFUSED, ISA vspill 0 (except the known FDR base ddraft_s16 vspill 3 = info),
# GATE PASS, DIG lines; 05 == 08 digests per cache (else ONECACHE_NEEDED <cache>); mbrel: any "SAME diff-expected" = ARM_NOOP.
# Lines -> s2_gates.txt (appended) and stdout. Waits (<= 40 min) until no yyq_tp8s_mb* container runs on either node.
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H05=${NODE_B0_SSH}; H08=${NODE_B1_SSH}
say() { echo "[s2_cbmgate $(date -u +%T)] $*"; }
st() { timeout 60 ssh $SSHO $1 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_(mb|ma|mc|hob|drh|m2)"'; }
for i in $(seq 1 160); do a=$(st $H05); b=$(st $H08); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 15; done
say "builds ended: running 11=$a 12=$b"
for h in 11 12; do HH=$H05; [ $h = 12 ] && HH=$H08
  timeout 90 ssh $SSHO $HH "for b in $*; do f=\$(ls -t ~/tp4mono/tp8s/wcl/\${b}_*/\${b}_*.out 2>/dev/null | head -1); [ -n \"\$f\" ] && sed \"s/^/\$b| /\" \$f || echo \"\$b| NO_OUTPUT\"; done" > s2_cbm_$h.out
done
for g in "$@"; do ok=1; why=""
  for h in 11 12; do f=s2_cbm_$h.out
    grep -q "^$g| RC=0" $f || { ok=0; why="$why RC@$h"; }
    grep -q "^$g| FRESH_REFUSED" $f && { ok=0; why="$why FRESH_REFUSED@$h"; }
    grep -qE "^$g\| (KEYS_REFUSED|WARM_FAIL|NO_OUTPUT|.*Traceback)" $f && { ok=0; why="$why FAIL@$h"; }
    grep -E "^$g\| ISA .* vspill [1-9]" $f | grep -vq "muse_spark_ddraft_s16_w8_f0_t0E" && { ok=0; why="$why VSPILL@$h"; }
    grep -qE "^$g\| GATE .* FAIL" $f && { ok=0; why="$why GATEFAIL@$h"; }
    grep -qE "^$g\| .*SAME diff-expected" $f && { ok=0; why="$why ARM_NOOP@$h"; }
    grep -qE "^$g\| .*DIFF same-expected" $f && { ok=0; why="$why SAME_BROKEN@$h"; }
  done
  note=""; d5=$(grep -hE "^$g\| KC .* DIG " s2_cbm_11.out | sed -E 's/^[A-Za-z0-9_]+\| KC [0-9:]+ DIG //' | sort -u)
  d8=$(grep -hE "^$g\| KC .* DIG " s2_cbm_12.out | sed -E 's/^[A-Za-z0-9_]+\| KC [0-9:]+ DIG //' | sort -u)
  case $g in *rel*) ;; *)
    [ -n "$d5" ] || { ok=0; why="$why NODIG"; }
    if [ "$d5" = "$d8" ]; then note=" 11==12 [$d5]"; else note=" ONECACHE_NEEDED 11 [$d5] 12 [$d8]"; fi ;; esac
  grep -qE "^$g\| ISA .* vspill [1-9]" s2_cbm_11.out && note="$note (info: FDR base ddraft_s16 vspill 3, known)"
  L="S2GATE $g $([ $ok = 1 ] && echo PASS || echo "FAIL$why")$note"; echo "$L" >> s2_gates.txt; say "$L"
done
grep -hE "^[a-z0-9]*rel\| (SAME|DIFF) " s2_cbm_11.out | cut -c1-220 | sed 's/^/  [11] /'
say "S2_CBMGATE DONE"
