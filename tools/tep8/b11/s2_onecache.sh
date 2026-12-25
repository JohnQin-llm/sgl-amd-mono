#!/bin/bash
# s2_onecache.sh <cache>... (TP8S2 12-24): the one-cache rule for node-a0/08 holds: copy h3/cache/<cache> 05 -> 08 (05's
# build is the one both nodes run). 08's own build is kept, renamed to h3/cache_n08_1224/<cache>.<HHMMSS> (a --rm no-GPU
# root container does the rename: cpuc.sh caches are root-owned). Then XCHK: cache_digest.sh on both nodes must be equal
# (ONECACHE OK <cache> <n> <digest>), else ONECACHE FAIL. Never during a timed job (only CPU-side files change).
set -u
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H05=${NODE_A0_SSH}; H08=${NODE_A1_SSH}
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
DG='bash ~/tp4mono/tp8s/b11/h3/work/cache_digest.sh'
rc=0
for c in "$@"; do
  case $c in */*|.*|'') echo "ONECACHE FAIL $c: bad name"; rc=1; continue;; esac
  t=$(date -u +%H%M%S)
  d5=$(timeout 120 ssh $SSHO $H05 "$DG ~/tp4mono/tp8s/b11/h3/cache/$c")
  [ "${d5%% *}" != 0 ] || { echo "ONECACHE FAIL $c: missing / empty on 05"; rc=1; continue; }
  timeout 300 ssh $SSHO $H08 "cd ~/tp4mono/tp8s/b11 && if [ -e h3/cache/$c ]; then docker run --rm --network none --name yyq_tp8s_oc_$t -v \$PWD/h3:/h3 $IMG bash -c 'mkdir -p /h3/cache_n08_1224 && mv /h3/cache/$c /h3/cache_n08_1224/$c.$t && chmod -R a+rX /h3/cache_n08_1224/$c.$t' && echo kept08 h3/cache_n08_1224/$c.$t; fi; [ ! -e h3/cache/$c ]" || { echo "ONECACHE FAIL $c: could not move 08's own copy aside"; rc=1; continue; }
  timeout 900 ssh $SSHO $H05 "tar -C ~/tp4mono/tp8s/b11/h3/cache -cf - $c" | timeout 900 ssh $SSHO $H08 "cd ~/tp4mono/tp8s/b11 && docker run --rm -i --network none --name yyq_tp8s_ox_$t -v \$PWD/h3:/h3 $IMG bash -c 'tar -C /h3/cache -xf - && chmod -R a+rX /h3/cache/$c'" || { echo "ONECACHE FAIL $c: copy"; rc=1; continue; }
  d8=$(timeout 120 ssh $SSHO $H08 "$DG ~/tp4mono/tp8s/b11/h3/cache/$c")
  if [ "$d5" = "$d8" ]; then echo "ONECACHE OK $c $d5 (05 -> 08 at $t)"; else echo "ONECACHE FAIL $c 05 [$d5] 08 [$d8]"; rc=1; fi
done
exit $rc
