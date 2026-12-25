#!/bin/bash
# push58.sh = push11.sh for the node-a0/08 pair (window 14:30-02:30Z, hosts node-a0,node-a1), TP8S 12-24 15:0xZ
# push11.sh PATH...: delta push of changed bundle files (paths relative to bundle/x, e.g. forge/TP8L/tr_keys.sh or a dir
# forge/FK3/np8) to node-b0 AND node-b1 inside the window, after relay11.sh. Same layout transforms as relay11.sh (forge -> kf,
# tp8s/ -> .), refreshed b11_expect, then parity of exactly these paths + b11_expect on both nodes vs the local bundle (rc 7).
# tar unlinks before it writes, so a reader holding an old file keeps it. Never run it under a hold that reads these files.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
[ $# -ge 1 ] || { echo "usage: push11.sh PATH..."; exit 5; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))  # TP8S 15:0xZ: node-a0/08 window 14:30-02:30Z
[ $m -ge 870 ] || [ $m -lt 150 ] || { echo "refusing: $(date -u +%T) is outside the 05/08 window 14:30-02:30Z"; exit 6; }
HL=${RELAY_HOSTS:-node-a0,node-a1}
for p in "$@"; do [ -e "$B/$p" ] || { echo "PUSH FAIL: $p not in the bundle"; exit 5; }; done
bash "$D/mkexpect11.sh" || { echo "PUSH FAIL: expect file"; exit 3; }
T=/tmp/tp8s_p11_$$.tar
tar -C "$B" -cf "$T" --exclude='__pycache__' --transform='s#^forge#kf#' --transform='s#^tp8s/##' "$@" || { echo "PUSH FAIL: tar"; exit 3; }
TM=$(md5sum < "$T" | cut -c1-32); echo "[push11 $(date -u +%T)] $# paths, $(du -h "$T" | cut -f1) md5 ${TM:0:12}"
r() { local i; for i in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $i: $*" | cut -c1-120; sleep 5; done; return 1; }
pids=(); for h in ${HL//,/ }; do
  ( H=${SSH_USER}@node-$h
    r timeout 240 scp $SSHO -q "$T" "$H:tp4mono/tp8s/.p11.tar" &&
    r timeout 60 scp $SSHO -q "$D/b11_expect" "$H:tp4mono/tp8s/b11/.b11_expect.new" &&
    r timeout 120 ssh $SSHO $H "cd ~/tp4mono/tp8s && [ \"\$(md5sum < .p11.tar | cut -c1-32)\" = $TM ] && tar -xf .p11.tar -C b11 --no-same-owner && rm -f .p11.tar && cd b11 && mv .b11_expect.new b11_expect && echo \"push ok \$(hostname -s) \$(date -u +%T)\"" ) 2>&1 | sed -u "s/^/[$h] /" &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
rm -f "$T"
[ $rc = 0 ] || { echo "PUSH FAIL (see above)"; exit 3; }
R=tp4mono/tp8s/b11; SP=()
for p in "$@"; do q=${p/#forge/kf}; q=${q#tp8s/}; [ -d "$B/$p" ] && SP+=("$R/${q%/}/=$B/${p%/}/") || SP+=("$R/$q=$B/$p"); done
bash "$A/parity.sh" "$HL" "${SP[@]}" "$R/b11_expect=$D/b11_expect" || { echo "PUSH FAIL: parity"; exit 7; }
# 03:28Z lesson (hold e2 presub [C] miss): b11_expect lists the WHOLE local bundle, so every listed file must also be on the
# node, not only the pushed paths -> full expect check on every node (sha256 of all listed files; read-only)
for h in ${HL//,/ }; do
  ec=$(timeout 300 ssh $SSHO "${SSH_USER}@node-$h" 'sed "s#^~/#$HOME/#" ~/tp4mono/tp8s/b11/b11_expect | awk "{print \$2\"  \"\$1}" | sha256sum -c --quiet 2>&1 | grep -c -E "FAILED|No such"' 2>/dev/null)
  [ "$ec" = 0 ] || { echo "PUSH FAIL: $h holds $ec file(s) that b11_expect lists but that differ or are missing (push the bundle paths that changed)"; exit 7; }
  echo "[push11 $(date -u +%T)] $h: all $(wc -l < "$D/b11_expect") b11_expect files match"
done
echo "[push11 $(date -u +%T)] PUSH OK"
