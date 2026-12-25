#!/bin/bash
# relay58.sh = relay11.sh for the node-a0/08 pair (window 14:30-02:30Z, hosts node-a0,node-a1), TP8S 12-24 15:0xZ
# relay11.sh: put TP8S's 11/12 bundle on node-b0 AND node-b1 at the window open (user ~00:25Z via main; refuses outside
# 02:30-14:30Z). No GPU, no container, nothing shared touched: everything lands under OUR root R11=~/tp4mono/tp8s/b11
#   kf/   = /k in every container (pylib FlyDSL 0.5.0, canon cgwrap, trees, lane kits; caches compiled there later)
#   h3/   = /w/t8 (mono tree = TP8K v2 fcab9fd, work = S4 kit, cache = the 05/08 caches, kept only as the digest reference)
#   xn1kit/ (fob probe sources), cpuc.sh (CPU canon compile container), b11_expect (precheck expect file for every hold)
# Then parity.sh: both nodes == each other == the local bundle for every dir (rc 7 on any diff, nothing runs after).
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))  # TP8S 15:0xZ: node-a0/08 window 14:30-02:30Z
# B11_PREP=1: user 02:0xZ via main, verbatim "node-b0/12 没开窗也可以上去准备环境" (env prep before 02:30Z: relay, parity, images,
# containers, CPU-only compiles; NO GPU touch). RELAY_HOSTS: subset (default both).
[ $m -ge 870 ] || [ $m -lt 150 ] || { echo "refusing: $(date -u +%T) is outside the 05/08 window 14:30-02:30Z"; exit 6; }
HL=${RELAY_HOSTS:-node-a0,node-a1}
bash "$D/mkexpect11.sh" || { echo "RELAY FAIL: expect file"; exit 3; }
T=/tmp/tp8s_b11_$$.tar
# pylib (274 MB) is NOT sent: ~/tp4mono/forge/pylib on 11/12 == ours file for file (parity 02:13Z, 344 files); copied node-side
tar -C "$B" -cf "$T" --exclude=forge/pylib --transform='s#^forge#kf#' --transform='s#^tp8s/##' --transform='s#^tp8s$#.#' forge tp8s || { echo "RELAY FAIL: tar"; exit 3; }
echo "[relay11 $(date -u +%T)] bundle $(du -h "$T" | cut -f1) md5 $(md5sum < "$T" | cut -c1-12)"
r() { local i; for i in 1 2 3 4 5 6 7 8; do "$@" && return 0; echo "retry $i: $*" | cut -c1-120; sleep 6; done; return 1; }  # pod sshd resets (kex) are intermittent
# 10 MB parts (a long single scp was reset every time 02:0xZ): each part retried alone, then cat + md5 == local on the node
TM=$(md5sum < "$T" | cut -c1-32); split -b 10M -d -a 2 "$T" "$T.part." || { echo "RELAY FAIL: split"; exit 3; }
pids=(); for h in ${HL//,/ }; do
  ( H=${SSH_USER}@node-$h
    r timeout 60 ssh $SSHO $H 'mkdir -p ~/tp4mono/tp8s/b11 ~/tp4mono/tp8s/.b11p && rm -f ~/tp4mono/tp8s/.b11p/[0-9][0-9]' &&
    for p in "$T".part.*; do r timeout 240 scp $SSHO -q "$p" "$H:tp4mono/tp8s/.b11p/${p##*.}" || exit 1; echo "part ${p##*.} $(date -u +%T)"; done &&
    r timeout 300 ssh $SSHO $H "cd ~/tp4mono/tp8s && cat .b11p/[0-9][0-9] > .b11_bundle.tar && [ \"\$(md5sum < .b11_bundle.tar | cut -c1-32)\" = $TM ] && rm -f .b11p/[0-9][0-9] && rmdir .b11p && tar -xf .b11_bundle.tar -C b11 --no-same-owner && rm -f .b11_bundle.tar && { [ -d b11/kf/pylib ] || cp -a ~/tp4mono/forge/pylib b11/kf/pylib; } && echo extracted md5 ${TM:0:12}" &&
    r timeout 60 scp $SSHO -q "$D/b11_expect" "$H:tp4mono/tp8s/b11/.b11_expect.new" &&
    r timeout 60 ssh $SSHO $H 'cd ~/tp4mono/tp8s/b11 && mv .b11_expect.new b11_expect && echo "relay ok $(hostname) $(date -u +%T)"' ) 2>&1 | sed -u "s/^/[$h] /" &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
rm -f "$T" "$T".part.*
[ $rc = 0 ] || { echo "RELAY FAIL (see above)"; exit 3; }
R=tp4mono/tp8s/b11
bash "$A/parity.sh" "$HL" "$R/kf/=$B/forge/" "$R/h3/=$B/tp8s/h3/" "$R/xn1kit/=$B/tp8s/xn1kit/" "$R/cpuc.sh=$B/tp8s/cpuc.sh" \
  "$R/b11_expect=$D/b11_expect" || { echo "RELAY FAIL: parity"; exit 7; }
echo "[relay11 $(date -u +%T)] RELAY OK"
