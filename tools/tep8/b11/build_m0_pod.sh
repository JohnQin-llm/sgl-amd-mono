#!/bin/bash
# build_m0_pod.sh: TP8X M0 probe (xnode_probe_fob2.hip 3a7cc0767f96, build_m0.sh ccc0cd5907f5) CPU-only build on node-b1 in a
# gap between holds (never beside a timed hold: refuses if one of our xlock containers runs there; chain8 waits on
# .m0build_running before its next go). Image = the np8 hold image (stage_b11 IMG, sgl-dev 12-21), no devices, --network none,
# nice 19. Output: m0build.out (gate lines) + stage_next/m0/bin/xnode_probe_fob2 (copied back from the node).
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H=${NODE_B1_SSH}
IMG=${M0_IMG:-rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221}
S=$D/stage_next/m0
say() { echo "[m0build $(date -u +%T)] $*"; }
[ "$(md5sum < $S/xnode_probe_fob2.hip | cut -c1-12)" = 3a7cc0767f96 ] && [ "$(md5sum < $S/build_m0.sh | cut -c1-12)" = ccc0cd5907f5 ] ||
  { say "REFUSE: staged M0 files are not TP8X's 3a7cc0767f96 / ccc0cd5907f5"; exit 3; }
TS=$(date -u +%m%d_%H%M%S)${M0_TAG:+_$M0_TAG}; R=tp4mono/tp8s/m0build_$TS
touch "$D/.m0build_running"
trap 'rm -f "$D/.m0build_running"' EXIT
# (08:2xZ) a KEPT xlock container (hang marker; only docker-init + 'sleep infinity' left) is not a timed hold: count only
# xlock containers with any other process
busy=$(timeout 60 ssh $SSHO $H 'n=0; for c in $(docker ps --format "{{.Names}}" | grep "^yyq_xl_"); do
  docker top $c -o args 2>/dev/null | tail -n +2 | grep -vqxE "/sbin/docker-init -- sleep infinity|sleep infinity" && n=$((n+1)); done; echo $n')
[ "${busy:-1}" = 0 ] || { say "REFUSE: node-b1 runs ${busy:-?} of our xlock containers with live steps (timed hold?)"; exit 4; }
timeout 60 ssh $SSHO $H "mkdir -p $R && docker image inspect -f '{{.Id}}' $IMG | cut -c8-19" || { say "STOP: image $IMG missing on node-b1"; exit 5; }
timeout 120 scp $SSHO -q $S/xnode_probe_fob2.hip $S/build_m0.sh "$H:$R/" || { say "STOP: scp"; exit 5; }
say "build on node-b1 in $R (image $IMG)"
timeout 1080 ssh $SSHO $H "cd ~/$R && timeout 1000 nice -n 19 docker run --rm --name yyq_m0build_$TS --network none --ulimit core=0 \
  -e HIP_VISIBLE_DEVICES=-1 -v ~/$R:/x -w /x $IMG bash /x/build_m0.sh /x" > m0build.out 2>&1; rc=$?
say "build rc=$rc"
mkdir -p $S/bin
timeout 120 scp $SSHO -q "$H:$R/bin/xnode_probe_fob2" $S/bin/ && say "binary $(md5sum < $S/bin/xnode_probe_fob2 | cut -c1-12) -> $S/bin/"
grep -E '^(hipcc|== |G[0-9]|   kernels|     [0-9]+ k_|BUILD_)' m0build.out | cut -c1-220
exit $rc
