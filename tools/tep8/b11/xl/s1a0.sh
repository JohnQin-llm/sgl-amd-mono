#!/bin/bash
# s1.sh (TP8S A0 copy for node-a0 + node-a1: hosts, accels 16-19 / 28-31, vpod 7/24, 05/08 window, 12-15 image, all 4 GPU
# domains in the FLAT gate (A0 5-min rule in xn1_s1.py)) [--prev auto|none|DIR] [--lockmode info|free|held] [--tag T] [--cache FILE]: xn1's read-only S1 on BOTH pod
# nodes. One ssh per node stages xnode_precheck.sh + xn1_s1.py (tar) and starts the check DETACHED on the node
# (nohup setsid; it survives a dropped ssh session), output in ~/tp4mono/xn1/s1out/<ts>_<tag>.out (a few KB; the
# snapshot dir is bounded too); then one fetch per node every 60 s until "RC=" appears (max 6 min). Local copy: logs/s1_<ts>_<tag>.log. Exit 0 only if both "S1 OK".
set -u
D=$(cd "$(dirname "$0")" && pwd)
PREVM=auto; LOCKMODE=info; TAG=s1; CACHE=""
while [ $# -gt 0 ]; do case $1 in
  --prev) PREVM=$2; shift 2 ;; --lockmode) LOCKMODE=$2; shift 2 ;; --tag) TAG=$2; shift 2 ;; --cache) CACHE=$2; shift 2 ;;
  *) echo "unknown $1"; exit 2 ;; esac; done
m=$((10#$(date -u +%H) * 60 + 10#$(date -u +%M)))
# the detached on-node check runs under `timeout 540`, so a start before 14:10Z ends by 14:19Z (followers end by 14:20Z)
{ [ $m -ge 870 ] || [ $m -lt 140 ]; } || { echo "refusing: A0 S1 starts only 14:30Z-02:20Z (now $(date -u +%H:%MZ))"; exit 6; }
IMAGE=${IMAGE:-lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215}
SSHO=(-o BatchMode=yes -o ConnectTimeout=30 -o LogLevel=ERROR -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o ControlMaster=no -o ControlPath=none)
TS=$(date -u +%m%d_%H%M%S); OUT=tp4mono/xn1/s1out/${TS}_$TAG.out
mkdir -p "$D/logs"; LOG=$D/logs/s1_${TS}_$TAG.log
TGZ=$(mktemp); tar czf "$TGZ" -C "$D" xnode_precheck.sh xn1_s1.py dmesgw.sh   # dmesgw.sh + its writer ride along
# sshd on pod is strained: at most one retry, 30-40 s later, only on an ssh-level failure (rc 255)
rs() { local n; for n in 1 2; do timeout "$1" ssh "${SSHO[@]}" "${@:2}"; local rc=$?; [ $rc = 255 ] || return $rc; [ $n = 2 ] || sleep $((30 + RANDOM % 10)); done; return 255; }
start() {  # host accels
  local h=${SSH_USER}@node-$1 acc=$2 pv="PREV="
  case $PREVM in auto) pv='PREV=$(ls -1d ~/tp4mono/xn1/s1/*/ 2>/dev/null | tail -1); PREV=${PREV%/}' ;; none) ;; *) pv="PREV=$PREVM" ;; esac
  rs 60 "$h" "mkdir -p ~/tp4mono/xn1/s1out ~/tp4mono/tp8s/s1k && cd ~/tp4mono/tp8s/s1k && tar xzf - && { nohup setsid bash -c '$pv; export PREV; \
    EXP_VPOD=7 EXP_VSIZE=24 EXP_PPOD=37daf93c EXP_LANES=ffffffffffffffffff EXP_ACCELS=\"$acc\" EXP_PAIR_ACCELS=\"16 17 18 19 28 29 30 31\" IMAGE=$IMAGE \
    LOCKMODE=$LOCKMODE TAG=$TAG FLAT_GPUS=\"0001 0002 0003 0004\" CACHE_EXPECT=$CACHE timeout -s TERM 540 bash ~/tp4mono/tp8s/s1k/xnode_precheck.sh; \
    echo RC=\$?' > ~/$OUT 2>&1 < /dev/null & } && echo started" < "$TGZ"
}
start node-a0 "16 17 18 19" > "$LOG.a" 2>&1 & pa=$!
start node-a1 "28 29 30 31" > "$LOG.b" 2>&1 & pb=$!
wait $pa; wait $pb; rm -f "$TGZ"
grep -q started "$LOG.a" && grep -q started "$LOG.b" || { cat "$LOG.a" "$LOG.b"; echo "S1 PAIR MISS: could not start on both nodes"; exit 1; }
ra=""; rb=""
for i in 1 2 3 4 5 6; do
  sleep 60
  [ -z "$ra" ] && { rs 60 ${NODE_A0_SSH} "cat ~/$OUT" > "$LOG.a" 2>&1; grep -q '^RC=' "$LOG.a" && ra=$(sed -n 's/^RC=//p' "$LOG.a"); }
  [ -z "$rb" ] && { rs 60 ${NODE_A1_SSH} "cat ~/$OUT" > "$LOG.b" 2>&1; grep -q '^RC=' "$LOG.b" && rb=$(sed -n 's/^RC=//p' "$LOG.b"); }
  [ -n "$ra" ] && [ -n "$rb" ] && break
done
{ echo "=== node-a0 rc=${ra:-?}"; cat "$LOG.a"; echo "=== node-a1 rc=${rb:-?}"; cat "$LOG.b"; } > "$LOG"; rm -f "$LOG.a" "$LOG.b"
cat "$LOG"
echo "S1 PAIR $( [ "$ra" = 0 ] && [ "$rb" = 0 ] && echo OK || echo MISS ) $(date -u +%FT%TZ) log $LOG (node file ~/$OUT)"
[ "$ra" = 0 ] && [ "$rb" = 0 ]
