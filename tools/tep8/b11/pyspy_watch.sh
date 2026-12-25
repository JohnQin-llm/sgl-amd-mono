#!/bin/bash
# pyspy_watch.sh <hold id> [step=s5ec]: main 06:4xZ approval S5_SHUT_PYSPY (for TP8K2's shutdown root cause): ONE read-only
# py-spy dump of each of OUR scheduler ranks (TP-tagged pids in our own server log), on both nodes, 8 s after node 0's session
# logs "stopping own server pid" for that step; bounded 10 s a rank; output -> the hold's step dir on each node
# (the step dir is root-owned: written to the xlock hold dir ~/tp4mono/xn1/run_<hold>/pyspy_<step>_n<NR>.txt). Nothing is signalled; a dump that fails (ptrace permission, rank gone) is just recorded.
set -u
HID=${1:?hold id}; ST=${2:-s5ec}
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H=(${NODE_B0_SSH} ${NODE_B1_SSH})
WD="tp4mono/tp8s/b11/kf/logs/serve/${HID}_$ST"; CTR="yyq_xl_$HID"; OD="tp4mono/xn1/run_$HID"
say() { echo "[pyspy $(date -u +%T)] $*"; }
t0=$(date +%s)
[ "${PYSPY_NOW:-0}" = 1 ] && l="$(date -u +%FT%TZ) [s5 node 0] stopping own server pid (PYSPY_NOW replay)"
while [ -z "${l:-}" ]; do
  l=$(timeout 30 ssh $SSHO ${H[0]} "grep -m1 'stopping own server pid' ~/$WD/session_n0.log 2>/dev/null")
  [ -n "$l" ] && break
  timeout 30 ssh $SSHO ${H[0]} "grep -qE 'RESULT s5 node0' ~/$WD/session_n0.log 2>/dev/null" && { say "node 0 ended without a stop line: no dump"; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt 7200 ] && { say "no node-0 stop within 2 h: no dump"; exit 0; }
  sleep 2
done
ts=$(echo "$l" | grep -oE '^[0-9T:-]+Z'); te=$(( $(date -u -d "$ts" +%s) + 8 )); now=$(date +%s)
say "node 0 stop at $ts; dump at +8 s ($(( te - now )) s from now)"
[ $te -gt $now ] && sleep $(( te - now ))
for n in 0 1; do
  ( timeout 120 ssh $SSHO ${H[$n]} "pids=\$(grep -oE 'TP[0-9]+ EP[0-9]+ PID[0-9]+' ~/$WD/server_n$n.log | sed -E 's/.*PID//' | sort -u | tr '\n' ' ')
      { echo \"# py-spy dump (read-only) $(date -u +%FT%TZ) node $n ranks: \$pids\"
        for p in \$pids; do echo \"## pid \$p\"; timeout 15 docker exec $CTR sh -c \"timeout 10 py-spy dump --pid \$p 2>&1 || echo 'py-spy rc '\\\$?\"; done
      } > ~/$OD/pyspy_${ST}_n$n.txt 2>&1; echo \"node $n: \$(grep -c '^## pid' ~/$OD/pyspy_${ST}_n$n.txt) ranks, \$(grep -c 'Thread' ~/$OD/pyspy_${ST}_n$n.txt) thread stacks, \$(wc -l < ~/$OD/pyspy_${ST}_n$n.txt) lines -> ~/$OD/pyspy_${ST}_n$n.txt\"" 2>&1 | sed "s/^/[pyspy n$n] /" ) &
done
wait
say "done"
