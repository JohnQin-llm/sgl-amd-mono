#!/bin/bash
# stage_fab44.sh (USER 06:1xZ "先跑4+4，通过后BP走fabric", main 06:1xZ): guarded 4+4 RCCL fabric smoke on all 8 GPUs of node-b0 + node-b1.
# Plain torch (no torchrun agent: 4 plain processes a node, so nothing ever signals a rank), default cuMem (RCCL picks
# P2P/CUMEMMNNVL itself), NCCL_DEBUG=INFO INIT,P2P,NET, NCCL_MIN_NCHANNELS unset, NCCL timeout 45 s = the deadline, step <= 60 s.
# AR 16K/128K/1M/16M/64M/256M + AG 16K. S1 pre/post (lanes, klog IMPORT/NPA/XA/LSDMA/SMU/UE/reset patterns, amended CE rule,
# fabric diff). The xlock watchdog never kills: a stuck rank is reported (m_hang), not killed. Rank logs live in /xrun (run dir).
# PASS (fab44_check.py on both step logs) = every cross-node channel via P2P/CUMEMMNNVL + MNNVL clique of 8 + CHECK OK x8.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0
b64() { printf '%s' "$1" | base64 -w0; }
IMG=${IMG:-lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215}
FAIL='Traceback|AR_SMOKE FAIL|CHECK .* BAD|Watchdog caught|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|core dumped|IMPORT:|NPA-|XA import|LSDMA|SMU: |refusing'
SZ='AR_SIZES=ar:16K:100,ag:16K:100,ar:128K:50,ar:1M:30,ar:16M:10,ar:64M:5,ar:256M:3'
NE='NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P,NET'
CMD='[ -f /r/ar_fab.py ] || { echo "refusing: no /r/ar_fab.py"; exit 3; }; pids=""; for i in 0 1 2 3; do env -u NCCL_MIN_NCHANNELS -u NCCL_CUMEM_ENABLE -u NCCL_MNNVL_ENABLE '"$NE $SZ"' RANK=$((XLOCK_RANK_BASE + i)) LOCAL_RANK=$i WORLD_SIZE=$XLOCK_WORLD python3 -u /r/ar_fab.py > /xrun/fab_r$((XLOCK_RANK_BASE + i)).log 2>&1 & pids="$pids $!"; done; rc=0; for p in $pids; do wait $p || rc=$?; done; for i in 0 1 2 3; do sed "s/^/[r$((XLOCK_RANK_BASE + i))] /" /xrun/fab_r$((XLOCK_RANK_BASE + i)).log; done; exit $rc'
args=(--node node-b0:0-3 --node node-b1:0-3 --image "$IMG"
      --label "yyq tp8s guarded 4+4 RCCL fabric smoke (all 8 GPUs, default cuMem/MNNVL, <= 60 s)"
      --id tp8s_fab44 --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 30080 --hold-cap 600
      --names fab44 --timeouts 60 --failons "$(b64 "$FAIL")" --bind "~/tp4mono/tp8s/rdma:/r:ro" --step "$CMD")
if [ "${1:-}" = --dry-print ]; then printf '%s\n' "${args[@]}"; exit 0; fi
echo "[stage_fab44 $(date -u +%T)] xlock_a0 1 step: fab44"
XN1_PROC_ALLOW="" XN1_GATE="node-b0:0001 node-b0:0002 node-b0:0003 node-b0:0004 node-b1:0001 node-b1:0002 node-b1:0003 node-b1:0004" XN1_GATE_RELEASE=1 \
  exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
