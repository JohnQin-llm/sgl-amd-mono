#!/bin/bash
# stage_rdma.sh (USER 05:48Z "把测试停了，不要用tcp了" via main): 1+1 cross-node RCCL smoke over RDMA (ionic_0), the only GPU work
# before main clears the next hold. node-b0 GPU1 + node-b1 GPU1 (avoids the CE-storm domains 0004 / 0001), 12-15 B image,
# xlock container with XLOCK_CTR_RDMA=1 (uverbs devices, memlock unlimited, host rdma-core 61 userspace read-only at /hostib).
# NCCL_NET=IB (no socket fallback: init fails instead), NCCL_IB_HCA=ionic_0, NCCL_IB_GID_INDEX=1 (RoCEv2 IPv4), INIT,NET logs.
# Steps: ar112 (image NCCL_MIN_NCHANNELS=112) and arun (NCCL_MIN_NCHANNELS unset, TP8K2 05:56Z). Deadline = 45 s NCCL timeout.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0
b64() { printf '%s' "$1" | base64 -w0; }
IMG=${IMG:-lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215}
FAIL='Traceback|AR_SMOKE FAIL|CHECK .* BAD|NET/Socket : Using|Using network Socket|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|HANG|refusing|not starting|core dumped'
NE='LD_LIBRARY_PATH=/hostib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} NCCL_NET=IB NCCL_IB_HCA=ionic_0 NCCL_IB_GID_INDEX=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET'
PRE='ls /dev/infiniband | tr "\n" " "; echo "memlock $(ulimit -l)"; [ -f /hostib/libibverbs.so.1 ] || { echo "refusing: no /hostib"; exit 3; };'
cmds=("$PRE env $NE python3 -u /r/ar_smoke.py" "$PRE env -u NCCL_MIN_NCHANNELS $NE python3 -u /r/ar_smoke.py")
names=(ar112 arun); touts=(180 180)
fails=(); for c in "${cmds[@]}"; do fails+=("$(b64 "$FAIL")"); done
args=(--node node-b0:1 --node node-b1:1 --image "$IMG"
      --label "yyq tp8s RDMA 1+1 RCCL smoke (ionic_0, NCCL_NET=IB) node-b0 GPU1 + node-b1 GPU1, <= 60 s a step"
      --id tp8s_rdma1p1 --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 30070 --hold-cap 900
      --names "$(IFS=,; echo "${names[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --bind "~/tp4mono/tp8s/rdma:/r:ro")
for c in "${cmds[@]}"; do args+=(--step "$c"); done
if [ "${1:-}" = --dry-print ]; then printf '%s\n' "${args[@]}"; exit 0; fi
echo "[stage_rdma $(date -u +%T)] xlock_a0 ${#cmds[@]} steps: ${names[*]}"
XLOCK_CTR_RDMA=1 XN1_PROC_ALLOW="" XN1_GATE="node-b0:0002 node-b1:0002" XN1_GATE_RELEASE=1 exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
