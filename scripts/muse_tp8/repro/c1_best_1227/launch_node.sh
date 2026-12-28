#!/usr/bin/env bash
# TEP8 c=1 (2026-12-27): the server on one node of two; start both nodes within a minute of each other. Same image, the
# SGLang tree with the VFOLD and sparse block-verification commits, this checkout, FlyDSL 0.5.0.
# Required: NODE_RANK (0 serves HTTP), DIST_INIT (<node-0 IP>:<port>, the same on both), NCCL_SOCKET_IFNAME (bootstrap
# NIC; the collectives use the fabric).
# Optional: MODEL, DRAFT, PORT (30300), SIM (1: simulated acceptance at the golden AL of the server's verifier, for
# benchmarks; 0: real acceptance), BLOCK_VERIFY (1: --speculative-use-block-verification), CACHE_ROOT (/k/cache), FLYDSL_CACHE,
# FLYDSL_PYLIB (a dir holding flydsl 0.5.0), ADMIN_KEY, DRY_RUN=1 (print the resolved env and command only).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPRO=$(cd "$HERE/.." && pwd)
TREE=$(cd "$HERE/../../../.." && pwd)
: "${NODE_RANK:?0 on the head node, 1 on the other}" "${DIST_INIT:?<node-0 IP>:<port>}" "${NCCL_SOCKET_IFNAME:?front-end NIC}"
MODEL=${MODEL:-/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4}
DRAFT=${DRAFT:-/models/Muse-Spark-Open-DFlash2}
PORT=${PORT:-30300}
SIM=${SIM:-1}
BLOCK_VERIFY=${BLOCK_VERIFY:-1}
CACHE_ROOT=${CACHE_ROOT:-/k/cache}
FLYDSL_CACHE=${FLYDSL_CACHE:-$CACHE_ROOT/flydsl_c1_best_1227}

# a caller's knob families out; the image's own ENV stays
for v in $(env | sed -n -E 's/^((SGLANG_AMD_MONO_|SGLANG_SIMULATE_|SGLANG_MUSE_|SGLANG_OPT_|SGLANG_PF_|FLYDSL_|MUSE_|TPN_|AG_|LLVM_GFX1250_|COMPILE_)[A-Za-z0-9_]*)=.*/\1/p'); do unset "$v"; done
unset PYTHONPATH GPU_ARCHS NCCL_DEBUG NCCL_DEBUG_SUBSYS

set -a
TRITON_CACHE_DIR=$CACHE_ROOT/s5_triton_1215
TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/s5_inductor_1215
. "$REPRO/env/bstack_th1_noh1.env"
. "$REPRO/env/tep8_s5_b_mono_d5.env"  # MUSE_DEADLINE_S=5
set +a
export SGLANG_AMD_MONO_MUSE_TP=8 SGLANG_RECORD_STEP_TIME=1 SGLANG_FOLLOWER_SUPERVISOR=1
export HF_HUB_OFFLINE=1 SGLANG_WARMUP_TIMEOUT=1800 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 SGLANG_TIMEOUT_KEEP_ALIVE=900
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 FLYDSL_RUNTIME_CACHE_DIR=$FLYDSL_CACHE
export PYTHONPATH=${FLYDSL_PYLIB:+$FLYDSL_PYLIB:}$TREE
# cross-node RCCL over the fabric, not TCP sockets: SGLang sets NCCL_CUMEM_ENABLE=0 when it is unset
export NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1 GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$NCCL_SOCKET_IFNAME}
unset NCCL_MIN_NCHANNELS
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET  # observe-only: the transport in the server log
export ARM_ENV=$HERE/arm.env

XARGS="--max-total-tokens 14647408 --port $PORT"
[ "$BLOCK_VERIFY" = 1 ] && XARGS="$XARGS --speculative-use-block-verification"
[ -n "${ADMIN_KEY:-}" ] && XARGS="$XARGS --admin-api-key $ADMIN_KEY"
LENV=(MODEL="$MODEL" DRAFT="$DRAFT" MONO_SRC="$TREE" NODE_RANK="$NODE_RANK" NNODES=2 DIST_INIT="$DIST_INIT" PORT="$PORT" SIM="$SIM"
  EXTRA_ARGS="$XARGS")
if [ "${DRY_RUN:-0}" = 1 ]; then
  exec env "${LENV[@]}" DRY_RUN=1 bash "$TREE/scripts/muse_spark_tp4/launch_tep8.sh" c1
fi
mkdir -p "$FLYDSL_CACHE" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
cd /tmp
exec env "${LENV[@]}" bash "$TREE/scripts/muse_spark_tp4/launch_tep8.sh" c1
