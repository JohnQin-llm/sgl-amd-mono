#!/bin/bash
# Muse Spark Open 816B (Quark MXFP4) + DFlash2, TEP8: TP 8 dense + EP 8 experts over 2 nodes x 4 MI455X (gfx1250, SPX),
# SGLang with the sgl-amd-mono monokernels. launch.sh (the TP4 served launch) with only these changes:
#   --tp-size 8 --ep-size 8, --nnodes 2 --node-rank $NODE_RANK --dist-init-addr $DIST_INIT, --cuda-graph-max-bs-decode 1
#   (c=1 only), env/mono_tep8.env (env/mono.env with SGLANG_AMD_MONO_MUSE_TP=8). env/sglang.env unchanged.
#
#   launch_tep8.sh [c1]     run on both nodes (same image, same overlay, same MONO_SRC), NODE_RANK 0 and 1
#
# Environment (as launch.sh, plus):
#   NODE_RANK      0 on the head node (serves HTTP), 1 on the other
#   DIST_INIT      host:port of node 0's torch.distributed rendezvous (both nodes the same)
#   NNODES         2
#   MODEL, DRAFT, PORT, MONO_SRC, HIP_VISIBLE_DEVICES (the node's 4 GPUs), SIM, EXTRA_ARGS, DRY_RUN as launch.sh
set -eu
case ${1:-} in
  "" | c1) ;;
  *) echo "unknown point $1 (TEP8: c1 only)" >&2; exit 2 ;;
esac
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MONO_SRC=${MONO_SRC:-$(cd "$HERE/../.." && pwd)}
MODEL=${MODEL:?set MODEL to the Muse-Spark-Open-816B-A42B-Quark-MXFP4 checkpoint directory}
DRAFT=${DRAFT:?set DRAFT to the Muse-Spark-Open-DFlash2 checkpoint directory}
PORT=${PORT:-30000}
NNODES=${NNODES:-2}
NODE_RANK=${NODE_RANK:?set NODE_RANK (0 on the head node, 1 on the other)}
DIST_INIT=${DIST_INIT:?set DIST_INIT to node 0 host:port}
MRR=${MRR:-1}
SERVED_NAME=${SERVED_NAME:-amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4}

export HF_HUB_OFFLINE=1 SGLANG_TIMEOUT_KEEP_ALIVE=900 SGLANG_WARMUP_TIMEOUT=1800 PYTHONNOUSERSITE=1
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 SGLANG_OPT_SCHEDULER_SHM_SYNC=1
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3}
export PYTHONPATH=$MONO_SRC${PYTHONPATH:+:$PYTHONPATH}
CFG_DIR=$HERE/cfg
set -a
. "$HERE/env/mono_tep8.env"
. "$HERE/env/sglang.env"
[ -z "${ARM_ENV:-}" ] || . "$ARM_ENV"  # an A/B arm's overrides, sourced last
set +a
SCHED=(--max-running-requests "$MRR" --cuda-graph-max-bs-decode 1 --chunked-prefill-size 8192
  --prefill-decode-interval 64 --min-free-slots-delay 1 --disable-cuda-graph-padding --stream-interval 20)
CMD=(python3 -m sglang.launch_server --model-path "$MODEL"
  --tp-size 8 --ep-size 8 --nnodes "$NNODES" --node-rank "$NODE_RANK" --dist-init-addr "$DIST_INIT" --attention-backend aiter --page-size 16 --kv-cache-dtype fp8_e4m3
  --mem-fraction-static 0.95 "${SCHED[@]}" --schedule-policy shortest-prefill-first
  --swa-full-tokens-ratio 0.2 --cuda-graph-max-bs-prefill 8192 --cuda-graph-backend-prefill breakable
  --scheduler-recv-interval 1 --tokenizer-worker-num 4
  --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT"
  --speculative-draft-attention-backend triton --speculative-num-draft-tokens 8 --speculative-draft-window-size 2048
  --mm-attention-backend triton_attn --reasoning-parser muse --tool-call-parser muse --watchdog-timeout 1800
  --served-model-name "$SERVED_NAME" --enable-metrics --random-seed 42 --enable-amd-monokernel ${EXTRA_ARGS:-}
  --host 0.0.0.0 --port "$PORT")
# SIM=1: the benchmark's golden acceptance length for these server flags (golden_sim_al.py)
if [ "${SIM:-1}" = 1 ]; then
  SIM_AL=$(python3 "$HERE/golden_sim_al.py" --explain --server-args "${CMD[*]}") || { echo "launch_tep8: no golden AL for these flags" >&2; exit 5; }
  export SGLANG_SIMULATE_ACC_LEN=$SIM_AL SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi

if [ "${DRY_RUN:-0}" = 1 ]; then
  env | grep -E '^(SGLANG|AITER_CONFIG|HSA_|HIP_VISIBLE_DEVICES|HF_HUB|PYTHONNOUSERSITE|PYTHONPATH)' | sort
  echo "${CMD[*]}"
  exit 0
fi
cd /tmp
exec "${CMD[@]}"
