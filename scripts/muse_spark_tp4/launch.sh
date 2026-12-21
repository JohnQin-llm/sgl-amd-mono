#!/bin/bash
# Muse Spark Open 816B (Quark MXFP4) + DFlash2 on 4x MI455X (gfx1250, SPX), TP4 / EP4: SGLang with the sgl-amd-mono
# TP4 monokernels, as served at the three AgentX points.
#
#   launch.sh c1|c8|c32
#
# Run it inside the serving container (README: image, overlay of the SGLang branch, devices), all 4 GPUs visible.
#   c1   one request at a time (MRR 1, decode graph bs 1), every decode step on the monokernel graph.
#   c8   MRR 1 as c1, with the c=8 scheduler flags (prefill-decode interval 128, stream interval 40).
#   c32  MRR 8, decode graphs up to bs 8: the monokernel graph at 1-2 running requests, the stock path at 3-8.
# Environment:
#   MODEL, DRAFT   checkpoint directories (Muse-Spark-Open-816B-A42B-Quark-MXFP4, Muse-Spark-Open-DFlash2)
#   PORT           server port (30000)
#   MONO_SRC       sgl-amd-mono checkout put on PYTHONPATH (default: this script's repository)
#   SIM            1 (default): InferenceX golden simulated acceptance 4.05, benchmarks only; 0: real acceptance
#                  (any accuracy or quality check)
#   EXTRA_ARGS     extra server flags
#   DRY_RUN=1      print the server environment and command instead of starting it
set -eu
POINT=${1:?usage: launch.sh c1|c8|c32}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MONO_SRC=${MONO_SRC:-$(cd "$HERE/../.." && pwd)}
MODEL=${MODEL:?set MODEL to the Muse-Spark-Open-816B-A42B-Quark-MXFP4 checkpoint directory}
DRAFT=${DRAFT:?set DRAFT to the Muse-Spark-Open-DFlash2 checkpoint directory}
PORT=${PORT:-30000}
SERVED_NAME=${SERVED_NAME:-amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4}

export HF_HUB_OFFLINE=1 SGLANG_TIMEOUT_KEEP_ALIVE=900 SGLANG_WARMUP_TIMEOUT=1800 PYTHONNOUSERSITE=1
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
export PYTHONPATH=$MONO_SRC${PYTHONPATH:+:$PYTHONPATH}
set -a
. "$HERE/env/mono.env"
case $POINT in
  c1 | c8) . "$HERE/env/c1_c8.env" ;;
  c32) CFG_DIR=$HERE/cfg; . "$HERE/env/c32.env" ;;
  *) echo "unknown point $POINT (c1, c8 or c32)" >&2; exit 2 ;;
esac
set +a
case $POINT in
  c1)
    SCHED=(--max-running-requests 1 --cuda-graph-max-bs-decode 1 --chunked-prefill-size 16384
      --prefill-decode-interval 0 --stream-interval 20) ;;
  c8)
    export SGLANG_OPT_SCHEDULER_SHM_SYNC=1 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0
    SCHED=(--max-running-requests 1 --cuda-graph-max-bs-decode 1 --chunked-prefill-size 16384
      --prefill-decode-interval 128 --prefill-decode-interval-min-bs 1 --disable-cuda-graph-padding --stream-interval 40) ;;
  c32)
    export SGLANG_OPT_SCHEDULER_SHM_SYNC=1 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0
    SCHED=(--max-running-requests 8 --cuda-graph-max-bs-decode 8 --chunked-prefill-size 8192
      --prefill-decode-interval 64 --min-free-slots-delay 4 --disable-cuda-graph-padding --stream-interval 20) ;;
esac
if [ "${SIM:-1}" = 1 ]; then
  export SGLANG_SIMULATE_ACC_LEN=4.05 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi

CMD=(python3 -m sglang.launch_server --model-path "$MODEL"
  --tp-size 4 --ep-size 4 --attention-backend aiter --page-size 16 --kv-cache-dtype fp8_e4m3
  --mem-fraction-static 0.95 "${SCHED[@]}" --schedule-policy shortest-prefill-first
  --swa-full-tokens-ratio 0.2 --cuda-graph-max-bs-prefill 8192 --cuda-graph-backend-prefill breakable
  --scheduler-recv-interval 1 --tokenizer-worker-num 4
  --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT"
  --speculative-draft-attention-backend triton --speculative-num-draft-tokens 8 --speculative-draft-window-size 2048
  --mm-attention-backend triton_attn --reasoning-parser muse --tool-call-parser muse --watchdog-timeout 1800
  --served-model-name "$SERVED_NAME" --enable-metrics --random-seed 42 --enable-amd-monokernel ${EXTRA_ARGS:-}
  --host 0.0.0.0 --port "$PORT")

if [ "${DRY_RUN:-0}" = 1 ]; then
  env | grep -E '^(SGLANG|AITER_CONFIG|HSA_|HF_HUB|PYTHONNOUSERSITE|PYTHONPATH)' | sort
  echo "${CMD[*]}"
  exit 0
fi
cd /tmp
exec "${CMD[@]}"
