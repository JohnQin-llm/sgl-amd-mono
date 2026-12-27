#!/usr/bin/env bash
# Best TEP8 c=1 configuration (measured 2026-12-26): the server on ONE node of two. NODE_RANK=0 on the head node (it
# serves HTTP), NODE_RANK=1 on the other. Both nodes: the same image with the same SGLang files (apply_sglang.sh), this
# same checkout as the mono tree, FlyDSL 0.5.0. Start both within a minute of each other.
#
# This is the environment of the measured session step without its lock / log / gate machinery, in the session's
# order. The server itself is started by the tree's scripts/muse_spark_tp4/launch_tep8.sh (point c1), which sources
# env/mono_tep8.env, env/sglang.env and then $ARM_ENV (arm.env) with set -a AFTER everything below.
#
#   DRY_RUN=1 ... bash launch_node.sh   prints the resolved env and command (no server) and checks them: the
#                                       SGLANG_AMD_MONO_ lines must equal word.txt, and every SGLANG* line must equal
#                                       the served one in served_env.txt (paths excepted). Run it once on each node.
#
# Required:  NODE_RANK, DIST_INIT (<node-0 front-end IP>:<port>, the same on both nodes), NCCL_SOCKET_IFNAME (front-end
#            NIC, bootstrap only; collectives go over the fabric)
# Optional:  MODEL, DRAFT (checkpoint dirs), PORT (30300), SIM (1 = simulated acceptance 4.05, the bench; 0 = real
#            acceptance, for GSM8K), CACHE_ROOT (/k/cache), FLYDSL_CACHE (the FlyDSL runtime cache dir; use a new one for
#            this config), FLYDSL_PYLIB (a dir holding flydsl 0.5.0, prepended to PYTHONPATH as measured), ADMIN_KEY
#            (optional --admin-api-key), HIP_VISIBLE_DEVICES (0,1,2,3)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPRO=$(cd "$HERE/.." && pwd)
TREE=$(cd "$HERE/../../../.." && pwd)
: "${NODE_RANK:?0 on the head node, 1 on the other}"
: "${DIST_INIT:?<node-0 front-end IP>:<port>, the same on both nodes}"
: "${NCCL_SOCKET_IFNAME:?the front-end NIC (RCCL / gloo bootstrap only)}"
MODEL=${MODEL:-/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4}
DRAFT=${DRAFT:-/models/Muse-Spark-Open-DFlash2}
PORT=${PORT:-30300}
SIM=${SIM:-1}
CACHE_ROOT=${CACHE_ROOT:-/k/cache}
FLYDSL_CACHE=${FLYDSL_CACHE:-$CACHE_ROOT/flydsl_c1_best_1226}
ARM_ENV=$HERE/arm.env

# 1. drop the knob families a caller may have exported (as the session does); the image's own ENV stays
for v in $(env | sed -n -E 's/^((SGLANG_AMD_MONO_|SGLANG_SIMULATE_|SGLANG_MUSE_|SGLANG_OPT_|SGLANG_PF_|FLYDSL_|MUSE_|TPN_|AG_|LLVM_GFX1250_|COMPILE_)[A-Za-z0-9_]*)=.*/\1/p'); do unset "$v"; done
unset PYTHONPATH GPU_ARCHS NCCL_DEBUG NCCL_DEBUG_SUBSYS

# 2. the session's env files, in its order (set -a): startup caches, the SGLang session env, the mono deadline word
SGLENV=$REPRO/env/bstack_th1_noh1.env
grep -qvE '^(SGLANG_[A-Z0-9_]+=[^ ]+|#.*|)$' "$SGLENV" && { echo "refusing: $SGLENV has non-SGLANG lines" >&2; exit 64; }
set -a
TRITON_CACHE_DIR=$CACHE_ROOT/s5_triton_1215          # = ../env/tep8_s5_b_startup.env with CACHE_ROOT=/k/cache
TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/s5_inductor_1215
. "$SGLENV"
. "$REPRO/env/tep8_s5_b_mono_d5.env"                 # MUSE_DEADLINE_S=5
set +a

# 3. session exports
export SGLANG_AMD_MONO_MUSE_TP=8 SGLANG_RECORD_STEP_TIME=1
export HF_HUB_OFFLINE=1 SGLANG_TIMEOUT_KEEP_ALIVE=900 SGLANG_WARMUP_TIMEOUT=1800 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 FLYDSL_RUNTIME_CACHE_DIR=$FLYDSL_CACHE
export PYTHONPATH=${FLYDSL_PYLIB:+$FLYDSL_PYLIB:}$TREE
[ "$SIM" = 1 ] && export SGLANG_SIMULATE_ACC_LEN=4.05 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token

# 4. transport: cross-node RCCL over the fabric (P2P/CUMEMMNNVL), never TCP sockets. SGLang writes NCCL_CUMEM_ENABLE=0
#    when it is unset (-> sockets); the image sets NCCL_MIN_NCHANNELS=112: both overridden exactly as measured.
#    NCCL_DEBUG INIT,NET is observe-only (the transport proof in the server log).
export NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1
unset NCCL_MIN_NCHANNELS
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$NCCL_SOCKET_IFNAME}

# 5. node-1 follower supervisor (clean teardown when node 0 stops; in the SGLang files' engine.py)
export SGLANG_FOLLOWER_SUPERVISOR=1

# 6. the arm env: NEXTL_FD must stay 0 (it can deadlock on short contexts)
grep -qE '^SGLANG_AMD_MONO_MUSE_NEXTL_FDF?=' "$ARM_ENV" && { echo "refusing: $ARM_ENV sets NEXTL_FD / NEXTL_FDF" >&2; exit 64; }
export ARM_ENV

LENV=(MODEL="$MODEL" DRAFT="$DRAFT" MONO_SRC="$TREE" NODE_RANK="$NODE_RANK" NNODES=2 DIST_INIT="$DIST_INIT" PORT="$PORT" SIM="$SIM"
  EXTRA_ARGS="--max-total-tokens 14647408 --port $PORT${ADMIN_KEY:+ --admin-api-key $ADMIN_KEY}")
if [ "${DRY_RUN:-0}" = 1 ]; then
  out=$(env "${LENV[@]}" DRY_RUN=1 bash "$TREE/scripts/muse_spark_tp4/launch_tep8.sh" c1)
  printf '%s\n' "$out"
  rc=0
  if diff <(grep '^SGLANG_AMD_MONO_' <<< "$out" | sort) <(sort "$HERE/word.txt") > /dev/null; then echo "WORD OK: the mono word == word.txt ($(wc -l < "$HERE/word.txt") lines)"
  else echo "WORD MISMATCH vs word.txt:"; diff <(grep '^SGLANG_AMD_MONO_' <<< "$out" | sort) <(sort "$HERE/word.txt") || true; rc=1; fi
  grep -q '^SGLANG_AMD_MONO_MUSE_NEXTL_FDF\?=[^0]' <<< "$out" && { echo "NEXTL_FD is on: not the served config"; rc=1; }
  if [ "$SIM" = 1 ]; then
    keep() { grep -E '^SGLANG' | grep -vE '^SGLANG_JIT_CACHE_DIR=' | sort; }
    if diff <(keep <<< "$out") <(keep < "$HERE/served_env.txt") > /dev/null; then echo "ENV OK: every SGLANG* line == served_env.txt"
    else echo "ENV DIFF vs served_env.txt (< here, > served):"; diff <(keep <<< "$out") <(keep < "$HERE/served_env.txt") || true; rc=1; fi
  fi
  exit $rc
fi

mkdir -p "$FLYDSL_CACHE" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
python3 -c 'import importlib.metadata as m, flydsl, os; print("flydsl", m.version("flydsl"), os.path.dirname(flydsl.__file__))' || true
echo "c1_best_1226 node $NODE_RANK: tree $TREE cache $FLYDSL_CACHE ($(bash "$REPRO/run/cache_digest.sh" "$FLYDSL_CACHE"))"
cd /tmp
exec env "${LENV[@]}" bash "$TREE/scripts/muse_spark_tp4/launch_tep8.sh" c1
