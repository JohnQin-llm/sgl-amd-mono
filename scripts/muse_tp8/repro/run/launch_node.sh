#!/usr/bin/env bash
# TEP8 c=1 server, ONE node of two: NODE_RANK=0 on the head node (serves HTTP), NODE_RANK=1 on the other.
# Both nodes: the same image, this same commit as MONO_SRC, the same SGLang overlay (apply_overlay.sh), the same FlyDSL
# cache content (cache_digest.sh). Start both within a minute of each other.
#
# This is the environment of the measured session step (measured/tep8_s5_session_th.sh with the arm env of REPRO.md),
# without its lock / log / gate machinery. The server itself is started by the tree's own launch script
# scripts/muse_spark_tp4/launch_tep8.sh, which sources scripts/muse_spark_tp4/env/mono_tep8.env + env/sglang.env (set -a)
# AFTER everything below, so the mono word and the SGLang knobs of the tree always win.
#
# Required:  NODE_RANK, DIST_INIT (<node-0 front-end IP>:<port>, the same on both nodes), NCCL_SOCKET_IFNAME (front-end NIC,
#            bootstrap only; collectives go over the fabric)
# Optional:  MODEL, DRAFT (checkpoint dirs), PORT (30300), SIM (1 = simulated acceptance 4.05; 0 for GSM8K / REF),
#            SGLENV (env/bstack_th1_noh1.env), CACHE_ROOT (/k/cache), FLYDSL_CACHE (FlyDSL runtime cache dir),
#            FLYDSL_PYLIB (a dir holding the flydsl 0.5.0 wheel, prepended to PYTHONPATH as measured), ADMIN_KEY (optional
#            --admin-api-key; the measured runs set one only for /get_server_info), HIP_VISIBLE_DEVICES (0,1,2,3)
set -euo pipefail
REPRO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TREE=$(cd "$REPRO/../../.." && pwd)
: "${NODE_RANK:?0 on the head node, 1 on the other}"
: "${DIST_INIT:?<node-0 front-end IP>:<port>, the same on both nodes}"
: "${NCCL_SOCKET_IFNAME:?the front-end NIC (RCCL / gloo bootstrap only)}"
MODEL=${MODEL:-/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4}
DRAFT=${DRAFT:-/models/Muse-Spark-Open-DFlash2}
PORT=${PORT:-30300}
SIM=${SIM:-1}
SGLENV=${SGLENV:-$REPRO/env/bstack_th1_noh1.env}
CACHE_ROOT=${CACHE_ROOT:-/k/cache}
. "$REPRO/repro.conf"                               # CONFIG_NAME, CACHE_NAME
CACHE_NAME=${ARM_CACHE:-$CACHE_NAME}                  # an A/B arm's own cache dir name
FLYDSL_CACHE=${FLYDSL_CACHE:-$CACHE_ROOT/$CACHE_NAME}

# 1. drop knob families a caller may have exported (as the session does); the image's own ENV stays
for v in $(env | sed -n -E 's/^((SGLANG_AMD_MONO_|SGLANG_SIMULATE_|SGLANG_MUSE_|SGLANG_OPT_|SGLANG_PF_|FLYDSL_|MUSE_|TPN_|AG_|LLVM_GFX1250_|COMPILE_)[A-Za-z0-9_]*)=.*/\1/p'); do unset "$v"; done
unset PYTHONPATH GPU_ARCHS NCCL_DEBUG NCCL_DEBUG_SUBSYS

# 2. the arm's env files (the SGLang arm env may only hold SGLANG_ assignments)
grep -qvE '^(SGLANG_[A-Z0-9_]+=[^ ]+|#.*|)$' "$SGLENV" && { echo "refusing: $SGLENV has non-SGLANG lines" >&2; exit 64; }
# then set -a, in the session's order: startup caches, the SGLang arm env, the mono deadline word
set -a
TRITON_CACHE_DIR=$CACHE_ROOT/s5_triton_1215          # = env/tep8_s5_b_startup.env with CACHE_ROOT=/k/cache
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

# 4. transport: cross-node RCCL over the UALink fabric (P2P/CUMEMMNNVL), never TCP sockets.
#    SGLang writes NCCL_CUMEM_ENABLE=0 when it is unset (-> sockets); the image sets NCCL_MIN_NCHANNELS=112 (-> 112 channels
#    for a 16 KB all-gather): both overridden here exactly as measured. NCCL_DEBUG INIT,NET is observe-only (transport proof).
export NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1
unset NCCL_MIN_NCHANNELS
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$NCCL_SOCKET_IFNAME}

# 5. node-1 follower supervisor (clean teardown when node 0 stops; in the overlay's engine.py)
export SGLANG_FOLLOWER_SUPERVISOR=1

mkdir -p "$FLYDSL_CACHE" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
python3 -c 'import importlib.metadata as m, flydsl, os; print("flydsl", m.version("flydsl"), os.path.dirname(flydsl.__file__))' || true
echo "$CONFIG_NAME node $NODE_RANK: tree $TREE cache $FLYDSL_CACHE ($(bash "$REPRO/run/cache_digest.sh" "$FLYDSL_CACHE"))"
cd /tmp
exec env MODEL="$MODEL" DRAFT="$DRAFT" MONO_SRC="$TREE" NODE_RANK="$NODE_RANK" NNODES=2 DIST_INIT="$DIST_INIT" PORT="$PORT" SIM="$SIM" \
  EXTRA_ARGS="--max-total-tokens 14647408 --port $PORT${ADMIN_KEY:+ --admin-api-key $ADMIN_KEY}${EXTRA_SRV_ARGS:+ $EXTRA_SRV_ARGS}" \
  bash "$TREE/scripts/muse_spark_tp4/launch_tep8.sh" c1
