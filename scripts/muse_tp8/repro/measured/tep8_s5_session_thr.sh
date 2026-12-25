#!/bin/bash
# (TP8S4 12-24 20:5xZ) v12 = v11 b0917e2b8a5b with ONE change: the sref block moved from 'first after ready' to right after the
#   T 0 ref block (order now smoke, sanity, ref, sref, gsm8k, ...). Why: v11's SREF-first fed the same 8 prompts into the radix
#   cache before REF, so REF ran on a different prefill history than arm c's e0 smoke,ref (th1sq REF 356f9886 != 1c7c6aaf;
#   DRH2 / main 20:3xZ: REF before SREF). SREF stays comparable between an arm and its control iff both run smoke,ref,sref.
# tep8_s5_session_th.sh = session v10 b18d3ad54d68 (TP8S) + v11 (TP8S2 12-24 18:4xZ, DRH T-H1 / T-H2a, main): phase sref = the 8 REF
#   prompts SAMPLED (temperature 1.0, top_k 64, top_p 1.0, seed 11, max_tokens 512, one at a time) -> $W/sref/, "SREF sha <16 hex>".
#   It runs FIRST after ready (before smoke), so an arm and its control (the same files, the DRH lines off) reach it with the
#   same server history (random-seed 42, the same warmup / health_generate): equal SREF sha = the sampled path is token-exact.
#   The T 0 ref phase now matches the word "ref" only ("sref" alone does not run it). Nothing else changed.
# tep8_s5_session.sh: lane TP8S stage S5 (H4), one xlock_xn1 step INSIDE the H4 container on each node: Muse Spark Open
# TEP8 (attention TP8 + MoE EP8, sglang --nnodes 2, mono fabric peer memory across the trays, DFLASH drafter at TP8 with the
# mono draft kernels, RS_NPES 16), then node 0 runs PHASES. TP8S copy of XN1's h2/s5_session.sh; TP8S changes:
#   - S5_TP 8 (2 nodes, xlock) | 4 (S5_NNODES 1: the same-stack TP4 control on one node, s5c_node.sh under gpulock)
#   - KV pool pinned: --max-total-tokens $S5_MTT (default 14647408 = t10's full_layer_tokens; TP8 auto-sizing would give
#     ~2-3x t10's rows [E]) + a fail-closed assert on every node-0 rank's "full_layer_tokens=" / "swa_layer_tokens=" line
#     before any phase (S5 STOP otherwise)
#   - one cache: S5_SEED (dir) copied into an EMPTY run cache first; S5_RUN_ONLY=1 -> FLYDSL_RUNTIME_RUN_ONLY=1 (a missing
#     key fails the rank, no serve-time compile); S5_XCHK=1 -> before the server starts, both nodes' cache digests must be
#     equal (XCHK onecache over MASTER_PORT+6, host TCP); the digest after the run must equal the one before (CACHE CHANGED)
#   - STEPTIME: SGLANG_RECORD_STEP_TIME=1 (env) + /get_server_info saved after AgentX (T4's measured ms/cycle basis)
#   - AgentX default 600 s (T4 E2E protocol: scenario agentx, semianalysis_cc_traces_weka_062126, c=1, SIM 4.05
#     match-expected real-draft-token, --unsafe-override below 900 s, as integ_session.sh); tok/s/chip over S5_TP chips
# b11 (12-24 02:4xZ, node-b0/12 window, user "只做tp8ep8，只做c1"): /k -> /kt8s = ~/tp4mono/tp8s/b11/kf (ext4, local); FlyDSL
#   0.5.0 from /k/pylib (PYTHONPATH=/k/pylib:tree; version + path logged); the mono env's ATTN_LV / ATTN_PLAN are kept unless
#   S5_ATTN_LV / S5_ATTN_PLAN are given; no curl (python urllib); allreduce/collective log lines -> ar_n<k>.txt (FK12 audit);
#   phase ref = token-exact reference (8 fixed prompts, temperature 0, full replies + sha); phase prof = one bounded GPU-only
#   /start_profile (prof_client.py: 32K random-id request, 25 steps, cap 120 s) -> $W/traces/p32 (node 0 ranks)
# v8 (TP8S 12-24 08:xZ, TP8K2 07:50Z Q4 short serving arms): phase sbench = c=1 bench of one resent ISL-S5_PROF_ISL prompt (OSL
#   4096, prefix-cached after the first) for S5_SB_DUR s + fresh 32K prefill(s) + readout (server-log ms/cycle median / p90 in the
#   115-135K bucket, STEPTIME of the window, client TTFT / ITL) -> "SBENCH ..." lines (work/s5/sbench.py) + arm proof
#   (S5_SB_PROOF control | mqpush | spoff); overlay isolation (one container a hold): per-step
#   kit-union md5 preflight KITCHK (earlier-kit files back to the image, S5 STOP on any mismatch)
# v9 (TP8S 09:23Z, main 09:2xZ): RANKTERM idle = KFD cu_occupancy from the host's kfdmon.py snapshot (0 on every GPU of every
#   own rank in 5 samples over 3 s + state S), only after a positive control (RANKCAL: each own rank seen with cu_occupancy > 0
#   while serving, fdinfo beside); DRM fdinfo is logged only, never idle evidence; node 0 also gfx 0%. F1 N0 (TP8X F1_NUM_KIT):
#   SGLANG_AMD_MONO_CHECK_K2_DUMP must be new/empty node-local disk (findmnt -T; never NFS) + K2DUMP lines; S5_SB_PFOSL; end-of-run
#   cache md5 list cache_n<k>_end.md5 (one-cache compare in chain13)
# v10 (TP8S 15:05Z, E0 serving hold on node-a0/08): S5_AKEY=1 sets the per-step admin key without prof (/get_server_info);
#   S5_SB_SAMPLING (greedy | agentx | default) -> sbench --sampling; proofs e0ctl (no fair line, no S1 line) | fair (fair line
#   on every node-0 rank TP0-3; chain_e0 checks all 8) | s1 (TP0 S1 startup line + /get_server_info dflash_sparse_verify_ct
#   > 0; a fair line in s1 is flagged, not a fail); phase gsm8k (TP8S 15:27Z user requirement) after ref on the SIM 0 server:
#   sglang.test.few_shot_gsm8k 200 questions, 5 shots, T 0 (defaults otherwise), dataset /k/data/gsm8k/test.jsonl or "GSM8K
#   SKIPPED: no dataset"; GSM8K line = accuracy, invalid, latency, wall, real accept len over the window (TP0 Decode lines)
# Below: XN1's original notes (S5 = tp8_plan.md §4 row S5).
# Fixed copy of tp8work/tp8_session.sh (tp8 agent, never run). Differences:
#   - self-contained env: what other H2 steps may pass (SGLANG_AMD_MONO_/SGLANG_MUSE_/SGLANG_OPT_/SGLANG_PF_/SGLANG_SIMULATE_/
#     FLYDSL_/MUSE_/TPN_/AG_/LLVM_GFX1250_/COMPILE_ vars, PYTHONPATH, GPU_ARCHS; the s4.steps set + more) is dropped first, the
#     image's own ENV is kept, then /k/work/s5/s5.env (T1 served env, TP8 form) + S5_ATTN_* + PYTHONHASHSEED=0;
#   - TREE = /k/$S5_TREE (trees/<id>, carries a sgl_amd_mono dist-info: the sgl-dev 12-21 image has no sglang.srt.plugins
#     entry point, so --enable-amd-monokernel finds the spec only through it); the plugin is checked before the start;
#   - scheduler = T1's launch.sh at MRR 1 except --cuda-graph-max-bs-decode 1 (MRR 1 never runs bs > 1; fewer cold builds);
#   - /usr/local/bin/python3 -> /usr/bin/python3.12 when missing (the AgentX venv's interpreter; absent in this image);
#   - node 1 polls node 0's /health (no generation; /health_generate would inject requests at MRR 1);
#   - end of run: node 0 stops ITS OWN server only after a fully successful run (health_generate 200 first), then serves an
#     end beacon "S5_END ok|fail" on MASTER_PORT+5 for 150 s; node 1 stops its own server only on "ok". Any failure: nothing
#     is stopped or killed (report only; the xlock watchdog flags the leftovers). Every wait is bounded.
# Step env from xlock_xn1: HIP_VISIBLE_DEVICES, XLOCK_NODE/NNODES/WORLD/ID/STEP_NAME, MASTER_ADDR, MASTER_PORT, *_SOCKET_IFNAME.
# Params (inline in the step CMD): S5_TREE (required), S5_PHASES (node 0: smoke,sanity | smoke,agentx), S5_SIM (0|1),
#   S5_KIT (ce02), S5_T_UP (s), S5_N1_MAX (s, node 1's overall bound), S5_AGX_DUR (300), S5_ATTN_LV, S5_ATTN_PLAN,
#   S5_KNOBS (optional extra env file under /k/work/s5, export SGLANG_* lines only), S5_PORT (30300).
set -u
ulimit -c 0
K=/k
T0=$(date +%s)
S5_TREE=${S5_TREE:?S5_TREE}; PHASES=${S5_PHASES:-smoke}; SIM=${S5_SIM:-0}; KIT=${S5_KIT:-ce02}; T_UP=${S5_T_UP:-2000}
N1_MAX=${S5_N1_MAX:-2850}; AGX_DUR=${S5_AGX_DUR:-600}; AGX_C=1; CHAT_TO=${S5_CHAT_TO:-120}; PORT=${S5_PORT:-30300}
TPS=${S5_TP:-8}; NNW=${S5_NNODES:-2}; MTT=${S5_MTT:-14647408}; SWAW=${S5_SWA_TOKENS:-2929472}; SEED=${S5_SEED:-}
RONLY=${S5_RUN_ONLY:-0}; XCHK=${S5_XCHK:-0}; ENVF=${S5_ENV:-tep8_s5.env}; CTAG=${S5_CACHE_TAG:-srv${TPS}}
KVMODE=${S5_KV_ASSERT:-eq}   # eq: every node-0 rank's pool == the pin (TEP8); le: <= the pin and all equal (TP4 control)
LV=${S5_ATTN_LV:-}; PLAN=${S5_ATTN_PLAN:-}; KNOBS=${S5_KNOBS:-}
NR=${XLOCK_NODE:-x}; NN=${XLOCK_NNODES:-x}
M=/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4; DR=/models/Muse-Spark-Open-DFlash2; SM=amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4
TID=$(basename "$S5_TREE")
W=$K/logs/serve/${XLOCK_ID:-manual}_${XLOCK_STEP_NAME:-s5}; mkdir -p "$W" || { echo "S5 STOP: cannot create $W"; exit 3; }
log() { echo "$(date -u +%FT%TZ) [s5 node $NR] $*" | tee -a "$W/session_n$NR.log"; }
mask() { sed -E 's/Traceback|HANG|STOP|refusing|illegal instruction|Memory access fault|not starting|server exited|FAIL/[w]/g'; }
# main 06:4xZ: one-shot phase add for ONE step of a running hold (its CMD is fixed at submission): work/s5/phase_add_<XLOCK_ID>_<step>.txt
# holds extra phase words (only prof is accepted); written + pushed before that step starts
PADD=$K/work/s5/phase_add_${XLOCK_ID:-none}_${XLOCK_STEP_NAME:-none}.txt
if [ -f "$PADD" ]; then
  pw=$(tr -cs 'a-z' ' ' < "$PADD" | xargs -n1 2> /dev/null | grep -xE 'prof' | sort -u | tr '\n' ',' | sed 's/,$//')
  [ -n "$pw" ] && [[ ",$PHASES," != *",$pw,"* ]] && PHASES="$PHASES,$pw"
  log "phase add $(basename "$PADD") (md5 $(md5sum < "$PADD" | cut -c1-12)): PHASES=$PHASES"
fi
# main 07:1xZ: /start_profile needs --admin-api-key (2081: "requires admin API key"). Node 0 with prof: a random per-step key in the
# hold dir only (/xrun, mode 600); it reaches the server via EXTRA_ARGS and prof_client via --admin-key-file; every log line and
# file this session writes passes red() (the key never lands in a log or manifest)
AKF=""
if [ "$NR" = 0 ] && { [[ $PHASES == *prof* ]] || [ "${S5_AKEY:-0}" = 1 ]; }; then  # v10: S5_AKEY=1 (E0: key set on every arm)
  AKF=${S5_AKDIR:-/xrun}/.s5_admin_key_${XLOCK_STEP_NAME:-s5}  # S5_AKDIR: only the CPU preflight (no /xrun bind there)
  ( umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$AKF" ) && [ -s "$AKF" ] || { log "WARN admin key file $AKF not written: prof will be skipped"; AKF=""; }
fi
red() { if [ -n "$AKF" ] && [ -s "$AKF" ]; then sed "s/$(cat "$AKF")/<admin-key>/g"; else cat; fi; }
# 0. under xlock, 2 nodes x 4 GPUs
ng=$(echo "${HIP_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c .)
if [ "$TPS" = 8 ]; then
  [ "${XNODE_UNDER_LOCK:-}" = 1 ] && [ "$ng" = 4 ] && [ "$NN" = 2 ] && [ "$NNW" = 2 ] && [ "${XLOCK_WORLD:-}" = 8 ] && [ -n "${MASTER_ADDR:-}" ] &&
    [ -n "${MASTER_PORT:-}" ] || { log "refusing: not an xlock 2x4 step (XNODE_UNDER_LOCK=${XNODE_UNDER_LOCK:-} gpus=$ng nnodes=$NN world=${XLOCK_WORLD:-} master=${MASTER_ADDR:-}:${MASTER_PORT:-})"; exit 64; }
else
  [ "$TPS" = 4 ] && [ "$NNW" = 1 ] && [ "$ng" = 4 ] && [ "${S5_GPULOCK:-}" = 1 ] || { log "refusing: TP4 control needs S5_TP=4 S5_NNODES=1, 4 locked GPUs, S5_GPULOCK=1 (gpus=$ng)"; exit 64; }
  NR=0; NN=1; export MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29990}
fi
[ "$(readlink /k)" = "${S5_KROOT:-/kt8s}" ] && [ -d "$K/$S5_TREE/sgl_amd_mono" ] || { log "refusing: /k -> $(readlink /k) or tree $K/$S5_TREE missing"; exit 64; }
# 1. env: drop what other H2 steps may have passed, then ours
# (the image's own ENV stays: SGLANG_USE_AITER, HSA_NO_SCRATCH_RECLAIM, AITER_USE_SYSTEM_TRITON, NCCL_MIN_NCHANNELS=112, ...)
for v in $(env | sed -n -E 's/^((SGLANG_AMD_MONO_|SGLANG_SIMULATE_|SGLANG_MUSE_|SGLANG_OPT_|SGLANG_PF_|FLYDSL_|MUSE_|TPN_|AG_|LLVM_GFX1250_|COMPILE_|XN1_)[A-Za-z0-9_]*)=.*/\1/p'); do unset "$v"; done
unset PYTHONPATH GPU_ARCHS NCCL_DEBUG NCCL_DEBUG_SUBSYS
MENV=${S5_MONO_ENV:-tep8_s5_mono.env}
head -1 "$K/work/s5/$MENV" 2>/dev/null | grep -qE "^# TP8[KS]-FINAL " || [ "${S5_ALLOW_PROVISIONAL:-0}" = 1 ] ||
  { log "refusing: $MENV is not TP8K-FINAL ($(head -1 "$K/work/s5/$MENV" 2>/dev/null | cut -c1-60))"; exit 64; }
STUP=${S5_STARTUP:-}   # TP8K startup cut (tep8_s5_startup.env: persistent Triton / Inductor caches), identical in every arm
if [ -n "${S5_SGLENV:-}" ]; then  # TP8K train1-only SGLang env (sourced after ENVF + STARTUP, set -a): SGLANG_ assignments only
  grep -qvE '^(SGLANG_[A-Z0-9_]+=[^ ]+|#.*|)$' "$K/work/s5/$S5_SGLENV" && { log "refusing: $S5_SGLENV has non-SGLANG lines"; exit 64; }
  log "sglenv $S5_SGLENV md5 $(md5sum < "$K/work/s5/$S5_SGLENV" | cut -c1-12): $(grep -E '^SGLANG_' "$K/work/s5/$S5_SGLENV" | tr '\n' ' ')"
fi
set -a; . $K/work/s5/$ENVF || { log "S5 STOP: $ENVF"; exit 3; }; if [ -n "$STUP" ]; then . $K/work/s5/$STUP || { log "S5 STOP: $STUP"; exit 3; }; fi; if [ -n "${S5_SGLENV:-}" ]; then . $K/work/s5/$S5_SGLENV || { log "S5 STOP: $S5_SGLENV"; exit 3; }; fi; . $K/work/s5/$MENV || { log "S5 STOP: $MENV"; exit 3; }; set +a
if [ -n "${SGLANG_AMD_MONO_CHECK_K2_DUMP:-}" ]; then  # F1 N0 (TP8X F1_NUM_KIT ce10e8a7): K2Ref dumps on node-local disk only, new or empty
  KDP=$SGLANG_AMD_MONO_CHECK_K2_DUMP; KDA=$KDP; while [ ! -e "$KDA" ]; do KDA=$(dirname "$KDA"); done
  fst=$(findmnt -n -o FSTYPE -T "$KDA" 2> /dev/null || stat -f -c %T "$KDA" 2> /dev/null); kav=$(df -Pk "$KDA" 2> /dev/null | awk 'NR == 2 {print int($4 / 1048576)}')
  case "$KDP:${fst:-unknown}" in "${S5_K2DUMP_ROOT:-/kt8s}"/*:ext*|"${S5_K2DUMP_ROOT:-/kt8s}"/*:xfs|"${S5_K2DUMP_ROOT:-/kt8s}"/*:btrfs) ;;
    *) log "S5 STOP: K2 dump dir $KDP must be under ${S5_K2DUMP_ROOT:-/kt8s} on node-local disk (fs '${fst:-unknown}' at $KDA; never NFS)"; exit 3 ;; esac
  [ -z "$(ls -A "$KDP" 2> /dev/null)" ] || { log "S5 STOP: K2 dump dir $KDP is not new/empty ($(ls -A "$KDP" | wc -l) entries)"; exit 3; }
  [ "${kav:-0}" -ge "${S5_K2DUMP_MIN_GB:-8}" ] || { log "S5 STOP: K2 dump disk ${kav:-?} GB free < ${S5_K2DUMP_MIN_GB:-8}"; exit 3; }
  if [ "${S5_PREFLIGHT_ONLY:-0}" != 1 ]; then mkdir -p "$KDP" || { log "S5 STOP: K2 dump dir $KDP not created"; exit 3; }
    chown "$(stat -L -c %u:%g "$K/logs")" "$KDP" 2> /dev/null || log "WARN K2 dump dir $KDP keeps its owner (chain13 then gathers node 1's files next to it)"; fi
  log "K2DUMP dir $KDP (fs $fst at $KDA, $kav GB free, new/empty) CHECK=${SGLANG_AMD_MONO_CHECK:-unset} K2_REF=${SGLANG_AMD_MONO_CHECK_K2_REF:-unset} BANDS=${SGLANG_AMD_MONO_CHECK_K2_BANDS:-unset} STEPS=${SGLANG_AMD_MONO_CHECK_MOE_REF_STEPS:-unset}"
fi
export SGLANG_AMD_MONO_MUSE_TP=$TPS SGLANG_RECORD_STEP_TIME=1
[ -n "$LV" ] && export SGLANG_AMD_MONO_ATTN_LV=$LV; [ -n "$PLAN" ] && export SGLANG_AMD_MONO_ATTN_PLAN=$PLAN
if [ -n "$KNOBS" ]; then
  grep -qvE '^(export SGLANG_[A-Z0-9_]+=[^ ]+( SGLANG_[A-Z0-9_]+=[^ ]+)*|#.*|)$' "$K/work/s5/$KNOBS" && { log "refusing: $KNOBS has non-SGLANG lines"; exit 64; }
  . "$K/work/s5/$KNOBS"
fi
export HF_HUB_OFFLINE=1 SGLANG_TIMEOUT_KEEP_ALIVE=900 SGLANG_WARMUP_TIMEOUT=1800 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 PYTHONPATH=$K/pylib:$K/$S5_TREE FLYDSL_RUNTIME_CACHE_DIR=$K/cache/${CTAG}_$TID
[ "$SIM" = 1 ] && export SGLANG_SIMULATE_ACC_LEN=4.05 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
mkdir -p "$FLYDSL_RUNTIME_CACHE_DIR"
cdig() { (cd "$FLYDSL_RUNTIME_CACHE_DIR" && find . -type f ! -name '*.lock' -print0 | LC_ALL=C sort -z | xargs -0 -r md5sum) | md5sum | cut -c1-16; }
if [ -n "$SEED" ]; then  # one cache: the seed goes into an EMPTY run cache only (never over a used one)
  if [ -z "$(ls -A "$FLYDSL_RUNTIME_CACHE_DIR")" ]; then cp -a "$K/$SEED/." "$FLYDSL_RUNTIME_CACHE_DIR/" || { log "S5 STOP: seed copy $SEED"; exit 3; }
    log "seed $SEED -> $FLYDSL_RUNTIME_CACHE_DIR ($(find "$FLYDSL_RUNTIME_CACHE_DIR" -type f | wc -l) files)"
  else log "seed $SEED not copied: run cache already holds $(find "$FLYDSL_RUNTIME_CACHE_DIR" -type f | wc -l) files (kept)"; fi
fi
[ "$RONLY" = 1 ] && export FLYDSL_RUNTIME_RUN_ONLY=1
C0=$(cdig); log "cache $FLYDSL_RUNTIME_CACHE_DIR digest before start: $C0 ($(find "$FLYDSL_RUNTIME_CACHE_DIR" -type f ! -name '*.lock' | wc -l) files) RUN_ONLY=$RONLY"
if [ "$XCHK" = 1 ] && [ "$TPS" = 8 ]; then
  # one cache = node 0's (precompile once, copy to both): node 0 sends its cache (tar over host TCP, MASTER_PORT+7), node 1
  # extracts it over its own; then both compare the digest of node 0's file set (XCHK, MASTER_PORT+6) before any start
  if [ "$NR" = 0 ]; then xo=$(python3 $K/work/s5/cachexfer.py send "$FLYDSL_RUNTIME_CACHE_DIR" "$MASTER_ADDR" $((MASTER_PORT + 7)) 300)
  else xo=$(python3 $K/work/s5/cachexfer.py recv "$FLYDSL_RUNTIME_CACHE_DIR" "$MASTER_ADDR" $((MASTER_PORT + 7)) 300); fi
  echo "$xo" | while read -r l; do log "$l"; done
  xd=$(echo "$xo" | grep -oE 'digest_n0set=[0-9a-f]+' | head -1 | cut -d= -f2)
  [ -n "$xd" ] || { log "S5 STOP: one-cache copy failed (XFER); not starting"; exit 3; }
  python3 $K/work/s5/xchk.py "$NR" "$MASTER_ADDR" $((MASTER_PORT + 6)) onecache "$xd" 300 | tee -a "$W/session_n$NR.log"
  [ "${PIPESTATUS[0]}" = 0 ] || { log "S5 STOP: the two nodes do not hold one cache (XCHK); not starting"; exit 3; }
  C0=$(cdig); log "cache digest after the one-cache copy: $C0"
fi
log "session: PHASES=$PHASES SIM=$SIM KIT=$KIT TREE=$S5_TREE ($(cat $K/$S5_TREE/TREE_ID 2>/dev/null)) gpus=$HIP_VISIBLE_DEVICES master $MASTER_ADDR:$MASTER_PORT if=${NCCL_SOCKET_IFNAME:-?} T_UP=$T_UP"
log "image: sglang $(cd /sgl-workspace/sglang 2>/dev/null && git log -1 --format=%h 2>/dev/null), $(pip list 2>/dev/null | grep -iE '^(flydsl|torch|amd-aiter) ' | tr -s ' ' | tr '\n' ';')"
fdv=$(cd /tmp && python3 -c 'import flydsl, os; print(flydsl.__version__, os.path.dirname(flydsl.__file__))' 2>&1 | tail -1)
log "flydsl: $fdv"
case "$fdv" in "0.5.0 /k/pylib/"*|"0.5.0 /kt8s/pylib/"*) ;; *) log "S5 STOP: FlyDSL is not 0.5.0 from /k/pylib ($fdv)"; exit 3;; esac
log "ATTN: LV=${SGLANG_AMD_MONO_ATTN_LV:-unset} PLAN=${SGLANG_AMD_MONO_ATTN_PLAN:-unset} (mono env $MENV unless S5_ATTN_* given)"
# cross-node RCCL transport, one mode a hold (S5_XPORT; USER 05:48Z no TCP, 06:1xZ "先跑4+4，通过后BP走fabric"):
#   fabric = NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1 (user-set values win over engine.py's default 0): RCCL's P2P/CUMEMMNNVL
#            over the UALink fabric; no IB env, no host-lib binds; S5_DDA_FABRIC_BUF -> RCCL_DDA_FABRIC_BUFFER_SIZE (RCCL's
#            DDA fabric scratch is ~572 MB a rank a communicator by default)
#   ib     = NIC only (diagnostic; collapsed at >= 16 MB in the 06:1x smokes): host rdma-core at /hostib first (xlock
#            XLOCK_CTR_RDMA=1), NCCL_NET=IB (no socket fallback), ionic_0, GID 1, NCCL_MNNVL_ENABLE=0; S5_GDR_LEVEL optional
#   (unset) = image default (B211: NET/Socket)
# S5_NCHAN: image (NCCL_MIN_NCHANNELS=112 from the image) | unset | <n>. NCCL INFO INIT,NET logging by default when S5_XPORT is set.
XPORT=${S5_XPORT:-}
if [ -n "$XPORT" ]; then
  [ "$TPS" = 8 ] || { log "refusing: S5_XPORT=$XPORT is a TP8 2-node setting"; exit 64; }
  case $XPORT in
    fabric) export NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1; [ -n "${S5_DDA_FABRIC_BUF:-}" ] && export RCCL_DDA_FABRIC_BUFFER_SIZE=$S5_DDA_FABRIC_BUF ;;
    ib) [ -f /hostib/libibverbs.so.1 ] && [ -c /dev/infiniband/uverbs0 ] || { log "refusing: S5_XPORT=ib needs /hostib + /dev/infiniband (xlock XLOCK_CTR_RDMA=1)"; exit 64; }
        export LD_LIBRARY_PATH=/hostib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} NCCL_NET=IB NCCL_IB_HCA=ionic_0 NCCL_IB_GID_INDEX=1 NCCL_MNNVL_ENABLE=0
        [ -n "${S5_GDR_LEVEL:-}" ] && export NCCL_NET_GDR_LEVEL=$S5_GDR_LEVEL ;;
    *) log "refusing: S5_XPORT=$XPORT (fabric|ib)"; exit 64 ;;
  esac
  case ${S5_NCHAN:-image} in image) ;; unset) unset NCCL_MIN_NCHANNELS ;; *[!0-9]*) log "refusing: S5_NCHAN=$S5_NCHAN"; exit 64 ;; *) export NCCL_MIN_NCHANNELS=$S5_NCHAN ;; esac
  : "${S5_NCCL_DEBUG:=INIT,NET}"
  log "transport: S5_XPORT=$XPORT NCHAN=${S5_NCHAN:-image} (NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS:-unset}) CUMEM=${NCCL_CUMEM_ENABLE:-unset} MNNVL=${NCCL_MNNVL_ENABLE:-unset} DDA_FABRIC_BUF=${RCCL_DDA_FABRIC_BUFFER_SIZE:-default}"
# TP8K2 E1 follower supervisor (main 07:1xZ: first run on the base prof-only hold, never in T1): S5_FSUP=1 -> the server env
# gets SGLANG_FOLLOWER_SUPERVISOR=1 (kit bstfsup = sglang-amd b0577775e9; it only acts on node_rank >= 1); RANKTERM stays the backstop
if [ "${S5_FSUP:-0}" = 1 ]; then export SGLANG_FOLLOWER_SUPERVISOR=1; log "fsup: SGLANG_FOLLOWER_SUPERVISOR=1 (E1, kit $KIT), node-1 wait before RANKTERM ${S5_N1_STOPN:-30} x 2 s"
else unset SGLANG_FOLLOWER_SUPERVISOR; fi
fi
log "env: $(env | grep -E '^(SGLANG_|HSA_|HIP_FORCE|NCCL_|RCCL_|TORCHINDUCTOR_|PYTHONHASHSEED|FLYDSL_|LD_LIBRARY_PATH)' | sort | tr '\n' ' ')"
# TP8K2/main 05:4xZ: observe-only RCCL transport logging (S5_NCCL_DEBUG=INIT,NET -> NCCL_DEBUG=INFO + that subsys list; log
# lines only, no behaviour change); the transport summary (NCCLNET) is logged right after server up on each node
if [ -n "${S5_NCCL_DEBUG:-}" ]; then export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=$S5_NCCL_DEBUG; log "NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=$S5_NCCL_DEBUG (observe-only)"; fi
nccl_net() {  # RCCL transport summary of this node's server (env of the server process + its NCCL INFO lines)
  local f="$W/server_n$NR.log"
  rankenv
  log "NCCLNET n$NR server env: $(tr '\0' '\n' < /proc/$SPID/environ 2>/dev/null | grep -E '^(NCCL_|RCCL_|MSCCL|HSA_|UCX_)' | sort | tr '\n' ' ')"
  log "NCCLNET n$NR counts: NCCL INFO lines $(grep -c 'NCCL INFO' "$f"), via P2P $(grep -cE 'NCCL INFO .*via P2P' "$f"), via NET $(grep -cE 'NCCL INFO .*via NET' "$f"), via SHM $(grep -cE 'NCCL INFO .*via SHM' "$f"), Init COMPLETE $(grep -c 'Init COMPLETE' "$f")"
  grep -E 'NCCL INFO' "$f" | sed -E 's/^.*NCCL INFO //' | grep -E 'NET/|Using network|[Pp]lugin|NCCL_|via NET|Init COMPLETE|Channel 00/|[Cc]onnected all' \
    | sed -E 's/0x[0-9a-f]+/0x_/g; s/Traceback/TB/g; s/HANG/H-NG/g' | sort | uniq -c | sort -rn | head -25 | cut -c1-260 | while read -r l; do log "NCCLNET n$NR | $l"; done
  # SERVER UP transport check (main 06:1xZ): WARN only (log + RUN_MANIFEST via xport_n<NR>.txt), never fatal. Cross-node = one
  # end in ranks 0-3, the other in 4-7 ("Channel c/x : a[d] -> b[d] via T").
  local ln; ln=$(grep -E 'NCCL INFO Channel [0-9]+/[0-9]+ : [0-9]+\[[0-9]+\] -> [0-9]+\[[0-9]+\]' "$f" | sed -E 's/^.*: ([0-9]+)\[[0-9]+\] -> ([0-9]+)\[[0-9]+\].* via ([^ ]+).*$/\1 \2 \3/' |
    awk '{x = (($1 < 4) != ($2 < 4)) ? "x" : "l"
          # ranks write the shared server log concurrently: a line spliced with text of another rank is counted as u:unparsed (info)
          if ($3 !~ /^(P2P\/(CUMEMMNNVL|CUMEM|IPC|direct)|SHM|NET\/(Socket|IB))(\/[A-Za-z0-9]+)*$/ || $1 > 7 || $2 > 7) x = "u"
          c[x == "u" ? "u:unparsed" : x ":" $3]++} END {for (k in c) printf "%s=%d ", k, c[k]}')
  local so mn xs; so=$(grep -cE 'NCCL INFO .*(via NET/Socket|NET/Socket : Using|Using network Socket)' "$f")
  mn=$(echo "$ln" | tr ' ' '\n' | awk -F= '/^x:/ && /P2P\/CUMEMMNNVL/ {n += $2} END {print n + 0}')
  xs=$(echo "$ln" | tr ' ' '\n' | grep -E '^x:' | grep -vE 'P2P/CUMEMMNNVL' | tr '\n' ' ')
  echo "xport=${XPORT:-image} nchan=${S5_NCHAN:-image} xnode_via_P2P_CUMEMMNNVL=$mn xnode_other=[${xs% }] socket_lines=$so channels=[${ln% }]" > "$W/xport_n$NR.txt"
  log "XPORT n$NR: $(cat "$W/xport_n$NR.txt")"
  # NET plugin init lines ("NET/Socket : Using", "Using network Socket") also appear in a pure fabric run (fab44: 4 + 4 a node, no
  # channel on it): WARN only for a CHANNEL on a socket; the init lines are counted as info (socket_lines)
  echo "$ln" | grep -q 'NET/Socket' && log "WARN transport n$NR: channel(s) via NET/Socket (no TCP rule): $(echo "$ln" | tr ' ' '\n' | grep 'NET/Socket' | tr '\n' ' ')"
  [ "${XPORT:-}" = ib ] || ! echo "$ln" | grep -q 'x:NET/IB' || log "WARN transport n$NR: cross-node channel(s) via NET/IB: $(echo "$ln" | tr ' ' '\n' | grep 'x:NET/IB' | tr '\n' ' ')"
  case ${XPORT:-} in
    fabric) [ -z "${xs// }" ] || log "WARN transport n$NR: cross-node channels not via P2P/CUMEMMNNVL: $xs"
            [ "$mn" -gt 0 ] || log "WARN transport n$NR: no cross-node via P2P/CUMEMMNNVL channel line in a fabric hold" ;;
    ib) echo "$xs" | grep -q 'NET/IB' || log "WARN transport n$NR: no cross-node via NET/IB channel line in an IB hold"
        [ "$mn" = 0 ] || log "WARN transport n$NR: $mn cross-node via P2P/CUMEMMNNVL line(s) in an IB hold" ;;
  esac
}
# 2. SGLang overlay (ported tp8kit ce02), checked file by file after the copy (the container's rootfs; idempotent)
if [ "$KIT" != none ]; then
  KD=$K/kit/$KIT/python/sglang; SG=${S5_SGDIR:-/sgl-workspace/sglang/python/sglang}  # S5_SGDIR: only the CPU replay of this block
  [ -d "$KD" ] || { log "kit $KD missing: not starting"; exit 3; }
  (cd "$KD" && find . -type f | sort) > "$W/kit_files_n$NR.txt"; sed 's|^\./||' "$W/kit_files_n$NR.txt" > "$W/kit_paths_n$NR.txt"
  # v8 overlay isolation (TP8S 08:xZ; union preflight TP8S/TP8K2 08:3xZ): xlock runs one container a hold (docker run once, docker
  # exec a step), so an earlier step's kit files stay in the rootfs (bstt1f3mqp adds request_receiver.py + req_push_queue.py to
  # bstt1f3's 48; fsup kits add engine.py). Ledger dir <sgl-workspace>/.s5_kit_ledger.d: orig/<path> = the image original of
  # every path a kit touched in this container (copied before its first overlay), absent.txt = paths the image does not have,
  # applied.txt = "<kit> <path>" of every applied kit file. Each step: (1) record the originals of this kit's new paths;
  # (2) earlier-kit paths this kit does not carry go back to the image (original restored, or the file removed when the image
  # has none; S5_KIT_RESTORE=0 -> S5 STOP instead); (3) copy this kit; (4) union check: every path of (this kit U applied) must
  # have md5 == this kit's file when listed, else the image original (absent: no file). Any mismatch -> S5 STOP before launch.
  LD=${S5_KIT_LEDGER:-$(dirname "$(dirname "$(dirname "$SG")")")/.s5_kit_ledger.d}
  mkdir -p "$LD/orig" && touch "$LD/applied.txt" "$LD/absent.txt" || { log "S5 STOP: kit ledger $LD not writable: not starting"; exit 3; }
  while read -r p; do
    { [ -e "$LD/orig/$p" ] || grep -qxF "$p" "$LD/absent.txt"; } && continue
    if [ -e "$SG/$p" ]; then mkdir -p "$(dirname "$LD/orig/$p")" && cp -p "$SG/$p" "$LD/orig/$p" || { log "S5 STOP: image original of $p not recorded: not starting"; exit 3; }
    else echo "$p" >> "$LD/absent.txt"; fi
  done < "$W/kit_paths_n$NR.txt"
  co=$(awk '{print $2}' "$LD/applied.txt" | sort -u | comm -23 - <(sort -u "$W/kit_paths_n$NR.txt")); nres=0; nrm=0
  if [ -n "$co" ]; then
    [ "${S5_KIT_RESTORE:-1}" = 1 ] || { log "S5 STOP: kit carry-over (S5_KIT_RESTORE=0): $(echo "$co" | wc -l) earlier-kit file(s) not in $KIT: $(echo "$co" | head -4 | tr '\n' ' ')"; exit 3; }
    for p in $co; do
      if grep -qxF "$p" "$LD/absent.txt"; then rm -f "$SG/$p" && nrm=$((nrm + 1)) || { log "S5 STOP: carry-over $p not removed: not starting"; exit 3; }
      else cp -p "$LD/orig/$p" "$SG/$p" && nres=$((nres + 1)) || { log "S5 STOP: carry-over $p not restored: not starting"; exit 3; }; fi
    done
    log "kit carry-over: $(echo "$co" | wc -l) earlier-kit file(s) not in $KIT back to the image (restored $nres, removed $nrm): $(echo "$co" | head -6 | tr '\n' ' ')"
  fi
  cp -r "$KD/." "$SG/" || { log "kit copy failed: not starting"; exit 3; }
  bad=$(cd "$KD" && find . -type f -exec cmp -s {} "$SG/{}" \; -o -type f -print | head -5)
  [ -z "$bad" ] || { log "kit copy mismatch: $bad: not starting"; exit 3; }
  python3 - "$SG" "$KD" "$LD" "$W/kit_paths_n$NR.txt" > "$W/kitchk_n$NR.txt" 2>&1 <<'PY'
import hashlib, os, sys
sg, kd, ld, kl = sys.argv[1:5]
kit = {l.strip() for l in open(kl) if l.strip()}
applied = {l.split(" ", 1)[1].strip() for l in open(os.path.join(ld, "applied.txt")) if " " in l.strip()}
absent = {l.strip() for l in open(os.path.join(ld, "absent.txt")) if l.strip()}
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else "ABSENT"
bad, rows = [], []
for p in sorted(kit | applied):
    if p in kit:
        want, src = md5(os.path.join(kd, p)), "kit"
    elif p in absent:
        want, src = "ABSENT", "image-absent"
    else:
        want, src = md5(os.path.join(ld, "orig", p)), "image"
    got = md5(os.path.join(sg, p))
    rows.append((p, got, src))
    if got != want:
        bad.append(f"{p} want {want[:12]} ({src}) got {got[:12]}")
dg = hashlib.md5("".join(f"{p} {g} {s}\n" for p, g, s in rows).encode()).hexdigest()[:16]
for f in ("srt/entrypoints/engine.py", "srt/environ.py", "srt/managers/scheduler.py"):
    r = [x for x in rows if x[0] == f]
    print(f"KITCHK file {f} " + (f"{r[0][1][:12]} ({r[0][2]})" if r else "untouched (image file, no kit in this container carries it)"))
print(f"KITCHK union {'PASS' if not bad else 'MISMATCH'} n={len(rows)} kit={len(kit)} carry={len(applied - kit)} digest={dg}")
for b in bad[:8]:
    print("KITCHK mismatch " + b)
sys.exit(1 if bad else 0)
PY
  kcrc=$?; while read -r l; do log "$l"; done < "$W/kitchk_n$NR.txt"
  [ $kcrc = 0 ] || { log "S5 STOP: KITCHK union check failed (rc $kcrc, overlay isolation; lines above): not starting"; exit 3; }
  sed "s|^|$KIT |" "$W/kit_paths_n$NR.txt" >> "$LD/applied.txt"
  log "kit $KIT: $(wc -l < "$W/kit_paths_n$NR.txt") files over $SG (ledger kits: $(awk '{print $1}' "$LD/applied.txt" | sort -u | tr '\n' ' ' | sed 's/ $//'); carry-over back to image: ${co:+$(echo "$co" | wc -l)}${co:-none})"
fi
# TP8K startup cut (1): c=1 CUDA graph lists, only when this SGLang has the flag (S5_CGBS=1)
CGX=()
if [ "${S5_CGBS:-0}" = 1 ]; then
  SA=/sgl-workspace/sglang/python/sglang/srt/server_args.py
  CGREF=$K/logs/serve/${XLOCK_ID:-manual}_${S5_CGREF_STEP:-s5w}/server_n$NR.log   # the old-flags producer's log (main guard)
  for fv in "--cuda-graph-bs-decode 1" "--cuda-graph-bs-prefill 8192"; do
    f=${fv%% *}
    if ! grep -q -- "\"$f\"" "$SA" 2>/dev/null; then log "startup cut: $f not in this SGLang (skipped)"; continue; fi
    if [ $f = --cuda-graph-bs-prefill ] && ! grep -q "Capture target prefill CUDA graph begin" "$CGREF" 2>/dev/null; then
      log "startup cut: $f dropped (no prefill graph capture in $CGREF: it may only narrow an existing list)"; continue; fi
    CGX+=($fv)
  done
fi
log "startup cut: env ${STUP:-none} (TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-unset} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-unset}); extra CLI: ${CGX[*]:-none}"
[ -n "${TRITON_CACHE_DIR:-}" ] && mkdir -p "$TRITON_CACHE_DIR"; [ -n "${TORCHINDUCTOR_CACHE_DIR:-}" ] && mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
# 3. mono plugin registration + import, checkpoint link dir (65 shards), draft
python3 - > "$W/plugin_n$NR.txt" 2>&1 <<'PY'
import importlib.metadata as m, os, sgl_amd_mono, sglang
eps = [e.value for e in m.entry_points(group="sglang.srt.plugins")]
print("plugins", eps, "sgl_amd_mono", os.path.dirname(sgl_amd_mono.__file__), "sglang", os.path.dirname(sglang.__file__))
assert "sgl_amd_mono:register_specs" in eps, eps
PY
[ $? = 0 ] || { log "mono plugin not registered or not importable ($(tail -2 "$W/plugin_n$NR.txt" | tr '\n' ' ')): not starting"; exit 3; }
log "$(tail -1 "$W/plugin_n$NR.txt")"
python3 - "$M" > "$W/ckpt_n$NR.txt" 2>&1 <<'PY'
import os, sys
from sgl_amd_mono.muse_spark.ckpt_guard import shard_problems
p = shard_problems(sys.argv[1], 65)
print("ckpt guard:", p or "65 shards OK")
sys.exit(1 if p else 0)
PY
[ $? = 0 ] || { log "checkpoint link dir incomplete ($(tail -1 "$W/ckpt_n$NR.txt")): not starting"; exit 3; }
[ -f $DR/model.safetensors ] && [ -f $DR/config.json ] || { log "draft $DR missing: not starting"; exit 3; }
if [ "$NR" = 0 ] && [[ $PHASES == *agentx* ]]; then
  [ -e /usr/local/bin/python3 ] || ln -s /usr/bin/python3.12 /usr/local/bin/python3
  [ -d /data/agentx1112/hfcache ] && timeout 120 /data/agentx1112/aiperf-venv/bin/python -c "import aiperf" > /dev/null 2>&1 ||
    { log "agentx client preflight failed (bundle /data/agentx1112, $(/usr/local/bin/python3 -V 2>&1)): not starting"; exit 3; }
  log "agentx client preflight ok ($(/usr/local/bin/python3 -V 2>&1))"
fi
# 4. server (T1 launch.sh flags at TP8/EP8, 2 nodes; c=1 scheduler at MRR 1)
DIST=(); [ "$TPS" = 8 ] && DIST=(--nnodes 2 --node-rank "$NR" --dist-init-addr "$MASTER_ADDR:$MASTER_PORT")
# main 12-24 04:1xZ: at TEP8 the breakable prefill CUDA graph capture fails (BCG output list vs tensor) -> prefill
# CUDA graph off by default in every arm; decode / verify / draft graphs stay on. S5_PFGRAPH=1 restores the T1 flags.
if [ "${S5_PFGRAPH:-0}" = 1 ]; then PFG=(--cuda-graph-max-bs-prefill 8192 --cuda-graph-backend-prefill breakable)
else PFG=(--cuda-graph-backend-prefill disabled); fi
log "prefill graph: ${PFG[*]} (S5_PFGRAPH=${S5_PFGRAPH:-0}; label: prefill-graph off (BCG list/tensor at TEP8) when 0)"
CMD=(python3 -m sglang.launch_server --model-path $M --tp-size $TPS --ep-size $TPS "${DIST[@]}" --max-total-tokens $MTT
  --attention-backend aiter --page-size 16 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.95
  --max-running-requests 1 --cuda-graph-max-bs-decode 1 --chunked-prefill-size 8192 --prefill-decode-interval 64
  --min-free-slots-delay 1 --disable-cuda-graph-padding --stream-interval 20 --schedule-policy shortest-prefill-first
  --swa-full-tokens-ratio 0.2 "${PFG[@]}"
  --scheduler-recv-interval 1 --tokenizer-worker-num 4
  --speculative-algorithm DFLASH --speculative-draft-model-path $DR --speculative-draft-attention-backend triton
  --speculative-num-draft-tokens 8 --speculative-draft-window-size 2048 --mm-attention-backend triton_attn
  --reasoning-parser muse --tool-call-parser muse --watchdog-timeout 1800 --served-model-name $SM --random-seed 42
  --enable-metrics --enable-amd-monokernel --host 0.0.0.0 --port $PORT "${CGX[@]}")
# B stack (main 04:4xZ, TP8K KIT c56d2bf58172 / 92f2bcbc3667): the user's launch script starts the server (it sources its own
# env/mono_tep8.env + env/sglang.env, set -a, so its knobs win); the session adds flags only via EXTRA_ARGS (listed in the
# manifest): --max-total-tokens (KV equality) and --port; prefill graph as served unless S5_PFGRAPH=0 (BCG fallback).
if [ -n "${S5_LAUNCH:-}" ]; then
  LX=$K/$S5_TREE/$S5_LAUNCH; [ -f "$LX" ] || { log "S5 STOP: launch script $LX missing"; exit 3; }
  XA="--max-total-tokens $MTT --port $PORT${S5_XARGS:+ $S5_XARGS}"
  [ "${S5_PFGRAPH:-1}" = 0 ] && XA="$XA --cuda-graph-backend-prefill disabled"
  [ -n "$AKF" ] && XA="$XA --admin-api-key $(cat "$AKF")"
  LENV=(MODEL=$M DRAFT=$DR MONO_SRC=$K/$S5_TREE NODE_RANK=$NR NNODES=$NN DIST_INIT=$MASTER_ADDR:$MASTER_PORT PORT=$PORT SIM=$SIM "EXTRA_ARGS=$XA")
  log "launch: $S5_LAUNCH md5 $(md5sum < "$LX" | cut -c1-12) env $(printf '%s ' "${LENV[@]}" | red)(prefill graph $([ "${S5_PFGRAPH:-1}" = 0 ] && echo 'off (fallback)' || echo 'ON as served'))"
  DRY=$(env "${LENV[@]}" DRY_RUN=1 bash "$LX" c1 2>&1) || { log "S5 STOP: launch DRY_RUN failed: $(tail -2 <<< "$DRY" | red)"; exit 3; }
  printf '%s\n' "$DRY" | red > "$W/launch_dry_n$NR.txt"
  CMD=(env "${LENV[@]}" bash "$LX" c1)
  log "start (B launch, DRY_RUN CMD): $(tail -1 <<< "$DRY" | red)"
  # main 07:1xZ preflight: with prof, the launch CMD must carry --admin-api-key (else /start_profile is refused: prof skipped)
  if [ "$NR" = 0 ] && [[ $PHASES == *prof* ]]; then
    if [ -n "$AKF" ] && grep -q -- "--admin-api-key $(cat "$AKF")" <<< "$DRY"; then log "PREFLIGHT admin key: present in the launch CMD (redacted; key file in the hold dir)"
    else log "WARN PREFLIGHT admin key: not in the launch CMD: prof will be skipped"; PHASES=$(sed 's/,prof//; s/^prof,//' <<< "$PHASES"); fi
  fi
fi
# S5_PREFLIGHT_ONLY=1 (main 04:4xZ lesson: a dry-run must run THIS script's preflight): every check above ran; exit 0 before
# the port check and the server start (CPU container, no GPU devices, --network none)
if [ "${S5_PREFLIGHT_ONLY:-0}" = 1 ]; then
  log "PREFLIGHT-ONLY PASS: all session checks done, server not launched; CMD: $(printf '%s ' "${CMD[@]}" | red)"
  if [ -n "${S5_PFCHK_PY:-}" ]; then  # TP8K2 knob-reach check (CPU, imports only) with the session env + the launch script's env files
    LD=$K/$S5_TREE/$(dirname "${S5_LAUNCH:-scripts/muse_spark_tp4/launch_tep8.sh}")
    # CFG_DIR exactly as launch_tep8.sh sets it before it sources the same two files (sglang.env reads it; set -u here)
    ( CFG_DIR=$LD/cfg; set -a; . "$LD/env/mono_tep8.env"; . "$LD/env/sglang.env"; set +a; export PYTHONPATH=$K/$S5_TREE:$K/pylib:$K/$S5_TREE
      cd /tmp && GPU_ARCHS=gfx1250 timeout 300 python3 -P "$K/$S5_PFCHK_PY" ${S5_PFCHK_ARG:-t1} ) > "$W/pfchk_n$NR.txt" 2>&1; prc=$?
    grep -E '^T1CHK' "$W/pfchk_n$NR.txt" | while read -r l; do log "$l"; done
    [ $prc = 0 ] || tail -3 "$W/pfchk_n$NR.txt" | while read -r l; do log "pfchk: $l"; done
    log "pfchk $S5_PFCHK_PY ${S5_PFCHK_ARG:-t1} md5 $(md5sum < "$K/$S5_PFCHK_PY" | cut -c1-12) rc $prc"; exit $prc
  fi
  exit 0
fi
(exec 3<>/dev/tcp/127.0.0.1/$PORT) 2> /dev/null && { log "refusing: port $PORT already in use on node $NR: not starting"; exit 3; }
log "start: $(printf '%s ' "${CMD[@]}" | red)"
cd /tmp
TL=$(date +%s)
"${CMD[@]}" > "$W/server_n$NR.log" 2>&1 &
SPID=$!
U=http://127.0.0.1:$PORT; BP=$((MASTER_PORT + 5))
FAULTS='Memory access fault|illegal instruction|page fault|HSA_STATUS_ERROR|core dumped|Watchdog caught|Health check failed'
code() {  # HTTP status of GET http://$1:$PORT/$2 (timeout $3 s), 000 on any error
  python3 -c 'import sys, urllib.request
try: print(urllib.request.urlopen(sys.argv[1], timeout=float(sys.argv[2])).status)
except Exception as e: print(getattr(e, "code", "000"))' "http://$1:$PORT/$2" "${3:-10}" 2>/dev/null; }
getj() {  # GET JSON; with an admin key set, sends it (2081 may rate /get_server_info admin_optional; TP8K2 07:2xZ). Key read from the file, never argv.
  python3 -c 'import sys, urllib.request
h = {}
if len(sys.argv) > 2 and sys.argv[2]: h["Authorization"] = "Bearer " + open(sys.argv[2]).read().strip()
sys.stdout.write(urllib.request.urlopen(urllib.request.Request(sys.argv[1], headers=h), timeout=30).read().decode())' "$1" "${AKF:-}" 2>/dev/null; }
ARPAT='spans across nodes|no fabric clique|DFlash2 gfx1250 selection|custom.?all.?reduce|quick.?all.?reduce|all_?reduce|all_?gather|RCCL|NCCL|mscclpp|symm|disabled|fallback'
argrep() {  # FK12 allreduce audit: every collective / disabled / fallback line of this node's server log (log only, no GPU work)
  { grep -aniE "$ARPAT" "$W/server_n$NR.log" | grep -av 'NCCL INFO'; grep -anE '\[AR\]|E-D' "$W/server_n$NR.log"; } 2>/dev/null | sort -t: -k1,1n -u | cut -d: -f2- > "$W/ar_n$NR.txt"
  log "AR lines n$NR: $(wc -l < "$W/ar_n$NR.txt") (-> ar_n$NR.txt); distinct: $(sed -E 's/^\[[^]]*\] //' "$W/ar_n$NR.txt" | cut -c1-140 | sort | uniq -c | sort -rn | head -12 | tr -s ' ' | tr '\n' ';' | mask)"
}
scan() {  # server log scan up to now: fault signatures -> FAIL-word lines (rc 1); tracebacks -> a WARN line only
  local f=$W/server_n$NR.log t fl
  t=$(grep -c "Traceback" "$f" 2>/dev/null); fl=$(grep -cE "$FAULTS" "$f" 2>/dev/null)
  log "server log scan: tb=${t:-0} faults=${fl:-0} lines=$(wc -l < "$f")"
  [ "${t:-0}" = 0 ] || log "WARN server log: ${t} tb block(s), first exception line: $(grep -m1 -A12 Traceback "$f" | grep -m1 -E '^[A-Za-z_.]+(Error|Exception)' | cut -c1-200 | mask)"
  [ "${fl:-0}" = 0 ] || { grep -m3 -E "$FAULTS" "$f" | cut -c1-300 | tee -a "$W/session_n$NR.log"; return 1; }
}
cache_md5() { (cd "$FLYDSL_RUNTIME_CACHE_DIR" && find . -type f ! -name '*.lock' -print0 | LC_ALL=C sort -z | xargs -0 -r md5sum) | tee "$W/cache_n$NR${1:-}.md5" | md5sum | cut -c1-16; }
k2sum() {  # F1 N0: this node's K2Ref dump files + the check-mode lines of its server log (rank 0, on node 0, logs them)
  [ -n "${SGLANG_AMD_MONO_CHECK_K2_DUMP:-}" ] || return 0
  local d=$SGLANG_AMD_MONO_CHECK_K2_DUMP f=$W/server_n$NR.log
  log "K2DUMP n$NR: $(find "$d" -type f -name 'k2_l*.pt' 2> /dev/null | wc -l) files $(du -sm "$d" 2> /dev/null | cut -f1) MB in $d; (layer, band): $(find "$d" -type f -name 'k2_l*.pt' -printf '%f\n' 2> /dev/null | sed -E 's/_s[0-9]+_r[0-9]+\.pt$//' | sort | uniq -c | awk '{printf "%s x%s;", $2, $1}'); log k2-ref $(grep -c 'monokernel k2-ref layer [0-9]*, ' "$f") skipped $(grep -c 'monokernel k2-ref layer [0-9]*: skipped' "$f") check-layer $(grep -c 'monokernel check layer' "$f")"
}
rankpids() {  # this node's own scheduler ranks: children of our launch_server $SPID that its log tags "TP<n> EP<n> PID<p>"
  comm -12 <(ps -o pid= --ppid $SPID 2> /dev/null | tr -d ' ' | sort) \
    <(grep -oE 'TP[0-9]+ EP[0-9]+ PID[0-9]+' "$W/server_n$NR.log" 2> /dev/null | sed -E 's/.*PID//' | sort -u) | tr '\n' ' ' | sed 's/ $//'
}
procdump() {  # procdump <tag> <pid...>: main 07:0xZ read-only shutdown fallback (py-spy has no ptrace here; no new caps): every
  # thread's /proc/<pid>/task/<tid>/{stat,wchan} (state + kernel wait channel), grouped -> $W/procdump_<tag>_n$NR.txt; no signal
  [ "${S5_PROCDUMP:-1}" = 1 ] || return 0
  local tag=$1 p t s c st wc f=$W/procdump_${1}_n$NR.txt; shift
  { echo "# procdump $tag $(date -u +%FT%TZ) node $NR server $SPID ranks: $*"
    for p in "$@"; do
      [ -d /proc/$p ] || { echo "## pid $p gone"; continue; }
      echo "## pid $p $(ps -o stat=,etime=,args= -p $p 2> /dev/null | cut -c1-120)"
      for t in /proc/$p/task/*; do
        s=$(cat $t/stat 2> /dev/null) || continue; c=${s#*(}; c=${c%)*}; st=${s##*) }; st=${st%% *}
        wc=$(cat $t/wchan 2>&1 | head -c 60); echo "${c// /_} $st ${wc// /_} ${t##*/}"
      done | awk '{k = $1 " " $2 " wchan=" $3; n[k]++; if (!(k in e)) e[k] = $4} END {for (k in n) printf "  %4d x %s (tid %s)\n", n[k], k, e[k]}' | sort -rn
    done; } > "$f" 2>&1
  log "procdump $tag n$NR: $(grep -c '^## pid [0-9]* [A-Z]' "$f") live of $# ranks -> $(basename "$f"); top: $(grep ' x ' "$f" | sort -rn | head -4 | tr -s ' ' | tr '\n' ';' | cut -c1-300)"
}
rankenv() {  # TP8K2 A3 audit (main OK 07:0xZ): one rank's real env (image-baked + ours), so a cross-node custom-AR switch is seen
  local p; p=$(rankpids | awk '{print $1}'); [ -n "$p" ] || { log "RANKENV n$NR: no rank pid yet"; return 0; }
  tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep -E '^(AITER_|SGLANG_|MORI_|NCCL_|RCCL_|HSA_)' | grep -vE '^SGLANG_(ADMIN_)?API_KEY=' | sort > "$W/rank_env_n$NR.txt"
  local k v ar=""; for k in AITER_CUSTOM_AR_USE_SYMM_MEM SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2; do
    v=$(grep -E "^$k=" "$W/rank_env_n$NR.txt" | cut -d= -f2-); ar="$ar $k=${v:-unset}"
    case ${v:-} in ""|0|false|False|FALSE) ;; *) log "WARN RANKENV n$NR: $k=$v in the rank env (opens a cross-node custom-AR path)";; esac
  done
  log "RANKENV n$NR pid $p: $(wc -l < "$W/rank_env_n$NR.txt") vars (AITER_ $(grep -c '^AITER_' "$W/rank_env_n$NR.txt"), SGLANG_ $(grep -c '^SGLANG_' "$W/rank_env_n$NR.txt"), MORI_ $(grep -c '^MORI_' "$W/rank_env_n$NR.txt"), NCCL_/RCCL_ $(grep -cE '^(NCCL|RCCL)_' "$W/rank_env_n$NR.txt"), HSA_ $(grep -c '^HSA_' "$W/rank_env_n$NR.txt")) -> rank_env_n$NR.txt;$ar"
}
stop_own() {  # SIGTERM our own launch_server once; bounded wait ($1 x 2 s, default 120 s); never a second signal
  local n=${1:-60} rp; rp=$(rankpids)
  log "stopping own server pid $SPID (SIGTERM, clean shutdown after a successful run)"; kill -TERM $SPID 2> /dev/null
  for i in $(seq $n); do kill -0 $SPID 2> /dev/null || return 0; [ $i = 4 ] && [ -n "$rp" ] && procdump stop8s $rp; sleep 2; done
  [ -n "$rp" ] && procdump stopend $rp
  if [ "$NR" = 0 ]; then log "HANG? own server pid $SPID still alive $((n * 2)) s after SIGTERM (left as is): $(ps -o pid,stat,etime,cmd --ppid $SPID | head -9 | tr '\n' ';')"
  else log "own server pid $SPID still up $((n * 2)) s after SIGTERM (node_rank >= 1 waits for rank-0's ShutdownReq, which the kit never delivers here; TP8K2 fix item): $(ps -o pid,stat,etime,cmd --ppid $SPID | head -9 | cut -c1-90 | tr '\n' ';')"; fi
  return 1
}
# main 09:2xZ (user standing rule automation; replaces 08:3xZ's fdinfo test): rank idle = KFD cu_occupancy (/sys/class/kfd/kfd/
# proc/<host pid>/stats_<gpuid>/cu_occupancy), read on the HOST by work/s5/kfdmon.py (chain13 runs it on node 1; read-only, no
# sudo; container pid -> host pid by NSpid of the host's /proc/<pid>/status) -> $KFDD/kfd_now.txt. Idle = cu_occupancy 0 on
# every GPU of every own rank in 5 fresh snapshots over 3 s + state S, and only after the positive control (RANKCAL: each own
# rank seen with cu_occupancy > 0 after node 0's server came up, fdinfo beside). No row, an unreadable file, a failed mapping or
# a stale snapshot -> UNKNOWN -> hold and ask. DRM fdinfo (sum of drm-engine-gfx / -compute ns) is logged only, never idle evidence
KFDD=${S5_KFDDIR:-$K/logs/serve/kfdmon}; TSEEN=0
FDI_PY='import os, sys
root, pid = sys.argv[1], sys.argv[2]
d = os.path.join(root, pid, "fdinfo")
try:
    fds = os.listdir(d)
except OSError as e:
    print("x fdinfo dir " + type(e).__name__)
    sys.exit(0)
seen, err = {}, 0
for fd in fds:
    try:
        txt = open(os.path.join(d, fd)).read()
    except OSError:
        err += 1
        continue
    kv = {}
    for l in txt.splitlines():
        if ":" in l:
            k, v = l.split(":", 1)
            kv[k.strip()] = v.strip()
    if kv.get("drm-driver") != "amdgpu" or not ("drm-engine-gfx" in kv or "drm-engine-compute" in kv):
        continue
    ns = lambda k: int((kv.get(k) or "0").split()[0])
    seen[(kv.get("drm-pdev"), kv.get("drm-client-id"))] = (ns("drm-engine-gfx"), ns("drm-engine-compute"))
if not seen:
    print("x no amdgpu drm-engine fdinfo (%d fds, %d unreadable)" % (len(fds), err))
    sys.exit(0)
print(sum(g for g, _ in seen.values()), sum(c for _, c in seen.values()), len(seen))'
fdsum() { local o; o=$(python3 -c "$FDI_PY" "${S5_PROCROOT:-/proc}" "$1" 2> /dev/null); echo "${o:-x fdinfo parse error}"; }  # "gfx_ns compute_ns clients" | "x <why>"
kfdsnap() {  # kfdsnap <max age s>: this hold's rows of the host's latest KFD snapshot, else one line "STALE <why>"
  awk -v now="$(date +%s.%N)" -v f="$1" -v c="ctr=yyq_xl_${XLOCK_ID:-none}" 'FNR == 1 {split($3, a, "="); if ($2 != "kfdmon" || now - a[2] > f) {printf "STALE %.1f s old\n", now - a[2]; exit} next} $2 == c' \
    "$KFDD/kfd_now.txt" 2> /dev/null || echo "STALE no readable $KFDD/kfd_now.txt"
}
rcal() {  # RANKCAL (positive control, main 09:2xZ): an own rank seen by kfdmon with cu_occupancy > 0 after node 0's server came
  # up (lastpos > TSEEN); one line a rank, fdinfo beside -> $W/rankcal_n$NR.txt; RANKTERM needs every own rank there
  local p r lp
  for p in $(rankpids); do
    grep -q "^$p " "$W/rankcal_n$NR.txt" 2> /dev/null && continue
    r=$(kfdsnap 30 | awk -v p="cpid=$p" '$4 == p' | tail -1); lp=$(sed -nE 's/.* lastpos=([0-9.]+) .*/\1/p' <<< "$r")
    [ "$TSEEN" -gt 0 ] && awk -v a="${lp:-0}" -v b="$TSEEN" 'BEGIN {exit !(a > b)}' || continue
    echo "$p $(sed -E 's/^ts=[^ ]+ ctr=[^ ]+ //' <<< "$r") | fdinfo gfx_ns compute_ns clients: $(fdsum "$p")" >> "$W/rankcal_n$NR.txt"
    log "RANKCAL n$NR pid=$p cu_occupancy > 0 while serving (positive control): $(tail -1 "$W/rankcal_n$NR.txt" | cut -d' ' -f2- | cut -c1-360)"
  done
}
KFDI_PY='import sys, time
f, ctr, fresh, pids = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]
ok, bad, last = {p: [] for p in pids}, {p: [] for p in pids}, 0.0
for i in range(5):  # 5 samples over 3 s
    if i:
        time.sleep(0.75)
    try:
        L = open(f).read().splitlines()
        ts = float(L[0].split()[2].split("=", 1)[1])
    except (OSError, IndexError, ValueError) as e:
        [bad[p].append("snapshot unreadable (%s)" % type(e).__name__) for p in pids]
        continue
    if time.time() - ts > fresh or ts <= last:
        [bad[p].append("snapshot %.1f s old%s" % (time.time() - ts, ", not new" if ts <= last else "")) for p in pids]
        continue
    last = ts
    rows = [dict(x.split("=", 1) for x in l.split() if "=" in x) for l in L[1:]]
    for p in pids:
        r = [x for x in rows if x.get("ctr") == ctr and x.get("cpid") == p]
        if len(r) == 1:
            ok[p].append(r[0])
        else:
            bad[p].append("%d KFD rows for this pid (host pid mapping)" % len(r))
rc = 0
for p in pids:
    s = ok[p]
    try:
        cu = [int(v.split(":")[1]) for r in s for v in r["cu"].split(",")]
    except (KeyError, IndexError, ValueError):
        cu = []
    why = sorted(set(bad[p] + [r.get("err", "?") for r in s if r.get("err") != "-"] + (["host pid changed"] if len({r.get("hpid") for r in s}) > 1 else [])))
    if why or len(s) != 5 or not cu:
        print("RANKTERM UNKNOWN pid=%s %s" % (p, "; ".join(why or ["no cu_occupancy value"])[:300]))
        rc = 1
    elif any(cu) or any(r.get("state") != "S" for r in s):
        print("RANKTERM BUSY pid=%s hpid=%s cu=%s state=%s" % (p, s[0]["hpid"], "|".join(r["cu"] for r in s), "".join(r.get("state", "?") for r in s)))
        rc = 1
    else:
        print("RANKTERM IDLE pid=%s hpid=%s cu_occupancy 0 on %d GPU(s) in 5 samples over 3 s, state %s" % (p, s[0]["hpid"], len(s[0]["cu"].split(",")), "".join(r["state"] for r in s)))
sys.exit(rc)'
ranks_idle() {  # ranks_idle <pid...>: rc 0 only if every pid has its RANKCAL (positive control) and is idle by KFD; RANKTERM lines
  local p l rc=0
  rcal
  for p in "$@"; do grep -q "^$p " "$W/rankcal_n$NR.txt" 2> /dev/null || { log "RANKTERM UNKNOWN pid=$p no positive control (no RANKCAL: no KFD row with cu_occupancy > 0 while serving): hold"; rc=1; }; done
  [ $rc = 0 ] || return 1
  touch "$KFDD/FAST_n$NR" 2> /dev/null; sleep 1  # kfdmon samples every 0.25 s while a FAST file is < 15 s old
  python3 -c "$KFDI_PY" "$KFDD/kfd_now.txt" "yyq_xl_${XLOCK_ID:-none}" "${S5_KFD_FRESH:-2}" "$@" > "$W/rankidle_n$NR.txt" 2>&1; rc=$?
  while read -r l; do log "$(sed 's/Traceback/TB/g' <<< "$l") | fdinfo $(fdsum "$(sed -nE 's/^RANKTERM [A-Z]+ pid=([0-9]+).*/\1/p' <<< "$l")")"; done < "$W/rankidle_n$NR.txt"
  return $rc
}
rankterm() {  # USER standing rule (05:5xZ), in-session automation approved by main 06:1xZ, exactly within the rule: only this node's
  # own scheduler ranks (children of our launch_server $SPID that its log tags "TP<n> EP<n> PID<p>"), in this container, after
  # the run ended (node 0's "S5_END ok"); idle first (main 09:2xZ: ranks_idle = KFD cu_occupancy 0 in 5 samples over 3 s + state
  # S, after the RANKCAL positive control; node 0 also gfx 0% on every GPU, sysfs gpu_busy_percent); busy or unknown -> RANKTERM HOLD, no signal,
  # report; ONE SIGTERM a rank, never SIGKILL; a rank still alive 60 s later -> stop and report, nothing more
  local kids tagged pids busy="" g v alive p
  kids=$(ps -o pid= --ppid $SPID | tr -d ' ' | sort)
  tagged=$(grep -oE 'TP[0-9]+ EP[0-9]+ PID[0-9]+' "$W/server_n$NR.log" | sed -E 's/.*PID//' | sort -u)
  pids=$(comm -12 <(echo "$kids") <(echo "$tagged") | tr '\n' ' '); pids=${pids% }
  [ -n "$pids" ] || { log "rank-term: no live scheduler rank of ours under pid $SPID (children: $(echo $kids))"; return 1; }
  if [ "$NR" = 0 ]; then  # node 0 keeps the sysfs gfx 0% test on top of KFD (main 08:3xZ)
    local sd=${S5_SYSDRM:-/sys/class/drm}  # (override only for the CPU replay of this function)
    ls $sd/card*/device/gpu_busy_percent > /dev/null 2>&1 || busy=" gpu_busy_percent unreadable"
    for g in $sd/card*/device/gpu_busy_percent; do [ -r "$g" ] || continue; v=$(cat "$g" 2> /dev/null); [ "$v" = 0 ] || busy="$busy $(basename "$(dirname "$(dirname "$g")")")=${v:-?}%"; done
    [ -z "$busy" ] || { log "RANKTERM HOLD: busy/unknown (node 0 gfx not 0%:$busy); ranks $pids left as is, no signal (report to main)"; return 1; }
  fi
  ranks_idle $pids || { log "RANKTERM HOLD: busy/unknown (KFD cu_occupancy / positive control; RANKTERM lines above); ranks $pids left as is, no signal (report to main)"; return 1; }
  log "RANKTERM (USER standing rule, main-approved automation): idle by KFD cu_occupancy after RANKCAL$([ "$NR" = 0 ] && echo ' + gfx 0% on every GPU'); one SIGTERM to own scheduler ranks $pids: $(ps -o pid=,stat=,etime=,args= -p "${pids// /,}" | cut -c1-80 | tr '\n' ';')"
  for p in $pids; do kill -TERM "$p" 2> /dev/null; done
  for i in $(seq 30); do alive=""; for p in $pids; do kill -0 "$p" 2> /dev/null && alive="$alive $p"; done; [ -z "$alive" ] && break; sleep 2; done
  if [ -n "$alive" ]; then log "HANG: RANKTERM ranks$alive still alive 60 s after one SIGTERM (no second signal; report): $(ps -o pid=,stat=,etime=,wchan=,args= -p "$(echo $alive | tr ' ' ',')" | cut -c1-100 | tr '\n' ';')"; return 1; fi
  log "RANKTERM: all ranks exited ($pids)"
  for i in $(seq 15); do kill -0 $SPID 2> /dev/null || break; sleep 2; done
  kill -0 $SPID 2> /dev/null && { log "HANG: launch_server pid $SPID still alive 30 s after its ranks exited (report)"; return 1; }
  return 0
}
chat() {  # chat MAXTOK PROMPT -> reply JSON
  python3 - "$U" "$SM" "$1" "$2" "$CHAT_TO" <<'PY'
import json, sys, time, urllib.request
url, sm, mt, prompt, to = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], float(sys.argv[5])
body = {"model": sm, "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": 0}
t = time.time()
r = urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                                  {"Content-Type": "application/json"}), timeout=to)
out = json.loads(r.read())
m = out["choices"][0]["message"]
print(json.dumps({"s": round(time.time() - t, 2), "content": (m.get("content") or "")[:800],
                  "reasoning": (m.get("reasoning_content") or "")[:300], "usage": out.get("usage")}))
PY
}
n1wait() {  # node 0: take node 1's one-line end report on MASTER_PORT+8 (bounded 330 s) -> $W/n1_end.txt
  [ "$NNW" = 1 ] && return 0
  timeout 340 python3 - $((MASTER_PORT + 8)) > "$W/n1_end.txt" 2>&1 <<'PY' || echo "no end report from node 1 within 330 s" >> "$W/n1_end.txt"
import socket, sys, time
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("0.0.0.0", int(sys.argv[1]))); s.listen(4)
s.settimeout(330)
c, a = s.accept(); c.settimeout(10)
print(c.recv(400).decode(errors="replace").strip(), "from", a[0])
PY
}
n1report() {  # node 1: one line to node 0's n1wait (3 tries)
  local i; for i in 1 2 3; do
    timeout 15 python3 -c 'import socket, sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), 5).sendall(sys.argv[3].encode())' "$MASTER_ADDR" $((MASTER_PORT + 8)) "S5_N1 $1 ${XLOCK_ID:-manual}" 2> /dev/null && return 0; sleep 3
  done; log "end report to node 0 not delivered ($1)"
}
beacon() {  # node 0: answer "S5_END <word> <id>" on MASTER_PORT+5 for 150 s (node 1's end signal)
  [ "$NNW" = 1 ] && { log "end '$1' (single-node control: no beacon)"; return 0; }
  log "end beacon '$1' on port $BP for 150 s"
  timeout 170 python3 - "$BP" "S5_END $1 ${XLOCK_ID:-manual}" <<'PY' || log "beacon could not serve on $BP (node 1 then leaves its server as is)"
import socket, sys, time
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("0.0.0.0", int(sys.argv[1]))); s.listen(8)
s.settimeout(2); end = time.time() + 150
while time.time() < end:
    try:
        c, _ = s.accept()
    except socket.timeout:
        continue
    try:
        c.sendall(sys.argv[2].encode() + b"\n")
    finally:
        c.close()
PY
}
if [ "$NR" = 0 ]; then
  t0=$(date +%s)
  until [ "$(code 127.0.0.1 health_generate 30)" = 200 ]; do
    kill -0 $SPID 2> /dev/null || { log "server exited during startup (node 0)"; tail -40 "$W/server_n0.log" | cut -c1-300 | tee -a "$W/session_n0.log"; beacon fail; log "RESULT s5 node0 FAIL (startup)"; exit 1; }
    [ $(( $(date +%s) - t0 )) -gt $T_UP ] && { log "HANG: not up after ${T_UP}s (server left running for inspection)"; tail -5 "$W/server_n0.log" | cut -c1-300 | tee -a "$W/session_n0.log"; beacon fail; log "RESULT s5 node0 FAIL (startup bound)"; exit 4; }
    sleep 10
  done
  [ -n "${S5_NCCL_DEBUG:-}" ] && nccl_net
  log "up after $(( $(date +%s) - t0 )) s; FlyDSL cache n0 $(find "$FLYDSL_RUNTIME_CACHE_DIR" -type f ! -name '*.lock' | wc -l) files md5 $(cache_md5)"
  # TP8S 12-24 17:3xZ (main): user rule, every in-kernel cross-node poll deadline <= 5 s -> each node-0 rank must print
  # "wait deadline 5 s" (kit binding.py clamp, MUSE_DEADLINE_S); any other value or < 4 lines is fatal before any phase
  DL5=$(grep -ac 'wait deadline 5 s' "$W/server_n0.log"); DLX=$(grep -aoE 'wait deadline [0-9.]+ s' "$W/server_n0.log" | grep -vc 'wait deadline 5 s')
  log "DEADLINE n0: 'wait deadline 5 s' lines $DL5, other values $DLX (gate ${S5_DL5_GATE:-1})"
  if [ "${S5_DL5_GATE:-1}" = 1 ] && { [ "$DL5" -lt 4 ] || [ "$DLX" != 0 ]; }; then log "S5 STOP: wait deadline not 5 s on every node-0 rank (DL5=$DL5 other=$DLX)"; beacon fail; log "RESULT s5 node0 FAIL (deadline gate)"; exit 1; fi
  # main 05:06Z (B base attempt 2 killed by a ce02-format assert): 2081 prints TWO pool lines a rank, the memory-derived
  # pre-cap sizing (e.g. 39511488 / 7902288) and then the capped final pool (= --max-total-tokens); the assert is on the
  # FINAL (last) "Use sliding window memory pool" line of each node-0 rank + its "Full KV Cache is allocated #tokens";
  # pre-cap lines are logged only. Fatal only when the target's final pool is wrong.
  python3 $K/work/s5/kvchk.py "$W/server_n0.log" "$MTT" "$SWAW" "$KVMODE" 4 > "$W/kvchk_n0.txt" 2>&1; kvrc=$?
  while read -r l; do log "$l"; done < "$W/kvchk_n0.txt"
  if [ $kvrc != 0 ]; then
    log "S5 STOP: KV pool is not the pinned one on all 4 node-0 ranks (want full_layer_tokens=$MTT, swa_layer_tokens=$SWAW; $(tail -1 "$W/kvchk_n0.txt"))"
    beacon fail; log "RESULT s5 node0 FAIL (KV pool)"; exit 1
  fi
  log "launch->ready $(( $(date +%s) - TL )) s (node 0, server start to health_generate 200)"
  CR=$(cdig); log "cache digest at ready: $CR"
  python3 - "$W/server_n0.log" "$TL" <<'PY' | tee -a "$W/session_n0.log"
import re, sys, datetime as dt
f, tl = sys.argv[1], int(sys.argv[2])
L = open(f, errors="replace").read().splitlines()
def t(pat, first=True):
    hit = None
    for l in L:
        if re.search(pat, l):
            m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", l)
            if m:
                hit = dt.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
                if first:
                    return hit
    return hit
lb, le = t(r"TP0 .*Load weight begin"), t(r"TP0 .*Load weight end", first=False)
kv, cb, ce = t(r"TP0 .*Memory pool end", first=False), t(r"TP0 .*Capture .*CUDA graph begin"), t(r"TP0 .*Capture .*CUDA graph end", first=False)
rd = t(r"The server is fired up")
d = lambda a, b: f"{b - a:.0f}" if a and b else "?"
print(f"STARTUP split [M, server log, s]: init {d(tl, lb)} | load (target+draft, incl. mono build) {d(lb, le)} | -> KV alloc {d(le, kv)} | KV -> ready {d(kv, rd)} (capture {d(cb, ce)}) | launch -> ready {d(tl, rd)}")
caps = sorted({re.sub(r"^\[[^]]*\] ", "", l.strip())[:200] for l in L if re.search(r"TP0 .*Capture .*CUDA graph (begin|end)", l, re.I)})
for c in caps[:8]:
    print("CAPTURE", c)
post = [l.strip()[:200] for l in L if "took" in l and "to compile after serving started" in l]
print(f"post-start compiles: {len(post)}" + (f" first: {post[0]}" if post else ""))
PY
  argrep
  grep -m8 -iE "monokernel|peer memory|fabric|muse_spark|plugin" "$W/server_n0.log" | cut -c1-300 | mask | sed 's/^/  /' | tee -a "$W/session_n0.log"
  rc=0
  if [[ $PHASES == *smoke* ]]; then
    SMT=64; [ "$SIM" = 1 ] || SMT=512  # reviewer 05:2xZ: SIM 0 = real reasoning; 64 tokens can end inside the thinking
    out=$(chat $SMT "What is 17 * 23? Answer with the number only." 2>&1); echo "$out" > "$W/smoke.json"
    log "smoke reply: $(echo "$out" | head -c 900 | mask)"
    if [ "$SIM" = 1 ]; then echo "$out" | grep -q '"content"' && log "RESULT s5 smoke PASS (SIM: reply only)" || { log "RESULT s5 smoke FAIL"; rc=1; }
    elif echo "$out" | grep -q '391'; then log "RESULT s5 smoke PASS (17*23 = 391)"
    elif echo "$out" | grep -q '"content"'; then log "WARN s5 smoke: reply without 391 in $SMT tokens (log-only; REF is the gate)"
    else log "RESULT s5 smoke FAIL (no reply)"; rc=1; fi
  fi
  if [ $rc = 0 ] && [[ $PHASES == *sanity* ]]; then
    i=0
    for p in "Name the capital of France and one famous landmark there, in one sentence." \
             "Write a Python function that returns the n-th Fibonacci number iteratively." \
             "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Show the computation briefly."; do
      i=$((i + 1)); out=$(chat 400 "$p" 2>&1); echo "$out" > "$W/sanity_$i.json"
      echo "$out" | grep -q '"content"' || { log "RESULT s5 sanity $i FAIL (no reply)"; rc=1; }
      log "sanity $i: $(echo "$out" | head -c 700 | tr '\n' ' ' | mask)"
    done
    grep -E "Decode batch" "$W/server_n0.log" | tail -3 | cut -c1-400 | sed 's/^/  /' | tee -a "$W/session_n0.log"
  fi
  if [ $rc = 0 ] && [[ ",$PHASES," == *,ref,* ]]; then  # token-exact reference (base vs train1 gate): full replies, temperature 0
    mkdir -p "$W/ref"; i=0
    for p in "What is 17 * 23? Answer with the number only." \
             "Name the capital of France and one famous landmark there, in one sentence." \
             "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring." \
             "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Show the computation briefly." \
             "Explain in three sentences why the sky is blue." \
             "List the first ten prime numbers, comma separated." \
             "Translate to French: The quick brown fox jumps over the lazy dog." \
             "Write a haiku about a GPU waiting on memory."; do
      i=$((i + 1))
      python3 - "$U" "$SM" "$p" "$W/ref/ref_$i.json" <<'PY' || { log "RESULT s5 ref $i FAIL"; rc=1; }
import json, sys, urllib.error, urllib.request
url, sm, prompt, out = sys.argv[1:5]
body = {"model": sm, "messages": [{"role": "user", "content": prompt}], "max_tokens": 512, "temperature": 0}
def post(b):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(),
                                             {"Content-Type": "application/json"}), timeout=300).read())
# main 03:3xZ (first served TEP8): real (SIM 0) acceptance + output ids beside the reply; the token-exact file keeps
# only prompt / reply / finish / token counts (per-request spec stats may differ between arms with equal tokens)
ext = {"return_spec_tokens_details": True, "return_output_ids_in_sglext": True}
try:
    r = post(dict(body, **ext)); xt = "ext"
except urllib.error.HTTPError as e:
    r = post(body); xt = f"plain (ext refused: HTTP {e.code})"
m = r["choices"][0]["message"]; u = r.get("usage") or {}
json.dump({"prompt": prompt, "content": m.get("content"), "reasoning": m.get("reasoning_content") or m.get("reasoning"),
           "finish": r["choices"][0].get("finish_reason"),
           "usage": {k: u.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}}, open(out, "w"), sort_keys=True)
sx = r.get("sglext") or r["choices"][0].get("sglext") or {}
sd = sx.get("spec_tokens_details") or {}
sd = sd[0] if isinstance(sd, list) and sd else sd
oi = sx.get("output_ids") or []
oi = oi[0] if oi and isinstance(oi[0], list) else oi
json.dump({"mode": xt, "spec": sd, "output_ids": oi, "usage": u}, open(out[:-5] + ".spec.json", "w"), sort_keys=True)
ct = u.get("completion_tokens")
print(f"REF_AL {out.rsplit('/', 1)[-1]} completion_tokens={ct} spec_accept_length={sd.get('spec_accept_length')} "
      f"spec_verify_ct={sd.get('spec_verify_ct')} tokens/verify={(ct / sd['spec_verify_ct']) if sd.get('spec_verify_ct') and ct else None} "
      f"output_ids={len(oi)} first8={oi[:8]} ({xt})")
PY
    done
    python3 - "$W/ref" <<'PY' 2>&1 | tee -a "$W/session_n0.log"
import glob, json, sys
xs = []
for f in sorted(glob.glob(sys.argv[1] + "/ref_*.spec.json")):
    d = json.load(open(f)); sd = d.get("spec") or {}; ct = (d.get("usage") or {}).get("completion_tokens")
    if sd.get("spec_verify_ct") and ct:
        xs.append((ct, sd["spec_verify_ct"], sd.get("spec_accept_length")))
if xs:
    print(f"REF_AL_SUMMARY [M] real (SIM 0) over {len(xs)} ref prompts: tokens/verify (pooled) {sum(c for c, _, _ in xs) / sum(v for _, v, _ in xs):.3f}, "
          f"mean spec_accept_length {sum((a or 0) for _, _, a in xs) / len(xs):.3f}, per prompt {[round(c / v, 2) for c, v, _ in xs]}")
else:
    print("REF_AL_SUMMARY none (no spec_tokens_details in the replies)")
PY
    log "REF sha $(cat "$W"/ref/ref_[0-9].json | sha256sum | cut -c1-16) ($i prompts, max_tokens 512, temperature 0; per prompt: $(for f in "$W"/ref/ref_[0-9].json; do sha256sum < "$f" | cut -c1-8; done | tr '\n' ' '))"
  fi
  if [[ ",$PHASES," == *,sref,* ]]; then  # v12: sampled REF AFTER smoke + ref (arm and control see the same history when both run smoke,ref,sref)
    mkdir -p "$W/sref"; i=0
    for p in "What is 17 * 23? Answer with the number only." \
             "Name the capital of France and one famous landmark there, in one sentence." \
             "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring." \
             "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Show the computation briefly." \
             "Explain in three sentences why the sky is blue." \
             "List the first ten prime numbers, comma separated." \
             "Translate to French: The quick brown fox jumps over the lazy dog." \
             "Write a haiku about a GPU waiting on memory."; do
      i=$((i + 1))
      python3 - "$U" "$SM" "$p" "$W/sref/sref_$i.json" <<'PY' || { log "RESULT s5 sref $i FAIL"; rc=1; }
import json, sys, urllib.request
url, sm, prompt, out = sys.argv[1:5]
body = {"model": sm, "messages": [{"role": "user", "content": prompt}], "max_tokens": 512, "temperature": 1.0,
        "top_k": 64, "top_p": 1.0, "seed": 11}
r = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                      {"Content-Type": "application/json"}), timeout=300).read())
m = r["choices"][0]["message"]; u = r.get("usage") or {}
json.dump({"prompt": prompt, "content": m.get("content"), "reasoning": m.get("reasoning_content") or m.get("reasoning"),
           "finish": r["choices"][0].get("finish_reason"),
           "usage": {k: u.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}}, open(out, "w"), sort_keys=True)
print(f"SREF_ONE {out.rsplit('/', 1)[-1]} completion_tokens={u.get('completion_tokens')} finish={r['choices'][0].get('finish_reason')}")
PY
    done
    log "SREF sha $(cat "$W"/sref/sref_[0-9].json | sha256sum | cut -c1-16) ($i prompts, max_tokens 512, temperature 1.0 top_k 64 top_p 1.0 seed 11, after smoke + ref (v12); per prompt: $(for f in "$W"/sref/sref_[0-9].json; do sha256sum < "$f" | cut -c1-8; done | tr '\n' ' '))"
  fi
  # >>> gsm8k (v10, TP8S 15:27Z user requirement): SIM 0 server only (forced accepts void the outputs); never fatal
  if [ $rc = 0 ] && [[ $PHASES == *gsm8k* ]]; then
    GDS=${S5_GSM_DATA:-/k/data/gsm8k/test.jsonl}; GCAP=${S5_GSM_CAP:-600}; el=$(( $(date +%s) - T0 ))
    if [ ! -s "$GDS" ]; then log "GSM8K SKIPPED: no dataset ($GDS)"
    elif [ "$SIM" != 0 ]; then log "GSM8K SKIPPED: SIM $SIM (the accuracy step needs the SIM 0 server)"
    elif [ $(( el + GCAP + 300 )) -gt "$N1_MAX" ]; then log "GSM8K SKIPPED: budget (${el} s elapsed + cap ${GCAP} s + 300 s end sequence > N1_MAX ${N1_MAX} s)"
    else
      GB0=$(stat -c %s "$W/server_n0.log"); gt0=$(date +%s.%N)
      log "GSM8K start: dataset $GDS md5 $(md5sum < "$GDS" | cut -c1-12) ($(wc -l < "$GDS") lines), 200 questions, 5 shots (default), T 0, port $PORT, cap ${GCAP} s"
      ( cd /tmp && timeout "$GCAP" python3 -m sglang.test.few_shot_gsm8k --host 127.0.0.1 --port "$PORT" --num-questions 200 --temperature 0 --data-path "$GDS" ) > "$W/gsm8k.txt" 2>&1; grc=$?
      gw=$(python3 -c 'import sys; print(f"{float(sys.argv[2]) - float(sys.argv[1]):.1f}")' "$gt0" "$(date +%s.%N)")
      GAL=$(tail -c +$((GB0 + 1)) "$W/server_n0.log" | grep -a ' TP0 ' | grep -a 'Decode batch' | grep -aoE 'accept len: [0-9.]+' | awk '{s += $3; n++} END {if (n) printf "%.3f (mean of %d TP0 Decode lines)", s / n, n; else print "none"}')
      gv() { grep -m1 -oE "^$1: [0-9.]+" "$W/gsm8k.txt" | awk '{print $2}'; }
      log "GSM8K [M] accuracy=$(gv Accuracy) invalid=$(gv Invalid) latency_s=$(gv Latency) wall_s=$gw accept_len_real=$GAL rc=$grc kit=$KIT sim=$SIM"
      [ $grc = 0 ] || log "WARN GSM8K rc $grc (not fatal): $(tail -3 "$W/gsm8k.txt" | tr '\n' ' ' | sed 's/Traceback/TB/g; s/HANG/H-NG/g' | cut -c1-300 | mask)"
    fi
  fi
  # main 05:0xZ: served-object check at SERVER UP, before AgentX (the FlyDSL cache is final once capture ends): a NO-OP /
  # stale arm stops here instead of burning the AgentX window. S5_OBJBASE = the base cache (rel /k), S5_OBJWANT = md5s
  if [ $rc = 0 ] && [ -n "${S5_OBJBASE:-}" ]; then
    PYTHONPATH=$K/pylib timeout 240 python3 -P $K/work/s5/objchk.py "$K/$S5_OBJBASE" "$FLYDSL_RUNTIME_CACHE_DIR" "${S5_OBJWANT:-5281c39f1de3}" > "$W/objchk_n0.txt" 2>&1; orc=$?
    grep -E '^OBJ' "$W/objchk_n0.txt" | cut -c1-300 | while read -r l; do log "$l"; done
    if [ $orc = 2 ]; then log "WARN objchk TOOL-ERROR at server up (rc 2): AgentX runs anyway, s5o re-checks after the run"; tail -3 "$W/objchk_n0.txt" | sed "s/Traceback/TB/g; s/HANG/H-NG/g" | while read -r l; do log "objchk: $l"; done
    elif [ $orc != 0 ]; then log "RESULT s5 objchk FAIL at server up (rc $orc): NO-OP / stale arm; AgentX not run"; tail -3 "$W/objchk_n0.txt" | while read -r l; do log "objchk: $l"; done; rc=1
    else log "objchk at server up PASS (base $S5_OBJBASE, want ${S5_OBJWANT:-5281c39f1de3})"; fi
  fi
  # >>> sbench (v8, TP8K2 07:50Z Q4 short serving arm; work/s5/sbench.py). Bounded like prof: skipped (WARN) when the elapsed time
  # + cap + 300 s end sequence passes N1_MAX. Fatal only when no bench request completes / the client fails (rc != 0, 3)
  if [ $rc = 0 ] && [[ $PHASES == *sbench* ]]; then
    [ -s "$W/rank_env_n0.txt" ] || rankenv
    av() { grep -E "^$1=" "$W/rank_env_n0.txt" 2> /dev/null | head -1 | cut -d= -f2-; }
    log "SBENCH armenv n0 (rank env): SGLANG_SCHED_MQ_PUSH=$(av SGLANG_SCHED_MQ_PUSH) SGLANG_ROCM_MUSE_PREFILL_SP=$(av SGLANG_ROCM_MUSE_PREFILL_SP) SGLANG_MUSE_LMHEAD_ARGMAX=$(av SGLANG_MUSE_LMHEAD_ARGMAX) SGLANG_AMD_MONO_MUSE_FDR_C1=$(av SGLANG_AMD_MONO_MUSE_FDR_C1) | kit $KIT sglenv ${S5_SGLENV:-none} cache $(basename "$FLYDSL_RUNTIME_CACHE_DIR") RUN_ONLY=$RONLY seed ${SEED:-none}"
    case ${S5_SB_PROOF:-none} in  # arm labels (TP8K2 08:07Z: SP-off is labelled with its placement side effect)
      control) SBL="control: T1 stack" ;; mqpush) SBL="MQP: T1 + SGLANG_SCHED_MQ_PUSH=1" ;;
      spoff) SBL="SP off + expert placement off (checkpoint order)" ;; f1n0) SBL="F1 N0: T1 control in check mode (eager, K2Ref dumps)" ;;
      e0ctl) SBL="E0a control: T1 fsup3" ;; fair) SBL="E0b T1+fair (sampled batch runs the real verify)" ;; s1) SBL="E0c T1+fair+S1 (sparse sampled verify)" ;;
      ed2) SBL="E0d T1+fair+S1+ED2 (inboxes + poll gate)" ;;
      *) SBL=${S5_SB_PROOF:-none} ;;
    esac
    SBD=${S5_SB_DUR:-120}; SBT=$(( SBD + ${S5_SB_SLACK:-300} )); SBI=${S5_SB_ISL:-${S5_PROF_ISL:-120720}}; el=$(( $(date +%s) - T0 ))
    if [ $(( el + SBT + 300 )) -gt "$N1_MAX" ]; then log "WARN sbench skipped: ${el} s elapsed + cap ${SBT} s + 300 s end sequence > N1_MAX ${N1_MAX} s"
    else
      log "sbench: c=1 ${SBD} s on one ISL $SBI prompt (${S5_PROF_ISL_SRC:-default}) resent with OSL ${S5_SB_OSL:-4096}, then ${S5_SB_PFN:-1} fresh ${S5_SB_PFISL:-32768}-token prefill(s) OSL ${S5_SB_PFOSL:-8}; SIM $SIM; cap ${SBT} s"
      timeout $SBT python3 $K/work/s5/sbench.py --url "$U" --log "$W/server_n0.log" --isl $SBI --osl ${S5_SB_OSL:-4096} --dur $SBD \
        --pf-isl ${S5_SB_PFISL:-32768} --pf-osl ${S5_SB_PFOSL:-8} --pf-n ${S5_SB_PFN:-1} --blo ${S5_SB_BLO:-115000} --bhi ${S5_SB_BHI:-135000} --tag "${XLOCK_STEP_NAME:-s5}" --label "$SBL" --sampling "${S5_SB_SAMPLING:-greedy}" \
        --json-out "$W/sbench.json" ${AKF:+--admin-key-file "$AKF"} 2>&1 | sed 's/Traceback/TB/g; s/HANG/H-NG/g' | red > "$W/sbench.txt"
      sbrc=${PIPESTATUS[0]}
      grep -E '^SBENCH ' "$W/sbench.txt" | cut -c1-700 | mask | while read -r l; do log "$l"; done
      MQL=$(grep -c 'SGLANG_SCHED_MQ_PUSH: requests pushed one way to 7 ranks (3 on this host, 4 remote)' "$W/server_n0.log")
      MQA=$(grep -c 'SGLANG_SCHED_MQ_PUSH: requests pushed one way' "$W/server_n0.log"); EPL=$(grep -c 'Muse expert placement (' "$W/server_n0.log")
      # v10 E0 proofs: fair line ranks (distinct TPn of this node), TP0 S1 startup line, dflash_sparse_verify_ct after the bench
      FAIRL='DFlash simulated acceptance: a sampled batch runs the real verify (gathered logits, sampling accept), then the forced counts'
      S1L='DFLASH sparse verify enabled for sampled batches with top_k <= 64.'
      FRR=$(grep -aF "$FAIRL" "$W/server_n0.log" | grep -oE ' TP[0-9]+ ' | tr -d ' ' | sort -u | tr '\n' ' '); FRN=$(echo $FRR | wc -w)
      S1N=$(grep -aF "$S1L" "$W/server_n0.log" | grep -cE '^\[[^]]* TP0 ')
      # E0 arm d (ED2 on fair+S1): node-0 ranks TP0-3 (chain_e0 checks all 8)
      rk() { grep -aF "$1" "$W/server_n0.log" | grep -aF "${2:-}" | grep -oE ' TP[0-9]+ ' | sort -u | wc -l; }
      EDN=$(rk 'DFlash2 E-D: draft inbox on (deadline 5 s)'); EVN=$(rk 'DFlash2 E-V: verify inbox on (deadline 5 s)')
      HSR=$(grep -acF 'Host stamp ring on' "$W/server_n0.log"); SSD=$(grep -acF 'side stream (SGLANG_MUSE_APPEND_SIDE): True' "$W/server_n0.log")
      PGW=$(grep -acF 'DFlash2 poll gate: startup window closed at decode cycle' "$W/server_n0.log"); FKN=0
      for r in 0 1 2 3; do n3=0; for k in "first ('draft forward', 1, True, 'argmax')" "first ('verify forward', 1, True)" "first ('draft forward', 1, True, 'sparse')"; do
        grep -aF "$k" "$W/server_n0.log" | grep -aF 'deadline 5 s' | grep -qE " TP$r " && n3=$((n3 + 1)); done; [ $n3 = 3 ] && FKN=$((FKN + 1)); done
      SVC=""; if [[ ${S5_SB_PROOF:-} =~ ^(e0ctl|fair|s1|ed2)$ ]]; then
        getj "$U/get_server_info" > "$W/server_info_sb.json"
        SVC=$(python3 -c 'import json, sys
def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "dflash_sparse_verify_ct": yield v
            else: yield from walk(v)
    elif isinstance(o, list):
        for v in o: yield from walk(v)
try: vs = list(walk(json.load(open(sys.argv[1]))))
except Exception: vs = []
print(int(sum(v for v in vs if isinstance(v, (int, float)))) if vs else "")' "$W/server_info_sb.json" 2> /dev/null)
        VCC=$(python3 -c 'import json, sys
r = json.load(open(sys.argv[1])).get("req", [])
print(sum(x.get("spec_verify_ct") or 0 for x in r))' "$W/sbench.json" 2> /dev/null)
        log "E0PROOF n0 ${S5_SB_PROOF}: fair_line_ranks=[${FRR% }] ($FRN of TP0-3) s1_tp0_lines=$S1N dflash_sparse_verify_ct=${SVC:-absent} bench_verify_ct_client=${VCC:-?} sampling=${S5_SB_SAMPLING:-greedy}"
        [ "${S5_SB_PROOF}" = ed2 ] && log "E0PROOF n0 ed2: E-D inbox ranks $EDN/4, E-V inbox ranks $EVN/4, host stamp ring lines $HSR, side stream True lines $SSD, poll-gate startup-window lines $PGW, ranks with the 3 first sampled keys (deadline 5 s) $FKN/4, steady-state: $(grep -aoE 'steady-state barriers [0-9]+' "$W/server_n0.log" | sort | uniq -c | tr -s ' ' | tr '\n' ';' | cut -c1-160)"
        [ "${S5_SB_PROOF}" = s1 ] && [ "$FRN" -gt 0 ] && log "WARN E0PROOF s1: fair line on $FRN rank(s) in the S1 arm (a dense sampled batch: top_p < 1 or top_k > 64?) -> flag"
      fi
      case ${S5_SB_PROOF:-none} in
        control) [ "$MQA" = 0 ] && [ -z "$(av SGLANG_ROCM_MUSE_PREFILL_SP)" ] && pr=PASS || pr=MISSING ;;
        mqpush)  [ "$MQL" -ge 1 ] && pr=PASS || pr=MISSING ;;
        spoff)   [ "$(av SGLANG_ROCM_MUSE_PREFILL_SP)" = 0 ] && [ "$MQA" = 0 ] && pr=PASS || pr=MISSING ;;
        e0ctl)   [ "$FRN" = 0 ] && [ "$S1N" = 0 ] && pr=PASS || pr=MISSING ;;
        fair)    [ "$FRN" -ge 4 ] && [ "$S1N" = 0 ] && pr=PASS || pr=MISSING ;;
        s1)      [ "$S1N" -ge 1 ] && [ "${SVC:-0}" -gt 0 ] 2> /dev/null && pr=PASS || pr=MISSING ;;
        ed2)     [ "$S1N" -ge 1 ] && [ "${SVC:-0}" -gt 0 ] 2> /dev/null && [ "$EDN" = 4 ] && [ "$EVN" = 4 ] && [ "$HSR" -ge 1 ] && [ "$SSD" -ge 1 ] && [ "$PGW" -ge 1 ] && [ "$FKN" = 4 ] && pr=PASS || pr=MISSING ;;
        f1n0)    [ "$(av SGLANG_AMD_MONO_CHECK)" = 1 ] && [ "$(find "${SGLANG_AMD_MONO_CHECK_K2_DUMP:-/nonexistent}" -type f -name 'k2_l*.pt' 2> /dev/null | wc -l)" -gt 0 ] && pr=PASS || pr=MISSING ;;
        *)       pr=n/a ;;
      esac
      log "SBENCH proof ${S5_SB_PROOF:-none} [$SBL] $pr: mq_push_lines=$MQL (any form $MQA; want >= 1 only in mqpush) rank-env PREFILL_SP=$(av SGLANG_ROCM_MUSE_PREFILL_SP) (want 0 only in spoff) expert_placement_lines=$EPL (info: needs SP prefill; 0 expected with SP off)"
      case $sbrc in
        0) log "RESULT s5 sbench PASS ($(grep -c '^SBENCH req [0-9]* ttft' "$W/sbench.txt") bench requests, rc 0)" ;;
        3) log "WARN sbench readout incomplete (rc 3: no bucket line, no STEPTIME or a readout error); the client numbers stand" ;;
        *) log "RESULT s5 sbench FAIL (rc $sbrc)"; tail -5 "$W/sbench.txt" | cut -c1-300 | mask | while read -r l; do log "sbench: $l"; done; rc=1 ;;
      esac
    fi
  fi
  # <<< sbench
  if [ $rc = 0 ] && [[ $PHASES == *agentx* ]]; then
    UNSAFE=; [ "$AGX_DUR" -lt 900 ] && UNSAFE=--unsafe-override
    A=$W/agentx/c${AGX_C}_${AGX_DUR}s_$(date -u +%H%M); mkdir -p "$A"
    log "agentx C$AGX_C ${AGX_DUR}s, scenario agentx with its defaults ${UNSAFE:+(--unsafe-override: window below 900 s)} -> $A"
    # reviewer/main 05:2xZ: aiperf's 6.29 GiB dataset mmap cache lives in ~/.cache/aiperf of a fresh container (cold every
    # hold); keep it on the local-disk agentx bind (host ~/agentx1112/aiperf_cache) so only the first hold builds it
    mkdir -p /data/agentx1112/aiperf_cache "$HOME/.cache" && { [ -e "$HOME/.cache/aiperf" ] || ln -s /data/agentx1112/aiperf_cache "$HOME/.cache/aiperf"; }
    log "aiperf cache: $HOME/.cache/aiperf -> $(readlink "$HOME/.cache/aiperf" || echo 'not a link'); mmap entries: $(ls /data/agentx1112/aiperf_cache/dataset_mmap 2>/dev/null | wc -l)"
    ( export HF_HUB_OFFLINE= TRANSFORMERS_OFFLINE= HF_DATASETS_OFFLINE=1 HF_HOME=/data/agentx1112/hfcache PYTHONPATH=/data/agentx1112/pyoverlay \
        AIPERF_DATASET_CONFIGURATION_TIMEOUT=10800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=10800
      cd / && exec timeout --signal=INT $(( AGX_DUR + 1200 )) /data/agentx1112/aiperf-venv/bin/aiperf profile \
        --scenario agentx --url "$U" --endpoint /v1/chat/completions \
        --model $SM --tokenizer $M --tokenizer-trust-remote-code \
        --concurrency $AGX_C --benchmark-duration "$AGX_DUR" --record-processors 1 --server-metrics "$U/metrics" \
        --public-dataset semianalysis_cc_traces_weka_062126 --output-artifact-dir "$A" $UNSAFE --no-gpu-telemetry --ui none ) \
      > "$W/agentx_c$AGX_C.log" 2>&1
    arc=$?; log "agentx C$AGX_C rc=$arc ($(ls "$A"/profile_export.jsonl 2>/dev/null | wc -l) profile_export.jsonl)"
    HIST_LAST_S=0 AGX_DUR_S=$AGX_DUR python3 $K/work/s5/agx_summary.py "$A" $TPS "$W/server_n0.log" > "$A/summary.json" 2>&1
    log "summary ($TPS chips): $(head -c 1500 "$A/summary.json" | tr '\n' ' ' | mask)"
    # TP8K2/main 05:2xZ: metric of record = the user's in-tree agx_req.py (InferenceX processing: P90 interactivity = 1/P90 of
    # per-request inter_token_latency, linear interp; throughput/chip = (ISL incl. cached + OSL)/(max end - min start)/chips)
    AQ=$K/$S5_TREE/scripts/muse_spark_tp4/agx_req.py
    if [ -f "$AQ" ]; then timeout 120 python3 -P "$AQ" --chips $TPS --point c1 "$A" > "$A/agx_req.txt" 2>&1; aqrc=$?
      log "agx_req (metric of record, $(md5sum < "$AQ" | cut -c1-12), rc $aqrc): $(head -c 1800 "$A/agx_req.txt" | tr '\n' ' ' | mask)"
    else log "agx_req: $AQ not in this tree (skipped)"; fi
    getj "$U/get_server_info" > "$A/server_info.json"
    python3 - "$A/server_info.json" <<'PY' 2>&1 | tee -a "$W/session_n0.log"
import json, statistics, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as ex:
    print(f"STEPTIME none ({type(ex).__name__})"); sys.exit(0)
def find(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "step_time_dict":
                return v
            r = find(v)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = find(v)
            if r is not None:
                return r
st = find(d)
if not st:
    print("STEPTIME none (no step_time_dict)"); sys.exit(0)
for k, v in (st.items() if isinstance(st, dict) else []):
    xs = [float(x) for x in (v if isinstance(v, list) else [v]) if isinstance(x, (int, float))]
    if xs:
        print(f"STEPTIME {k}: n={len(xs)} median={statistics.median(xs):.4f} (server units) [M]")
PY
    log "decode log lines: cuda graph True $(grep 'Decode batch' "$W/server_n0.log" | grep -c 'cuda graph: True'), False $(grep 'Decode batch' "$W/server_n0.log" | grep -c 'cuda graph: False')"
    # reviewer/main 05:2xZ: fail only when no profiling records exist; rc != 0 with records is a WARN (run kept)
    np=$(grep -c '"benchmark_phase":"profiling"' "$A/profile_export.jsonl" 2>/dev/null); np=${np:-0}
    if [ "$np" -gt 0 ]; then [ $arc = 0 ] || log "WARN agentx rc $arc but $np profiling records kept"
    else log "RESULT s5 agentx FAIL (rc $arc, 0 profiling records)"; tail -15 "$W/agentx_c$AGX_C.log" | cut -c1-300 | tee -a "$W/session_n0.log"; rc=1; fi
  fi
  if [ $rc = 0 ] && [[ $PHASES == *prof* ]]; then  # bounded GPU-only traces (no CPU activities, no stacks), every rank's files
    # main 05:3xZ/05:4xZ (user: profile right after the run): two captures, node 1's ranks write the same paths on node 1's disk.
    # decode : ISL = AgentX median input length (S5_PROF_ISL <= 128K, source S5_PROF_ISL_SRC) else 32K; /start_profile 25 steps
    #          posted after the first streamed token (prefill done). prefill: fresh 32K request, /start_profile 3 steps posted
    #          right before it (~3 cold 8192-token chunks). A prof failure is a WARN (the AgentX number is already taken; a dead
    #          server still fails at health_generate below)
    PISL=${S5_PROF_ISL:-32768}
    for pm in decode prefill; do
      if [ $pm = decode ]; then PD="$W/traces/prof_decode_isl$PISL"; PA=(--isl $PISL --osl 1200 --steps 25 --prefix tep8dec); PT=600
      else PD="$W/traces/prof_prefill_isl32768"; PA=(--isl 32768 --osl 8 --steps 3 --prefix tep8pf); PT=300; fi
      # node 1 gives up at N1_MAX without node 0's end beacon: run a capture only if it plus the end sequence (~300 s) still fits
      el=$(( $(date +%s) - T0 )); if [ $(( el + PT + 300 )) -gt "$N1_MAX" ]; then
        log "WARN prof $pm skipped: ${el} s elapsed + cap ${PT} s + 300 s end sequence > N1_MAX ${N1_MAX} s"; continue; fi
      mkdir -p "$PD"
      log "prof $pm: GPU-only /start_profile ${PA[*]}, cap 120 s, SIM $SIM$([ $pm = decode ] && echo ", ISL source: ${S5_PROF_ISL_SRC:-default 32K}") -> $PD"
      timeout $PT python3 $K/work/s5/prof_client.py --url "$U" --mode $pm "${PA[@]}" --outdir "$PD" --ranks 4 --activities GPU ${AKF:+--admin-key-file "$AKF"} \
        --cap-s 120 --sampling "${S5_PROF_SAMPLING:-greedy}" > "$W/prof_$pm.log" 2>&1
      prc=$?; log "prof $pm rc=$prc $(grep -E '^(sampling|warmup|mode |request done|start_profile|CAP)' "$W/prof_$pm.log" | tr '\n' ' ' | sed "s/Traceback/TB/g; s/HANG/H-NG/g" | cut -c1-500 | mask); node-0 traces $(ls "$PD"/*.trace.json.gz 2>/dev/null | wc -l) ($(du -sh "$PD" 2>/dev/null | cut -f1))"
      [ $prc = 0 ] || log "WARN prof $pm rc $prc (print-and-continue): $(tail -3 "$W/prof_$pm.log" | tr "\n" " " | sed "s/Traceback/TB/g; s/HANG/H-NG/g" | cut -c1-300 | mask)"
    done
  fi
  argrep
  scan || rc=1
  log "server.log monokernel lines: $(grep -c -i monokernel "$W/server_n0.log")"
  C1=$(cdig); if [ "$RONLY" = 1 ] && [ "$C1" != "$C0" ]; then log "CACHE CHANGED under RUN_ONLY: before $C0 after $C1"; rc=1; else log "cache digest after: $C1 (before $C0)"; fi
  [ "$RONLY" = 1 ] || [ "$C1" = "${CR:-$C1}" ] || log "CACHE GREW DURING SERVE (RUN_ONLY=0, warning): at ready $CR, after $C1 ($(find "$FLYDSL_RUNTIME_CACHE_DIR" -type f ! -name '*.lock' -newermt "@$(( TL ))" | wc -l) files newer than launch)"
  log "one-cache end n0: md5 list $(cache_md5 _end) (cache_n0_end.md5)"; k2sum
  if [ $rc = 0 ] && [ "$(code 127.0.0.1 health_generate 60)" = 200 ]; then
    n1wait & LPID=$!  # node 1's end report (stopped / rank-term / hang) on MASTER_PORT+8, bounded 330 s
    beacon ok & BPID=$!
    sleep 45  # node 1 polls the beacon every ~15-30 s and snapshots its log scan before either server stops
    if stop_own; then wait $BPID; wait $LPID; log "node 1 end report: $(cat "$W/n1_end.txt" 2> /dev/null | tr '\n' ' ' | sed 's/HANG/H-NG/g' | cut -c1-200)"
      touch "$W/DONE"; log "RESULT s5 node0 rc=0 ($(( $(date +%s) - T0 )) s)"; exit 0; fi
    wait $BPID; wait $LPID; log "RESULT s5 node0 FAIL (own stop) ($(( $(date +%s) - T0 )) s)"; exit 1
  fi
  log "server left running for inspection (report only: nothing stopped or killed)"; beacon fail
  log "RESULT s5 node0 FAIL rc=1 ($(( $(date +%s) - T0 )) s)"; exit 1
else
  seen=0; t0=$(date +%s); end=""
  while kill -0 $SPID 2> /dev/null; do
    if [ "$(code "$MASTER_ADDR" health 10)" = 200 ]; then
      [ $seen = 0 ] && log "node 0's server up after $(( $(date +%s) - t0 )) s; FlyDSL cache n$NR $(find "$FLYDSL_RUNTIME_CACHE_DIR" -type f ! -name '*.lock' | wc -l) files md5 $(cache_md5)"
      [ $seen = 0 ] && [ -n "${S5_NCCL_DEBUG:-}" ] && nccl_net
      [ $seen = 0 ] && { TSEEN=$(date +%s); log "KFD n$NR at node 0 up: $(head -1 "$KFDD/kfd_now.txt" 2> /dev/null || echo "no snapshot $KFDD/kfd_now.txt (kfdmon not running: RANKTERM will hold)"); own rows $(kfdsnap 30 | grep -c ' cpid=')"; }
      seen=1; rcal
    fi
    end=$(timeout 5 python3 -c 'import socket, sys; print(socket.create_connection((sys.argv[1], int(sys.argv[2])), 3).recv(200).decode().strip())' "$MASTER_ADDR" $BP 2> /dev/null)
    [ -n "$end" ] && break
    # node 0 beacons "fail" on each of its own failure paths, so node 1 waits for the beacon (or N1_MAX) even when node 0's
    # port is not reachable from here; the /health probe above is informative only
    [ $seen = 0 ] && [ -z "${warned:-}" ] && [ $(( $(date +%s) - t0 )) -gt $((T_UP + 200)) ] && { log "node 0's /health not seen from node $NR after $((T_UP + 200))s (still waiting for its end beacon)"; warned=1; }
    [ $(( $(date +%s) - T0 )) -gt "$N1_MAX" ] && { log "node 1 bound ${N1_MAX}s reached without node 0's end beacon"; break; }
    sleep 15
  done
  if kill -0 $SPID 2> /dev/null; then
    case $end in
      "S5_END ok"*) log "node 0 ended ok ($end)"; for d in "$W"/traces/*/; do [ -d "$d" ] && log "node $NR traces $d: $(ls "$d" | wc -l) files $(du -sh "$d" | cut -f1)"; done; argrep
                    log "one-cache end n$NR: md5 list $(cache_md5 _end) (cache_n${NR}_end.md5)"; k2sum
                    sc=0; scan || sc=1
                    # end sequence (main 06:1xZ): our launch_server first (60 s); its ranks wait for a rank-0 ShutdownReq that never
                    # arrives (kit bug, TP8K2), so then the USER standing rule (rankterm); node 0 gets the outcome on MASTER_PORT+8
                    st=stopped; stop_own ${S5_N1_STOPN:-30} || { if rankterm; then st=stopped_by_rankterm; else st=left_running; fi; }
                    [ "${S5_FSUP:-0}" = 1 ] && grep -E 'SGLANG_FOLLOWER_SUPERVISOR|follower supervisor|schedulers exited|terminated with -15' "$W/server_n$NR.log" | tail -14 | cut -c1-260 | while read -r l; do log "FSUP n$NR | $l"; done
                    n1report "$st"
                    [ $sc = 0 ] && [ $st != left_running ] && { log "RESULT s5 node$NR done (ok, $st) ($(( $(date +%s) - T0 )) s)"; exit 0; }
                    log "RESULT s5 node$NR FAIL (scan rc $sc, own stop: $st)"; exit 1 ;;
    esac
    argrep; scan; log "node 0 end '${end:-none}': own server left running for inspection (report only)"; log "RESULT s5 node$NR FAIL"; exit 1
  fi
  log "node $NR: own server process ended before node 0's ok (beacon '${end:-none}')"; tail -40 "$W/server_n$NR.log" | cut -c1-300 | tee -a "$W/session_n$NR.log"
  scan; log "RESULT s5 node$NR FAIL"; exit 1
fi
