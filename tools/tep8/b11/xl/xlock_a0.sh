#!/bin/bash
# xlock_a0.sh: lane TP8S copy of XN1's xlock_xn1.sh for the A0 pair node-a0 + node-a1 (user OK via main 12-23 23:05Z):
# only full() + expvars() gain the two hosts (S0 values); the gate text "FLAT" now means TP8S A0's 5-min rule (xn1_s1.py
# copy: < 10 ACA lines per GPU domain in the last 300 s, and no minute since the previous snapshot with >= 50).
# xlock_xn1.sh: XN1 copy of xlock.sh (report-only watchdog, no remote deletion, no SIGTERM to queued clients,
# xn1 S1 precheck with lock mode + delta vs the previous snapshot before submit / every step / after the run).
# xlock.sh: two-phase cross-node gpulock for TP8 (2-node) runs. Runs on the WORKSTATION (coordinator); every node
# keeps its own gpulock, this script only coordinates them. (From the c=1 lead's draft; owned by the xlock agent.)
#
#   xlock.sh --pair pod|node-e [--gpus 0-3] (--image IMG | --ctr NAME) --step 'CMD' [--step 'CMD' ...] [options]
#   xlock.sh --node HOST:GPUS --node HOST:GPUS ...                                  (instead of --pair)
#
# 1. nodes in sorted-hostname order (fixed lock order); one xlock run per node set at a time (local flock)
# 2. --image: a fresh container yyq_xl_<id> per node (--init, --ulimit core=0, no --privileged, host net/ipc, the two
#    Muse model dirs bound read-only one by one, run dir at /xrun, --bind extras); removed at the end. --ctr: an
#    existing container of that name on every node (left as it is).
# 3. vPod precheck on every node, then a normal `gpulock run -g GPUS` job per node (`--own-container`), body:
#    amd-smi process gate -> m_acquired_<h> -> waits for m_go_<k> or m_abort (deadline --go-wait, default 600 s) ->
#    runs its part -> exits 0 on abort/timeout so the lock is released.
#    --lead HOST: submit there first; the other node(s) only once the lead holds its GPUs (used when one node's queue
#    is long: the long queue is waited in, the short one is taken last). Default: all nodes at once.
# 4. coordinator polls the markers over ssh (every ssh has a timeout). All nodes hold -> precheck on every node ->
#    m_go_1. A node not holding within --go-wait of the first holder, a failed precheck, a foreign process, a failed
#    step -> m_abort: every body releases, a client still waiting in a queue gets SIGTERM (leaves the queue).
# 5. steps start on all nodes together (precheck before EVERY step). Step env: HIP_VISIBLE_DEVICES (first n of the
#    locked GPUs, n = --ns entry, default all), MASTER_ADDR (node 0's front-end NIC), MASTER_PORT (--port + 10*(k-1)),
#    GLOO/NCCL_SOCKET_IFNAME, XLOCK_NODE=NODE_RANK, XLOCK_NNODES=NNODES, XLOCK_RANK_BASE (= node*n: ranks 0-3 on node
#    A, 4-7 on node B), XLOCK_LOCAL_N, XLOCK_WORLD=WORLD_SIZE, XLOCK_STEP(_NAME), XLOCK_ID, XLOCK_HOST,
#    XLOCK_UNDER_LOCK=1, XNODE_UNDER_LOCK=1, --env K=V extras. torchrun: --nnodes $NNODES --node-rank $NODE_RANK
#    --nproc-per-node $XLOCK_LOCAL_N --master-addr $MASTER_ADDR --master-port $MASTER_PORT
# 6. host-side watchdog per step (node side, under the lock), XN1: at the step timeout or abort+grace it only writes
#    m_hang and logs (never TERM/KILL), lock kept, coordinator prints HANG and exits 4 (report to main). Markers removed at the end; node files
#    stay in ~/tp4mono/xnode/run_<id>/, copies + result.json in --logdir (default <this dir>/logs/xlock_<id>).
#
# options:
#   --label TEXT          what this is (gpulock note: "xlock TEXT [nodeA+nodeB] run <id>")
#   --id ID               job id prefix of the run id
#   --names "a,b"         step names            --timeouts "300,600"  per-step timeouts (default --step-timeout)
#   --ns "2,4"            per-step GPUs per node (default: all locked GPUs)
#   --failons "B64,B64"   per-step base64 ERE: a step that exits 0 but whose log matches it counts as failed (rc 65)
#   --step-timeout S      default step timeout (default 900)
#   --go-wait S           per-node wait for go after acquiring (default 600)
#   --acquire-wait DUR    overall deadline for all nodes to hold their GPUs (default 3h; e.g. 90m, 2h)
#   --abort-grace S       wait for a running step to end by itself after an abort (default 60)
#   --port P              MASTER_PORT base (default 29700)
#   --env K=V             extra env for every step (repeatable)       --pass-env "A B": names from this environment
#   --bind SRC:DST[:ro]   extra bind for the --image container (repeatable; SRC on the node, ~ = node home)
#   --klog-mode M         precheck kernel-log rule: since-activation (default, main 12-21) | strict
#   --nogpu-test          no GPU work: private lock dir ~/tp4mono/xnode/locktest (real gpulock binary, never queues
#                         on the real GPUs), gpulock --foreign ignore, amd-smi gate only reports, watchdog sees idle
#   --dry-run             --nogpu-test without gpulock at all (bodies start at once): marker/go/abort logic only
#   --exp-override 'K=V'  test only (with --nogpu-test): override an EXP_* precheck value on every node
#   --no-precheck         skip the vPod precheck (refused unless --nogpu-test)
#   --yield-host HOST     a shared node: never hold it while another user waits for it. Checked (gpulock status, read
#                         only) every ~15 s while we hold it and wait for the other node (-> abort, rc 3), and before
#                         every step after the first (-> stop the chain, release, rc 7)
#   --follow-when-next    (with --lead) submit the other nodes once the lead's ticket is next in line (read-only
#                         gpulock status on the lead every --pos-every s, default 300), not only once it holds
#   --follow-go-wait S    go-wait of the non-lead nodes (default --go-wait): they may hold until the lead frees
#   --lead-idle S         never hold the lead longer than this without the other nodes (default --go-wait - 60)
#   --hold-cap S          hard cap on holding (from the lead's / first acquisition): a step that could end after it
#                         is not started; the chain stops there, rc 7, the rest stays queued
#   --keep-ctr            keep the --image container at the end
#   --precheck-only       stage + read-only vPod precheck on every node, then exit (0 ok, 2 abort); needs a --step
#                         placeholder (e.g. --step true); no container (header check skipped), no lock
# hosts: full ssh names, or the aliases node-e0 node-e1 node-b0 node-b1 (node-<alias>)
# pod pair: refuses to submit outside 02:30Z-14:05Z, aborts a wait past 14:05Z, and starts no step that could
# run past 14:25Z.
# exit: 0 ok | 1 a step failed | 2 precheck abort | 3 not acquired / foreign / gpulock error | 4 HANG (report)
#       | 5 usage | 6 pod window | 7 stopped early (yield-host waiter or hold cap; steps before it ok)
#       | 8 --pre-go condition not met on a node once all held (nothing ran; locks released)
#       | 9 gated stop (XN1_GATE_RELEASE=1): step k's gate was NOTFLAT/LATE -> step k.. not run, locks released at once
#   --pre-go B64          base64 shell test run on every node (host side, 60 s) once all nodes hold, before step 1;
#                         nonzero on any node -> exit 8 (e.g. a gate marker that may appear while we queue)
set -u
# edit this file only by write-new + rename (a running coordinator keeps reading the old inode)
DIR=$(cd "$(dirname "$0")" && pwd)
NODES=(); STEPS=(); CTR=""; IMAGE=""; LABEL="tp8"; STEP_T=900; GO_WAIT=600; ACQ_WAIT=3h; ABORT_GRACE=60; PORT0=29700
PASS_ENV=""; KLOG=since-activation; NOGPU=0; NOLOCK=0; NOPRE=0; PAIR=""; PGPUS=0-3; LEAD=""; YIELD=""; LOGDIR=""; JOBID=""
FOLNEXT=0; FOLLOW_GO_WAIT=""; LEAD_IDLE=""; POS_EVERY=300; HOLDCAP=0; HCFROM=lead; PREGO=""
NAMES=""; TOUTS=""; NS=""; FAILONS=""; EXPOVR=""; PREONLY=0; KEEPCTR=0; BINDS=(); XENV=()
MODELS_UNUSED="/apps/helios_h21_shared/models/bangtliu_muse/Muse-Spark-Open-816B-A42B-Quark-MXFP4 /apps/helios_h21_shared/models/bangtliu_muse/Muse-Spark-Open-DFlash2 ~/models/Muse-Spark-Open-DFlash2:/models/Muse-Spark-Open-DFlash2"
# pod (12-22): the same share is mounted at /shareddata there; bind it at the node-e path so in-container paths match (missing dirs are skipped)
MODELS_UNUSED="$MODELS_UNUSED /shareddata/models/bangtliu_muse/Muse-Spark-Open-816B-A42B-Quark-MXFP4:/apps/helios_h21_shared/models/bangtliu_muse/Muse-Spark-Open-816B-A42B-Quark-MXFP4 /shareddata/models/bangtliu_muse/Muse-Spark-Open-DFlash2:/apps/helios_h21_shared/models/bangtliu_muse/Muse-Spark-Open-DFlash2"
dur() { local s=$1; case $s in *h*) h=${s%%h*}; m=${s#*h}; m=${m%m}; echo $((h * 3600 + ${m:-0} * 60)) ;; *m) echo $((${s%m} * 60)) ;; *s) echo ${s%s} ;; *) echo "$s" ;; esac; }
while [ $# -gt 0 ]; do
  case $1 in
    --node) NODES+=("$2"); shift 2 ;;
    --pair) PAIR=$2; shift 2 ;;
    --gpus) PGPUS=$2; shift 2 ;;
    --step) STEPS+=("$2"); shift 2 ;;
    --ctr) CTR=$2; shift 2 ;;
    --image) IMAGE=$2; shift 2 ;;
    --bind) BINDS+=("$2"); shift 2 ;;
    --env) XENV+=("$2"); shift 2 ;;
    --label) LABEL=$2; shift 2 ;;
    --id) JOBID=$2; shift 2 ;;
    --names) NAMES=$2; shift 2 ;;
    --timeouts) TOUTS=$2; shift 2 ;;
    --ns) NS=$2; shift 2 ;;
    --failons) FAILONS=$2; shift 2 ;;
    --lead) LEAD=$2; shift 2 ;;
    --yield-host) YIELD=$2; shift 2 ;;
    --follow-when-next) FOLNEXT=1; shift ;;
    --follow-go-wait) FOLLOW_GO_WAIT=$2; shift 2 ;;
    --lead-idle) LEAD_IDLE=$2; shift 2 ;;
    --pos-every) POS_EVERY=$2; shift 2 ;;
    --hold-cap) HOLDCAP=$2; shift 2 ;;
    --hold-cap-from) HCFROM=$2; shift 2 ;;  # lead (default: from the lead's lock) | all (from when every node holds)
    --pre-go) PREGO=$2; shift 2 ;;
    --logdir) LOGDIR=$2; shift 2 ;;
    --step-timeout) STEP_T=$2; shift 2 ;;
    --go-wait) GO_WAIT=$2; shift 2 ;;
    --acquire-wait) ACQ_WAIT=$2; shift 2 ;;
    --abort-grace) ABORT_GRACE=$2; shift 2 ;;
    --port) PORT0=$2; shift 2 ;;
    --pass-env) PASS_ENV=$2; shift 2 ;;
    --klog-mode) KLOG=$2; shift 2 ;;
    --nogpu-test) NOGPU=1; shift ;;
    --dry-run) NOGPU=1; NOLOCK=1; shift ;;
    --exp-override) EXPOVR=$2; shift 2 ;;
    --no-precheck) NOPRE=1; shift ;;
    --keep-ctr) KEEPCTR=1; shift ;;
    --precheck-only) PREONLY=1; shift ;;
    -h|--help) sed -n '2,52p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 5 ;;
  esac
done
case $PAIR in
  "") ;;
  pod) NODES=("node-b0:$PGPUS" "node-b1:$PGPUS") ;;
  node-e) NODES=("node-e0:$PGPUS" "node-e1:$PGPUS") ;;
  *) echo "--pair pod|node-e"; exit 5 ;;
esac
[ ${#NODES[@]} -ge 1 ] && [ ${#STEPS[@]} -ge 1 ] || { echo "need --pair/--node and --step CMD"; exit 5; }
[ $NOPRE = 1 ] && [ $NOGPU = 0 ] && { echo "--no-precheck only with --nogpu-test"; exit 5; }
[ -n "$EXPOVR" ] && [ $NOGPU = 0 ] && { echo "--exp-override only with --nogpu-test"; exit 5; }
[ -n "$CTR" ] && [ -n "$IMAGE" ] && { echo "--ctr or --image, not both"; exit 5; }
[ -n "$CTR" ] || [ -n "$IMAGE" ] || [ $NOGPU = 1 ] || [ $PREONLY = 1 ] || { echo "--ctr or --image is required for GPU runs"; exit 5; }
case $KLOG in strict|since-activation) ;; *) echo "--klog-mode strict|since-activation"; exit 5 ;; esac
[[ -z $JOBID || $JOBID =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "--id: letters digits _ . - only"; exit 5; }
ACQ_S=$(dur "$ACQ_WAIT")
FOLLOW_GO_WAIT=${FOLLOW_GO_WAIT:-$GO_WAIT}; LEAD_IDLE=${LEAD_IDLE:-$((GO_WAIT - 60))}
mkdir -p "$HOME/.cache/xlock"
# one multiplexed connection per node (busy sshd's throttle new connections: "kex ... reset by peer")
SSHO=(-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ServerAliveInterval=10 -o ServerAliveCountMax=3
  -o ControlMaster=no -o ControlPath=none)  # 12-22 00:4xZ: no mux (a wedged master kept timeout-killed clients' pipes open; coordinator stalled 30 min)
full() { case $1 in *.*) echo "$1" ;; node-e-1[23]|node-b[12]|node-a[58]) echo "node-$1" ;; *) echo "$1" ;; esac; }
rsh() {  # ssh with a deadline; up to 3 tries, 10-20 s apart, only when ssh itself fails (rc 255: the command did not run)
  # (pod sshd is strained on 12-23: keep connection attempts sparse)
  local h=$1 t=$2 rc n; shift 2
  for n in 1 2 3; do timeout "$t" ssh "${SSHO[@]}" "${USER}@$h" "$@"; rc=$?; [ $rc = 255 ] || return $rc; [ $n = 3 ] || sleep $((10 + RANDOM % 10)); done; return $rc
}
put() {  # put <host> <local file> <remote path>: the file is re-read on every try
  local n; for n in 1 2 3; do timeout 30 ssh "${SSHO[@]}" "${USER}@$1" "cat > $3" < "$2" && return 0; [ $n = 3 ] || sleep $((10 + RANDOM % 10)); done; return 1
}
ts() { date -u +%T; }
say() { echo "[xlock $(ts)] $*"; }
umin() { echo $((10#$(date -u +%H) * 60 + 10#$(date -u +%M))); }
ngpus() { echo "$1" | awk -F, '{c=0; for (j=1;j<=NF;j++) { if ($j ~ /-/) { split($j,r,"-"); c+=r[2]-r[1]+1 } else c++ } print c}'; }

# fixed order: sort by full host name
mapfile -t SORTED < <(for n in "${NODES[@]}"; do h=${n%%:*}; g=${n#*:}; [ "$g" != "$n" ] || { echo "node '$n' needs HOST:GPUS" >&2; exit 5; }; echo "$(full "$h") $g"; done | sort)
[ ${#SORTED[@]} -eq ${#NODES[@]} ] || exit 5
HOSTS=(); GPUS=(); for l in "${SORTED[@]}"; do HOSTS+=("${l%% *}"); GPUS+=("${l#* }"); done
[ "$(printf '%s\n' "${HOSTS[@]}" | sort -u | wc -l)" -eq ${#HOSTS[@]} ] || { echo "a host is listed twice"; exit 5; }
NN=${#HOSTS[@]}
LOCALN=$(ngpus "${GPUS[0]}")
for g in "${GPUS[@]}"; do [ "$(ngpus "$g")" = "$LOCALN" ] || { echo "every node needs the same GPU count"; exit 5; }; done
LEAD_I=-1; YIELD_I=-1
if [ -n "$YIELD" ]; then for i in "${!HOSTS[@]}"; do [ "${HOSTS[$i]}" = "$(full "$YIELD")" ] && YIELD_I=$i; done
  [ $YIELD_I -ge 0 ] || { echo "--yield-host $YIELD is not one of the nodes"; exit 5; }; fi
if [ -n "$LEAD" ]; then for i in "${!HOSTS[@]}"; do [ "${HOSTS[$i]}" = "$(full "$LEAD")" ] && LEAD_I=$i; done
  [ $LEAD_I -ge 0 ] || { echo "--lead $LEAD is not one of the nodes"; exit 5; }; fi
NSTEPS=${#STEPS[@]}
IFS=, read -ra A_NAMES <<< "$NAMES"; IFS=, read -ra A_TOUTS <<< "$TOUTS"; IFS=, read -ra A_NS <<< "$NS"
ST_T=(); ST_N=(); ST_NM=()
for k in $(seq 1 $NSTEPS); do
  ST_T+=("${A_TOUTS[$((k - 1))]:-$STEP_T}"); ST_N+=("${A_NS[$((k - 1))]:-$LOCALN}"); ST_NM+=("${A_NAMES[$((k - 1))]:-s$k}")
  [ "${ST_N[$((k - 1))]}" -ge 1 ] && [ "${ST_N[$((k - 1))]}" -le "$LOCALN" ] || { echo "--ns: step $k wants ${ST_N[$((k - 1))]} of $LOCALN GPUs"; exit 5; }
done

# pod window: 02:30Z-14:30Z, submit nothing after 14:05Z (the check runs before ANY ssh to a pod node)
G13=0; for h in "${HOSTS[@]}"; do [[ $h == *node-b* ]] && G13=1; done
if [ $G13 = 1 ]; then m=$(umin); [ $m -ge 150 ] && [ $m -lt 845 ] || { echo "refusing: pod is only usable 02:30Z-14:05Z (submit) / 14:30Z (end); now $(date -u +%H:%MZ)"; exit 6; }; fi
# TP8S A0: node-a0/08 window 14:30Z-02:30Z: submit 14:30Z-02:05Z only; abort a lock wait past 02:05Z; no step that could
# run past 02:20Z (epoch E05 = the coming 02:05Z, so the check is right across midnight)
G05=0; for h in "${HOSTS[@]}"; do [[ $h == *node-a[58]* ]] && G05=1; done
if [ $G05 = 1 ]; then m=$(umin); { [ $m -ge 870 ] || [ $m -lt 125 ]; } || { echo "refusing: node-a0/08 submit only 14:30Z-02:05Z; now $(date -u +%H:%MZ)"; exit 6; }
  E05=$(date -u -d "$( [ $m -ge 870 ] && date -u -d tomorrow +%F || date -u +%F ) 02:05:00 UTC" +%s); fi

mkdir -p "$HOME/.cache/xlock"
SET=$(printf '%s\n' "${HOSTS[@]}" | sed 's/\..*//' | paste -sd+)
# TP8S 00:3xZ (main: node-a1 = 4 parallel 1-GPU slots): the workstation flock is per host set AND GPU list, so 1-GPU items on
# different GPUs of one node run side by side (gpulock still serializes any overlap on the node).
SET="$SET@$(printf '%s\n' "${NODES[@]}" | sed 's/^[^:]*://' | paste -sd+ | tr ',' '_')"
exec 9> "$HOME/.cache/xlock/$SET.lock"
flock -n 9 || { echo "another xlock run on $SET is active (from this workstation)"; exit 5; }

ID=${JOBID:+${JOBID}_}$(date -u +%m%d_%H%M%S)
RREL=tp4mono/xn1/run_$ID
LLOG=${LOGDIR:-$DIR/logs/xlock_$ID}; mkdir -p "$LLOG"
[ -n "$IMAGE" ] && CTR=yyq_xl_$ID
exec > >(tee -a "$LLOG/coordinator.log") 2>&1
T_START=$(date +%s)

# per-node facts: short name, front-end NIC + address (read-only)
SHORT=(); IFC=(); ADDR=()
for i in "${!HOSTS[@]}"; do
  out=$(rsh "${HOSTS[$i]}" 40 'hostname -s; for f in enp4s0np0 ionic_0 $(ls /sys/class/net); do a=$(ip -4 -o addr show dev "$f" 2>/dev/null | awk "{print \$4}" | cut -d/ -f1 | head -1); case $f in lo|docker*|veth*|br-*) continue ;; esac; [ -n "$a" ] && { echo "$f $a"; break; }; done') ||
    { say "cannot reach ${HOSTS[$i]}"; exit 3; }
  SHORT+=("$(echo "$out" | sed -n 1p)"); IFC+=("$(echo "$out" | sed -n 2p | cut -d' ' -f1)"); ADDR+=("$(echo "$out" | sed -n 2p | cut -d' ' -f2)")
  [ -n "${ADDR[$i]}" ] || { say "no front-end address on ${HOSTS[$i]}"; exit 3; }
done
NSHORT=$(printf '%s\n' "${SHORT[@]}" | sed 's/^node-//' | paste -sd+)
say "run $ID label '$LABEL' nodes $NSHORT gpus/node $LOCALN master ${ADDR[0]} (${IFC[0]}) steps $NSTEPS [$(IFS=,; echo "${ST_NM[*]}")] ctr '${CTR:-<host>}'${IMAGE:+ (new, $IMAGE)} lead ${LEAD:-none} klog $KLOG $([ $NOLOCK = 1 ] && echo 'DRY RUN, no gpulock' || { [ $NOGPU = 1 ] && echo 'NO-GPU TEST, private lock dir'; })"

expvars() {  # EXP_* of a host for the precheck
  case $1 in
    *node-e0) echo 'EXP_VPOD=1 EXP_VSIZE=24 EXP_PPOD=32d6786d EXP_LANES=ffffffcccfffffffff EXP_ACCELS="44 45 46 47"' ;;
    *node-e1) echo 'EXP_VPOD=1 EXP_VSIZE=24 EXP_PPOD=32d6786d EXP_LANES=ffffffcccfffffffff EXP_ACCELS="48 49 50 51"' ;;
    *node-b0) echo 'EXP_VPOD=9 EXP_VSIZE=16 EXP_PPOD=37daf93c EXP_LANES= EXP_ACCELS="40 41 42 43" EXP_PAIR_ACCELS="40 41 42 43 44 45 46 47"' ;;
    *node-b1) echo 'EXP_VPOD=9 EXP_VSIZE=16 EXP_PPOD=37daf93c EXP_LANES= EXP_ACCELS="44 45 46 47" EXP_PAIR_ACCELS="40 41 42 43 44 45 46 47"' ;;
    # TP8S A0 (S0 read-only 12-23 22:52Z: both vpod 7/24, ppod 37daf93c, lanes ffffffffffffffffff, all accels active)
    *node-a0) echo 'EXP_VPOD=7 EXP_VSIZE=24 EXP_PPOD=37daf93c EXP_LANES=ffffffffffffffffff EXP_ACCELS="16 17 18 19" EXP_PAIR_ACCELS="16 17 18 19 28 29 30 31" FLAT_GPUS="0001 0002 0003 0004"' ;;
    *node-a1) echo 'EXP_VPOD=7 EXP_VSIZE=24 EXP_PPOD=37daf93c EXP_LANES=ffffffffffffffffff EXP_ACCELS="28 29 30 31" EXP_PAIR_ACCELS="16 17 18 19 28 29 30 31" FLAT_GPUS="0001 0002 0003 0004"' ;;
    *) echo "" ;;
  esac
}
B64=(); for s in "${STEPS[@]}"; do B64+=("$(printf '%s' "$s" | base64 -w0)"); done
BB64=""; for b in "${BINDS[@]}"; do BB64="$BB64 $(printf '%s' "$b" | base64 -w0)"; done
PASSV=""; for e in $PASS_ENV; do PASSV="${PASSV}export $e=$(printf '%q' "${!e:-}")"$'\n'; done
for kv in "${XENV[@]}"; do k=${kv%%=*}; [[ $k =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || { say "bad --env $kv"; exit 5; }
  PASSV="${PASSV}export $k=$(printf '%q' "${kv#*=}")"$'\n'; PASS_ENV="$PASS_ENV $k"; done

# stage the node side: env file + helper + precheck
for i in "${!HOSTS[@]}"; do
  ev=$(expvars "${SHORT[$i]}")
  [ -n "$ev" ] || [ $NOPRE = 1 ] || { say "no vPod preset for ${SHORT[$i]}: add it to expvars()"; exit 5; }
  {
    echo "export XLOCK_ID=$ID XLOCK_LABEL=$(printf '%q' "$LABEL") XLOCK_NODES_SHORT=$NSHORT XLOCK_GPUS=${GPUS[$i]} XLOCK_HOST=${SHORT[$i]}"
    echo "export XLOCK_NODE=$i XLOCK_NNODES=$NN XLOCK_RANK_BASE=$((i * LOCALN)) XLOCK_LOCAL_N=$LOCALN XLOCK_WORLD=$((NN * LOCALN))"
    echo "export MASTER_ADDR=${ADDR[0]} XLOCK_PORT0=$PORT0 GLOO_SOCKET_IFNAME=${IFC[$i]} NCCL_SOCKET_IFNAME=${IFC[$i]}"
    echo "export XLOCK_CTR=$(printf '%q' "$CTR") CTR=$(printf '%q' "$CTR") XLOCK_IMAGE=$(printf '%q' "$IMAGE") XLOCK_STEP_T=$STEP_T XLOCK_GO_WAIT=$( { [ $LEAD_I -lt 0 ] || [ $i = $LEAD_I ]; } && echo $GO_WAIT || echo $FOLLOW_GO_WAIT) XLOCK_ABORT_GRACE=$ABORT_GRACE"
    echo "export XLOCK_NSTEPS=$NSTEPS XLOCK_NOGPU=$NOGPU XLOCK_NOLOCK=$NOLOCK XNODE_KLOG_MODE=$KLOG XLOCK_PASS_ENV=$(printf '%q' "$PASS_ENV")"
    echo "export XLOCK_CTR_RDMA=${XLOCK_CTR_RDMA:-0} XLOCK_CTR_IPCLOCK=${XLOCK_CTR_IPCLOCK:-0} XLOCK_GO2=1"
    echo "export XLOCK_BINDS_B64=$(printf '%q' "$BB64") XN1_CACHE_EXPECT=$(printf '%q' "${XN1_CACHE_EXPECT:-}") XN1_PROC_ALLOW=$(printf '%q' "${XN1_PROC_ALLOW:-}") XN1_FABRIC_INFO=$(printf '%q' "${XN1_FABRIC_INFO:-0}") XN1_CEQ_WARN=$(printf '%q' "${XN1_CEQ_WARN:-0}") XN1_LEAN=$(printf '%q' "${XN1_LEAN:-1}")"
    [ $NOGPU = 1 ] && echo "export XLOCK_LOCKDIR=\$HOME/tp4mono/xnode/locktest"
    echo "XLOCK_CMD_B64=(dummy ${B64[*]})"
    echo "XLOCK_STEP_TS=(0 ${ST_T[*]}); XLOCK_STEP_NS=(0 ${ST_N[*]}); XLOCK_STEP_NAMES=(s0 $(printf '%q ' "${ST_NM[@]}"))"
    echo "XLOCK_FAILON_B64=(x $(echo "$FAILONS" | tr ',' ' '))"
    [ -n "$ev" ] && echo "export $ev"
    [ -n "$EXPOVR" ] && echo "export $EXPOVR"
    printf '%s' "$PASSV"
  } > "$LLOG/env_${SHORT[$i]}.sh"
  rsh "${HOSTS[$i]}" 30 "mkdir -p ~/$RREL" &&
  put "${HOSTS[$i]}" "$LLOG/env_${SHORT[$i]}.sh" "~/$RREL/env_${SHORT[$i]}.sh" &&
  put "${HOSTS[$i]}" "$DIR/xlock_node_xn1.sh" "~/$RREL/xlock_node.sh" &&
  put "${HOSTS[$i]}" "$DIR/xnode_precheck.sh" "~/$RREL/xnode_precheck.sh" &&
  put "${HOSTS[$i]}" "$DIR/xn1_s1.py" "~/$RREL/xn1_s1.py" || { say "staging on ${SHORT[$i]} failed"; exit 3; }
done
node() { rsh "${HOSTS[$1]}" "$2" "bash ~/$RREL/xlock_node.sh $3"; }
allnodes() {  # $1 timeout, $2 sub: run on every node in parallel, output prefixed; rc = number of failures
  local t=$1 sub=$2 i pids=() bad=0
  for i in "${!HOSTS[@]}"; do node "$i" "$t" "$sub" > "$LLOG/.out_$i" 2>&1 & pids+=($!); done
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || bad=$((bad + 1)); sed "s/^/  [${SHORT[$i]}] /" "$LLOG/.out_$i"; done
  return $bad
}
precheck_all() {  # $1 = when, $2 = lock mode (free|held|info), $3 = snapshot tag
  [ $NOPRE = 1 ] && { say "precheck skipped (no-GPU test)"; return 0; }
  allnodes 300 "precheck ${2:-held} ${3:-pre}" > "$LLOG/.pre" 2>&1; local rc=$?
  { echo "=== precheck $1 $(date -u +%FT%TZ)"; cat "$LLOG/.pre"; } >> "$LLOG/precheck.log"
  grep -E "S1 (OK|MISS)|MISS \[|ii-delta|iii-aca|F-diff|ACANEW|NEW:" "$LLOG/.pre"
  [ $rc -eq 0 ] && return 0
  say "precheck FAILED $1"; return 1
}
# XN1 step gate: after each step's precheck, write m_flat_<k> = FLAT | NOTFLAT | LATE into every node's run dir (/xrun
# in the container). FLAT only if every "host:dom" in XN1_GATE (e.g. "node-b0:0004 node-b1:0001") shows "gate: FLAT <dom>
# FLAT" (0 ACA lines in 30 min) in this precheck AND the step's name has no passed deadline in XN1_STEP_DEADLINES
# ("name=HH:MM ..." UTC). Steps decide themselves (they read /xrun/m_flat_$XLOCK_STEP); without XN1_GATE: always FLAT.
# XN1_GATE_RELEASE=1 (H2, main 06:3xZ): a NOTFLAT/LATE gate ends the hold right there (no go for step k, m_abort as the
# release path: every body exits 0 and gpulock frees the GPUs; nothing is killed), rc 9; steps before k stay ok.
write_gate() {
  local k=$1 g=FLAT why="" hd h dom nm dl i
  [ "${XN1_LEAN:-1}" = 1 ] && [ -n "${XN1_GATE:-}" ] && { say "XN1_GATE FLAT gate skipped (lean policy, TP8S 15:4xZ)"; XN1_GATE_LEAN_SKIP=1; }
  for hd in $([ "${XN1_LEAN:-1}" = 1 ] || echo ${XN1_GATE:-}); do
    h=${hd%%:*}; dom=${hd#*:}
    grep -qE "\[[^]]*${h}\] +gate: FLAT ${dom} FLAT" "$LLOG/.pre" || { g=NOTFLAT; why="$why ${h}:${dom}=$(grep -E "\[[^]]*${h}\] +gate: FLAT ${dom} " "$LLOG/.pre" | awk '{print $5, $6}' | head -1)"; }
  done
  nm=${ST_NM[$((k - 1))]}
  for dl in ${XN1_STEP_DEADLINES:-}; do
    [ "${dl%%=*}" = "$nm" ] || continue
    case ${dl#*=} in  # TP8S A0: epoch-second deadlines (the HH:MM string compare breaks across midnight)
      *[!0-9]*) [ "$(date -u +%H:%M)" \> "${dl#*=}" ] && { g=LATE; why="$why past ${dl#*=}Z"; } ;;
      *) [ "$(date +%s)" -gt "${dl#*=}" ] && { g=LATE; why="$why past $(date -u -d @"${dl#*=}" +%H:%M:%S)Z"; } ;;
    esac
  done
  for i in "${!HOSTS[@]}"; do rsh "${HOSTS[$i]}" 30 "echo $g > ~/$RREL/m_flat_$k" || finish 3 "could not write m_flat_$k"; done
  say "gate step $k ($nm): $g${why:+ (}${why# }${why:+)}"
  grep -hE "gate: STORM" "$LLOG/.pre" | sed 's/^/    /' | head -2
  if [ "$g" != FLAT ] && [ "${XN1_GATE_RELEASE:-0}" = 1 ]; then
    STEPRC[$k]=gated; finish 9 "gated stop before step $k ($nm): $g${why:+ (}${why# }${why:+)}; pair released at once, steps $k.. not run"
  fi
}
status_all() {  # fills ST[i] with each node's status line ("" = ssh failed)
  local i; ST=()
  for i in "${!HOSTS[@]}"; do ST+=("$(node "$i" 30 status 2>/dev/null | grep '^STATUS')"); done
}
field() { echo "$1" | tr ' ' '\n' | sed -n "s/^$2=//p"; }
fetch_logs() {
  for i in "${!HOSTS[@]}"; do
    rsh "${HOSTS[$i]}" 60 "cd ~/$RREL && tail -c 2000000 gpulock_${SHORT[$i]}.log" > "$LLOG/gpulock_${SHORT[$i]}.log" 2>/dev/null
    for k in $(seq 1 $NSTEPS); do
      rsh "${HOSTS[$i]}" 60 "cd ~/$RREL && [ -e step${k}_${SHORT[$i]}.log ] && tail -c 5000000 step${k}_${SHORT[$i]}.log" > "$LLOG/step${k}_${SHORT[$i]}.log" 2>/dev/null ||
        rm -f "$LLOG/step${k}_${SHORT[$i]}.log"
    done
  done
}
wait_released() {  # $1 deadline seconds: every gpulock client has exited
  local dl=$(( $(date +%s) + $1 )) i left
  while :; do
    status_all; left=""
    for i in "${!HOSTS[@]}"; do [ "$(field "${ST[$i]}" gl)" = alive ] && left="$left ${SHORT[$i]}"; [ -n "${ST[$i]}" ] || left="$left ${SHORT[$i]}(unreadable)"; done
    [ -z "$left" ] && return 0
    [ "$(date +%s)" -ge $dl ] && { say "still not released:$left"; return 1; }
    sleep 10
  done
}
SUBM=(); for i in "${!HOSTS[@]}"; do SUBM+=(0); done
YMISS=0
yield_check() {  # 0 = nobody else waits on the yield host; 1 = someone does (prints who); unreadable 4x in a row = 1
  [ $YIELD_I -ge 0 ] || return 0
  local out n; out=$(node $YIELD_I 45 foreign 2>/dev/null | grep '^FOREIGN'); n=$(echo "$out" | awk '{print $2}')
  if [ -z "$n" ] || [ "$n" = "?" ]; then YMISS=$((YMISS + 1)); [ $YMISS -ge 4 ] && { YWHO="status of ${SHORT[$YIELD_I]} unreadable 4x"; return 1; }; return 0; fi
  YMISS=0; [ "$n" = 0 ] && return 0
  YWHO=$(echo "$out" | cut -d' ' -f3-); return 1
}
submit_node() {
  local out; out=$(node "$1" 60 submit 2>&1) || { echo "  $out"; finish 3 "submit failed on ${SHORT[$1]}"; }
  echo "  $out"; SUBM[$1]=$(date +%s); ANYSUB=1
}
CTR_MADE=0; STEPDUR=(); STEPRC=(); T_ALL=null; ANYSUB=0
write_result() {  # $1 rc, $2 reason
  local i k waits="" steps=""
  for i in "${!HOSTS[@]}"; do
    local s=${ST[$i]:-} sub acq w=null
    sub=$(field "$s" sub); acq=$(field "$s" acqts)
    [ -n "$acq" ] && [ "$acq" != 0 ] && [ -n "$sub" ] && [ "$sub" != 0 ] && w=$((acq - sub))
    waits="$waits${waits:+,}\"${SHORT[$i]}\":$w"
  done
  for k in $(seq 1 $NSTEPS); do
    steps="$steps${steps:+,}{\"k\":$k,\"name\":\"${ST_NM[$((k - 1))]}\",\"rc\":\"${STEPRC[$k]:-notrun}\",\"s\":${STEPDUR[$k]:-null},\"n\":${ST_N[$((k - 1))]}}"
  done
  printf '{"id":"%s","nodes":"%s","rc":%d,"reason":"%s","all_held_after_s":%s,"lock_wait_s":{%s},"steps":[%s],"wall_s":%d,"start":"%s","end":"%s","logdir":"%s","ctr":"%s","dry":%d}\n' \
    "$ID" "$NSHORT" "$1" "$(echo "$2" | tr '"' "'")" "${T_ALL:-null}" "$waits" "$steps" $(( $(date +%s) - T_START )) \
    "$(date -u -d @$T_START +%FT%TZ)" "$(date -u +%FT%TZ)" "$LLOG" "$CTR" "$NOGPU" > "$LLOG/result.json"
}
finish() {  # $1 rc, $2 reason
  local rc=$1 hang=0 i
  trap - INT TERM
  if [ $rc -ne 0 ]; then  # abort marker first (a body that just got its lock sees it), then take waiting clients out of the queue
    [ $rc = 9 ] && say "STOP (gated, not an abort): $2" || say "ABORT: $2"
    for i in "${!HOSTS[@]}"; do rsh "${HOSTS[$i]}" 30 "touch ~/$RREL/m_abort" || say "could not write m_abort on ${SHORT[$i]}"; done
    allnodes 30 cancel
  fi
  wait_released $((ABORT_GRACE + 240)) || hang=1
  status_all; for i in "${!HOSTS[@]}"; do echo "  ${ST[$i]:-[${SHORT[$i]}] status unreadable}"; [ "$(field "${ST[$i]}" hang)" = none ] || [ -z "${ST[$i]}" ] || hang=1; done
  fetch_logs
  if [ $hang = 1 ]; then
    say "HANG: a step is still running or flagged (m_hang): NOT killed, locks may still be held; markers + container kept; report to main"
    rc=4
  else
    if [ $NOPRE = 0 ] && [ $ANYSUB = 1 ]; then precheck_all "after the run" info post || { say "WARNING: S1 precheck FAILS AFTER the run (delta = last step): stop all cross-node work, report"; [ $rc = 0 ] && rc=2; }; fi
    if [ $CTR_MADE = 1 ] && [ $KEEPCTR = 0 ]; then allnodes 120 ctr_rm || say "WARNING: a container was kept (see above)"; fi
  fi
  for f in "$LLOG"/step*_*.log; do [ -e "$f" ] || continue; echo "--- ${f##*/} (tail)"; tail -15 "$f"; done
  write_result $rc "$2"
  say "END run $ID nodes $NSHORT rc=$rc ($2) logs $LLOG"
  exit $rc
}
trap 'finish 3 "coordinator interrupted"' INT TERM

if [ $PREONLY = 1 ]; then
  trap - INT TERM
  precheck_all "standalone" info solo; rc=$?
  say "END precheck-only $ID nodes $NSHORT: $([ $rc = 0 ] && echo OK || echo ABORT) (log $LLOG/precheck.log)"; exit $(( rc == 0 ? 0 : 2 ))
fi
# phase 0: container, precheck, then submit in sorted order (or the lead only)
if [ -n "$IMAGE" ]; then
  allnodes 180 ctr_mk || { CTR_MADE=1; finish 3 "container setup failed"; }
  CTR_MADE=1
fi
# presub in lock mode "info": with --lead/--follow-when-next we queue behind a holder on purpose (campaign-infra 04:5xZ);
# "no foreign GPU process while we hold" is enforced by the "held" precheck before every step
precheck_all "before submitting" info presub || finish 2 "S1 precheck failed before submitting"
if [ $LEAD_I -ge 0 ]; then say "lead ${SHORT[$LEAD_I]}: submitting there first"; submit_node $LEAD_I
else for i in "${!HOSTS[@]}"; do submit_node "$i"; done; fi

# phase 1: wait until every node holds its GPUs
#   no lead: all submitted at once; abort when not all hold within GO_WAIT-60 s of the first holder
#   --lead: the others are submitted once the lead holds, or (--follow-when-next) once the lead's ticket is next in line
#     (read-only `gpulock status` on the lead every --pos-every s). Lead holds, others not: abort after LEAD_IDLE s
#     (never hold the lead idle longer). Others hold, lead not: they wait up to --follow-go-wait, abort 60 s before.
T0=$(date +%s); FIRST=0; LEADACQ=0; FOLACQ=0; last=0; miss=0; ylast=0; plast=0; POS=""
while :; do
  status_all; nacq=0; nfol=0; now=$(date +%s); blind=0
  for i in "${!HOSTS[@]}"; do
    s=${ST[$i]}
    [ "${SUBM[$i]}" = 0 ] && continue
    if [ -z "$s" ]; then blind=1; [ $miss -ge 5 ] && finish 3 "status of ${SHORT[$i]} unreadable for 5 polls (>75 s)"; continue; fi
    a=$(field "$s" acq); g=$(field "$s" gl)
    [ "$a" = fail ] && finish 3 "${SHORT[$i]}: amd-smi lists other processes on the locked GPUs"
    if [ "$a" = 1 ]; then
      nacq=$((nacq + 1)); [ $FIRST = 0 ] && FIRST=$now && say "${SHORT[$i]} holds its GPUs ($((now - T0)) s after the first submit)"
      if [ $i = $LEAD_I ]; then [ $LEADACQ = 0 ] && LEADACQ=$now && say "lead ${SHORT[$i]} holds its GPUs ($((now - T0)) s after submit)"
      else nfol=$((nfol + 1)); fi
      continue
    fi
    [[ $g == exit:* ]] && finish 3 "${SHORT[$i]}: gpulock ended ($g) before holding (see gpulock log)"
  done
  [ $blind = 1 ] && miss=$((miss + 1)) || miss=0
  [ $nacq -eq $NN ] && break
  if [ $LEAD_I -ge 0 ]; then
    unsub=0; for i in "${!HOSTS[@]}"; do [ "${SUBM[$i]}" = 0 ] && unsub=1; done
    if [ $unsub = 1 ] && [ $LEADACQ = 0 ] && [ $FOLNEXT = 1 ] && [ $((now - plast)) -ge $POS_EVERY ]; then
      plast=$now; POS=$(node $LEAD_I 45 position 2>/dev/null | grep '^POS'); say "lead ${SHORT[$LEAD_I]} queue position: ${POS:-unreadable}"
    fi
    if [ $unsub = 1 ] && { [ $LEADACQ != 0 ] || [[ $POS == "POS next"* ]] || [[ $POS == "POS holding"* ]]; }; then
      for i in "${!HOSTS[@]}"; do [ "${SUBM[$i]}" = 0 ] && { say "lead ${SHORT[$LEAD_I]} $([ $LEADACQ != 0 ] && echo holds || echo 'is next in line'): submitting on ${SHORT[$i]}"; submit_node "$i"; }; done
    fi
    [ $LEADACQ != 0 ] && [ $((now - LEADACQ)) -ge $LEAD_IDLE ] && finish 3 "lead ${SHORT[$LEAD_I]} held ${LEAD_IDLE}s without the other node: released (never hold it idle longer)"
    [ $nfol -gt 0 ] && [ $FOLACQ = 0 ] && FOLACQ=$now
    [ $FOLACQ != 0 ] && [ $LEADACQ = 0 ] && [ $((now - FOLACQ)) -ge $((FOLLOW_GO_WAIT - 60)) ] && finish 3 "the other node held $((FOLLOW_GO_WAIT - 60))s, lead ${SHORT[$LEAD_I]} still not ours"
  else
    [ $FIRST != 0 ] && [ $((now - FIRST)) -ge $((GO_WAIT - 60)) ] && finish 3 "not every node got its GPUs within $((GO_WAIT - 60))s of the first holder"
  fi
  if [ $YIELD_I -ge 0 ] && [ "$(field "${ST[$YIELD_I]}" acq)" = 1 ] && [ $((now - ylast)) -ge 15 ]; then
    ylast=$now; yield_check || finish 3 "another user waits on ${SHORT[$YIELD_I]} while we hold it and wait for the other node: released ($YWHO)"
  fi
  [ $((now - T0)) -ge "$ACQ_S" ] && finish 3 "acquire deadline $ACQ_WAIT passed"
  [ $G13 = 1 ] && [ "$(umin)" -ge 845 ] && finish 6 "pod: 14:05Z passed while waiting for the locks"
  [ $G05 = 1 ] && [ "$(date +%s)" -ge "$E05" ] && finish 6 "node-a0/08: 02:05Z passed while waiting for the locks"
  [ $((now - last)) -ge 600 ] && { say "waiting for locks: $(for i in "${!HOSTS[@]}"; do printf '%s acq=%s gl=%s  ' "${SHORT[$i]}" "$(field "${ST[$i]}" acq)" "$(field "${ST[$i]}" gl)"; done)"; last=$now; }
  sleep 15   # status polls: one ssh per node per 15 s (strained sshd)
done
T_ALL=$(( $(date +%s) - T0 ))
say "all $NN nodes hold their GPUs ($T_ALL s after the first submit)"
if [ -n "$PREGO" ]; then
  pg=$(echo "$PREGO" | base64 -d)
  for i in "${!HOSTS[@]}"; do
    rsh "${HOSTS[$i]}" 60 "bash -c $(printf '%q' "$pg")" > /dev/null 2>&1 || finish 8 "pre-go condition not met on ${SHORT[$i]}: $pg"
  done
  say "pre-go condition met on all nodes: $pg"
fi

# phase 2: steps, precheck before each, all nodes start together
for k in $(seq 1 $NSTEPS); do
  T=${ST_T[$((k - 1))]}
  if [ $G13 = 1 ] && [ $(( $(umin) + (T + 300) / 60 )) -ge 865 ]; then finish 6 "pod: step $k (T=${T}s) could run past 14:25Z"; fi
  if [ $G05 = 1 ] && [ $(( $(date +%s) + T + 120 )) -gt $((E05 + 900)) ]; then finish 6 "node-a0/08: step $k (T=${T}s) could run past 02:20Z"; fi
  HC0=${LEADACQ:-0}; [ "$HC0" = 0 ] && HC0=$FIRST; [ "$HCFROM" = all ] && HC0=$((T0 + T_ALL))
  if [ $HOLDCAP -gt 0 ] && [ $(( $(date +%s) - HC0 + T )) -gt $HOLDCAP ]; then
    finish 7 "hold cap ${HOLDCAP}s: step $k (T=${T}s) would end after it ($(( $(date +%s) - HC0 )) s held); steps $k.. not run"
  fi
  # TP8S 11/12 (main 03:1xZ): continuous lane sampler (soak11.sh SOAK_STOPF) -> a LANEDROP / accel STATE line in
  # XL_STOPFILE ends the hold before the next step (nothing killed; the running step was left to finish)
  if [ -n "${XL_STOPFILE:-}" ] && [ -s "$XL_STOPFILE" ]; then finish 2 "lane sampler stop before step $k: $(head -c 300 "$XL_STOPFILE")"; fi
  if [ $k -gt 1 ] && ! yield_check; then finish 7 "yielded ${SHORT[$YIELD_I]} after step $((k - 1)): another user waits ($YWHO); steps $k.. not run"; fi
  precheck_all "before step $k" held "pre$k" || finish 2 "S1 precheck failed before step $k (the delta covers the previous step)"
  write_gate "$k"
  # (TP8S4 12-24 21:1xZ, main 21:0xZ: at 20:58Z a 30 s ssh timeout to node-a0 split the L1a start: node-a1 had m_go_1 and ran
  # alone) two-phase go, all-or-none: phase 1 m_go_k on every node (60 s a try, 2 tries); a failure = finish 3 (m_abort) BEFORE
  # any body starts, because the bodies (XLOCK_GO2=1) start step k only on m_go_k AND m_goall_k; phase 2 m_goall_k on every node
  # (same retries), written only after every m_go_k landed.
  gw() { local n; for n in 1 2; do rsh "$1" 60 "touch ~/$RREL/$2" && return 0; [ $n = 2 ] || sleep 5; done; return 1; }
  gp=(); for i in "${!HOSTS[@]}"; do gw "${HOSTS[$i]}" "m_go_$k" & gp+=($!); done
  for p in "${gp[@]}"; do wait "$p" || finish 3 "could not write m_go_$k (two-phase go: no body started; they wait for m_goall_$k)"; done
  gp=(); for i in "${!HOSTS[@]}"; do gw "${HOSTS[$i]}" "m_goall_$k" & gp+=($!); done
  for p in "${gp[@]}"; do wait "$p" || finish 3 "could not write m_goall_$k"; done
  say "go step $k (${ST_NM[$((k - 1))]}, ${ST_N[$((k - 1))]} GPU/node, T=${T}s): ${STEPS[$((k - 1))]}"
  tg=$(date +%s); dl=$(( tg + T + 240 ))
  while :; do
    sleep 10; status_all; ndone=0; bad=""   # one ssh per node per ~10 s during a step
    if [ -n "${XL_STOPFILE:-}" ] && [ -s "$XL_STOPFILE" ] && [ -z "${XLSTOP_SAID:-}" ]; then XLSTOP_SAID=1; say "LANE SAMPLER STOP during step $k (step left to finish, nothing killed; no further step): $(head -c 300 "$XL_STOPFILE")"; fi
    for i in "${!HOSTS[@]}"; do
      s=${ST[$i]}; [ -n "$s" ] || continue
      [ "$(field "$s" hang)" = none ] || finish 4 "${SHORT[$i]} flags a possible hang in step $k"
      r=$(field "$s" done | tr ',' '\n' | sed -n "s/^$k:\([^:]*\).*/\1/p")
      if [ -n "$r" ]; then ndone=$((ndone + 1)); [ "$r" = 0 ] || bad="$bad ${SHORT[$i]}:rc=$r"
      elif [[ $(field "$s" gl) == exit:* ]]; then bad="$bad ${SHORT[$i]}:released-early"; fi
    done
    if [ -n "$bad" ]; then STEPRC[$k]=fail; STEPDUR[$k]=$(( $(date +%s) - tg )); finish 1 "step $k (${ST_NM[$((k - 1))]}) failed:$bad"; fi
    [ $ndone -eq $NN ] && break
    [ "$(date +%s)" -ge $dl ] && finish 4 "step $k not done ${T}+240 s after go"
  done
  STEPRC[$k]=0; STEPDUR[$k]=$(( $(date +%s) - tg ))
  say "step $k (${ST_NM[$((k - 1))]}) done on all nodes (${STEPDUR[$k]} s)"
done
finish 0 "all $NSTEPS steps ok"
