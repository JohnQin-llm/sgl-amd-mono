#!/bin/bash
# xlock_node.sh <sub> : node side of xlock.sh (copied into ~/tp4mono/xnode/run_<id>/ on every node by xlock.sh).
#   ctr_mk   create this run's container (only with xlock --image): --init, --ulimit core=0, no --privileged,
#            models bound read-only one dir at a time, run dir bound at /xrun
#   submit   start this node's gpulock job in the background (detached); its body is "body"
#   body     runs UNDER gpulock: amd-smi process gate -> m_acquired_<h> -> per step: wait m_go_<k> | m_abort (deadline)
#            -> run the step in its own process group (setsid, inside the container) with a HOST-SIDE watchdog ->
#            m_done_<k>_<h> = rc
#   status   one line of markers for the coordinator
#   cancel   SIGTERM our own gpulock client ONLY if it is still waiting in the queue (it leaves the queue cleanly)
#   precheck read-only vPod health check of this node (xnode_precheck.sh with this node's EXP_*)
#   ctr_rm   remove this run's container (only one made by ctr_mk; refuses while a step process is alive)
#   cleanup  remove the markers (logs stay)
# Watchdog (step timeout, or abort + grace): GPUs idle (max gfx_activity < 10 %) -> SIGTERM the step's process group,
# 30 s later still alive and still idle -> SIGKILL the group. GPUs busy -> a kernel may be spinning: NOTHING is killed,
# m_hang_<k>_<h> is written, the lock stays held, the coordinator reports HANG to main.
set -u
R=$(cd "$(dirname "$0")" && pwd)
H=$(hostname -s)
. "$R/env_$H.sh" || { echo "no env_$H.sh"; exit 64; }
now() { date -u +%s; }
log() { echo "[xlock $H $(date -u +%T)] $*"; }
SMI=$(command -v amd-smi || echo /usr/local/bin/amd-smi)

expand_gpus() {  # "0-3" / "0,1" -> "0 1 2 3"
  echo "$1" | tr ',' '\n' | awk -F- 'NF==2{for(i=$1;i<=$2;i++)print i; next} NF==1&&$1!=""{print $1}' | tr '\n' ' '
}
gpu_busy() {  # busiest gfx_activity % of the given GPUs (amd-smi query only); 100 when unreadable (= do not kill)
  local g=${1:-}
  [ "${XLOCK_NOGPU:-0}" = 1 ] && { echo 0; return; }  # no-GPU test: the step never touches a GPU
  [ -n "$g" ] || { echo 100; return; }
  timeout 40 "$SMI" metric -u -g $g --json 2>/dev/null | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin); d=d.get("gpu_data",d) if isinstance(d,dict) else d
    v=[x["usage"]["gfx_activity"]["value"] for x in d]
    print(max(int(a) if str(a).isdigit() else 100 for a in v))
except Exception:
    print(100)'
}
in_ctr() {  # run a command where the step runs (container or host)
  if [ -n "${XLOCK_CTR:-}" ]; then timeout 30 docker exec "$XLOCK_CTR" "$@"; else timeout 30 "$@"; fi
}
grp_alive() { [ -n "$1" ] && in_ctr kill -0 -- "-$1" 2>/dev/null; }
grp_sig() { log "signal $1 -> step process group $2 (ours, ${XLOCK_CTR:-host})"; in_ctr kill -s "$1" -- "-$2"; }

# stop our own step group: idle GPUs -> TERM, 30 s, still idle -> KILL; busy GPUs -> hang marker, nothing killed.
# $1 step, $2 pgid, $3 why. Returns 0 when the group is gone, 1 when it was left alone (hang).
stop_group() {
  local k=$1 pg=$2 why=$3 b t
  [ -n "$pg" ] || { echo "$why: step $k pgid unknown, NOT killed $(date -u +%T)" > "$R/m_hang_${k}_$H"; log "HANG: $why, no pgid"; return 1; }
  b=$(gpu_busy "$STEP_GPUS")
  if [ "$b" -ge 10 ]; then
    echo "$why: step $k still running, GPU busy (max gfx $b %), NOT killed $(date -u +%T)" > "$R/m_hang_${k}_$H"
    log "HANG? $why: step $k busy (max gfx $b %): not killing, lock stays held"; return 1
  fi
  grp_sig TERM "$pg"
  t=$(( $(now) + 30 )); while [ "$(now)" -lt $t ] && grp_alive "$pg"; do sleep 2; done
  grp_alive "$pg" || return 0
  b=$(gpu_busy "$STEP_GPUS")
  if [ "$b" -ge 10 ]; then
    echo "$why: step $k alive 30 s after SIGTERM, GPU busy (max gfx $b %), NOT killed $(date -u +%T)" > "$R/m_hang_${k}_$H"
    log "HANG? step $k survives SIGTERM with busy GPUs (max gfx $b %): not killing"; return 1
  fi
  grp_sig KILL "$pg"; sleep 3
  grp_alive "$pg" && { echo "$why: step $k survives SIGKILL $(date -u +%T)" > "$R/m_hang_${k}_$H"; log "HANG: survives SIGKILL"; return 1; }
  return 0
}

run_step() {  # $1 = step index; writes m_done_<k>_<h>
  local k=$1 cmd tag pid rc t0 T n all pg="" aborted_at=0 hang=0 why=""
  cmd=$(echo "${XLOCK_CMD_B64[$k]}" | base64 -d)
  T=${XLOCK_STEP_TS[$k]:-$XLOCK_STEP_T}
  n=${XLOCK_STEP_NS[$k]:-$XLOCK_LOCAL_N}
  all=$HIP_VISIBLE_DEVICES
  STEP_GPUS=$(echo "$all" | tr ',' ' ')
  tag="xlock_${XLOCK_ID}_s$k"
  # per-step GPU count: the first n locked GPUs; ranks are node-major (node i owns ranks i*n .. i*n+n-1)
  export HIP_VISIBLE_DEVICES=$(echo "$all" | cut -d, -f1-"$n")
  export XLOCK_LOCAL_N=$n XLOCK_RANK_BASE=$((XLOCK_NODE * n)) XLOCK_WORLD=$((XLOCK_NNODES * n))
  export XLOCK_STEP=$k XLOCK_STEP_NAME=${XLOCK_STEP_NAMES[$k]:-s$k} MASTER_PORT=$((XLOCK_PORT0 + 10 * (k - 1)))
  export NNODES=$XLOCK_NNODES NODE_RANK=$XLOCK_NODE WORLD_SIZE=$XLOCK_WORLD XLOCK_UNDER_LOCK=1 XNODE_UNDER_LOCK=1
  log "step $k ($XLOCK_STEP_NAME) start: gpus=$HIP_VISIBLE_DEVICES node $XLOCK_NODE/$XLOCK_NNODES ranks $XLOCK_RANK_BASE..$((XLOCK_RANK_BASE + n - 1)) of $XLOCK_WORLD master $MASTER_ADDR:$MASTER_PORT T=${T}s"
  log "step $k cmd: $cmd"
  local ENVS=(HIP_VISIBLE_DEVICES XLOCK_UNDER_LOCK XNODE_UNDER_LOCK XLOCK_ID XLOCK_STEP XLOCK_STEP_NAME XLOCK_NODE XLOCK_NNODES
    XLOCK_RANK_BASE XLOCK_LOCAL_N XLOCK_WORLD XLOCK_LABEL XLOCK_HOST XLOCK_NODES_SHORT MASTER_ADDR MASTER_PORT NNODES NODE_RANK
    WORLD_SIZE GLOO_SOCKET_IFNAME NCCL_SOCKET_IFNAME ${XLOCK_PASS_ENV:-})
  local EA=(); for e in "${ENVS[@]}"; do EA+=(-e "$e"); done
  local SL="$R/step${k}_$H.log"
  # own session + process group; first output line is its pgid (in the container's pid namespace)
  local WRAP='echo "XLOCK_PGID=$$"; ulimit -c 0; exec bash -c "$1" "$2"'
  if [ -n "${XLOCK_CTR:-}" ]; then
    docker exec "${EA[@]}" "$XLOCK_CTR" setsid -w bash -c "$WRAP" xlock_wrap "$cmd" "$tag" > "$SL" 2>&1 &
  else
    setsid -w bash -c "$WRAP" xlock_wrap "$cmd" "$tag" > "$SL" 2>&1 &
  fi
  pid=$!; t0=$(now)
  while kill -0 $pid 2>/dev/null; do
    sleep 2
    [ -n "$pg" ] || pg=$(sed -n 's/^XLOCK_PGID=\([0-9][0-9]*\)$/\1/p' "$SL" 2>/dev/null | head -1)
    if [ -e "$R/m_abort" ] && [ $aborted_at = 0 ]; then aborted_at=$(now); log "abort seen while step $k runs; grace ${XLOCK_ABORT_GRACE}s"; fi
    [ $hang = 1 ] && continue
    why=""
    [ "$(now)" -ge $((t0 + T)) ] && why="step timeout ${T}s"
    [ $aborted_at != 0 ] && [ $(($(now) - aborted_at)) -ge "$XLOCK_ABORT_GRACE" ] && why="abort + ${XLOCK_ABORT_GRACE}s grace"
    if [ -n "$why" ]; then
      log "step $k: $why"
      stop_group "$k" "$pg" "$why" || hang=1
      [ $hang = 0 ] && { sleep 2; kill -0 $pid 2>/dev/null && { sleep 10; kill -0 $pid 2>/dev/null && hang=1 && echo "docker exec client of step $k does not end after its group is gone" > "$R/m_hang_${k}_$H"; }; }
    fi
  done
  wait $pid; rc=$?
  local fo; fo=$(echo "${XLOCK_FAILON_B64[$k]:-}" | base64 -d 2>/dev/null)
  if [ $rc = 0 ] && [ -n "$fo" ] && grep -qE -- "$fo" "$SL"; then log "step $k exited 0 but its log matches the fail pattern: rc 65"; grep -E -- "$fo" "$SL" | head -3; rc=65; fi
  # leftovers of the group (a daemon the step started): same rule, never a busy GPU
  if [ $hang = 0 ] && grp_alive "$pg"; then log "step $k ended, its process group still has members"; stop_group "$k" "$pg" "leftover processes" || hang=1; fi
  echo "$rc $(( $(now) - t0 ))" > "$R/m_done_${k}_$H"
  export HIP_VISIBLE_DEVICES=$all
  log "step $k end rc=$rc ($(( $(now) - t0 )) s)"
  [ $hang = 0 ] || { log "step $k flagged HANG: keeping the lock until it is resolved"; while [ -e "$R/m_hang_${k}_$H" ] && grp_alive "$pg"; do sleep 10; done; }
  return $rc
}

case ${1:?sub} in
ctr_mk)
  [ -n "${XLOCK_IMAGE:-}" ] && [[ ${XLOCK_CTR:-} == yyq_xl_* ]] || { echo "ctr_mk: needs XLOCK_IMAGE and a yyq_xl_* name"; exit 64; }
  timeout 30 docker image inspect "$XLOCK_IMAGE" > /dev/null 2>&1 || { echo "image $XLOCK_IMAGE is not on $H"; exit 3; }
  timeout 30 docker inspect "$XLOCK_CTR" > /dev/null 2>&1 && { echo "container $XLOCK_CTR already up on $H (this run)"; exit 0; }
  B=(-v "$R:/xrun")
  # entries: DIR (bound at the same path) or SRC:DST; ~ = node home. NFS stat gives EIO ~1/20: 3 tries.
  for m in ${XLOCK_MODELS:-}; do
    src=${m%%:*}; dst=${m#*:}; src=${src/#\~/$HOME}; [ "$m" = "${m#*:}" ] && dst=$src
    ok=0; for t in 1 2 3; do timeout 20 test -d "$src" && { ok=1; break; }; sleep 2; done
    if [ $ok = 1 ]; then B+=(-v "$src:$dst:ro"); else echo "WARN $H: model dir $src not found, not bound"; fi
  done
  for b64 in ${XLOCK_BINDS_B64:-}; do b=$(echo "$b64" | base64 -d); b=${b/#\~/$HOME}; B+=(-v "$b"); done
  timeout 120 docker run -d --name "$XLOCK_CTR" --init --ulimit core=0 --network host --ipc host \
    --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined --security-opt label=disable \
    --shm-size 64g "${B[@]}" -w /xrun "$XLOCK_IMAGE" sleep infinity > /dev/null || { echo "docker run failed on $H"; exit 3; }
  timeout 20 docker exec "$XLOCK_CTR" true || { echo "container $XLOCK_CTR not responding on $H"; exit 3; }
  echo "container $XLOCK_CTR up on $H ($XLOCK_IMAGE; binds: ${B[*]})"
  ;;
ctr_rm)
  [[ ${XLOCK_CTR:-} == yyq_xl_* ]] || { echo "ctr_rm: not a per-run container (${XLOCK_CTR:-none}), left alone"; exit 0; }
  timeout 20 docker inspect "$XLOCK_CTR" > /dev/null 2>&1 || { echo "container $XLOCK_CTR not present on $H"; exit 0; }
  ls "$R"/m_hang_* > /dev/null 2>&1 && { echo "container $XLOCK_CTR KEPT on $H: hang marker present"; exit 4; }
  extra=$(timeout 30 docker top "$XLOCK_CTR" -eo pid,args 2>/dev/null | awk 'NR>1 && $0 !~ /sleep infinity|docker-init|tini/' | head -5)
  if [ -n "$extra" ]; then
    b=$(gpu_busy "$(expand_gpus "$XLOCK_GPUS")")
    [ "$b" -lt 10 ] || { echo "container $XLOCK_CTR KEPT on $H: processes left and GPUs busy ($b %): $extra"; exit 4; }
    echo "container $XLOCK_CTR on $H: leftover processes, GPUs idle: docker stop (TERM, KILL after 20 s): $extra"
  fi
  timeout 60 docker stop -t 20 "$XLOCK_CTR" > /dev/null; timeout 60 docker rm "$XLOCK_CTR" > /dev/null &&
    echo "container $XLOCK_CTR removed on $H"
  ;;
submit)
  GL=""
  for g in ${XLOCK_GPULOCK:-} "$HOME/yyq_pod/tools/gpulock/gpulock" "$HOME/yyq_e/tools/gpulock/gpulock" "$HOME/yyq_kt/tools/gpulock/gpulock"; do
    [ -f "$g" ] && GL=$g && break
  done
  p=$(cat "$R/gl_pid_$H" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && { echo "submitted on $H already (pid $p)"; exit 0; }
  [ -e "$R/m_submit_$H" ] && { echo "submitted on $H already (ended)"; exit 0; }
  date -u +%s > "$R/m_submit_$H"
  if [ "${XLOCK_NOLOCK:-0}" = 1 ]; then  # dry run: no gpulock at all, the body runs right away (no GPU work)
    HV=$(expand_gpus "$XLOCK_GPUS" | xargs | tr ' ' ,)
    nohup setsid bash -c 'HIP_VISIBLE_DEVICES=$1 bash "$0/xlock_node.sh" body & echo $! > "$0/gl_pid_'"$H"'"; wait $!; echo $? > "$0/m_glrc_'"$H"'"' \
      "$R" "$HV" > "$R/gpulock_$H.log" 2>&1 < /dev/null &
    sleep 1; echo "submitted on $H: DRY RUN (no gpulock) gpus $XLOCK_GPUS pid $(cat "$R/gl_pid_$H" 2>/dev/null)"; exit 0
  fi
  [ -n "$GL" ] || { echo "no gpulock on $H"; exit 3; }
  FO=(); [ "${XLOCK_NOGPU:-0}" = 1 ] && FO=(--foreign ignore)
  [ -n "${XLOCK_CTR:-}" ] && FO+=(--own-container "$XLOCK_CTR")
  [ -n "${XLOCK_LOCKDIR:-}" ] && export GPULOCK_DIR=$XLOCK_LOCKDIR && mkdir -p "$XLOCK_LOCKDIR"
  # the client runs detached; its pid is kept so that "cancel" can take it out of the queue
  nohup setsid bash -c '
    GPULOCK_UPDATE=off python3 "$0" run -g "$1" -n "$2" "${@:4}" -- bash "$3/xlock_node.sh" body &
    echo $! > "$3/gl_pid_'"$H"'"; wait $!; echo $? > "$3/m_glrc_'"$H"'"' \
    "$GL" "$XLOCK_GPUS" "xlock $XLOCK_LABEL [$XLOCK_NODES_SHORT] run $XLOCK_ID" "$R" "${FO[@]}" \
    > "$R/gpulock_$H.log" 2>&1 < /dev/null &
  sleep 1; echo "submitted on $H: $GL -g $XLOCK_GPUS lockdir=${GPULOCK_DIR:-shared} pid $(cat "$R/gl_pid_$H" 2>/dev/null)"
  ;;
body)
  log "locked GPUs $HIP_VISIBLE_DEVICES (run $XLOCK_ID, $XLOCK_LABEL, nodes $XLOCK_NODES_SHORT)"
  [ -e "$R/m_abort" ] && { log "abort already set: releasing"; exit 0; }
  out=$(timeout 40 "$SMI" process 2>/dev/null); src=$?
  P=$(echo "$out" | awk -v g="$HIP_VISIBLE_DEVICES" 'BEGIN{n=split(g,a,",");for(i=1;i<=n;i++)w[a[i]]=1} /GPU:/{cur=$2} /PID: [0-9]/{if(cur in w)print "gpu" cur, $2}' | head -5 | tr '\n' ' ')
  [ $src = 0 ] || log "WARNING: amd-smi process failed/timed out (rc $src); relying on gpulock's own process check"
  if [ -n "$P" ]; then
    if [ "${XLOCK_NOGPU:-0}" = 1 ]; then log "no-GPU test: amd-smi lists processes on these GPUs ($P), ignored"
    else echo "foreign/other GPU processes: $P" > "$R/m_acqfail_$H"; log "not starting: amd-smi lists $P"; exit 76; fi
  fi
  echo "$HIP_VISIBLE_DEVICES $(now)" > "$R/m_acquired_$H"
  for k in $(seq 1 "$XLOCK_NSTEPS"); do
    dl=$(( $(now) + XLOCK_GO_WAIT ))
    while :; do
      [ -e "$R/m_abort" ] && { log "abort before step $k: releasing"; exit 0; }
      [ -e "$R/m_go_$k" ] && break
      [ "$(now)" -ge $dl ] && { echo "no go for step $k within ${XLOCK_GO_WAIT}s" > "$R/m_gotimeout_$H"; log "no go for step $k within ${XLOCK_GO_WAIT}s: releasing"; exit 0; }
      sleep 1
    done
    run_step "$k" || { log "step $k failed: releasing"; exit 0; }
  done
  echo "$(now)" > "$R/m_end_$H"; log "all $XLOCK_NSTEPS steps done: releasing"
  ;;
status)  # acq=<0|1|fail> gl=<alive|exit:rc|none> done=<k:rc,...> hang=<k,...> gotimeout=<0|1> end=<0|1> sub=<ts> acqts=<ts>
  acq=0; [ -e "$R/m_acquired_$H" ] && acq=1; [ -e "$R/m_acqfail_$H" ] && acq=fail
  gl=none; p=$(cat "$R/gl_pid_$H" 2>/dev/null)
  if [ -e "$R/m_glrc_$H" ]; then gl=exit:$(cat "$R/m_glrc_$H"); elif [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then gl=alive; fi
  d=""; for f in "$R"/m_done_*_"$H"; do [ -e "$f" ] || continue; k=${f##*/m_done_}; k=${k%_$H}; d="$d$k:$(cut -d' ' -f1 "$f"):$(cut -d' ' -f2 "$f"),"; done
  hg=""; for f in "$R"/m_hang_*_"$H"; do [ -e "$f" ] || continue; k=${f##*/m_hang_}; hg="$hg${k%_$H},"; done
  echo "STATUS $H acq=$acq gl=$gl done=${d:-none} hang=${hg:-none} gotimeout=$([ -e "$R/m_gotimeout_$H" ] && echo 1 || echo 0) end=$([ -e "$R/m_end_$H" ] && echo 1 || echo 0) sub=$(cat "$R/m_submit_$H" 2>/dev/null || echo 0) acqts=$(cut -d' ' -f2 "$R/m_acquired_$H" 2>/dev/null || echo 0)"
  ;;
cancel)  # only a client that is still waiting (no m_acquired): SIGTERM = leave the queue cleanly
  p=$(cat "$R/gl_pid_$H" 2>/dev/null)
  if [ -e "$R/m_acquired_$H" ]; then echo "cancel $H: already holding; the body sees m_abort and releases"
  elif [ -n "$p" ] && kill -0 "$p" 2>/dev/null && ps -o args= -p "$p" | grep -qE "gpulock.* run |xlock_node.sh body"; then
    kill -TERM "$p"; echo "cancel $H: SIGTERM to our waiting gpulock client $p"
  else echo "cancel $H: no waiting client"; fi
  ;;
foreign)  # read-only: other users' holders/waiters/backlog on XLOCK_GPUS in the node's SHARED gpulock dir
  GL=""; for g in ${XLOCK_GPULOCK:-} "$HOME/yyq_pod/tools/gpulock/gpulock" "$HOME/yyq_e/tools/gpulock/gpulock"; do [ -f "$g" ] && GL=$g && break; done
  [ -n "$GL" ] || { echo "FOREIGN ? no gpulock"; exit 3; }
  GPULOCK_UPDATE=off timeout 30 env -u GPULOCK_DIR python3 "$GL" status --json 2>/dev/null | XG="$(expand_gpus "$XLOCK_GPUS")" python3 -c '
import json, os, sys
me = os.environ.get("USER") or "${USER}"
want = {int(x) for x in os.environ["XG"].split()}
try:
    d = json.load(sys.stdin)
except Exception:
    print("FOREIGN ? status unreadable"); sys.exit(3)
out = set()
for g in d.get("gpus", []):
    if g.get("gpu") not in want:
        continue
    h = g.get("holder")
    if h and h.get("user") != me:
        out.add("gpu%d %s holds" % (g["gpu"], h["user"]))
    for t in (g.get("waiting") or []) + (g.get("backlog") or []):
        if t and t.get("user") != me:
            out.add("%s waits" % t["user"])
for t in (d.get("any_gpu") or {}).get("waiting", []) + (d.get("any_gpu") or {}).get("backlog", []):
    if t and t.get("user") != me:
        out.add("%s waits (any GPU)" % t["user"])
print("FOREIGN %d %s" % (len(out), "; ".join(sorted(out))))'
  ;;
position)  # read-only: where our gpulock ticket (pid in gl_pid_<h>) stands on this node: holding | next | behind
  GL=""; for g in ${XLOCK_GPULOCK:-} "$HOME/yyq_pod/tools/gpulock/gpulock" "$HOME/yyq_e/tools/gpulock/gpulock"; do [ -f "$g" ] && GL=$g && break; done
  p=$(cat "$R/gl_pid_$H" 2>/dev/null)
  [ -n "$GL" ] && [ -n "$p" ] || { echo "POS ? no gpulock or no ticket"; exit 3; }
  [ -n "${XLOCK_LOCKDIR:-}" ] && export GPULOCK_DIR=$XLOCK_LOCKDIR
  GPULOCK_UPDATE=off timeout 30 python3 "$GL" status --json 2>/dev/null | XG="$(expand_gpus "$XLOCK_GPUS")" ME=$p python3 -c '
import json, os, sys
me, want = int(os.environ["ME"]), {int(x) for x in os.environ["XG"].split()}
try:
    d = json.load(sys.stdin)
except Exception:
    print("POS ? status unreadable"); sys.exit(3)
state, ahead = [], set()
for g in d.get("gpus", []):
    if g.get("gpu") not in want:
        continue
    h, r, w = g.get("holder") or {}, g.get("reserved") or {}, g.get("waiting") or []
    if h.get("pid") == me:
        state.append("holding"); continue
    if h:
        ahead.add("%s(holds)" % h.get("user"))
    mine = [i for i, t in enumerate(w) if t.get("pid") == me]
    if r.get("pid") == me or (not r and mine and mine[0] == 0):
        state.append("next"); continue
    if r and r.get("pid") != me:
        ahead.add("%s(multi-GPU first)" % r.get("user"))
    for t in w[: mine[0] if mine else len(w)]:
        if t.get("pid") != me:
            ahead.add("%s(waits)" % t.get("user"))
    state.append("behind")
s = "holding" if state and all(x == "holding" for x in state) else "next" if state and all(x in ("holding", "next") for x in state) else "behind"
print("POS %s %s" % (s, " ".join(sorted(ahead)) or "-"))'
  ;;
precheck)  # read-only vPod health check of this node with this node's EXP_* (from env_<h>.sh)
  bash "$R/xnode_precheck.sh"
  ;;
cleanup)
  rm -f "$R"/m_* "$R"/gl_pid_*; echo "markers removed on $H"
  ;;
*) echo "unknown sub $1"; exit 64 ;;
esac
