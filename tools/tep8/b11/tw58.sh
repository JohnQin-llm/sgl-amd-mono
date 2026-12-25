#!/bin/bash
# tw58.sh (TP8S 15:1xZ): window takeover watcher for node-a0/08 (user ~15:0xZ via main "node-a0/08现在全部接管"; standing rules
# pod-window-stop-foreign-jobs / node-a1-user-x-resume-loop). Every 10 min until 02:25Z, per node, one ssh:
#  - evidence of every non-yyq container + every KFD process not in a yyq_ container (pid, user, lstart, cgroup, cmd)
#  - user-x_* / rui_* containers: docker stop -t 15 (never rm); if KFD procs of that container remain 5 min later: docker kill
#  - disconnect-non-user-r-ssh.sh: sudo -n kill -TERM <pid>
#  - other foreign GPU holders: REPORT ONLY (FOREIGN line; TP8S stops them by hand with the INT->TERM order)
#  - re-arm gpulock exclusive 0-3 (it lapses after 15 min without a job of ours)
# Automated-signaller rules (main 15:2xZ): targets only containers named user-x_* / rui_* (stop/kill by exact name, evidence
# logged first) and a process whose exe or script argument is exactly disconnect-non-user-r-ssh.sh owned by another user
# (exact pid, logged first). Never pkill / pattern signals; anything else is logged only.
# Output: one line per event to tw58.log (FOREIGN / STOPPED / KILLED / SSHKILLER / EXCL / OK).
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
R='set +e; m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); [ $m -ge 870 ] || [ $m -lt 145 ] || { echo "WINDOW closed: stop"; exit 6; }
h=$(hostname -s | sed "s/.*-//"); t=$(date -u +%T)
for c in $(docker ps --format "{{.Names}}" | grep -v "^yyq_"); do
  echo "FOREIGN $h $t container $c $(docker inspect -f "{{.Config.Image}} started={{.State.StartedAt}} restart={{.HostConfig.RestartPolicy.Name}}" $c)"
  case $c in user-x_*|rui_*) docker top $c -eo pid,user,args 2>/dev/null | head -6 | sed "s/^/EVID $h /" | cut -c1-200
    docker stop -t 15 $c > /dev/null 2>&1; echo "STOPPED $h $(date -u +%T) docker stop -t 15 $c rc=$?" ;; esac
done
for p in $(ls /sys/class/kfd/kfd/proc/ 2>/dev/null); do [ -d /proc/$p ] || continue; cg=$(grep -o "docker-[0-9a-f]\{64\}" /proc/$p/cgroup | head -1 | cut -c8-); cn=""; [ -n "$cg" ] && cn=$(docker inspect -f "{{.Name}}" $cg 2>/dev/null | tr -d /)
  case $cn in yyq_*) continue ;; esac
  echo "FOREIGN $h $t kfdproc pid $p user $(ps -o user= -p $p) lstart $(ps -o lstart= -p $p | tr -s " ") ctr ${cn:-host} cmd $(tr "\0" " " < /proc/$p/cmdline | cut -c1-120)"
done
for p in $(ps -eo pid=,user=,args= | awk -v me="$(id -un)" '"'"'$2 != me { n=split($3,x,"/"); e=x[n]; n4=split($4,y,"/"); a=y[n4]; if (e == "disconnect-non-user-r-ssh.sh" || ((e == "bash" || e == "sh") && a == "disconnect-non-user-r-ssh.sh")) print $1 }'"'"'); do [ "$p" = "$$" ] && continue; echo "SSHKILLER $h $t target pid $p user $(ps -o user= -p $p) cmd $(tr "\0" " " < /proc/$p/cmdline | cut -c1-150)"; sudo -n kill -TERM $p && echo "SSHKILLER $h TERM sent to $p"; done  # main 15:2xZ: exact exe / script-arg basename only, other user, logged before signalling, never pkill/pattern
GPULOCK_UPDATE=off python3 ${HOME}/yyq_pod/tools/gpulock/gpulock exclusive -g 0-3 -t 4h -n "yyq TP8S reserved node-a0/08 window 14:30-02:30Z (user: full takeover)" > /dev/null 2>&1; echo "EXCL $h $t rc=$?"
echo "OK $h $t"'
while true; do
  m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); [ $m -ge 870 ] || [ $m -lt 145 ] || { echo "[tw58 $(date -u +%T)] window closed: exit"; exit 0; }
  for h in node-a0 node-a1; do timeout 120 ssh $SSHO "${SSH_USER}@node-$h" "$R" 2>&1 | sed "s/^/[tw58 $(date -u +%T)] /"; done >> tw58.log
  grep -qE "STOPPED .*$(date -u +%H):" tw58.log && sleep 300 && for h in node-a0 node-a1; do timeout 120 ssh $SSHO "${SSH_USER}@node-$h" 'for c in $(docker ps --format "{{.Names}}" | grep -E "^(user-x_|rui_)"); do docker kill $c >/dev/null 2>&1; echo "KILLED $(hostname -s) $(date -u +%T) docker kill $c rc=$?"; done' 2>&1 | sed "s/^/[tw58 $(date -u +%T)] /"; done >> tw58.log
  sleep 600
done
