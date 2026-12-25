#!/bin/bash
# s5loop.sh: lane TP8S recover-and-retry driver for the S5 holds on node-b0 + node-b1 (USER via main 03:4xZ "就是这八张卡了...
# 必须要跑": a lane drop no longer ends cross-node; the stop file blocks the next step while lanes are not all-ones; once all
# 8 GPUs on both nodes read all-ones for >= LOOP_OK_S (120 s) the interrupted step resumes; no retry cap this window; every
# drop + retry logged with timestamps; never kill ranks / never TERM a started wrapper; a hang (rc 4) is reported, not retried).
# Env: S5_ARM (base | train1), LOOP_STEPS (e.g. "s5ec s5g s5w"), LOOP_TAG. Reads the samplers' full logs (soak11.sh,
# both nodes, 10 s) for the lane state; XL_STOPFILE = the samplers' stop file (archived by rename before a retry).
set -u
D=$(cd "$(dirname "$0")" && pwd)
ARM=${S5_ARM:-base}; REM=${LOOP_STEPS:?LOOP_STEPS}; TAG=${LOOP_TAG:-r}; OKS=${LOOP_OK_S:-120}
SF=$(cat "$D/.cur_stopf"); LOG=$D/s5loop_${ARM}_$(date -u +%H%M%S).log
say() { echo "[s5loop $(date -u +%T)] $*" | tee -a "$LOG"; }
# latest full sampler log per node (soak11.sh writes soak_<ts>.log; several samplers may run)
lanes_ok_since() {  # prints the epoch since when both nodes read all-ones without a break (0 = not ok now)
  python3 - "$D" <<'PY'
import glob, os, re, sys, time, datetime
d = sys.argv[1]; now = time.time(); last = {}
pat = re.compile(r"^SOAK (node-b[12]) (\d\d:\d\d:\d\d) (\S+)( STATE)?")
for f in sorted(glob.glob(d + "/soak_*.log"), key=os.path.getmtime)[-4:]:
    if now - os.path.getmtime(f) > 120:
        continue
    for l in open(f, errors="replace"):
        m = pat.match(l)
        if not m:
            continue
        t = datetime.datetime.combine(datetime.datetime.utcnow().date(), datetime.time.fromisoformat(m.group(2)),
                                      tzinfo=datetime.timezone.utc).timestamp()
        if t > now + 60:
            t -= 86400
        last.setdefault(m.group(1), []).append((t, m.group(3) == "OK" and not m.group(4)))
since = []
for h in ("node-b0", "node-b1"):
    xs = sorted(last.get(h, []))
    if not xs or now - xs[-1][0] > 60 or not xs[-1][1]:
        print(0); sys.exit()
    s = xs[-1][0]
    for t, ok in reversed(xs):
        if not ok:
            break
        s = t
    since.append(s)
print(int(max(since)))
PY
}
wait_lanes() {
  local s n=0
  while :; do
    s=$(lanes_ok_since); [ -n "$s" ] || s=0
    if [ "$s" != 0 ] && [ $(( $(date +%s) - s )) -ge "$OKS" ]; then say "lanes all-ones on 8/8 GPUs since $(date -u -d @"$s" +%T) (>= ${OKS}s)"; return 0; fi
    [ $((n % 12)) = 0 ] && say "waiting for lanes: all-ones since $([ "$s" = 0 ] && echo 'not now' || date -u -d @"$s" +%T) (need ${OKS}s)"
    n=$((n + 1)); sleep 10
    [ "$(date -u +%H%M)" \> 1350 ] && { say "STOP: 13:50Z passed while waiting for lanes"; exit 6; }
  done
}
say "start arm $ARM steps [$REM] stopfile $SF ok-window ${OKS}s"
try=0
while [ -n "${REM// /}" ]; do
  try=$((try + 1))
  wait_lanes
  if [ -s "$SF" ]; then mv "$SF" "${SF%.txt}_arch_$(date -u +%H%M%S).txt"; say "lane events archived ($(ls "${SF%.txt}"_arch_* | wc -l) archive files)"; fi
  bash "$D/expchk11.sh" | tee -a "$LOG" | grep -q FAIL && { say "STOP: bundle expect check failed"; exit 7; }
  if [ $try -gt 1 ]; then  # re-baseline the S1 delta after a lane event (read-only standalone S1 on both nodes)
    say "retry $try: standalone S1 re-baseline on 11/12 (xlock --precheck-only, read-only)"
    S5_PREONLY=1 S5_ARM=$ARM S5_STEPS="$REM" S5_TAG=rb$TAG$try timeout 900 bash "$D/stage_s5b.sh" >> "$LOG" 2>&1; say "re-baseline rc=$?"
  fi
  L=$D/s5${ARM}_${TAG}${try}_$(date -u +%H%M).log; echo "$(basename "$L")" > "$D/.cur_s5log"
  say "try $try: stage_s5b arm $ARM steps [$REM] -> $(basename "$L")"
  XL_STOPFILE=$SF S5_ARM=$ARM S5_STEPS="$REM" S5_TAG=$TAG$try bash "$D/stage_s5b.sh" > "$L" 2>&1; rc=$?
  done_steps=$(grep -oE 'step [0-9]+ \(([a-z0-9]+)\) done on all nodes' "$L" | sed -E 's/.*\(([a-z0-9]+)\).*/\1/' | tr '\n' ' ')
  for s in $done_steps; do REM=$(echo " $REM " | sed "s/ $s / /; s/^ *//; s/ *$//"); done
  endl=$(grep -E 'END run|STAGE_S5B EXIT|refusing' "$L" | tail -1 | cut -c1-300)
  say "try $try rc=$rc done [${done_steps% }] remaining [$REM]: $endl"
  [ -z "${REM// /}" ] && break
  if [ -s "$SF" ]; then say "LANE EVENT during try $try: $(head -c 200 "$SF") -> recover and retry"; continue; fi
  case $endl in *"possible hang"*|*"not done"*) say "STOP: hang reported (rc $rc), not retried; ranks left as they are"; exit 4 ;; esac
  say "STOP: try $try failed without a lane event (rc $rc): report"; exit 1
done
say "ALL DONE arm $ARM after $try tries"
