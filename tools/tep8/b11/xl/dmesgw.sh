#!/bin/bash
# dmesgw.sh start|status|stop : HOST side (not in a container). Follows the kernel log with `sudo -n dmesg -W` (new lines
# only; falls back to -w) — the only sudo used, read-only. Output goes through the capped writer `xn1_s1.py dmesgw`
# (next to this script) into node-local ~/tp4mono/xn1/dmesg/dmesgw_<host>_<ts>.{log,raw}:
#   .log = every non-ACA line + 2 ACA samples and a count per (minute, source); 6 MB cap (incident lines up to 8 MB)
#   .raw = everything verbatim up to 3 MB
# Line-buffered and fsynced every 2 s and at once on incident lines (node-b0 lost its last minutes on 12-22).
# Nothing is truncated or deleted. stop = SIGTERM to OUR follower (timeout -> sudo -> dmesg); nothing else.
# Hard end: the follower runs under `timeout` until END_UTC (default 14:20Z today), so it ends even if nobody stops it.
set -u
H=$(hostname -s); DD=$HOME/tp4mono/xn1/dmesg; mkdir -p "$DD"; P=$DD/dmesgw_$H.pids
W=$(cd "$(dirname "$0")" && pwd)/xn1_s1.py
case ${1:-status} in
start)
  [ -f "$W" ] || { echo "dmesgw $H: writer $W missing"; exit 1; }
  if [ -f "$P" ] && kill -0 "$(cut -d' ' -f1 "$P")" 2>/dev/null; then echo "dmesgw already running on $H: $(cat "$P")"; exit 0; fi
  END_UTC=${END_UTC:-14:20}
  LEFT=$(( $(date -u -d "$(date -u +%F) $END_UTC" +%s) - $(date -u +%s) ))
  [ "$LEFT" -gt 60 ] || { echo "dmesgw $H: refusing, less than 1 min before the $END_UTC Z hard end"; exit 6; }
  B=$DD/dmesgw_${H}_$(date -u +%m%d_%H%M%S)
  TF=(--time-format iso); timeout 10 sudo -n dmesg "${TF[@]}" > /dev/null 2>&1 || TF=(-T)
  FW=-w; timeout 10 dmesg --help 2>&1 | grep -q -- '--follow-new' && FW=-W
  nohup setsid bash -c '
    B=$1; P=$2; W=$3; FW=$4; LEFT=$5; shift 5
    echo "[dmesgw $(date -u +%FT%TZ)] start: timeout -s TERM $LEFT sudo -n dmesg $FW $* (host $(hostname -s))" >> "$B.log"
    timeout -s TERM "$LEFT" sudo -n dmesg $FW "$@" > >(timeout -s TERM $((LEFT + 30)) python3 "$W" dmesgw "$B") 2>&1 &
    sp=$!; echo "$sp $$ $B" > "$P"
    wait $sp; rc=$?
    sleep 3; echo "[dmesgw $(date -u +%FT%TZ)] follower ended rc=$rc" >> "$B.log"; sync "$B.log"' _ "$B" "$P" "$W" "$FW" "$LEFT" "${TF[@]}" > /dev/null 2>&1 < /dev/null &
  sleep 4
  echo "dmesgw started on $H ($FW ${TF[*]}, hard end $END_UTC Z in ${LEFT}s): pids(timeout loop) $(cut -d' ' -f1,2 "$P" 2>/dev/null) writer $(pgrep -u "$(id -u)" -f "xn1_s1.py dmesgw $B" | xargs) log $B.log $(wc -l < "$B.log" 2>/dev/null) lines"
  ;;
status)
  [ -f "$P" ] || { echo "dmesgw $H: not started"; exit 1; }
  read -r sp lp B < "$P"
  echo "dmesgw $H: sudo pid $sp $(kill -0 "$sp" 2>/dev/null && echo alive || echo GONE) loop $lp $(kill -0 "$lp" 2>/dev/null && echo alive || echo gone)" \
       "log $(wc -c < "$B.log") B $(wc -l < "$B.log") lines, raw $(wc -c < "$B.raw" 2>/dev/null) B, last: $(tail -1 "$B.log" | cut -c1-160)"
  ;;
stop)
  [ -f "$P" ] || { echo "dmesgw $H: not started"; exit 0; }
  read -r sp lp B < "$P"
  if kill -0 "$sp" 2>/dev/null && ps -o args= -p "$sp" | grep -q "sudo -n dmesg -[wW]"; then kill -TERM "$sp"; echo "dmesgw $H: SIGTERM to our follower $sp ($(ps -o args= -p "$sp" | cut -c1-60))"; else echo "dmesgw $H: follower $sp not running"; fi
  sleep 4; sync "$B.log" "$B.raw" 2>/dev/null; echo "dmesgw $H: log $B.log $(wc -l < "$B.log") lines $(wc -c < "$B.log") B"
  ;;
esac
