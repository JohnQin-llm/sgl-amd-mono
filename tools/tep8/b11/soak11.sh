#!/bin/bash
# soak11.sh <until HH:MM:SS UTC> [cadence s]: READ-ONLY UALink lane + ACA soak on node-b0 and node-b1 (main 02:58Z after the
# 02:54:25 GPU3 lane drop): every <cadence> s per node: station_lane_en_bitmap + accel_state of the 4 GPUs, count of
# "Hardware Error" kernel-log lines (sudo -n dmesg, read-only). Full log -> b11/soak_<ts>.log; stdout = only LANEDROP /
# ACANEW / STATE / ssh-loss lines and one SOAK_END summary per node (Monitor-friendly). No GPU, no fabric traffic.
set -u
D=$(cd "$(dirname "$0")" && pwd)
UNTIL=${1:?until HH:MM:SS UTC}; CAD=${2:-10}
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none -o ServerAliveInterval=15"
LOG=$D/soak_$(date -u +%m%d_%H%M%S).log
R='end=$(date -u -d "$(date -u +%F) '"$UNTIL"'" +%s); base=$(sudo -n dmesg 2>/dev/null | grep -c "Hardware Error"); n=0; drops=0; acas=0
h=$(hostname -s | sed "s/.*-//"); echo "SOAK_START pod-$h $(date -u +%T) until '"$UNTIL"' aca_base=$base"
while [ "$(date -u +%s)" -lt "$end" ]; do
  s=""; bad=0; st=""
  for d in 0001 0002 0003 0004; do p=/sys/bus/pci/devices/$d:01:00.0/ualink; b=$(cat $p/station_lane_en_bitmap 2>/dev/null); a=$(cat $p/accel_state 2>/dev/null)
    s="$s $d=$b"; [ "$b" = ffffffffffffffffff ] || bad=1; [ "$a" = active ] || st="$st $d:$a"; done
  c=$(sudo -n dmesg 2>/dev/null | grep -c "Hardware Error"); tag=OK
  [ $bad = 1 ] && { tag=LANEDROP; drops=$((drops + 1)); }
  [ -n "$st" ] && tag="$tag STATE$st"
  [ "$c" -gt "$base" ] && { tag="$tag ACANEW(+$((c - base)))"; acas=$((acas + c - base)); sudo -n dmesg -T 2>/dev/null | grep "Hardware Error" | tail -n $((c - base)) | grep -E "Accelerator Check|STATUS=|IPID=|SYND=|Corrected|Uncorrect" | sed "s/^/  ACALINE pod-$h /" | head -12; base=$c; }
  n=$((n + 1)); echo "SOAK pod-$h $(date -u +%T) $tag$s aca=$c"
  sleep '"$CAD"'
done
echo "SOAK_END pod-$h $(date -u +%T) samples=$n lane_drop_samples=$drops new_aca_lines=$acas"'
# SOAK_STOPF=<file> (main 03:1xZ, continuous sampler for a whole hold): every LANEDROP / accel STATE line is appended to it
# (xlock_a0 XL_STOPFILE: no further step). SOAK_SSH_LOST is shown but not a stop (re-arm the sampler).
STOPF=${SOAK_STOPF:-}
TO=$(( $(date -u -d "$(date -u +%F) $UNTIL" +%s) - $(date -u +%s) + 180 )); [ $TO -gt 60 ] || TO=60
for h in ${SOAK_HOSTS:-node-b0 node-b1}; do
  # main 05:15Z: auto-reconnect on ssh loss (the 05:12:22 node-b1 loss ended the old sampler): retry every 10 s until UNTIL
  ( END=$(( $(date -u +%s) + TO )); while :; do
      left=$(( END - $(date -u +%s) )); [ $left -gt 30 ] || break
      timeout $left ssh $SSHO "${SSH_USER}@node-$h" "$R" 2>&1 && break
      r=$?; echo "SOAK_SSH_LOST $h $(date -u +%T) rc=$r (reconnect in 10 s)"; sleep 10
    done ) &
done | tee -a "$LOG" | while IFS= read -r l; do
  case $l in *LANEDROP*|*" STATE "*) [ -n "$STOPF" ] && echo "$l" >> "$STOPF" ;; esac
  case $l in *SOAK_START*|*LANEDROP*|*ACANEW*|*ACALINE*|*STATE*|*SOAK_END*|*SOAK_SSH_LOST*|*denied*|*refused*|*reset*) echo "$l" ;; esac
done
wait
