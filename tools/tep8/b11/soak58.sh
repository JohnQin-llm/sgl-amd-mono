#!/bin/bash
# soak58.sh <until HH:MM:SS UTC> [cadence s] (Q3 fork for TP8S 12-24 15:1xZ = soak11.sh for the node-a0/08 pair): READ-ONLY UALink
# lane + ACA soak on node-a0 and node-a1. Every <cadence> s per node: station_lane_en_bitmap + accel_state of the 4 GPU domains
# 0001..0004, count of "Hardware Error" kernel-log lines (sudo -n dmesg, read-only; new ones printed as ACALINE lines).
# Changes vs soak11.sh: hosts node-a0 node-a1 (SOAK_HOSTS overrides), log soak58_<ts>.log, UNTIL may be after midnight (02:20:00
# = the coming 02:20Z), refuses outside the 05/08 window 14:30-02:30Z, and a node without sudo -n dmesg prints NODMESG once
# (so a silent CE feed is visible, never read as "no CE").
# Full log -> b11/soak58_<ts>.log; stdout = only LANEDROP / ACANEW / ACALINE / STATE / NODMESG / ssh-loss lines and SOAK_END.
# SOAK_STOPF=<file>: every LANEDROP / accel STATE line is appended to it (xlock_a0 XL_STOPFILE: no further step).
# No GPU, no container, no fabric traffic.
set -u
D=$(cd "$(dirname "$0")" && pwd)
UNTIL=${1:?until HH:MM:SS UTC}; CAD=${2:-10}
m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))
[ $m -ge 870 ] || [ $m -lt 150 ] || { echo "refusing: $(date -u +%T) is outside the 05/08 window 14:30-02:30Z"; exit 6; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none -o ServerAliveInterval=15"
LOG=${SOAK_LOG:-$D/soak58_$(date -u +%m%d_%H%M%S).log}
endat() { local e; e=$(date -u -d "$(date -u +%F) $1" +%s); [ $e -gt $(date -u +%s) ] || e=$((e + 86400)); echo $e; }
END0=$(endat "$UNTIL")
R='end='"$END0"'; base=$(sudo -n dmesg 2>/dev/null | grep -c "Hardware Error"); sudo -n dmesg > /dev/null 2>&1 || echo "NODMESG pod-$(hostname -s | sed "s/.*-//") $(date -u +%T): sudo -n dmesg fails: no CE feed from this node"
n=0; drops=0; acas=0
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
STOPF=${SOAK_STOPF:-}
TO=$(( END0 - $(date -u +%s) + 180 )); [ $TO -gt 60 ] || TO=60
for h in ${SOAK_HOSTS:-node-a0 node-a1}; do
  ( END=$(( $(date -u +%s) + TO )); while :; do
      left=$(( END - $(date -u +%s) )); [ $left -gt 30 ] || break
      timeout $left ssh $SSHO "${SSH_USER}@node-$h" "$R" 2>&1 && break
      r=$?; echo "SOAK_SSH_LOST $h $(date -u +%T) rc=$r (reconnect in 10 s)"; sleep 10
    done ) &
done | tee -a "$LOG" | while IFS= read -r l; do
  case $l in *LANEDROP*|*" STATE "*) [ -n "$STOPF" ] && echo "$l" >> "$STOPF" ;; esac
  case $l in *SOAK_START*|*LANEDROP*|*ACANEW*|*ACALINE*|*STATE*|*SOAK_END*|*SOAK_SSH_LOST*|*NODMESG*|*denied*|*refused*|*reset*) echo "$l" ;; esac
done
wait
