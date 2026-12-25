#!/bin/bash
# get_traces_s5w.sh <hold>: BP's prof ran in s5w (phase add), chain9's get_traces copies only s5ec. After the hold's END line:
# both nodes' s5w trace dirs -> traces/<hold>/{decode,prefill}/n0|n1, plus the py-spy dumps of the s5ec stop (xlock run dir).
set -u
K=${WS}/tp4mono/campaign/lanes/TP8S/kit/b11; HID=$1; LOG=${2:-$K/s5base_BP1_0634.log}
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
for i in $(seq 1 240); do grep -q "END run $HID" "$LOG" 2>/dev/null && break; sleep 15; done
grep -q "END run $HID" "$LOG" || { echo "[gts] no END line for $HID in 60 min"; exit 1; }
echo "[gts $(date -u +%T)] $(grep "END run $HID" "$LOG" | cut -c1-200)"
dst=$K/traces/$HID
for n in 0 1; do
  h=$H11; [ $n = 1 ] && h=$H12
  for pm in decode prefill; do
    mkdir -p "$dst/$pm/n$n"
    timeout 1200 scp $SSHO -q "$h:tp4mono/tp8s/b11/kf/logs/serve/${HID}_s5w/traces/prof_${pm}_isl*/*" "$dst/$pm/n$n/" 2>&1 | tail -2 | sed "s/^/  [traces $pm n$n] /"
  done
  mkdir -p "$dst/pyspy"; timeout 120 scp $SSHO -q "$h:tp4mono/xn1/run_$HID/pyspy_s5ec_n$n.txt" "$dst/pyspy/" 2>&1 | tail -1
done
for pm in decode prefill; do
  echo "TRACES(s5w) $HID $pm: n0 $(ls "$dst/$pm/n0" 2>/dev/null | grep -c 'trace.json.gz') files $(du -sh "$dst/$pm/n0" | cut -f1), n1 $(ls "$dst/$pm/n1" 2>/dev/null | grep -c 'trace.json.gz') files $(du -sh "$dst/$pm/n1" | cut -f1) -> $dst/$pm"
  ls "$dst/$pm/n0" "$dst/$pm/n1" 2>/dev/null | grep 'trace.json.gz' | head -3
done
echo "PYSPY files: $(ls "$dst/pyspy" 2>/dev/null | tr '\n' ' ') ($(cat "$dst"/pyspy/*.txt 2>/dev/null | wc -l) lines)"
