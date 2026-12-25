#!/bin/bash
# admin-key fix (main 07:1xZ) for Train-1's s5ec: install the staged session + prof_client (temp+mv) right AFTER T1's first go
# (lmhb; stage_s5b's parity already passed with the old files) and push them before s5ec starts. No AgentX window is open then.
set -u
K=${WS}/tp4mono/campaign/lanes/TP8S/kit/b11; S=$K/bundle/x/forge/work/s5
for i in $(seq 1 240); do
  sl=$(grep -oE "\-> s5train1_[A-Za-z0-9_]+\.log" $K/s5loop_t1B.out 2>/dev/null | tail -1 | cut -c4-)
  [ -n "$sl" ] && grep -q "go step 1 (lmhb" "$K/$sl" 2>/dev/null && break
  [ -n "$sl" ] && grep -qE "END run|refusing|rc=7" "$K/$sl" 2>/dev/null && { echo "[pw3 $(date -u +%T)] T1 ended/refused before go: not installing"; exit 1; }
  sleep 5
done
grep -q "go step 1 (lmhb" "$K/${sl:-none}" 2>/dev/null || { echo "[pw3 $(date -u +%T)] no T1 lmhb go in 20 min: not installing"; exit 1; }
echo "[pw3 $(date -u +%T)] T1 go seen in $sl: $(grep -m1 -oE 'go step 1 \(lmhb[^:]*' "$K/$sl")"
cp $K/.sess_v5_staged.sh $S/.tep8_s5_session.sh.tmp && chmod --reference=$S/tep8_s5_session.sh $S/.tep8_s5_session.sh.tmp && mv $S/.tep8_s5_session.sh.tmp $S/tep8_s5_session.sh
cp $K/.prof_v5_staged.py $S/.prof_client.py.tmp && mv $S/.prof_client.py.tmp $S/prof_client.py
echo "[pw3 $(date -u +%T)] installed session $(md5sum < $S/tep8_s5_session.sh | cut -c1-12) prof_client $(md5sum < $S/prof_client.py | cut -c1-12)"
cd $K && timeout 600 bash push11.sh forge/work/s5/tep8_s5_session.sh forge/work/s5/prof_client.py 2>&1 | tail -4
grep -E "go step 2|step 1 \(lmhb\) done" "$K/$sl" | head -2
