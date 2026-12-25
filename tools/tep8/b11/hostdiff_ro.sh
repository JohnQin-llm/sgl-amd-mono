#!/bin/bash
# hostdiff_ro.sh (run on a pod host via `ssh h bash -s`): READ-ONLY. No GPU, no writes, no sudo except `sudo -n dmesg`
# (read-only, as soak11.sh). main 09:0xZ: amdgpu params + uname, XNACK recipe of the served build, served-cache md5s,
# plus the 09:05:56Z LANEDROP context (our containers / KFD processes now, kernel log 09:03-09:12).
set -u
R=$HOME/tp4mono/tp8s/b11/kf
h=$(hostname -s)
echo "HOST $h $(date -u +%T)"
echo "UNAME $(uname -r)"
for p in noretry mes sched_policy mcbp cwsr_enable; do echo "PARAM $p=$(cat /sys/module/amdgpu/parameters/$p 2>&1)"; done
for p in mes_kiq lockup_timeout ras_enable vm_fragment_size hws_max_conc_proc; do
  v=$(cat /sys/module/amdgpu/parameters/$p 2>/dev/null) && echo "PARAMX $p=$v"; done
echo "MODVER version=$(cat /sys/module/amdgpu/version 2>/dev/null || echo -) srcversion=$(cat /sys/module/amdgpu/srcversion 2>/dev/null || echo -)"
for d in 0001 0002 0003 0004; do p=/sys/bus/pci/devices/$d:01:00.0
  echo "FW $d mec=$(cat $p/fw_version/mec_fw_version 2>/dev/null) mes=$(cat $p/fw_version/mes_fw_version 2>/dev/null) mes_kiq=$(cat $p/fw_version/mes_kiq_fw_version 2>/dev/null) rlc=$(cat $p/fw_version/rlc_fw_version 2>/dev/null) sos=$(cat $p/fw_version/sos_fw_version 2>/dev/null) vbios=$(cat $p/vbios_version 2>/dev/null)"; done
# (2) XNACK recipe the served build reads (sgl_amd_mono/common/arch.py + gfx1250 runner log line)
for s in tp8s_s5base_BP1_1224_063445 tp8s_s5train1_T11_1224_071341; do
  for f in $R/logs/serve/${s}_*/server_n[01].log; do [ -f "$f" ] || continue
    echo "XNACKLOG ${f#$R/logs/serve/} $(grep -am1 -oE 'XNACK codegen [^,]*\), [^ ]+ = [^ ]+' "$f" || echo 'no XNACK line')"; done; done
# (3) served FlyDSL cache snapshots recorded at serve time (session cache_n<NR>.md5) and the run cache dirs now
for f in $R/logs/serve/tp8s_s5base_BP1_1224_063445_*/cache_n[01].md5 $R/logs/serve/tp8s_s5train1_T11_1224_071341_*/cache_n[01].md5; do
  [ -f "$f" ] || continue; echo "SESSMD5 ${f#$R/logs/serve/} n=$(wc -l < "$f") d=$(md5sum < "$f" | cut -c1-16)"
  sed "s|^|SMD5 ${f#$R/logs/serve/} |" "$f"; done
for c in srv8base_B_tep8_rel1_6a64099 srv8train1_B_tep8_rel1_6a64099 srv8base_tep8_bef2a79c6035_mn1; do
  [ -d "$R/cache/$c" ] || { echo "CACHEDIR $c missing"; continue; }
  l=$(cd "$R/cache/$c" && find . -type f ! -name '*.lock' -print0 | LC_ALL=C sort -z | xargs -0 -r md5sum)
  echo "CACHEDIR $c n=$(printf '%s\n' "$l" | grep -c .) d=$(printf '%s\n' "$l" | md5sum | cut -c1-16)"
  printf '%s\n' "$l" | sed "s|^|CMD5 $c |"; done
# LANEDROP 09:05:56Z context
echo "NOW $(date -u +%T)"
docker ps -a --filter name=yyq_ --format '{{.Names}}|{{.Status}}' | while IFS='|' read -r n st; do
  echo "CTR $n | $st | started $(docker inspect -f '{{.State.StartedAt}}' "$n" 2>/dev/null | cut -c1-19) | procs: $(docker top "$n" -eo comm 2>/dev/null | tail -n +2 | sort | uniq -c | tr -s ' ' | tr '\n' ',')"; done
for p in /sys/class/kfd/kfd/proc/*; do [ -d "$p" ] || continue; pid=${p##*/}
  echo "KFD $pid $(ps -o user=,comm=,lstart= -p "$pid" 2>/dev/null || echo gone)"; done
sudo -n dmesg -T 2>/dev/null | grep -aE "Dec 24 09:(0[3-9]|1[0-2])" | grep -aE "Hardware Error|STATUS=|SYND=|IPID=|ualink|UALink|lane|link down|link up|fatal|reset" | sed 's/^/DMESG /' | head -160
echo "END $h $(date -u +%T)"
