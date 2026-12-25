#!/bin/bash
# survey58.sh (from survey11.sh, TP8S 12-24 14:5xZ): READ-ONLY first touch of node-a0/08 at the 14:30Z window open (main 14:56Z) (user ~00:25Z via main: "02:30Z 后在 node-b0/12 上跨机").
# READ-ONLY, one ssh per node: refuses before 02:30:00Z (local date -u AND the node's date -u). Reports per node: clock,
# uptime/boot, images (sgl-dev 12-21 / mi45x 12-15), every container (co-tenants), gpulock status, per-GPU VRAM + gfx busy,
# non-root processes holding /dev/kfd (names only via ps; no sudo), disk, our dirs (tp8s/kf/h3/xn1 kit) and the shared forge
# root's presence only (never listed or touched). Main's rule: any other user's process on our GPUs -> no cross-node until
# main clears it. Output: stdout + b11/survey_<UTC>.out.
set -u
D=$(cd "$(dirname "$0")" && pwd)
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); [ $m -ge 870 ] || [ $m -lt 150 ] || { echo "refusing: $(date -u +%T) is outside the node-a0/08 window 14:30-02:30Z"; exit 6; }
OUT=$D/survey58_$(date -u +%m%d_%H%M%S).out
R='set +e; m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); [ $m -ge 870 ] || [ $m -lt 150 ] || { echo "NODE CLOCK $(date -u +%T) outside window: stop"; exit 6; }
echo "== $(hostname) $(date -u +%FT%TZ) up $(uptime -p) boot $(uptime -s)"
echo "== images"; docker images --format "{{.Repository}}:{{.Tag}} {{.ID}} {{.CreatedSince}}" 2>&1 | grep -E "sgl|sglang|rocm" | head -12
echo "== containers (all users)"; docker ps --format "{{.Names}} | {{.Image}} | {{.Status}} | {{.RunningFor}}" 2>&1 | head -40
echo "== ssh-disconnect / foreign launchers (read-only)"; ps -eo pid,user,lstart,args 2>/dev/null | grep -E "disconnect-non|user-x|resume|matrix_worker|atom|sglang.launch_server|vllm" | grep -v grep | cut -c1-220 | head -20
echo "== gpulock"; GPULOCK_UPDATE=off timeout 30 python3 ${HOME}/yyq_pod/tools/gpulock/gpulock status --json 2>&1 | head -c 3000; echo
echo "== gpus (used MB, gfx %)"; timeout 40 amd-smi metric -m -u --json 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); d=d.get(\"gpu_data\",d) if isinstance(d,dict) else d
for g in d:
    m=g.get(\"mem_usage\",{}); u=g.get(\"usage\",{})
    vr=m.get(\"used_vram\",{}).get(\"value\"); ga=u.get(\"gfx_activity\",{}); ga=ga.get(\"value\") if isinstance(ga,dict) else ga
    print(\"gpu%s used_vram=%sMB gfx=%s\"%(g.get(\"gpu\"),vr,ga))" 2>&1 | head -12
echo "== GPU processes (amd-smi process; owner via ps)"; timeout 40 amd-smi process --json 2>/dev/null | python3 -c "
import json,sys,subprocess
d=json.load(sys.stdin); d=d if isinstance(d,list) else d.get(\"gpu_data\",[d])
for g in d:
    for pr in (g.get(\"process_list\") or []):
        pi=pr.get(\"process_info\",pr) if isinstance(pr,dict) else {}
        pid=pi.get(\"pid\"); nm=pi.get(\"name\"); mem=pi.get(\"mem_usage\",pi.get(\"memory_usage\",{}))
        own=subprocess.run([\"ps\",\"-o\",\"user=,etime=\",\"-p\",str(pid)],capture_output=True,text=True).stdout.strip() if pid else \"\"
        print(\"gpu%s pid=%s name=%s owner/etime=%s mem=%s\"%(g.get(\"gpu\"),pid,nm,own,json.dumps(mem)[:120]))" 2>&1 | head -40
echo "== non-system users with processes"; ps -eo user= | sort | uniq -c | sort -rn | grep -vE " (root|systemd|messagebus|syslog|_chrony|chrony|daemon|nobody|polkitd|dbus|rpc|sshd|avahi|colord|rtkit|ntp|statd|lp|postfix|munge|slurm)$" | head -12
echo "== disk"; df -h / ~ 2>&1 | tail -2
echo "== ours"; for p in ~/tp4mono/tp8s ~/tp4mono/tp8s/kf ~/tp4mono/tp8s/h3 ~/tp4mono/xn1/kit; do [ -e $p ] && echo "present $p" || echo "absent  $p"; done
[ -d ~/tp4mono/forge ] && echo "shared forge root present (not touched)"
echo "== kernel log (last 10 amdgpu lines, read-only)"; sudo -n dmesg -T 2>/dev/null | grep -iE "amdgpu|xgmi|ras|aca" | tail -10 || echo "(no sudo -n dmesg)"
echo "== end"'
for h in node-a0 node-a1; do
  echo "######## $h"; timeout 150 ssh $SSHO "${SSH_USER}@node-$h" "$R" 2>&1
done | tee "$OUT"
echo "survey -> $OUT"
