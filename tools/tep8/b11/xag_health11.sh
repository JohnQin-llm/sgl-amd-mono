#!/bin/bash
# xag_health11.sh (T3CH 12-24 23:5xZ, Train-3) = xag_health.sh 2978aa08e550 for node-b0 + node-b1 (HEALTH_HOSTS) with ONE policy change
# (main 12-24, 11/12 lane rule: a UALink lane drop is not a fault unless new fault lines appear): a GPU-event line counts as
# HEALTH_FAULT (rc 1) only if it matches FPAT (page / VM / retry / protection fault, GPU reset, ring timeout, MES fail / timeout /
# hang, uncorrectable, Hardware Error with UC=1 / PCC=1, SMU no response); any other PAT line (e.g. UALink / xgmi lane messages) is
# HEALTH_EV (info, rc 0). SMU not answering stays rc 1. Original header below.
# xag_health.sh <label> <since UTC "YYYY-mm-dd HH:MM:SS"> (TP8S2 12-24, DRH H1 xag; main: read-only health check before and after
# XFAB's first-ever pod cross-node probe): READ-ONLY, one ssh per node (node-a0, node-a1), never signals anything. Per node:
# amd-smi metric (gfx %, VRAM MB per GPU), amd-smi process (GPU processes), SMU alive (amd-smi answers for 4 GPUs), and the kernel
# log since <since>: GPU events = amdgpu / kfd / drm lines with reset | page fault | VM fault | retry fault | protection fault |
# ring .* timeout | MES (timeout|fail|hang|error) | hang | SMU (No response|fail|timeout) | uncorrect | Hardware Error with UC=1/PCC=1
# (sudo -n dmesg -T; journalctl -k as a second source). Prints HEALTH lines; rc 0 = clean on both nodes, rc 1 = any GPU event,
# SMU not answering, or a GPU process on our GPUs while we hold none (pre: report; the caller decides), rc 2 = ssh failed.
set -u
LAB=${1:?label}; SINCE=${2:?since}
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
R='set +e; S="'"$SINCE"'"; h=$(hostname -s | sed "s/.*-//")
m=$(timeout 40 amd-smi metric -m -u --json 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); d=d.get(\"gpu_data\",d) if isinstance(d,dict) else d
out=[]
for g in d:
    u=g.get(\"usage\",{}).get(\"gfx_activity\",{}); u=u.get(\"value\") if isinstance(u,dict) else u
    v=g.get(\"mem_usage\",{}).get(\"used_vram\",{}).get(\"value\")
    out.append(\"gpu%s:gfx%s/vram%sMB\"%(g.get(\"gpu\"),u,v))
print(len(d), \" \".join(out))" 2>/dev/null)
n=${m%% *}; echo "HEALTH $h amd-smi metric gpus=${n:-0} ${m#* }"
[ "${n:-0}" = 4 ] && echo "HEALTH $h SMU alive (4 GPUs answer)" || echo "HEALTH_BAD $h SMU/amd-smi: ${n:-0} GPUs answered"
p=$(timeout 40 amd-smi process --json 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); d=d if isinstance(d,list) else d.get(\"gpu_data\",[d])
r=[]
for g in d:
    for pr in (g.get(\"process_list\") or []):
        pi=pr.get(\"process_info\",pr) if isinstance(pr,dict) else {}
        if isinstance(pi,dict) and pi.get(\"pid\"): r.append(\"gpu%s:pid%s:%s\"%(g.get(\"gpu\"),pi.get(\"pid\"),pi.get(\"name\")))
print(\" \".join(r))" 2>/dev/null)
echo "HEALTH $h GPU processes: ${p:-none}"
[ -n "$p" ] && echo "HEALTH_PROC $h GPU processes present: $p"
PAT="(amdgpu|kfd|drm|\[drm\]|SMU|smu|MES|mes|ring|gfx_|sdma|vcn|jpeg|xgmi|UALink|ualink).*(reset|page fault|VM fault|vm fault|retry fault|protection fault|ring .*timeout|timed out|timeout|hang|No response|uncorrect|failed to|GPU fault|fatal)|uncorrectable|Hardware Error.*(UC=1|PCC=1)"
since_ep=$(date -u -d "$S" +%s)
dm=$(sudo -n dmesg -T 2>/dev/null) && src=dmesg || { dm=""; src="no-sudo-dmesg"; }
ev=$(printf "%s\n" "$dm" | python3 -c "
import re,sys,datetime as dt,os
since=int(sys.argv[1]); pat=re.compile(sys.argv[2])
boot=dt.datetime.now(dt.timezone.utc).timestamp()-float(open(\"/proc/uptime\").read().split()[0])
n=0
for l in sys.stdin:
    m=re.match(r\"^\[(\w{3} \w{3} +\d+ \d\d:\d\d:\d\d \d{4})\] (.*)$\", l.rstrip())
    if not m: continue
    try: t=dt.datetime.strptime(m.group(1), \"%a %b %d %H:%M:%S %Y\").timestamp()
    except ValueError: continue
    if t < since - 5: continue
    if pat.search(m.group(2)) and \"systemd\" not in m.group(2):
        n+=1
        if n<=8: print(\"EV \"+l.rstrip()[:220])
print(\"N %d\"%n)" "$since_ep" "$PAT" 2>/dev/null)
ne=$(printf "%s\n" "$ev" | sed -n "s/^N //p")
jk=$(journalctl -k --since "$S UTC" --no-pager 2>/dev/null || sudo -n journalctl -k --since "$S UTC" --no-pager 2>/dev/null)
nj=$(printf "%s\n" "$jk" | grep -E "$PAT" | grep -vc systemd)
echo "HEALTH $h kernel log since $S UTC: $src GPU-event lines ${ne:-?}, journal -k GPU-event lines ${nj:-?}"
printf "%s\n" "$ev" | grep "^EV " | sed "s/^EV /HEALTH_EV $h dmesg /"
printf "%s\n" "$jk" | grep -E "$PAT" | grep -v systemd | head -8 | sed "s/^/HEALTH_EV $h journal /" | cut -c1-260
FPAT="page fault|VM fault|vm fault|retry fault|protection fault|GPU reset|gpu reset|ring .*timeout|MES .*(fail|timeout|hang)|uncorrect|Hardware Error.*(UC=1|PCC=1)|SMU.*No response|GPU fault"
nf=$( { printf "%s\n" "$ev" | grep "^EV "; printf "%s\n" "$jk" | grep -E "$PAT" | grep -v systemd; } | grep -cE "$FPAT")
[ "${nf:-0}" = 0 ] || { echo "HEALTH_BAD $h FAULT-class kernel lines since $S UTC: $nf"; { printf "%s\n" "$ev" | grep "^EV "; printf "%s\n" "$jk" | grep -E "$PAT"; } | grep -E "$FPAT" | head -4 | cut -c1-220 | sed "s/^/HEALTH_FAULT $h /"; }
{ [ "${ne:-0}" = 0 ] || [ "$src" != dmesg ]; } && [ "${nj:-0}" = 0 ] || echo "HEALTH_EVINFO $h GPU-event kernel lines since $S UTC (dmesg ${ne:-?}, journal ${nj:-?}; fault-class $nf)"
echo "HEALTH $h end"'
rc=0; out=""
for h in ${HEALTH_HOSTS:-node-b0 node-b1}; do
  o=$(timeout 150 ssh $SSHO "${SSH_USER}@node-$h" "$R" 2>&1) || { echo "HEALTH_SSH_FAIL $h ($LAB)"; rc=2; }
  echo "$o" | sed "s/^/[$LAB] /"; out="$out$o"$'\n'
done
echo "$out" | grep -q "^HEALTH_BAD" && [ $rc = 0 ] && rc=1
echo "[$LAB] XAGHEALTH11 $([ $rc = 0 ] && echo CLEAN || echo "NOT CLEAN rc=$rc") since $SINCE UTC ($(echo "$out" | grep -c '^HEALTH_PROC') node(s) with GPU processes: info)"
exit $rc
