#!/bin/bash
# stage_xf.sh [--dry-print]: lane TP8S XFAB own-fabric probe hold on node-b0 + node-b1 (Q5, XFAB GO 08:2xZ; main 08:3xZ: <= 20 min,
# then XFAB parks). Copy of stage_b11.sh 26f7f9bed929 (same xlock_a0 hold: all 8 GPUs, one sgl-dev 12-21 container a node,
# FlyDSL 0.5.0 /k/pylib, binds /w/t8 = b11/h3, /k = b11/kf direct, /x = b11/xn1kit ro; pre-go S0 clean-GPU gate; S1 precheck
# before + after every step; 5-min ACA FLAT gate; b11_expect; staged-file parity) with its own step catalog:
#   x8    4+4 uncached (mono np8 type), STOP=0: check + graph + skew + decode-size sweep 4 KB..4 MB with RCCL rows + fp64 judge
#   x2p   1+1 (GPU0 each node, --ns 1), pinned fabric allocation, check only (safety step: never imported on these nodes)
#   x8tp  4+4 pinned: check + the same sweep with RCCL rows (TP8X's pinned / uncached hop A/B)
#   x8dl  4+4 forced 0.5 s deadline (rank 0 skips a call; the others flag within ~2.5 s)
# Each step = /k/xfab/xfstep.sh <step> = one run of XFAB's run_xfab_xnode.sh 24aed6592504 (tree /k/trees/XFAB/ownfab_f5a11ad,
# tgz 7abcff008aad + that script) with XF_CACHE = /xrun/xfab_cache_n<NR> seeded from the pod canon build (xfcc.sh). Stop at
# the first failure (xlock aborts the chain). XF_STUCK / HANG: nothing killed (xlock watchdog only reports) -> main.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=${IMG:-rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221}
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='XF_STUCK|XF_FAIL|RESULT .* FAIL|RCCL_XNODE_(NET|OTHER)|HANG|Traceback|Memory access fault|page fault|illegal instruction|HSA_STATUS_ERROR|core dumped|Segmentation|Aborted|\] exit [1-9]|refusi|unknown step'
XS="bash /k/xfab/xfstep.sh"
names=(x8 x2p x8tp x8dl)
touts=(420 360 420 360)   # run_xfab_xnode.sh: 290 s run timeout (probe watchdog 280 s) + seed copy + RCCL channel scan
nss=(4 1 4 4)
cmds=("$XS x8" "$XS x2p" "$XS x8tp" "$XS x8dl")
B11_STEPS=${XF_STEPS:-x8 x2p x8tp x8dl}
n2=(); t2=(); c2=(); s2=(); for i in "${!names[@]}"; do case " $B11_STEPS " in *" ${names[$i]} "*) n2+=("${names[$i]}"); t2+=("${touts[$i]}"); c2+=("${cmds[$i]}"); s2+=("${nss[$i]}");; esac; done
names=("${n2[@]}"); touts=("${t2[@]}"); cmds=("${c2[@]}"); nss=("${s2[@]}")
[ ${#names[@]} -ge 1 ] || { echo "refusing: XF_STEPS selects nothing"; exit 5; }
fails=(); for i in "${!cmds[@]}"; do fails+=("$(b64 "$FAIL")"); done
E1405=$(date -u -d "$(date -u +%F) 14:05:00" +%s)
DL=""; for i in "${!names[@]}"; do DL="$DL ${names[$i]}=$((E1405 - touts[$i] - 120))"; done
R='~/tp4mono/tp8s/b11'
BINDS=("$R/h3:/w/t8" "$R/h3/mono:/w/t8/mono:ro" "$R/h3/work:/w/t8/work:ro" "$R/kf:/k" "$R/xn1kit:/x:ro")
# pre-go (host side, once all 8 GPUs are held, before step 1): disk, kit, ZERO foreign GPU activity / processes (main 01:5xZ (1))
PG='fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); fh=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9); [ "$fr" -ge 20 ] && [ "$fh" -ge 20 ] && [ -d ~/tp4mono/tp8s/b11/kf/pylib/flydsl ] && [ -x ~/tp4mono/tp8s/b11/kf/work/cgwrap_canon/bin/mlir-opt ] && [ -x ~/tp4mono/tp8s/b11/xn1kit/bin/resid_probe ] && [ -s ~/tp4mono/tp8s/b11/h3/mono/.rev ] && python3 -c "
import json,subprocess,sys,time
def j(a):
    o=subprocess.run([\"timeout\",\"40\",\"amd-smi\"]+a+[\"--json\"],capture_output=True,text=True).stdout
    d=json.loads(o); return d.get(\"gpu_data\",d) if isinstance(d,dict) else d
bad=[]; gfx={}; vr={}
for s in range(5):
    for g in j([\"metric\",\"-u\",\"-m\"]):
        u=g.get(\"usage\",{}).get(\"gfx_activity\",0); u=u.get(\"value\",0) if isinstance(u,dict) else u
        m=g.get(\"mem_usage\",{}).get(\"used_vram\",{}).get(\"value\",0)
        k=g.get(\"gpu\"); gfx[k]=max(gfx.get(k,0),float(u or 0)); vr[k]=max(vr.get(k,0),float(m or 0))
    time.sleep(2)
pr=[]
for g in j([\"process\"]):
    for p in (g.get(\"process_list\") or []):
        pi=p.get(\"process_info\",p) if isinstance(p,dict) else {}
        if isinstance(pi,dict) and pi.get(\"pid\"): pr.append((g.get(\"gpu\"),pi.get(\"pid\"),pi.get(\"name\")))
print(\"pre-go S0 gpus=%d max gfx%% %s max used MB %s foreign procs %s\"%(len(gfx),gfx,vr,pr))
ok=len(gfx)==4 and max(gfx.values())==0 and max(vr.values())<=4096 and not pr
print(\"pre-go S0 \"+(\"CLEAN\" if ok else \"NOT CLEAN\")); sys.exit(0 if ok else 1)"'
cap=$(( E1405 + 1200 - $(date +%s) )); [ $cap -gt 900 ] || { echo "refusing: less than 15 min to 14:25Z"; exit 6; }
[ "${B11_CAP:-0}" -gt 0 ] 2>/dev/null && [ "$B11_CAP" -lt $cap ] && cap=$B11_CAP
# staged-file parity (main 01:4xZ): both nodes == each other == the local bundle for every kit dir the steps read
PAR=("tp4mono/tp8s/b11/kf/xfab/=$B/forge/xfab/" "tp4mono/tp8s/b11/kf/trees/XFAB/ownfab_f5a11ad/=$B/forge/trees/XFAB/ownfab_f5a11ad/"
     "tp4mono/tp8s/b11/kf/tp8k/s4v2/cache_digest.sh=$B/forge/tp8k/s4v2/cache_digest.sh" "tp4mono/tp8s/b11/h3/work/keys_tep8.sh=$B/tp8s/h3/work/keys_tep8.sh"
     "tp4mono/tp8s/b11/b11_expect=$D/b11_expect")
if [ "${1:-}" = --dry-print ]; then
  echo "== image $IMG steps: ${names[*]} deadlines (UTC):$(for x in $DL; do printf ' %s=%s' "${x%%=*}" "$(date -u -d @"${x#*=}" +%H:%M:%S)"; done)"
  printf '== bind %s\n' "${BINDS[@]}"; echo "== pre-go: $PG"
  for i in "${!names[@]}"; do echo "== ${names[$i]} T=${touts[$i]} ns=${nss[$i]}"; echo "   ${cmds[$i]}"; done; echo "== failon: $FAIL"
  printf '== parity %s\n' "${PAR[@]}"; exit 0
fi
bash "$A/parity.sh" node-b0,node-b1 "${PAR[@]}" || { echo "STAGE_XF EXIT rc=7 (parity refused) $(date -u +%T)"; exit 7; }
args=(--node node-b0:0-3 --node node-b1:0-3 --image "$IMG" ${B11_CUTOFF:+--env A0_CUTOFF_EPOCH=$B11_CUTOFF}
      --label "yyq tp8s XFAB own-fabric probe node-b0+node-b1 (Q5: x8 x2p x8tp x8dl), gated, <=7 min a step"
      --id tp8s_xf${B11_TAG:+_$B11_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 29870 --hold-cap "$cap"
      --names "$(IFS=,; echo "${names[*]}")" --ns "$(IFS=,; echo "${nss[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --pre-go "$(b64 "$PG")")
for b in "${BINDS[@]}"; do args+=(--bind "$b"); done
for c in "${cmds[@]}"; do args+=(--step "$c"); done
[ "${B11_PREONLY:-0}" = 1 ] && args+=(--precheck-only)
echo "[stage_xf $(date -u +%T)] xlock_a0 ${#cmds[@]} steps: ${names[*]} hold-cap ${cap}s"
XN1_PROC_ALLOW="" XN1_GATE="node-b0:0001 node-b0:0002 node-b0:0003 node-b0:0004 node-b1:0001 node-b1:0002 node-b1:0003 node-b1:0004" XN1_GATE_RELEASE=1 \
  XN1_STEP_DEADLINES="${DL# }" XN1_CACHE_EXPECT='~/tp4mono/tp8s/b11/b11_expect' exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
