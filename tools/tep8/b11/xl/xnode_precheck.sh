#!/bin/bash
# xn1/xnode_precheck.sh: S1 of analysis/tp8_plan.md §4 (lane XN1, window 1). READ-ONLY health check of THIS node.
# Opens no GPU (no HIP/torch): sysfs, `sudo -n dmesg` (the only sudo used), amd-smi {fabric,metric,process,xgmi,static}
# queries, gpulock status, docker image inspect. Writes only a small snapshot dir under ~/tp4mono/xn1/s1/ (never
# deletes anything). Parsers: xn1_s1.py next to this file. Exit 0 = every check holds ("S1 OK"); 1 = a miss.
#
#   V  ualink sysfs: EXP_N accels, all active, vpod EXP_VPOD/EXP_VSIZE, ppod EXP_PPOD*, lanes all f (or EXP_LANES),
#      accel ids == EXP_ACCELS; every ualink sysfs file copied into the snapshot (for the diff)
#   i  amd-smi fabric -t: every local GPU ACCEL_STATE ACTIVE and LOCAL_ACTIVE_ACCELERATORS contains EXP_PAIR_ACCELS
#      (the peer node's 4 accels too); the full active list (incl. foreign trays) is recorded
#   ii kernel log since boot: no IMPORT:|NPA-|XA import|LSDMA|SMU: No response|Uncorrect|MES|reset|ring .*timeout|
#      page fault|integrity fail. "reset"-only lines before the first amdgpu line of this boot are listed as boot-time.
#      With PREV (an earlier snapshot dir): any NEW pattern line since PREV = miss (the stage delta rule).
#   iii corrected ACA / MCE lines per PCI domain (GPU) + CPU: last 30 min in 5-min buckets; since PREV.
#      FLAT_GPUS="0004" (domains) -> FLAT (0 lines in 30 min) / NOT_FLAT
#   iv amd-smi metric answers on every local GPU (power + temperature numeric = SMU alive)
#   v  amdgpu noretry == 1; no HSA_XNACK / CU-mask env (HSA_CU_MASK ROC_GLOBAL_CU_MASK HIP_CU_MASK) in this shell or
#      in IMAGE's Config.Env
#   vi uptime > 1 h; LOCKMODE info (report only) | free (no holder/waiter on GPUS, no GPU process) | held (we hold:
#      no GPU process between steps)
#   F  fabric/link counters (amd-smi fabric --telemetry, xgmi, metric -e, static -r, fabric -t, ualink sysfs); with
#      PREV: any error-like counter that rose, any state/status that changed -> miss
#   C  CACHE_EXPECT ("<path> <sha256>" lines) digests match on this node
set -u
R=$(cd "$(dirname "$0")" && pwd)
H=$(hostname -s); TS=$(date -u +%m%d_%H%M%S)
: "${EXP_VPOD:?}" "${EXP_VSIZE:?}" "${EXP_PPOD:?}" "${EXP_ACCELS:?}"
EXP_N=${EXP_N:-4}; EXP_PAIR_ACCELS=${EXP_PAIR_ACCELS:-"40 41 42 43 44 45 46 47"}; LOCKMODE=${LOCKMODE:-info}; GPUS=${GPUS:-"0 1 2 3"}
SNAP=$HOME/tp4mono/xn1/s1/${TS}_${TAG:-s1}; mkdir -p "$SNAP" || { echo "S1 MISS $H cannot create $SNAP"; exit 1; }
SMI=$(command -v amd-smi || echo /usr/local/bin/amd-smi)
GL=$HOME/yyq_pod/tools/gpulock/gpulock
PY="python3 $R/xn1_s1.py"
# XN1_LEAN=1 (DEFAULT, TP8S 15:4xZ; user "健康检查过于严格了" via main): fatal only = gpulock / foreign GPU processes (vi),
# NEW GPU-event kernel lines since the previous snapshot (ii-delta via NEWGPU: reset / page+VM fault / MES+ring timeout / hang /
# uncorrect), UE in ACA (iii-ue: UC=1 / PCC=1 / uncorrect), SMU alive (iv) and noretry/xnack (v, codegen pin). Everything else
# (V lanes, i fabric, F-link/F-diff, ii since-boot, iii-aca, vi-up, C digests) is info; i / F / C are not even collected.
LEAN=${XN1_LEAN:-1}
MISS=(); miss() {
  if [ "$LEAN" = 1 ]; then case $1 in V|i|F-link|F-diff|ii|iii-aca|iii-ce|vi-up|C) echo "  info [$1] (lean policy: not a gate) ${2:-}"; return 0 ;; esac; fi
  # XN1_FABRIC_INFO=1 (TP8S 1-GPU farm on 11/12, main 03:3xZ: zero fabric traffic, single-GPU jobs do not stop for lane
  # events): the fabric checks V / i / F-link / F-diff are reported as info, every GPU / kernel-log / CE check stays a miss
  case $1 in V|i|F-link|F-diff) [ "${XN1_FABRIC_INFO:-0}" = 1 ] && { echo "  info [$1] (1-GPU farm: fabric info only) ${2:-}"; return 0; } ;; esac
  MISS+=("$1"); echo "  MISS [$1] ${2:-}"; }
ok() { echo "  ok   [$1] ${2:-}"; }
echo "S1 $H $(date -u +%FT%TZ) snapshot $SNAP lockmode $LOCKMODE prev ${PREV:-none}"

# ---------------------------------------------------------------- V: ualink sysfs
rd() { cat "$1/ualink/$2" 2>/dev/null || cat "$1/ualink/info/$2" 2>/dev/null; }
n=0; act=0; ids=(); vps=(); pps=(); lns=(); : > "$SNAP/ualink_sysfs.txt"; : > "$SNAP/bdf_accel.txt"
for d in /sys/bus/pci/devices/*; do
  [ -d "$d/ualink" ] || continue
  st=$(rd "$d" accel_state | tr -d '[:space:]'); id=$(rd "$d" accel_id | tr -d '[:space:]')
  vp="$(rd "$d" vpod_id | tr -d '[:space:]')/$(rd "$d" vpod_size | tr -d '[:space:]')"
  pp=$(rd "$d" ppod_id | tr -d '[:space:]'); ln=$(rd "$d" station_lane_en_bitmap | tr -d '[:space:]')
  echo "$(basename "$d") $id" >> "$SNAP/bdf_accel.txt"
  echo "  $(basename "$d") accel_id=$id state=$st vpod=$vp ppod=${pp:0:8} lanes=$ln"
  n=$((n + 1)); [ "${st,,}" = active ] && act=$((act + 1)); ids+=("$id"); vps+=("$vp"); pps+=("$pp"); lns+=("$ln")
  find "$d/ualink/" -maxdepth 3 -type f -readable 2>/dev/null | sort | while read -r f; do
    v=$(timeout 2 head -c 512 "$f" 2>/dev/null | tr '\n' ' ' | tr -s ' '); echo "$(basename "$d")/${f#"$d"/ualink/} = $v"
  done >> "$SNAP/ualink_sysfs.txt"
done
U_VP=$(printf '%s\n' "${vps[@]:-}" | sort -u); U_PP=$(printf '%s\n' "${pps[@]:-}" | sort -u); U_LN=$(printf '%s\n' "${lns[@]:-}" | sort -u)
IDS=$(printf '%s\n' "${ids[@]:-}" | sort -n | xargs); WANT=$(printf '%s\n' $EXP_ACCELS | sort -n | xargs)
lanes_ok=0
if [ -n "${EXP_LANES:-}" ]; then [ "${U_LN,,}" = "${EXP_LANES,,}" ] && lanes_ok=1; else [[ "${U_LN,,}" =~ ^(0x)?[f_,:]+$ ]] && lanes_ok=1; fi
if [ "$n" -eq "$EXP_N" ] && [ "$act" -eq "$EXP_N" ] && [ "$U_VP" = "$EXP_VPOD/$EXP_VSIZE" ] && [[ "${U_PP,,}" == "${EXP_PPOD,,}"* ]] &&
   [ "$(printf '%s\n' "$U_PP" | wc -l)" -eq 1 ] && [ "$(printf '%s\n' "$U_LN" | wc -l)" -eq 1 ] && [ "$IDS" = "$WANT" ] && [ $lanes_ok = 1 ]; then
  ok V "$act/$n accels active, vpod $U_VP, ppod ${U_PP:0:8}, lanes $U_LN, ids $IDS"
else miss V "n=$n active=$act vpod='$U_VP' ppod='${U_PP:0:8}' lanes='$(echo $U_LN)' ids='$IDS' (want $EXP_N active $EXP_VPOD/$EXP_VSIZE ${EXP_PPOD} ids '$WANT')"; fi

# ---------------------------------------------------------------- i: amd-smi fabric -t (peer accels active)
if [ "$LEAN" = 1 ]; then echo "  info [i] skipped (lean policy)"; else
timeout 60 "$SMI" fabric -t > "$SNAP/smi_fabric_t.txt" 2>&1; rc=$?
FV=$($PY fabric "$SNAP/smi_fabric_t.txt" "$EXP_PAIR_ACCELS" "$EXP_N" 2>&1)
if [ $rc -eq 0 ] && grep -q '^GOOD' <<< "$FV"; then ok i "$(head -1 <<< "$FV") (all of $EXP_PAIR_ACCELS active on every local GPU)"
else miss i "amd-smi fabric -t rc=$rc $(echo $FV)"; fi

fi
# ---------------------------------------------------------------- ii / iii: kernel log (read once, parsed from stdin)
UP=$(cut -d' ' -f1 /proc/uptime)
PREVTS=""; [ -n "${PREV:-}" ] && [ -f "$PREV/klog_mark" ] && PREVTS=$(cut -d' ' -f1 "$PREV/klog_mark")
KO=$(timeout 30 sudo -n dmesg 2>/dev/null | $PY klog "$SNAP" "$UP" "$PREVTS" "${FLAT_GPUS:-}" "${PREV:-}" 2>&1)
echo "$KO" | sed 's/^/  klog: /' | head -40
# flatness per domain for the coordinator's step gate (xlock_xn1 XN1_GATE), never cut by the head above
grep -E '^(FLAT|STORM) ' <<< "$KO" | sed 's/^/  gate: /'
# TP8S 11/12 (main 03:1xZ): log-only CE signature as events, printed with the precheck tag (preK = after step K-1)
grep -E '^(CETOL|CEBURST|CESTOP|CEOK|CEWARN|CERATE) ' <<< "$KO" | sed "s/^/  ce[${TAG:-}]: /"
KS="$SNAP/klog_summary.txt"
if [ ! -s "$KS" ] || grep -q 'lines 0 ' "$KS"; then miss ii "kernel log unreadable (sudo -n dmesg)"
else
  if grep -q '^CESTOP' <<< "$KO"; then miss iii-ce "$(grep '^CESTOP' <<< "$KO")"; else ok iii-ce "$(grep '^CEOK' <<< "$KO")"; fi
  if [ "$LEAN" = 1 ]; then UEL=$(grep '^CEUE ' <<< "$KO" | head -1); if [ -z "$UEL" ] || [ "$UEL" = 'CEUE none' ]; then ok iii-ue "no uncorrectable ACA (UC/PCC/uncorrect)"; else MISS+=(iii-ue); echo "  MISS [iii-ue] $UEL"; fi; fi
  nh=$(grep -c '^HIT ' "$KS"); nn=$(grep -c '^NEW ' "$KS")
  if [ "$LEAN" = 1 ]; then nn=$(grep -oE '^NEWGPU [0-9]+' <<< "$KO" | head -1 | cut -d' ' -f2); nn=${nn:-0}; grep -E '^   NEWGPU: ' <<< "$KO" | sed 's/^/  /'; fi
  if [ "$nh" -eq 0 ]; then ok ii "no S1 pattern since boot ($(grep -c '^BOOTRESET' "$KS") pre-amdgpu 'reset' lines ignored)"
  else miss ii "$nh pattern line(s) since boot (see HIT lines in $KS)"; fi
  if [ -n "$PREVTS" ]; then
    if [ "$nn" -eq 0 ]; then ok ii-delta "no new pattern line since $(basename "$PREV")"; else miss ii-delta "$nn NEW pattern line(s) since prev"; fi
    # the delta before submitting and before step 1 covers time before we held the GPUs (foreign load): report only
    if grep -q '^ACAOVER' <<< "$KO"; then
      case ${TAG:-} in *_presub|*_pre1) echo "  info [iii-aca] (pre-hold delta, report only) $(grep '^ACAOVER' <<< "$KO")" ;;
        *) if [ "${XN1_CEQ_WARN:-0}" = 1 ]; then echo "  WARN [iii-aca] (XN1_CEQ_WARN: no-fabric hold, main 09:5xZ; CESTOP / ii stay fatal) $(grep '^ACAOVER' <<< "$KO")"
           else miss iii-aca "$(grep '^ACAOVER' <<< "$KO")"; fi ;; esac
    else ok iii-aca "$(grep '^ACAOK' <<< "$KO")"; fi
  fi
fi

# ---------------------------------------------------------------- iv: SMU alive (amd-smi metric on every GPU)
timeout 90 "$SMI" metric --json > "$SNAP/metric.json" 2> "$SNAP/metric.err"; rc=$?
IV=$($PY metric "$SNAP/metric.json" "$EXP_N" 2>&1)
if [ $rc -eq 0 ] && [[ $IV == GOOD* ]]; then ok iv "${IV#GOOD }"; else miss iv "amd-smi metric rc=$rc ${IV} $(head -c 200 "$SNAP/metric.err")"; fi

# ---------------------------------------------------------------- v: noretry, xnack, CU mask
NR=$(cat /sys/module/amdgpu/parameters/noretry 2>/dev/null || echo "?")
ENVBAD=$(env | grep -E '^(HSA_XNACK|HSA_CU_MASK|ROC_GLOBAL_CU_MASK|HIP_CU_MASK)=' | tr '\n' ' ')
IMGBAD=""; IMGNOTE="no IMAGE given"
if [ -n "${IMAGE:-}" ]; then
  ie=$(timeout 30 docker image inspect "$IMAGE" --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null); irc=$?
  if [ $irc -ne 0 ]; then IMGBAD="image $IMAGE not present"; else
    IMGBAD=$(echo "$ie" | grep -E '^(HSA_XNACK|HSA_CU_MASK|ROC_GLOBAL_CU_MASK|HIP_CU_MASK)=' | tr '\n' ' ')
    IMGNOTE="image $IMAGE id $(timeout 30 docker image inspect "$IMAGE" --format '{{.Id}}' | cut -c8-19)"; fi
fi
if [ "$NR" = 1 ] && [ -z "$ENVBAD" ] && [ -z "$IMGBAD" ]; then ok v "noretry=1, no HSA_XNACK / CU mask in shell or image ($IMGNOTE)"
else miss v "noretry=$NR shellenv='$ENVBAD' image='$IMGBAD' ($IMGNOTE)"; fi

# ---------------------------------------------------------------- vi: uptime, lock, processes
upm=$(awk '{printf "%d", $1/60}' /proc/uptime)
GPULOCK_UPDATE=off timeout 30 python3 "$GL" status --json > "$SNAP/gpulock_status.json" 2> "$SNAP/gpulock_status.err"
LK=$($PY lock "$SNAP/gpulock_status.json" "$GPUS" "$(id -un)" 2>&1)
timeout 40 "$SMI" process > "$SNAP/amdsmi_process.txt" 2>&1
# A0 00:1xZ (main: npes-1 items co-run on sibling GPUs): only processes on THIS hold's GPUS count (a 4-GPU hold = all)
PROCS=$(awk -v g="$GPUS" 'BEGIN{n=split(g,a," ");for(i=1;i<=n;i++)w[a[i]]=1} /GPU:/{cur=$2} /PID: [0-9]/{if(cur in w)print "gpu" cur, $2}' "$SNAP/amdsmi_process.txt" | head -12 | tr '\n' ' ')
OTHERP=$(awk -v g="$GPUS" 'BEGIN{n=split(g,a," ");for(i=1;i<=n;i++)w[a[i]]=1} /GPU:/{cur=$2} /PID: [0-9]/{if(!(cur in w))print "gpu" cur, $2}' "$SNAP/amdsmi_process.txt" | head -12 | tr '\n' ' ')
[ -n "$OTHERP" ] && echo "  info [vi] processes on GPUs outside this hold (co-run): $OTHERP"
NAMES=$(awk '/NAME:/{print $2}' "$SNAP/amdsmi_process.txt" | sort | uniq -c | xargs)
# A0 co-run allowlist (user via main 12-23): XN1_PROC_ALLOW="<host>:<gpu index>:<container>:<cmdline substring>"; a pid
# is dropped from PROCS only if ALL match (host, amd-smi GPU index, cgroup = that container's full id, cmdline substring)
if [ -n "$PROCS" ]; then
  IFS=: read -r ah ag ac ap <<< "${XN1_PROC_ALLOW:-}"; aid=""
  { [ "$H" = "$ah" ] || [[ $(hostname) == *"$ah"* ]]; } && aid=$(timeout 20 docker inspect -f '{{.Id}}' "$ac" 2>/dev/null)
  P2=""; ALLOWED=""; PA=($PROCS)
  for ((pi = 0; pi + 1 < ${#PA[@]}; pi += 2)); do
    g=${PA[$pi]#gpu}; p=${PA[$((pi + 1))]}
    if [ ! -d "/proc/$p" ] && [ ! -d "/sys/class/kfd/kfd/proc/$p" ]; then  # exited between amd-smi and this check
      ALLOWED="$ALLOWED gpu$g:$p:gone"
    elif [ ${#aid} -eq 64 ] && [[ ",$ag," == *",$g,"* ]] && grep -q "docker-$aid" "/proc/$p/cgroup" 2>/dev/null \
       && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -qF -- "$ap"; then
      ALLOWED="$ALLOWED gpu$g:$p:$(cat /sys/class/kfd/kfd/proc/$p/vram_* 2>/dev/null | awk '{s+=$1} END{printf "%.1fGB", s/1e9}')"
    else P2="$P2${PA[$pi]} $p "; fi
  done
  PROCS=$P2; [ -n "$ALLOWED" ] && echo "  info [vi] dropped (gone, or co-run allowlisted ${XN1_PROC_ALLOW:-none}):$ALLOWED"
fi
timeout 30 docker ps --format '{{.Names}} {{.Image}} {{.Status}}' > "$SNAP/docker_ps.txt" 2>&1
timeout 60 docker ps -q 2>/dev/null | head -20 | xargs -r timeout 60 docker inspect --format '{{.Name}} {{.Config.Image}} started={{.State.StartedAt}}' > "$SNAP/docker_inspect.txt" 2>&1
FOREIGN=$(grep -v '^/yyq_' "$SNAP/docker_inspect.txt" | sed 's#^/##' | tr '\n' ';' | cut -c1-500)
echo "  info [vi] containers not ours: ${FOREIGN:-none}"
echo "  info [vi] GPU processes (amd-smi): ${PROCS:-none} names: ${NAMES:-none}"
[ "$upm" -gt 60 ] && ok vi-up "uptime ${upm} min (since $(uptime -s))" || miss vi-up "uptime only ${upm} min"
case $LOCKMODE in
  info) echo "  info [vi] gpulock: $LK; GPU procs: ${PROCS:-none} ${NAMES}" ;;
  free) if [ -z "$PROCS" ] && [[ $LK == FREE* ]]; then ok vi-lock "gpulock free on GPUs $GPUS, no GPU processes"
        else miss vi-lock "lock: $LK procs: ${PROCS:-none} $NAMES"; fi ;;
  held) if [ -z "$PROCS" ]; then ok vi-procs "no GPU processes while we hold the lock ($LK)"; else miss vi-procs "GPU processes: $PROCS $NAMES"; fi ;;
esac
echo "  info [host] kernel $(uname -r) amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null) cmdline: $(tr ' ' '\n' < /proc/cmdline | grep -E 'panic|watchdog|amdgpu' | xargs) kfd=$(ls /dev/kfd 2>/dev/null) containers=$(wc -l < "$SNAP/docker_ps.txt")"

if [ "$LEAN" = 1 ]; then echo "  info [F] skipped (lean policy)"; else
# ---------------------------------------------------------------- F: fabric / link counters
for spec in "fabric_tel:fabric --telemetry" "xgmi:xgmi" "xgmi_m:xgmi -m" "ecc:metric -e" "ras:static -r"; do
  name=${spec%%:*}; args=${spec#*:}
  timeout 60 "$SMI" $args > "$SNAP/smi_$name.txt" 2>&1; echo "$? $args" > "$SNAP/smi_$name.rc"
done
FS=$($PY diff "$SNAP" "${PREV:-}" 2>&1)
# fabric files only: `static -r` (smi_ras) lists the scale-out ionic NIC ports, whose LINK_STATE down is not UALoE
DOWN=$(grep -ihE "link[^:]*:\s*(down|inactive)|STATE:\s*(DOWN|INACTIVE|ERROR)" "$SNAP"/smi_fabric_t.txt "$SNAP"/smi_fabric_tel.txt "$SNAP"/smi_xgmi.txt "$SNAP"/smi_xgmi_m.txt 2>/dev/null | head -3 | tr '\n' '|')
grep -q '^DIFFINFO' <<< "$FS" && echo "  info [F] $(grep '^DIFFINFO' <<< "$FS" | cut -c1-600)"
echo "  info [F] $(head -1 <<< "$FS"); amd-smi rcs: $(cat "$SNAP"/smi_*.rc 2>/dev/null | awk '{$1=$1; print}' | sed 's/ /=/' | xargs)"
[ -n "$DOWN" ] && miss F-link "link down/inactive in amd-smi: $DOWN"
if [ -n "${PREV:-}" ]; then
  if grep -q '^DIFFOK' <<< "$FS"; then ok F-diff "$(grep '^DIFF' <<< "$FS")"; else miss F-diff "$(grep '^DIFF' <<< "$FS" | cut -c1-900)"; fi
fi

fi
# ---------------------------------------------------------------- C: cache rule (same bytes on both nodes)
cache_digest1() { if [ -d "$1" ]; then (set -o pipefail; cd "$1" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) | sha256sum | cut -c1-64
  else sha256sum < "$1" | cut -c1-64; fi; return "${PIPESTATUS[0]}"; }
# a read error (EIO on the flaky NFS share, main 05:2xZ) is retried ONCE after 30 s, before any GPU allocation
cache_digest() { local o; o=$(cache_digest1 "$1" 2>/dev/null) && { echo "$o"; return 0; }
  echo "  info [C] read error on $1, retrying once in 30 s" >&2; sleep 30; cache_digest1 "$1"; }
if [ "$LEAN" = 1 ] && [ -n "${CACHE_EXPECT:-}" ]; then echo "  info [C] skipped (lean policy: digests checked at push time)"; elif [ -n "${CACHE_EXPECT:-}" ]; then
  CXF=${CACHE_EXPECT/#\~/$HOME}; cbad=""; cn=0
  [ -f "$CXF" ] || cbad=" $CACHE_EXPECT:missing"
  [ -f "$CXF" ] && while read -r cp sha _; do case $cp in ''|'#'*) continue ;; esac; p=${cp/#\~/$HOME}; cn=$((cn + 1))
    [ -e "$p" ] || { cbad="$cbad $cp:missing"; continue; }
    got=$(cache_digest "$p"); [ "$got" = "$sha" ] || cbad="$cbad $cp:${got:0:12}!=${sha:0:12}"
  done < "$CXF"
  [ -z "$cbad" ] && ok C "$cn binary/cache digests match ($CACHE_EXPECT)" || miss C "$cbad"
fi

echo "$TS ${MISS[*]:-none}" > "$SNAP/result"
if [ ${#MISS[@]} -eq 0 ]; then echo "S1 OK $H $(date -u +%FT%TZ) snapshot $SNAP"; exit 0; fi
echo "S1 MISS $H $(date -u +%FT%TZ) [${MISS[*]}] snapshot $SNAP"; exit 1
