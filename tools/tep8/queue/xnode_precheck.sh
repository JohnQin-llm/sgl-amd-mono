#!/bin/bash
# xnode_precheck.sh: READ-ONLY UALink vPod health check of THIS node. Runs no GPU binary (sysfs, kernel log,
# `amd-smi fabric -t`, header greps). Exit 0 = healthy; anything else prints "PRECHECK ABORT ..." and exits 1.
# Host-agnostic: the expected values are parameters (env), so either node pair can be checked.
#   EXP_N       accelerators with a ualink node on this host (default 4), all must read accel_state "active"
#   EXP_VPOD    vPod id (pod pair: 9;  node-e0/13 pair: 1)            [required]
#   EXP_VSIZE   vPod size (pod: 16;  node-e: 24)                       [required]
#   EXP_PPOD    pPod id prefix (pod: 37daf93c;  node-e: 32d6786d)      [required]
#   EXP_LANES   exact station_lane_en_bitmap of every accel; empty = must be all f (pod reads 72/72 lanes on)
#   EXP_ACCELS  this node's accel ids, space separated (node-b0: "40 41 42 43", node-b1: "44 45 46 47") [required]
#   CTR         container whose /opt/rocm HIP headers must have hipMemHandleTypeFabric (empty: skipped, no-GPU tests only)
#   cache rule  (main 12-21 23:5xZ: W=8 TP8 loop builds compile nondeterministically) if ~/tp4mono/xnode/cache_expect
#               exists, every line "<path> <sha256>" must match this node's content digest of <path> (both nodes are
#               checked against the same line, so a mismatch between the nodes aborts); digest = cache_digest below
# Prints one summary line "<n> active <vpod>/<vsize> <ppod> <lanes>", the accel ids, the ualink/vpod kernel-log
# lines, and `amd-smi fabric -t`.
set -u
H=$(hostname -s)
abort() { echo "PRECHECK ABORT $H $(date -u +%FT%TZ): $*"; exit 1; }
: "${EXP_VPOD:?}" "${EXP_VSIZE:?}" "${EXP_PPOD:?}" "${EXP_ACCELS:?}"
EXP_N=${EXP_N:-4}
rd() { cat "$1/ualink/$2" 2>/dev/null || cat "$1/ualink/info/$2" 2>/dev/null; }

n=0; act=0; ids=(); vps=(); pps=(); lns=()
for d in ${XNODE_SYS:-/sys/bus/pci/devices}/*; do
  [ -d "$d/ualink" ] || continue
  st=$(rd "$d" accel_state | tr -d '[:space:]'); id=$(rd "$d" accel_id | tr -d '[:space:]')
  vp="$(rd "$d" vpod_id | tr -d '[:space:]')/$(rd "$d" vpod_size | tr -d '[:space:]')"
  pp=$(rd "$d" ppod_id | tr -d '[:space:]'); ln=$(rd "$d" station_lane_en_bitmap | tr -d '[:space:]')
  echo "  $(basename "$d") accel_id=$id state=$st vpod=$vp ppod=$pp lanes=$ln"
  n=$((n + 1)); [ "${st,,}" = active ] && act=$((act + 1))
  ids+=("$id"); vps+=("$vp"); pps+=("$pp"); lns+=("$ln")
done
uniq1() { printf '%s\n' "$@" | sort -u; }
U_VP=$(uniq1 "${vps[@]:-}"); U_PP=$(uniq1 "${pps[@]:-}"); U_LN=$(uniq1 "${lns[@]:-}")
echo "SUMMARY $H: $act active $U_VP ${U_PP:0:8}... ${U_LN:0:8}...  (ualink accels $n)"
echo "ACCELS  $H: $(printf '%s\n' "${ids[@]:-}" | sort -n | tr '\n' ' ')"
[ "$n" -eq "$EXP_N" ] || abort "found $n ualink accels, expected $EXP_N"
[ "$act" -eq "$EXP_N" ] || abort "only $act of $n accels are active"
[ "$(printf '%s\n' "$U_VP" | wc -l)" -eq 1 ] && [ "$U_VP" = "$EXP_VPOD/$EXP_VSIZE" ] || abort "vpod/size '$U_VP' != $EXP_VPOD/$EXP_VSIZE"
[ "$(printf '%s\n' "$U_PP" | wc -l)" -eq 1 ] && [[ "${U_PP,,}" == "${EXP_PPOD,,}"* ]] || abort "ppod '$U_PP' does not start with $EXP_PPOD"
[ "$(printf '%s\n' "$U_LN" | wc -l)" -eq 1 ] || abort "lane bitmaps differ across accels: $(echo $U_LN)"
if [ -n "${EXP_LANES:-}" ]; then
  [ "${U_LN,,}" = "${EXP_LANES,,}" ] || abort "lanes '$U_LN' != expected '$EXP_LANES'"
else
  [[ "${U_LN,,}" =~ ^(0x)?[f_,:]+$ ]] || abort "lanes '$U_LN' not all on"
fi
[ "$(printf '%s\n' "${ids[@]}" | sort -n | tr '\n' ' ' | xargs)" = "$(printf '%s\n' $EXP_ACCELS | sort -n | tr '\n' ' ' | xargs)" ] ||
  abort "accel ids '${ids[*]}' != expected '$EXP_ACCELS'"

# kernel log (this boot). XNODE_KLOG_MODE=strict (default): abort on ANY "integrity fail".
# XNODE_KLOG_MODE=since-activation (only when main has approved it for that pair): abort if an integrity fail is
# younger than 1 h, or is not followed by an "is now ACTIVE" line for EVERY local accel (i.e. it may be current).
log=$(timeout 20 dmesg 2>/dev/null)
[ -n "$log" ] || log=$(timeout 20 sudo -n dmesg 2>/dev/null)
[ -n "$log" ] || log=$(timeout 30 journalctl -k -b -o short-monotonic --no-pager 2>/dev/null)
[ -n "$log" ] || abort "kernel log unreadable (dmesg, sudo -n dmesg, journalctl -k)"
echo "$log" | grep -iE "ualink|vpod" | tail -12 | sed 's/^/  klog: /'
nif=$(echo "$log" | grep -ic "integrity fail")
if [ "$nif" -gt 0 ]; then
  echo "$log" | grep -i "integrity fail" | tail -6 | sed 's/^/  klog integrity: /'
  if [ "${XNODE_KLOG_MODE:-strict}" = since-activation ]; then
    up=$(cut -d' ' -f1 /proc/uptime)
    v=$(echo "$log" | awk -v up="$up" -v ids="$EXP_ACCELS" -v fresh="${XNODE_KLOG_FRESH_S:-3600}" '
      BEGIN { n = split(ids, a, " "); for (i = 1; i <= n; i++) need[a[i]] = 1 }
      { ts = -1; if (match($0, /\[ *[0-9]+\.[0-9]+\]/)) { t = substr($0, RSTART + 1, RLENGTH - 2); gsub(/ /, "", t); ts = t + 0 } }
      tolower($0) ~ /integrity fail/ { lastif = NR; lastts = ts; delete act; next }
      /is now ACTIVE/ && match($0, /accel_id=[0-9]+/) { act[substr($0, RSTART + 9, RLENGTH - 9)] = 1 }
      END {
        if (!lastif) { print "none"; exit }
        if (lastts < 0) { print "fail no timestamp on the last integrity fail"; exit }
        age = up - lastts; if (age < fresh) { printf "fail last integrity fail is only %d s old\n", age; exit }
        for (i in need) if (!(i in act)) { printf "fail accel %s not re-activated after the last integrity fail\n", i; exit }
        printf "ok last integrity fail %d s ago, all local accels re-activated after it\n", age }')
    case $v in
      ok*) echo "  klog: $nif historical 'integrity fail' line(s), since-activation mode: $v" ;;
      none) ;;
      *) abort "kernel log integrity fail ($v)" ;;
    esac
  else
    abort "kernel log has $nif 'integrity fail' line(s) (strict mode)"
  fi
fi

# fabric view from the management tool
SMI=$(command -v amd-smi || echo /usr/local/bin/amd-smi)
out=$(timeout 60 "$SMI" fabric -t 2>&1); rc=$?
echo "$out" | head -40 | sed 's/^/  amd-smi fabric -t: /'
[ $rc -eq 0 ] || abort "amd-smi fabric -t exit $rc"

# headers: host and image must know the FABRIC handle type
grep -q hipMemHandleTypeFabric ${XNODE_HIPH:-/opt/rocm/include/hip/hip_runtime_api.h} 2>/dev/null || abort "host HIP headers lack hipMemHandleTypeFabric"
if [ -n "${CTR:-}" ]; then
  timeout 30 ${XNODE_DOCKER:-docker} exec "$CTR" grep -q hipMemHandleTypeFabric /opt/rocm/include/hip/hip_runtime_api.h ||
    abort "container $CTR HIP headers lack hipMemHandleTypeFabric (or container down)"
else
  echo "  headers: no container given (no-GPU test), container header check skipped"
fi

# one precompiled cache per 2-node TP8 run, the same bytes on every node (no node compiles its own)
cache_digest() {  # content digest of a dir (relative paths + file bytes) or a file
  if [ -d "$1" ]; then (cd "$1" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) | sha256sum | cut -c1-64
  else sha256sum < "$1" | cut -c1-64; fi
}
CX=${XNODE_CACHE_EXPECT:-$HOME/tp4mono/xnode/cache_expect}
if [ -f "$CX" ]; then
  while read -r cp sha _; do
    case $cp in ''|'#'*) continue ;; esac
    p=${cp/#\~/$HOME}
    [ -e "$p" ] || abort "cache $cp missing (cache rule)"
    got=$(timeout 90 bash -c "$(declare -f cache_digest); cache_digest \"\$1\"" _ "$p") || abort "cache $cp digest failed (cache rule)"
    [ "$got" = "$sha" ] || abort "cache $cp digest ${got:0:16} != expected ${sha:0:16} (cache rule: nodes differ or a node compiled)"
    echo "  cache $cp digest ${sha:0:16} ok"
  done < "$CX"
fi
echo "PRECHECK OK $H $(date -u +%FT%TZ)"
