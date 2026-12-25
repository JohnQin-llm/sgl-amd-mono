#!/bin/bash
# chain14.sh (TP8S 12-24, Q5 = XFAB pod probe, XFAB GO 08:2xZ; main 08:3xZ: <= 20 min, Q8 cancelled, XFAB parks after Q5).
# Starts when K/.q5_go exists (the coordinator touches it at the Q5 slot). Then:
#   1. staged-file checks (tree ownfab_f5a11ad = tgz 7abcff008aad + XFAB's run_xfab_xnode.sh 24aed6592504; xfcc.sh / xfstep.sh)
#   2. install into the bundle (forge/xfab, forge/trees/XFAB/ownfab_f5a11ad) + push11 of exactly those two paths
#   3. idle check (no local xlock_a0 coordinator, no live xlock step / yyq_tp8s_ compile container on 11/12), then the CPU gap:
#      xfcc.sh (canon XFAB kernels -> h3/cache/xfab_f5a11ad_cc) in a cpuc container on BOTH nodes (12-21 image), gate
#      RC=0 + "XF_CPUC PASS kernels=36" on both (digest 11 != 12 -> WARN only)
#   4. CE pause, then ONE stage_xf.sh hold (B11_TAG=Q5): x8 -> x2p -> x8tp -> x8dl, xlock stops the chain at the first failure
#   5. raw RESULT / XF_ / XFSTEP / XF_RCCLX lines per step and node -> xf_results.txt; NCCL INFO files -> xfout/<hold>/
# XF_STUCK / HANG: nothing is killed (xlock only reports); this chain prints CHAIN14 HANG and stops (report to main).
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
B=$D/bundle/x; X=$D/stage_next/xf/forge; TR=trees/XFAB/ownfab_f5a11ad
IMG12=rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221
say() { echo "[chain14 $(date -u +%T)] $*"; }
ce_last() {
  local t; t=$(grep -h 'ACANEW' $(ls -t "$D"/soak_1224_*.log | head -3) 2>/dev/null | grep -oE '^SOAK node-b[12] [0-9:]{8}' | awk '{print $3}' | sort | tail -1)
  [ -n "$t" ] && date -u -d "$(date -u +%F) $t" +%s || echo 0
}
ce_pause() {
  local t0 now last; t0=$(date +%s)
  while :; do
    now=$(date +%s); last=$(ce_last)
    if [ $((now - last)) -ge 120 ]; then say "CE quiet $((now - last)) s -> go $1"; return 0; fi
    if [ $((now - t0)) -ge 300 ]; then say "CE still active after 300 s -> go $1 anyway (main: corrected-only, must run)"; return 0; fi
    sleep 10
  done
}
lanes_ok_since() {  # s5loop.sh's: epoch since when both nodes' samplers (soak_*.log, fresh < 120 s) read all-ones (0 = not now)
  python3 - "$D" <<'PY'
import glob, os, re, sys, time, datetime
d = sys.argv[1]; now = time.time(); last = {}
pat = re.compile(r"^SOAK (node-b[12]) (\d\d:\d\d:\d\d) (\S+)( STATE)?")
for f in sorted(glob.glob(d + "/soak_*.log"), key=os.path.getmtime)[-4:]:
    if now - os.path.getmtime(f) > 120:
        continue
    for l in open(f, errors="replace"):
        m = pat.match(l)
        if not m:
            continue
        t = datetime.datetime.combine(datetime.datetime.utcnow().date(), datetime.time.fromisoformat(m.group(2)),
                                      tzinfo=datetime.timezone.utc).timestamp()
        if t > now + 60:
            t -= 86400
        last.setdefault(m.group(1), []).append((t, m.group(3) == "OK" and not m.group(4)))
since = []
for h in ("node-b0", "node-b1"):
    xs = sorted(last.get(h, []))
    if not xs or now - xs[-1][0] > 60 or not xs[-1][1]:
        print(0); sys.exit()
    s = xs[-1][0]
    for t, ok in reversed(xs):
        if not ok:
            break
        s = t
    since.append(s)
print(int(max(since)))
PY
}
# 0. start marker (latest submit 13:40Z: the hold needs ~25 min incl. S1 gates before 14:05Z)
say "waiting for $D/.q5_go"
while [ ! -e .q5_go ]; do
  [ "$(date -u +%H%M)" -lt 1340 ] || { say "STOP: no .q5_go before 13:40Z"; exit 3; }
  sleep 10
done
say "go marker: $(cat .q5_go 2>/dev/null | head -1)"
# 1. staged files
[ "$(md5sum < $X/$TR/run_xfab_xnode.sh | cut -c1-12)" = 24aed6592504 ] || { say "STOP: staged run_xfab_xnode.sh is not 24aed6592504"; exit 3; }
[ "$(md5sum < $X/xfab/xfcc.sh | cut -c1-12)" = 34b801f76279 ] && [ "$(md5sum < $X/xfab/xfstep.sh | cut -c1-12)" = 0a6412bb02b2 ] ||
  { say "STOP: staged xfcc.sh / xfstep.sh changed since chain14 was written"; exit 3; }
[ "$(md5sum < stage_xf.sh | cut -c1-12)" = cfc82303efe2 ] || { say "STOP: stage_xf.sh is not cfc82303efe2"; exit 3; }
# tree == the tgz (+ only run_xfab_xnode.sh added)
T=$(mktemp -d /tmp/c14t.XXXX); tar -xzf ${WS}/tp4mono/campaign/lanes/XFAB/kit/ownfab_f5a11ad.tgz -C $T
dq=$(diff -rq $T/ownfab_f5a11ad $X/$TR 2>&1); [ "$dq" = "Only in $X/$TR: run_xfab_xnode.sh" ] || { say "STOP: staged tree != tgz + run_xfab_xnode.sh: $(echo "$dq" | head -3 | tr '\n' ' ')"; exit 3; }
say "staged: tree = tgz 7abcff008aad + run_xfab_xnode.sh 24aed6592504; xfcc 34b801f76279 xfstep 0a6412bb02b2; stage_xf cfc82303efe2"
# 2. install + push (push11 regenerates b11_expect over the whole bundle; only these two paths changed here)
mkdir -p $B/forge/xfab $B/forge/trees/XFAB
cp -a $X/xfab/. $B/forge/xfab/ && mkdir -p $B/forge/$TR && cp -a $X/$TR/. $B/forge/$TR/ || { say "STOP: install"; exit 3; }
diff -rq $X/xfab $B/forge/xfab && diff -rq $X/$TR $B/forge/$TR || { say "STOP: bundle copy differs from the staged files"; exit 3; }
# 3a. idle: no local xlock coordinator, no live step / compile container on 11/12 (<= 30 min)
idle() {
  pgrep -f "a0/xl/xlock_a0.sh" > /dev/null && return 1
  local h o; for h in $H11 $H12; do
    o=$(timeout 60 ssh $SSHO $h 'n=0; for c in $(docker ps --format "{{.Names}}" | grep "^yyq_xl_"); do
      docker top $c -o args 2>/dev/null | tail -n +2 | grep -vqxE "/sbin/docker-init -- sleep infinity|sleep infinity" && n=$((n+1)); done
      echo "$n $(docker ps --format "{{.Names}}" | grep -c "^yyq_tp8s_")"')
    [ "$o" = "0 0" ] || return 1
  done; return 0; }
for i in $(seq 1 60); do idle && break; [ $i = 1 ] && say "waiting: a hold or compile container is live on 11/12"; sleep 30; done
idle || { say "STOP: 11/12 not idle after 30 min"; exit 3; }
bash push11.sh forge/xfab forge/$TR > push_c14.out 2>&1; r=$?
say "PUSH rc=$r: $(tail -1 push_c14.out | cut -c1-160)"; [ $r = 0 ] || { say "STOP: push (push_c14.out)"; exit 3; }
# 3b. CPU gap: canon XFAB kernels on both nodes (never during a timed job: idle was checked above, nothing else is submitted here)
TS=$(date -u +%H%M%S)
for h in $H11 $H12; do
  timeout 90 ssh $SSHO $h 'cd ~/tp4mono/tp8s/b11 || exit 3
    [ "$(docker images --no-trunc -q '"$IMG12"' | head -1 | cut -c8-19)" = ca0185b57f5a ] || { echo "IMAGE MISSING/ID MISMATCH on $(hostname)"; exit 3; }
    hs=$(hostname -s | sed "s/.*-//"); export IMG='"$IMG12"' KF=$HOME/tp4mono/tp8s/b11/kf
    H3=$PWD/h3 nohup bash cpuc.sh xfcc'"$TS"'_$hs bash /k/xfab/xfcc.sh > /dev/null 2>&1 &
    sleep 3; docker ps --filter name=yyq_tp8s_xfcc --format "{{.Names}} {{.Status}}"' | sed "s/^/  [${h#*pod-}] /" || { say "STOP: xfcc start on $h"; exit 3; }
done
for i in $(seq 1 40); do
  a=$(timeout 60 ssh $SSHO $H11 "tail -1 ~/tp4mono/tp8s/wcl/xfcc${TS}_11/xfcc${TS}_11.out 2>/dev/null"); b=$(timeout 60 ssh $SSHO $H12 "tail -1 ~/tp4mono/tp8s/wcl/xfcc${TS}_12/xfcc${TS}_12.out 2>/dev/null")
  case "$a" in RC=*) case "$b" in RC=*) break ;; esac ;; esac; sleep 15
done
for n in 11 12; do h=$H11; [ $n = 12 ] && h=$H12
  timeout 60 ssh $SSHO $h "cat ~/tp4mono/tp8s/wcl/xfcc${TS}_$n/xfcc${TS}_$n.out" > xfcc_$n.out 2>/dev/null
  grep -E "^XFCC|XF_CPUC|BAD$|Traceback|Error|^RC=" xfcc_$n.out | cut -c1-220 | sed "s/^/  [$n] /"
done
for n in 11 12; do
  grep -q "^RC=0" xfcc_$n.out && grep -q "^XF_CPUC PASS kernels=36" xfcc_$n.out || { say "STOP: xfcc on pod-$n not 'XF_CPUC PASS kernels=36' + RC=0 (xfcc_$n.out); Q5 not run"; exit 3; }
done
node-b0=$(grep -oE "^XFCC DIG .*" xfcc_11.out); node-b1=$(grep -oE "^XFCC DIG .*" xfcc_12.out)
[ "${node-b0#*DIG }" = "${node-b1#*DIG }" ] && say "xfcc PASS both nodes, digest 11 == 12 (${node-b0#*DIG })" || say "WARN xfcc digests differ: 11 [${node-b0#*DIG }] 12 [${node-b1#*DIG }] (host codegen; probe runs per node)"
# 4. the hold
idle || { say "STOP: 11/12 became busy before the Q5 submit"; exit 3; }
for i in $(seq 1 60); do  # lanes all-ones on 8/8 GPUs for >= 120 s (s5loop's gate; the per-step S1 F-diff covers drops in the hold)
  ls_=$(lanes_ok_since); [ -n "$ls_" ] || ls_=0
  [ "$ls_" != 0 ] && [ $(( $(date +%s) - ls_ )) -ge 120 ] && { say "lanes all-ones on 8/8 GPUs since $(date -u -d @"$ls_" +%T)"; break; }
  [ $i = 1 ] && say "waiting for lanes all-ones >= 120 s (soak samplers)"; sleep 10
done
[ "$ls_" != 0 ] && [ $(( $(date +%s) - ls_ )) -ge 120 ] || { say "STOP: lanes not all-ones >= 120 s within 10 min (or no fresh soak sampler log); Q5 not run"; exit 3; }
ce_pause "Q5 XFAB hold"
XF_STEPS="x8 x2p x8tp x8dl" B11_TAG=Q5 bash stage_xf.sh > xfhold_Q5.log 2>&1; r=$?
endl=$(grep -E "END run|EXIT|refus" xfhold_Q5.log | tail -1 | cut -c1-220)
say "Q5 hold rc=$r: $endl"
hid=$(grep -m1 -oE "run tp8s_xf_Q5_[0-9]{4}_[0-9]{6}" xfhold_Q5.log | cut -c5-)
LD=$(grep -oE 'logs /[^ ]+' xfhold_Q5.log | tail -1 | cut -c6-)
# 5. raw lines per step / node (step<k>_<host>.log, k = order in XF_STEPS)
st=(x8 x2p x8tp x8dl); : > xf_results.txt
if [ -n "$LD" ] && [ -d "$LD" ]; then
  for k in 1 2 3 4; do for f in "$LD"/step${k}_*.log; do [ -e "$f" ] || continue
    hn=$(basename "$f" .log); hn=${hn##*-}
    grep -E "RESULT|XF_|XFSTEP|RCCL_XNODE|Traceback|Error|error|fault|Fault" "$f" | cut -c1-400 | sed "s/^/${st[$((k-1))]} $hn: /" >> xf_results.txt
  done; done
fi
for s in "${st[@]}"; do
  say "$s: XF_PASS $(grep -c "^$s [^:]*: .*XF_PASS" xf_results.txt) XF_FAIL $(grep -c "^$s [^:]*: .*XF_FAIL" xf_results.txt) XF_STUCK $(grep -c "^$s [^:]*: .*XF_STUCK" xf_results.txt) | $(grep -E "^$s [^:]*: .*(XFSTEP .* rc=|XF_RCCLX)" xf_results.txt | sed 's/^[^:]*: //' | tr '\n' ' ' | cut -c1-260)"
done
if [ -n "$hid" ]; then mkdir -p xfout/$hid
  for h in $H11 $H12; do timeout 300 scp $SSHO -q "$h:tp4mono/xn1/run_$hid/xf_nccl_*" xfout/$hid/ 2>&1 | tail -1; done
  say "NCCL INFO files: $(ls xfout/$hid 2>/dev/null | wc -l) in xfout/$hid ($(du -sh xfout/$hid 2>/dev/null | cut -f1))"
fi
if [ $r = 4 ] || grep -q "HANG" xfhold_Q5.log; then say "CHAIN14 HANG: xlock HANG marker (nothing killed); report to main, lock may be held until the step ends"; exit 4; fi
say "CHAIN14 DONE rc=$r hold ${hid:-?} results $D/xf_results.txt ($(wc -l < xf_results.txt) lines)"
