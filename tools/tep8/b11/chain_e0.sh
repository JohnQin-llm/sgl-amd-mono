#!/bin/bash
# chain_e0.sh v2 [--dry-print] (TP8S fork 12-24; v2 = TP8S 15:45Z user "health checks too strict" lean policy + TP8K2 15:49Z /
# 15:52Z order + E2EW review of v1): ONE xlock_a0 hold on node-a0 (node 0) + node-a1 (node 1) per try, steps
#   fab0 fab3 (first try only; again only after an RCCL/fabric failure) e0aq e0a e0cq e0c e0dq e0d e0p
# (stage_e0.sh v2: image lmsysorg 12-15 335bbec778cb, B stack, mono env d5, S5_XPORT=fabric, SIM 4.05, fsup3, S5_XCHK=1, admin
# key per step (redacted), session v10; sbench AgentX sampling T 1.0 / top_k 64 / top_p 1.0).
#   e0a T1 control (bstt1f3) | e0c T1+fair+S1 (bstt1fs1 + bstack_t1_lmh_s1.env) | e0d T1+fair+S1+ED2 (bstt1fs1e2 + ed2 env)
#   e0Xq = the arm's SIM 0 server (smoke, REF, GSM8K-200); e0X = SIM 1 (smoke, sbench + proofs). e0p = A1 LAST (arm c config,
#   own warm start, prof_client --sampling agentx): a failed e0p is a WARN, the arms still report. Arm b and N0: later hold.
# 1. window 14:30-02:05Z; staged md5s checked; install by temp+mv into the bundle; push58 exactly those paths (parity of the
#    pushed paths at push time only)
# 2. CPU preflight (pfchk_b58.sh, --network none, no GPU, XCHK=0) of arms a / c / d's exact env on both nodes (e0p = c's env)
# 3. INFO only: lane + ACA sampler (soak11.sh, log-only event file, never a stop file), kfdmon.py on node-a1's host (read-only KFD
#    cu_occupancy for RANKCAL / RANKTERM)
# 4. per try: wait (<= 60 min) for no other node-a0/08 xlock coordinator on this workstation, no yyq_xl_ / yyq_tp8s_ container
#    on either node (HC4TR hold, cb58b compile); then stage_e0 "[fab0 fab3] <remaining>". Retry (<= 2) only after an
#    RCCL/fabric failure (fab step failed, RCCL/NCCL/socket/fabric text in the try / step / server logs, or a lane drop during
#    the try), with fab0 fab3 redone first. A hang -> stop (nothing killed); any other failure -> stop.
# 5. collect (both nodes) -> e0/logs/<hold>/<step>/n0|n1; results e0/e0_results.txt: REF token-exact (HARD) c vs a, d vs a
#    (+ d vs c, info); GSM8K-200 of c and d vs a (> 2.0 points below -> NOT TRAIN-ELIGIBLE (GSM8K)); proofs; one-cache n0 == n1
#    (WARN); readout; RANKCAL sample; per-arm CE/ACA + lane-drop counts (info); RUN_MANIFEST_E0_arm<arm>_<hold>.txt per arm; A1
#    node-0 traces copied here + path printed.
# Lean policy (TP8S 15:45Z): no lane >= 120 s / CE-quiet >= 600 s wait, no CE-burst stop, no XL_STOPFILE, no expchk / parity
# per hold, no XN1_GATE. Never sets XN1_FABRIC_INFO / XN1_CEQ_WARN; XN1_LEAN stays at xlock's default 1. Kills nothing on the
# nodes; stops only its own local sampler at the end.
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H0=${NODE_A0_SSH}; H1=${NODE_A1_SSH}
B=${E0_B:-$D/bundle/x/forge}; S=$B/work/s5; SN=$D/stage_next/sb/forge; OUT=${E0_OUT:-$D/e0}; mkdir -p "$OUT"
SSH=${E0_SSH:-ssh $SSHO}; SCP=${E0_SCP:-scp -O $SSHO}; PUSH=${E0_PUSH:-bash $D/push58.sh}; STAGE=${E0_STAGE:-bash $D/stage_e0.sh}
SOAK=${E0_SOAK:-bash $D/soak11.sh}; SLEEP=${E0_SLEEP:-15}; PGREP=${E0_PGREP:-pgrep}
say() { echo "[chain_e0 $(date -u +%T)] $*"; }
umin() { echo $(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); }
inwin() { [ "${E0_NOWIN:-0}" = 1 ] && return 0; local m; m=$(umin); [ $m -ge 870 ] || [ $m -lt 125 ]; }
DRY=0; [ "${1:-}" = --dry-print ] && DRY=1
[ $DRY = 1 ] || inwin || { say "refusing: $(date -u +%T) is outside 14:30Z-02:05Z (node-a0/08 window)"; exit 6; }
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; IMGID=335bbec778cb
REM=${E0_STEPS:-e0aq e0a e0cq e0c e0dq e0d e0p}; NTRY=${E0_TRIES:-3}
# RCCL / fabric failure text (decides recover-and-retry; any other failure stops)
RCCLP='Input/output error|Stale file handle|\[Errno 5\]|\[Errno 116\]|NCCL error|RCCL error|ncclRemoteError|ncclSystemError|ncclInternalError|ncclUnhandledCudaError|unhandled system error|remote process exited or there was a network error|NCCL WARN .*([Nn]et|[Ss]ocket|IB|[Tt]ransport|[Tt]ime ?out|[Cc]onnect)|Connection reset by peer|Connection refused|NET/(Socket|IB).*([Ee]rror|[Ff]ail)|ProcessGroupNCCL.*([Tt]imeout|timed out|[Ee]rror)|Watchdog caught collective operation timeout|torn=[1-9]|deadline_hit=[1-9]|peer_stop=[1-9]|fault_word=[1-9]|UALink|LANEDROP'
# 1. staged md5s (any drift since the fork's report stops here), install, push
want() { [ "$(md5sum < "$1" | cut -c1-12)" = "$2" ] || { say "STOP: staged $1 md5 $(md5sum < "$1" | cut -c1-12) != $2"; exit 3; }; }
want "$D/.sess_v10_staged.sh" b18d3ad54d68; want "$D/stage_e0.sh" 445a07268201; want "$D/pfchk_b58.sh" de75a9703e99
want "$SN/work/s5/sbench.py" 1368b825b770; want "$SN/work/s5/prof_client.py" d01105aaab41; want "$SN/work/s5/bstack_t1_lmh_s1.env" 651ee8f8264d
want "$SN/work/s5/kfdmon.py" b9125b9e23f8; want "$S/bstack_t1_lmh.env" 0faf47725a6a; want "$S/tep8_s5_b_mono_d5.env" d924f6c7f285
want "$SN/kit/bstt1f3.files.md5" 0e315d967291; want "$SN/kit/bstt1fair.files.md5" a954bd85b6c2; want "$SN/kit/bstt1fs1.files.md5" 9bf031e77b1f
want "$SN/kit/bstt1fs1e2.files.md5" 4a1e3a4721a6; want "$SN/work/s5/bstack_t1_s1_ed2.env" 5e9cfe73356f
if [ $DRY = 1 ]; then
  echo "== chain_e0 v2 plan (no install, no push, no node access)"
  echo "== try 1: stage_e0 S5_STEPS=\"fab0 fab3 $REM\"; tries <= $NTRY (first + <= $((NTRY - 1)) recover-and-retry, only after an RCCL/fabric failure; fab0 fab3 redone only then)"
  echo "== lean health policy (TP8S 15:45Z, user): NO lane >= 120 s wait, NO CE-quiet >= 600 s wait, NO CE-burst stop, NO XL_STOPFILE (soak events -> log-only file), NO expchk / parity per hold (push58 parity at push time only), NO XN1_GATE / XN1_CACHE_EXPECT; XN1_LEAN = xlock default 1; XN1_FABRIC_INFO / XN1_CEQ_WARN never set"
  echo "== kept fatal: gpulock + pre-go zero foreign GPU procs, xlock S1 precheck (NEW GPU-event kernel lines / UE), arm pins (image id, kit / env / object md5, pfchk, proofs), REF token-exact (c vs a, d vs a; d vs c info), GSM8K-200 gate vs a, step timeouts + hang watchdog, RANKTERM rules; e0p (A1, last) failure = WARN"
  echo "== before each try: wait <= $(( ${E0_WAIT_N:-240} * SLEEP / 60 )) min for no other node-a0/08 xlock coordinator here + no yyq_xl_ / yyq_tp8s_ container on either node"
  echo "== retry trigger (RCCL/fabric): a fab step failed, or /$RCCLP/ in the try log, the local step logs or the failing step's server logs, or a lane drop during the try"
  echo "== stage_e0 dry-print:"
  S5_STEPS="fab0 fab3 $REM" $STAGE --dry-print; exit $?
fi
inst() {  # inst <src> <dst>: temp + mv, mode of the file it replaces (644 for a new one)
  local t; t=$(dirname "$2")/.$(basename "$2").e0tmp
  cp "$1" "$t" && { if [ -e "$2" ]; then chmod --reference="$2" "$t"; else chmod 644 "$t"; fi; } && mv "$t" "$2" || { say "STOP: install $2"; exit 3; }
}
inst "$D/.sess_v10_staged.sh" "$S/tep8_s5_session.sh"
for f in sbench.py prof_client.py bstack_t1_lmh_s1.env bstack_t1_s1_ed2.env kfdmon.py; do inst "$SN/work/s5/$f" "$S/$f"; done
for k in bstt1f3 bstt1fair bstt1fs1 bstt1fs1e2; do
  if [ -d "$B/kit/$k" ]; then diff -rq -x __pycache__ "$SN/kit/$k" "$B/kit/$k" > /dev/null || { say "STOP: $B/kit/$k exists and differs from the staged kit"; exit 3; }
  else cp -a "$SN/kit/$k" "$B/kit/.$k.e0tmp" && mv "$B/kit/.$k.e0tmp" "$B/kit/$k" || { say "STOP: kit $k install"; exit 3; }; fi
  ( cd "$B/kit/$k" && sed 's|  sglang/python/|  python/|' "$SN/kit/$k.files.md5" | md5sum -c --quiet ) || { say "STOP: kit $k != its md5 list"; exit 3; }
  [ "$(cd "$B/kit/$k/python/sglang" && find . -type f ! -path '*__pycache__*' | wc -l)" = "$(wc -l < "$SN/kit/$k.files.md5")" ] || { say "STOP: kit $k file count"; exit 3; }
done
SESM=$(md5sum < "$S/tep8_s5_session.sh" | cut -c1-12)
say "installed: session $SESM sbench $(md5sum < "$S/sbench.py" | cut -c1-12) prof_client $(md5sum < "$S/prof_client.py" | cut -c1-12) kfdmon $(md5sum < "$S/kfdmon.py" | cut -c1-12) kits bstt1f3 bstt1fair bstt1fs1 bstt1fs1e2"
GSMW=6493e22fc90d491ae8da0b88ffcfebae  # TP8S 15:33Z: forge/data/gsm8k/test.jsonl (1319 rows), pushed to 05/08 by TP8S
if [ -s "$B/data/gsm8k/test.jsonl" ]; then GSMM=$(md5sum < "$B/data/gsm8k/test.jsonl" | cut -c1-32); [ "$GSMM" = $GSMW ] && say "GSM8K dataset $GSMM ($(wc -l < "$B/data/gsm8k/test.jsonl") rows) in the bundle" || say "WARN GSM8K dataset md5 $GSMM != $GSMW (the arms log what they read)"
else say "WARN GSM8K dataset not in the local bundle: the arms print GSM8K SKIPPED unless the node copy exists"; fi
$PUSH forge/work/s5/tep8_s5_session.sh forge/work/s5/sbench.py forge/work/s5/prof_client.py forge/work/s5/bstack_t1_lmh_s1.env \
  forge/work/s5/kfdmon.py forge/work/s5/bstack_t1_s1_ed2.env forge/kit/bstt1f3 forge/kit/bstt1fair forge/kit/bstt1fs1 forge/kit/bstt1fs1e2 forge/tp8s/mres.sh forge/tp8s/m816_files.txt > "$OUT/push_e0.out" 2>&1; r=$?
say "PUSH rc=$r: $(tail -1 "$OUT/push_e0.out" | cut -c1-200)"; [ $r = 0 ] || { say "STOP: push rc $r ($OUT/push_e0.out)"; exit 3; }
# 1b. (v2.1 TP8S 16:3xZ, main) model presence + bind source on BOTH nodes before anything else: ~/tp4mono/tp8s/models/<m> (per-node
#     symlink: 05 -> /mnt/data/yyq_models, 08 -> /mnt/yyq_nvme1/yyq_models (816B) + ~/yyq_models (DFlash2)); fails in seconds
for h in $H0 $H1; do mo=$($SSH $h 'for m in Muse-Spark-Open-816B-A42B-Quark-MXFP4 Muse-Spark-Open-DFlash2; do d=~/tp4mono/tp8s/models/$m; [ -s $d/config.json ] && [ -d "$(readlink -f $d)" ] || { echo "MISSING $m ($(readlink $d))"; continue; }; echo "OK $m -> $(readlink -f $d) files $(find -L $d -type f | wc -l) bytes $(du -sbL $d | cut -f1)"; done' 2>&1)
  say "MODEL ${h#*node-}: $(echo "$mo" | tr '\n' ' ' | sed "s/${HOST_DOMAIN:-.example}//g")"; echo "$mo" | grep -q "^MISSING\|^$" && { say "STOP: model / bind source missing on ${h#*node-}"; exit 3; }
  [ $(echo "$mo" | grep -c "^OK") = 2 ] || { say "STOP: model check incomplete on ${h#*node-}"; exit 3; }; done
# 2. CPU preflight of the arms' exact env, both nodes (pfchk_b58.sh -> ~/tp4mono/tp8s/ on each node)
for h in $H0 $H1; do $SCP -q "$D/pfchk_b58.sh" "$h:tp4mono/tp8s/.pfchk_b58.sh.new" && $SSH $h 'mv ~/tp4mono/tp8s/.pfchk_b58.sh.new ~/tp4mono/tp8s/pfchk_b58.sh' || { say "STOP: pfchk_b58.sh copy to $h"; exit 3; }; done
PB="S5_TREE=s5trees/tep8_rel1_6a64099 S5_ENV=tep8_s5_b.env S5_STARTUP=tep8_s5_b_startup.env S5_MONO_ENV=tep8_s5_b_mono_d5.env S5_CACHE_TAG=srv8train1_B S5_SEED= S5_PHASES=smoke,ref,sbench S5_SIM=1 S5_RUN_ONLY=0 S5_SB_DUR=120 S5_SB_SAMPLING=agentx S5_AKEY=1 S5_AKDIR=/tmp S5_FSUP=1 S5_N1_STOPN=100 S5_XPORT=fabric S5_NCHAN=unset S5_PFGRAPH=1 S5_PROF_ISL=120720 S5_PFCHK_PY=work/s5/t1chk.py S5_PFCHK_ARG=t1"
pf() {  # pf <step> KEY=VAL...
  local lab=$1; shift
  timeout 960 $SSH $H0 "PF_TAG=$lab PF_STEP=$lab bash ~/tp4mono/tp8s/pfchk_b58.sh 0 $PB $*" > "$OUT/pfchk_${lab}_n0.out" 2>&1 &
  timeout 960 $SSH $H1 "PF_TAG=$lab PF_STEP=$lab bash ~/tp4mono/tp8s/pfchk_b58.sh 1 $PB $*" > "$OUT/pfchk_${lab}_n1.out" 2>&1 &
}
pfv() {  # pfv <step> <kit> <env file> <env md5> <knob line or ->
  local lab=$1 kit=$2 ef=$3 em=$4 kn=$5 ok=1 n f nk
  nk=$(wc -l < "$SN/kit/$kit.files.md5")
  for n in 0 1; do
    f=$OUT/pfchk_${lab}_n$n.out
    grep -E 'T1CHK RESULT|KITCHK (union|file|mismatch)|fsup:|sglenv|transport:|mono env|PREFLIGHT|PFCHK END|S5 STOP|refusing' "$f" | cut -c1-230 | sed "s/^/  [$lab n$n] /"
    grep -q "T1CHK RESULT arm=t1 PASS" "$f" && grep -q 'PFCHK END .* rc=0 ' "$f" || { say "pfchk $lab n$n: T1CHK / rc not PASS"; ok=0; }
    grep -q "KITCHK union PASS n=$nk kit=$nk carry=0 " "$f" || { say "pfchk $lab n$n: no KITCHK union PASS line for $kit"; ok=0; }
    [ "$(grep -cE 'KITCHK file srt/(entrypoints/engine|environ)\.py [0-9a-f]{12} \(kit\)' "$f")" = 2 ] || { say "pfchk $lab n$n: engine.py / environ.py not from the kit"; ok=0; }
    grep -q "fsup: SGLANG_FOLLOWER_SUPERVISOR=1" "$f" || { say "pfchk $lab n$n: no fsup line"; ok=0; }
    grep -q "sglenv $ef md5 $em: " "$f" || { say "pfchk $lab n$n: sglenv $ef $em line missing"; ok=0; }
    [ "$kn" = - ] || grep "sglenv $ef md5" "$f" | grep -q -- "$kn" || { say "pfchk $lab n$n: knob $kn not in the sglenv line"; ok=0; }
    grep -q "mono env tep8_s5_b_mono_d5.env" "$f" || { say "pfchk $lab n$n: mono env d5 not in use"; ok=0; }
    grep -q "transport: S5_XPORT=fabric .*CUMEM=1 MNNVL=1" "$f" || { say "pfchk $lab n$n: transport line not fabric CUMEM=1 MNNVL=1"; ok=0; }
    ! grep -qE -- '--admin-api-key [0-9a-f]{8}' "$f" || { say "pfchk $lab n$n: a raw admin key in the pfchk output"; ok=0; }
  done
  [ $ok = 1 ]
}
PFA=" ${E0_PFARMS:-e0a e0c e0d} "  # (v2.2 TP8S 16:4xZ, user "只跑一组c": E0_PFARMS="e0c")
has() { case "$PFA" in *" $1 "*) return 0;; esac; return 1; }
has e0a && { pf e0a S5_KIT=bstt1f3 S5_SGLENV=bstack_t1_lmh.env S5_SB_PROOF=e0ctl; sleep 3; }
has e0c && { grep -q "^MUSE_DEADLINE_CAP_S = 5.0" "$B/kit/bstt1fs1/python/sglang/srt/kernel_plugins/amd/binding.py" || { say "STOP: kit bstt1fs1 has no 5 s deadline clamp (binding.py)"; exit 3; }; }
has e0c && { pf e0c S5_KIT=bstt1fs1 S5_SGLENV=bstack_t1_lmh_s1.env S5_SB_PROOF=s1; sleep 3; }
has e0d && pf e0d S5_KIT=bstt1fs1e2 S5_SGLENV=bstack_t1_s1_ed2.env S5_SB_PROOF=ed2; wait
T1M=$(md5sum < "$S/bstack_t1_lmh.env" | cut -c1-12)
has e0a || true; has e0a && ! pfv e0a bstt1f3 bstack_t1_lmh.env "$T1M" - && { say "STOP: pfchk e0a not PASS"; exit 3; }
has e0c && ! pfv e0c bstt1fs1 bstack_t1_lmh_s1.env 651ee8f8264d SGLANG_OPT_DFLASH_SPARSE_VERIFY=1 && { say "STOP: pfchk e0c not PASS"; exit 3; }
has e0d && ! pfv e0d bstt1fs1e2 bstack_t1_s1_ed2.env 5e9cfe73356f SGLANG_MUSE_DRAFT_ED=1 && { say "STOP: pfchk e0d not PASS"; exit 3; }
say "pfchk [$PFA] PASS (T1CHK, KITCHK union, fsup, arm env, mono d5, transport fabric, no raw admin key)"
# 3. INFO-only sampler (lanes + ACA; events go to a log-only file, never to xlock) and kfdmon (read-only on the nodes)
LEV=$OUT/lane_events_e0_$(date -u +%H%M%S).txt; : > "$LEV"; T0=$(date +%s)
if [ "$(umin)" -ge 870 ]; then ENDE=$(date -u -d "$(date -u -d @$((T0 + 86400)) +%F) 02:25:00" +%s); else ENDE=$(date -u -d "$(date -u +%F) 02:25:00" +%s); fi
[ -n "${E0_END:-}" ] && ENDE=$E0_END
SOAK_HOSTS="node-a0 node-a1" SOAK_STOPF=$LEV $SOAK "$(date -u -d @"$ENDE" +%T)" 10 > "$OUT/soak_e0.out" 2>&1 &
SOAKP=$!; sleep 5
SOAKF=""; for i in $(seq 1 12); do for f in $(ls -t "$D"/soak_*.log 2> /dev/null | head -4); do grep -q '^SOAK node-a[58] ' "$f" && [ "$(stat -c %Y "$f")" -ge "$T0" ] && { SOAKF=$f; break; }; done; [ -n "$SOAKF" ] && break; sleep 5; done
if [ -n "$SOAKF" ]; then say "INFO sampler pid $SOAKP log $(basename "$SOAKF") events (log only) $(basename "$LEV") until $(date -u -d @"$ENDE" +%T)Z"
else say "WARN no node-a0/08 sampler log after 65 s (info only, chain goes on): $(tail -2 "$OUT/soak_e0.out" | tr '\n' ' ' | cut -c1-200)"; fi
: > "$OUT/ce_pre.txt"; for h in $H0 $H1; do $SSH $h 'sudo -n dmesg -T 2> /dev/null | grep "Hardware Error" | grep "STATUS=" | tail -5' 2> /dev/null | sed "s/^/  ACALINE ${h#*node-} /; s/\.site\//" | cut -c1-300 >> "$OUT/ce_pre.txt"; done
say "INFO pre-start ACA STATUS lines: $(wc -l < "$OUT/ce_pre.txt") (newest: $(tail -1 "$OUT/ce_pre.txt" | cut -c1-160))"
KD=tp4mono/tp8s/b11/kf/logs/serve/kfdmon
kfdstart() {  # kfdmon on node-a1's host (exits 900 s after no container -> started per try once the hold holds its GPUs)
  # pid file, not pgrep -f (the ssh shell's own command line names kfdmon.py); kill -0 only tests the pid
  $SSH $H1 "mkdir -p ~/$KD && rm -f ~/$KD/STOP && p=\$(cat ~/$KD/kfdmon.pid 2> /dev/null); if [ -n \"\$p\" ] && kill -0 \$p 2> /dev/null && grep -qa kfdmon.py /proc/\$p/cmdline; then echo kfdmon already running pid \$p; else nohup setsid python3 ~/tp4mono/tp8s/b11/kf/work/s5/kfdmon.py --out ~/$KD --ctr-prefix yyq_xl_tp8s_s5e0 --until $ENDE > ~/$KD/kfdmon_\$(date -u +%H%M%S).out 2>&1 < /dev/null & echo \$! > ~/$KD/kfdmon.pid; echo kfdmon pid \$!; fi" 2>&1 | sed "s/^/  [node-a1 $(date -u +%T)] /"
  sleep 12; KFH=$($SSH $H1 "head -1 ~/$KD/kfd_now.txt 2> /dev/null" 2> /dev/null); say "kfdmon node-a1: ${KFH:-no snapshot yet (RANKTERM holds until one exists)}"; }
cleanup() { kill $SOAKP 2> /dev/null; $SSH $H1 "touch ~/$KD/STOP" 2> /dev/null; }
# 4. hold tries
quiet() {  # no other node-a0/08 xlock coordinator on this workstation, no yyq_xl_ / yyq_tp8s_ container on either node; <= 60 min
  local i h n bad
  for i in $(seq 1 ${E0_WAIT_N:-240}); do bad=""
    n=$($PGREP -af 'xl/xlock_a0\.sh' 2> /dev/null | grep -cE 'node-a[58]'); [ "${n:-0}" = 0 ] || bad="$bad local-xlock:$n"
    for h in $H0 $H1; do n=$($SSH $h 'l=$(docker ps --format "{{.Names}}") || exit 1; echo "N=$(grep -cE "^yyq_(xl|tp8s)_" <<< "$l") $(grep -E "^yyq_(xl|tp8s)_" <<< "$l" | head -3 | tr "\n" " ")"' 2> /dev/null)
      [ "${n%% *}" = N=0 ] || bad="$bad ${h#*node-}:[${n:-ssh/docker failed}]"; done
    [ -z "$bad" ] && return 0; [ $((i % 8)) = 1 ] && say "waiting: other hold / compile on node-a0/08:${bad///}"; sleep $SLEEP; done
  say "STOP: another hold / compile still live after $(( ${E0_WAIT_N:-240} * SLEEP / 60 )) min:${bad///}"; return 1; }
try=0; HIDS=""; RC=0; WHY=""; FABS="fab0 fab3 "; RETRIES=""
while [ -n "${REM// /}" ]; do
  try=$((try + 1))
  [ $try -le $NTRY ] || { RC=1; WHY="STOP: $NTRY tries used"; break; }
  inwin || { RC=6; WHY="STOP: 02:05Z passed"; break; }
  quiet || { RC=3; WHY="STOP: another hold / compile container beside the hold"; break; }
  L=$OUT/e0_try${try}_$(date -u +%H%M).log; LEV0=$(wc -l < "$LEV")
  say "try $try: stage_e0 [$FABS$REM] -> $(basename "$L")"
  env -u XL_STOPFILE -u XN1_FABRIC_INFO -u XN1_CEQ_WARN S5_STEPS="$FABS$REM" S5_TAG=E0$try $STAGE > "$L" 2>&1 & SP=$!; KS=0
  while kill -0 $SP 2> /dev/null; do
    [ $KS = 0 ] && grep -qE 'nodes hold their GPUs|pre-go condition met' "$L" && { kfdstart; KS=1; }
    sleep 5; done
  wait $SP; r=$?
  h=$(grep -m1 -oE "tp8s_s5e0_E0[0-9]+_[0-9]{4}_[0-9]{6}" "$L" | head -1); [ -n "$h" ] && HIDS="$HIDS $h:$try"
  ds=$(grep -oE 'step [0-9]+ \(([a-z0-9]+)\) done on all nodes' "$L" | sed -E 's/.*\(([a-z0-9]+)\).*/\1/' | tr '\n' ' ')
  for s in $ds; do REM=$(echo " $REM " | sed "s/ $s / /; s/^ *//; s/ *$//"); done
  endl=$(grep -E 'END run|STAGE_E0 EXIT|refusing' "$L" | tail -1 | cut -c1-300)
  say "try $try rc=$r hold ${h:-none} done [${ds% }] remaining [$REM]: $endl"
  [ -z "${REM// /}" ] && break
  case $endl in *"possible hang"*|*"not done"*) RC=4; WHY="STOP: hang reported (rc $r), not retried; ranks left as they are"; break ;; esac
  if [ "$REM" = e0p ]; then say "WARN A1 (e0p, last) not done (rc $r): non-fatal, no retry; arms a / c / d report below"; RC=0; WHY="arms done, A1 not done (WARN, rc $r)"; break; fi
  # RCCL / fabric classification: failed step name, local logs, the failing step's server logs on both nodes, lane drops
  fst=$(grep -oE 'step [0-9]+ \(([a-z0-9]+)\) failed' <<< "$endl" | sed -E 's/.*\(([a-z0-9]+)\).*/\1/'); EV=""
  case $fst in fab*) EV="fab step $fst failed" ;; esac
  LLOG=$(grep -oE 'END run .* logs \S+' "$L" 2> /dev/null | tail -1 | awk '{print $NF}')
  [ -n "$EV" ] || EV=$(grep -ahE "$RCCLP" "$L" ${LLOG:+$LLOG/step*_*.log} 2> /dev/null | grep -v 'NCCL_' | head -1 | cut -c1-200)
  if [ -z "$EV" ] && [ -n "$h" ] && [ -n "$fst" ]; then
    for hh in $H0 $H1; do EV=$(timeout 60 $SSH $hh "grep -ahE '$RCCLP' tp4mono/tp8s/b11/kf/logs/serve/${h}_$fst/server_n*.log 2> /dev/null | head -1" 2> /dev/null | cut -c1-200); [ -n "$EV" ] && { EV="${hh#*node-}: $EV"; break; }; done; fi
  [ -n "$EV" ] || { [ "$(wc -l < "$LEV")" -gt "$LEV0" ] && EV="lane event during the try: $(tail -n +$((LEV0 + 1)) "$LEV" | head -1 | cut -c1-160)"; }
  if [ -n "$EV" ]; then
    if [ $try -lt $NTRY ]; then RETRIES="$RETRIES try$try:${fst:-?}"; FABS="fab0 fab3 "
      say "RCCL/fabric failure in try $try (${fst:-step ?}): ${EV///} -> recover and retry [fab0 fab3 $REM] in ${E0_RETRY_S:-60} s"; sleep ${E0_RETRY_S:-60}; continue; fi
    RC=1; WHY="STOP: RCCL/fabric failure in try $try and no retry left ($NTRY tries): ${EV///}"; break; fi
  RC=1; WHY="STOP: try $try failed (rc $r${fst:+, step $fst}), not an RCCL/fabric failure: fatal under the lean policy"; break
done
[ -n "$WHY" ] || WHY="ALL DONE after $try tries"
say "$WHY${RETRIES:+ (retries:$RETRIES)}"
# 5. collect + results (every try's hold; a step that did not run leaves its files missing, reported). Per step: the latest
# hold that ran it. Arm = q step (SIM 0: REF, GSM8K) + bench step (SIM 1: sbench, proofs, RANKCAL).
RT=$OUT/.e0_results.tmp; : > "$RT"
ARMS="a:e0aq:e0a:bstt1f3:sgl_t1_fsup3_46a2cdf380.tgz 86c31575fbe0:yyq/tep8-serve-fsup 46a2cdf380:0e315d967291:bstack_t1_lmh.env
c:e0cq:e0c:bstt1fs1:sgl_t1_fsup3_fair_s1_3a662b5fdc.tgz d8f33b580c9e:yyq/tep8-serve-fair-s1 3a662b5fdc:c06be08a714c:bstack_t1_lmh_s1.env
d:e0dq:e0d:bstt1fs1e2:sgl_t1_fair_s1_ed2_89a14da857.tgz 04cc83eac74f:yyq/tep8-serve-fair-s1-ed2 89a14da857:4a1e3a4721a6:bstack_t1_s1_ed2.env
p:-:e0p:bstt1fs1:sgl_t1_fsup3_fair_s1_3a662b5fdc.tgz d8f33b580c9e:yyq/tep8-serve-fair-s1 3a662b5fdc:c06be08a714c:bstack_t1_lmh_s1.env"
FAIRL='DFlash simulated acceptance: a sampled batch runs the real verify (gathered logits, sampling accept), then the forced counts'
S1L='DFLASH sparse verify enabled for sampled batches with top_k <= 64.'
lsum() { [ -s "$1" ] && md5sum < "$1" | cut -c1-12 || echo none; }
declare -A SD  # step -> collected dir (latest hold that ran it)
for ht in $HIDS; do hid=${ht%%:*}; tr=${ht#*:}
  TL=$(ls "$OUT"/e0_try${tr}_*.log 2> /dev/null | head -1); LLOG=$(grep -oE 'END run .* logs \S+' "$TL" 2> /dev/null | tail -1 | awk '{print $NF}')
  { echo "#### hold $hid (try $tr): fabric probes"; grep -hE "FSMOKE|fsmoke .*(PASS|FAIL|ok)|RESULT fsmoke|step [0-9]+ \(fab[03]\)" "$TL" ${LLOG:+$LLOG/step*_*.log} 2> /dev/null | cut -c1-300 | head -20; } >> "$RT"
  for st in e0aq e0a e0cq e0c e0dq e0d e0p; do
    for n in 0 1; do
      h=$H0; [ $n = 1 ] && h=$H1; o=$OUT/logs/$hid/$st/n$n; mkdir -p "$o"; P="tp4mono/tp8s/b11/kf/logs/serve/${hid}_$st"
      timeout 900 $SCP -q "$h:$P/{session_n$n.log,server_n$n.log,kitchk_n$n.txt,rank_env_n$n.txt,cache_n$n.md5,cache_n${n}_end.md5}" "$o/" 2> /dev/null
      if [ $n = 0 ]; then timeout 300 $SCP -q "$h:$P/{sbench.txt,sbench.json,server_info_sb.json,gsm8k.txt}" "$o/" 2> /dev/null; timeout 300 $SCP -q -r "$h:$P/ref" "$o/" 2> /dev/null
      else timeout 300 $SCP -q "$h:$P/{rankcal_n1.txt,rankidle_n1.txt,n1_end.txt}" "$o/" 2> /dev/null; fi
    done
    if [ -s "$OUT/logs/$hid/$st/n0/session_n0.log" ]; then SD[$st]=$OUT/logs/$hid/$st; else rmdir "$OUT/logs/$hid/$st/n0" "$OUT/logs/$hid/$st/n1" "$OUT/logs/$hid/$st" 2> /dev/null; fi
  done
done
ocl() {  # ocl <dir> <suffix> <label>: one-cache n0 == n1 (WARN on a difference)
  local a=$1/n0/cache_n0$2.md5 b=$1/n1/cache_n1$2.md5 x y; x=$(lsum "$a"); y=$(lsum "$b")
  if [ "$x" = none ] || [ "$y" = none ]; then echo "WARN one-cache $3: list missing (n0 $x, n1 $y)"; elif [ "$x" = "$y" ]; then echo "one-cache $3: n0 == n1 $x"
  else echo "WARN one-cache $3: n0 $x != n1 $y (only n0 $(comm -23 <(sort "$a") <(sort "$b") | wc -l), only n1 $(comm -13 <(sort "$a") <(sort "$b") | wc -l) lines)"; fi; }
hinfo() {  # hinfo <step dir>: CE/ACA + lane-drop counts from the sampler log inside the step's session-log window (INFO only)
  [ -n "${SOAKF:-}" ] && [ -s "$SOAKF" ] || { echo "HEALTH INFO: no sampler log"; return; }
  python3 - "$1/n0/session_n0.log" "$SOAKF" <<'EOF'
import re, sys, datetime as dt
ts = [m[1] for l in open(sys.argv[1], errors="replace") if (m := re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) \[s5 node", l))]
if not ts: print("HEALTH INFO: no session timestamps"); sys.exit(0)
a, b = (dt.datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ") for x in (ts[0], ts[-1]))
cnt = {h: [0, 0, 0] for h in ("node-a0", "node-a1")}
for l in open(sys.argv[2], errors="replace"):
    p = l.split()
    if len(p) < 4 or p[0] != "SOAK" or p[1] not in cnt: continue
    try: t = dt.datetime.combine(a.date(), dt.time.fromisoformat(p[2]))
    except ValueError: continue
    if t < a - dt.timedelta(hours=12): t += dt.timedelta(days=1)
    if not (a <= t <= b): continue
    c = cnt[p[1]]; c[0] += 1; c[1] += "LANEDROP" in l; c[2] += sum(int(x) for x in re.findall(r"ACANEW\(\+(\d+)\)", l))
print(f"HEALTH INFO (not a gate) {a:%H:%M:%S}-{b:%H:%M:%S}Z: " + "; ".join(f"{h} samples {c[0]} lane-drop samples {c[1]} new ACA/CE lines {c[2]}" for h, c in cnt.items()))
EOF
}
stepblock() {  # stepblock <step>: the step's lines for the results file
  local st=$1 o=${SD[$1]:-} n f
  [ -n "$o" ] || { echo "== $st: no node-0 session log (step not run)"; return; }
  echo "== $st ($(basename "$(dirname "$o")")) n0 [$(ls "$o/n0" | tr '\n' ' ')] n1 [$(ls "$o/n1" | tr '\n' ' ')]"
  echo "  $(ocl "$o" "" start)"; echo "  $(ocl "$o" _end end)"; echo "  $(hinfo "$o")"
  grep -hE 'REF sha|REF_AL_SUMMARY|GSM8K|SBENCH (client|thru|cycle|steptime|prefill|flags|cfg)|E0PROOF|RESULT s5|launch->ready|STARTUP split|post-start compiles|CACHE GREW|cache .*digest|XCHK|transport:|XPORT n0|WARN transport|sglenv|fsup:|KITCHK union|session: PHASES|prof (decode|prefill) rc=' "$o/n0/session_n0.log" | cut -c1-400 | sed 's/^/  n0 /'
  grep -hE 'RESULT s5|XCHK|XPORT n1|WARN transport|fsup:|FSUP n1|RANKCAL|RANKTERM|KFD n1|own server pid|node 0 ended|one-cache end' "$o/n1/session_n1.log" 2> /dev/null | cut -c1-400 | sed 's/^/  n1 /'
  for n in 0 1; do f=$o/n$n/server_n$n.log; [ -s "$f" ] || continue
    echo "  n$n teardown: $(grep -c 'Scheduler teardown' "$f") step lines, $(grep -c 'Timeout (0:00:08)' "$f") stack dumps, $(grep -c 'Schedulers still alive' "$f") 'still alive'"; done
  [ "$(grep -lE -- '--admin-api-key [0-9a-f]{8}' "$o"/n0/* "$o"/n1/* 2> /dev/null | wc -l)" = 0 ] || echo "  WARN: a collected file carries a raw admin key (redaction miss): not quoted"
}
gsm() { grep -oE 'GSM8K \[M\] accuracy=[0-9.]+' "${SD[$1]:-/nonexistent}/n0/session_n0.log" 2> /dev/null | tail -1 | cut -d= -f2; }
refof() { grep -oE 'REF sha [0-9a-f]{16}' "${SD[$1]:-/nonexistent}/n0/session_n0.log" 2> /dev/null | tail -1 | awk '{print $3}'; }
GA=$(gsm e0aq); REFA=$(refof e0aq); REFC=$(refof e0cq)
while IFS=: read -r arm qs bs kit tgz br lst envf; do
  q=""; [ "$qs" = - ] || q=${SD[$qs]:-}; o=${SD[$bs]:-}
  [ -z "$q" ] && [ -z "$o" ] && { echo "#### arm $arm ($qs / $bs): not run" >> "$RT"; continue; }
  # REF gate (q step, SIM 0, T 0): c and d token-exact vs a (HARD, TP8K2 15:52Z); d vs c reported as info
  REF=$(grep -oE 'REF sha [0-9a-f]{16}' "${q:-/nonexistent}/n0/session_n0.log" 2> /dev/null | tail -1 | awk '{print $3}')
  case $arm in a) RG="REF a ${REF:-none} (reference, SIM 0)";; p) RG="REF n/a (prof step)";;
    *) if [ -z "$REF" ]; then RG="REF GATE $arm FAIL: no REF sha ($qs not run or no REF)"; elif [ -z "$REFA" ]; then RG="REF GATE $arm NO-REF: arm a has no REF sha ($arm $REF)";
       elif [ "$REF" = "$REFA" ]; then RG="REF GATE $arm PASS: $REF == a (token-exact, 8 prompts T 0, SIM 0)"; else RG="REF GATE $arm FAIL: $REF != a $REFA (HARD: arm VOID)"; fi
       [ "$arm" = d ] && { [ -z "$REF" ] || [ -z "$REFC" ] && RG="$RG | d vs c n/a (c ${REFC:-none})" || { [ "$REF" = "$REFC" ] && RG="$RG | d vs c: == (info)" || RG="$RG | d vs c: != c $REFC (info)"; }; } ;; esac
  # GSM8K (q step): > 2.0 points below arm a -> NOT TRAIN-ELIGIBLE (GSM8K)
  G=$(gsm "$qs"); GL=$(grep -hE 'GSM8K' "${q:-/nonexistent}/n0/session_n0.log" 2> /dev/null | tail -1 | sed -E 's/^[^ ]+ \[s5 node 0\] //' | cut -c1-300)
  if [ "$arm" = p ]; then GG="GSM8K n/a (prof step)"; elif [ -z "$G" ]; then GG="GSM8K gate $arm n/a: ${GL:-no GSM8K line}"
  elif [ "$arm" = a ]; then GG="GSM8K a accuracy $G (control)"; elif [ -z "$GA" ]; then GG="GSM8K gate $arm n/a: arm a has no accuracy ($arm $G)"
  else GG=$(python3 -c 'import sys; a, x = float(sys.argv[1]), float(sys.argv[2]); d = (x - a) * 100
print(f"GSM8K gate {sys.argv[3]} " + ("NOT TRAIN-ELIGIBLE (GSM8K)" if d < -2.0 else "ok") + f": {x:.3f} vs a {a:.3f} ({d:+.1f} points; flag below -2.0)")' "$GA" "$G" "$arm"); fi
  # proofs (bench step, SIM 1, AgentX sampling)
  if [ -n "$o" ]; then
    FR=$(cat "$o/n0/server_n0.log" "$o/n1/server_n1.log" 2> /dev/null | grep -aF "$FAIRL" | grep -oE ' TP[0-9]+ ' | tr -d ' ' | sort -uV | tr '\n' ' '); FRN=$(echo $FR | wc -w)
    S1N=$(grep -aF "$S1L" "$o/n0/server_n0.log" 2> /dev/null | grep -cE '^\[[^]]* TP0 ')
    SVC=$(grep -oE 'dflash_sparse_verify_ct=[0-9a-z]+' "$o/n0/session_n0.log" | tail -1 | cut -d= -f2); VCC=$(grep -oE 'bench_verify_ct_client=[0-9?]+' "$o/n0/session_n0.log" | tail -1 | cut -d= -f2)
    case $arm in
      a) [ "$FRN" = 0 ] && [ "$S1N" = 0 ] && PV="PROOF a PASS: no fair line, no S1 line" || PV="PROOF a FAIL: fair ranks [$FR] S1 lines $S1N (control must show neither)" ;;
      c) [ "$S1N" -ge 1 ] && [ "${SVC:-0}" -gt 0 ] 2> /dev/null && PV="PROOF c PASS: TP0 S1 line x$S1N, dflash_sparse_verify_ct=$SVC (client bench verify_ct $VCC)" || PV="PROOF c FAIL: TP0 S1 lines $S1N dflash_sparse_verify_ct=${SVC:-absent}" ;;
      d) rk8() { cat "$o/n0/server_n0.log" "$o/n1/server_n1.log" 2> /dev/null | grep -aF "$1" | grep -aF "${2:-}" | grep -oE ' TP[0-9]+ ' | sort -u | wc -l; }
         EDN=$(rk8 'DFlash2 E-D: draft inbox on (deadline 5 s)'); EVN=$(rk8 'DFlash2 E-V: verify inbox on (deadline 5 s)')
         HSR=$(cat "$o/n0/server_n0.log" "$o/n1/server_n1.log" 2> /dev/null | grep -acF 'Host stamp ring on'); SSD=$(cat "$o/n0/server_n0.log" "$o/n1/server_n1.log" 2> /dev/null | grep -acF 'side stream (SGLANG_MUSE_APPEND_SIDE): True')
         PGW=$(cat "$o/n0/server_n0.log" "$o/n1/server_n1.log" 2> /dev/null | grep -aoE 'DFlash2 poll gate: startup window closed at decode cycle [0-9]+' | sort | uniq -c | tr -s ' ' | tr '\n' ';')
         K1=$(rk8 "first ('draft forward', 1, True, 'argmax')" 'deadline 5 s'); K2=$(rk8 "first ('verify forward', 1, True)" 'deadline 5 s'); K3=$(rk8 "first ('draft forward', 1, True, 'sparse')" 'deadline 5 s')
         SSB=$(cat "$o/n0/server_n0.log" "$o/n1/server_n1.log" 2> /dev/null | grep -aoE 'steady-state barriers [0-9]+' | awk '{print $3}' | sort -n | tail -1)
         FAT=$(cat "$o/n0/server_n0.log" "$o/n1/server_n1.log" 2> /dev/null | grep -acE 'poll ERR|guard stop')
         X="E-D inbox $EDN/8, E-V inbox $EVN/8, stamp ring $HSR, side stream True $SSD, startup window [${PGW:-none}], first sampled keys argmax $K1/8 verify $K2/8 sparse $K3/8 (deadline 5 s), max steady-state barriers ${SSB:-none} (expect <= 6), TP0 S1 x$S1N, dflash_sparse_verify_ct=${SVC:-absent}"
         if [ "$FAT" -gt 0 ]; then PV="PROOF d FAIL (FATAL: $FAT poll ERR / guard stop line(s)): $X"
         elif [ "$EDN" = 8 ] && [ "$EVN" = 8 ] && [ "$HSR" -ge 1 ] && [ "$SSD" -ge 1 ] && [ -n "$PGW" ] && [ "$K1" = 8 ] && [ "$K2" = 8 ] && [ "$K3" = 8 ] && [ "$S1N" -ge 1 ] && [ "${SVC:-0}" -gt 0 ] 2> /dev/null; then PV="PROOF d PASS: $X"
         else PV="PROOF d FAIL: $X"; fi ;;
      p) PV="PROOF p (A1 prof step, arm c config): TP0 S1 line x$S1N" ;;
    esac
    [ "$arm" != a ] && [ "$FRN" -gt 0 ] && PV="$PV | FLAG: fair line on $FRN rank(s) [$FR] in the S1 arm (top_p < 1 or top_k > 64?)"
    RCAL=$(grep -m1 'RANKCAL' "$o/n1/session_n1.log" 2> /dev/null | cut -c1-420)
  else PV="PROOF $arm n/a: $bs not run"; RCAL=""; fi
  { echo "#### arm $arm [$kit] q=$qs bench=$bs"; echo "  $RG"; echo "  $GG"; echo "  $PV"; echo "  RANKCAL sample: ${RCAL:-none}"
    [ "$qs" = - ] || stepblock "$qs"; stepblock "$bs"; } >> "$RT"
  M=$OUT/RUN_MANIFEST_E0_arm${arm}_$(basename "$(dirname "${o:-$q}")").txt
  { echo "RUN_MANIFEST E0 arm $arm (chain_e0 v2, TP8S P1, node-a0 node 0 + node-a1 node 1, TEP8 c=1): q step $qs ${q:+($(basename "$(dirname "$q")"))} bench step $bs ${o:+($(basename "$(dirname "$o")"))}"
    echo "image $IMG id $IMGID"
    echo "kit $kit: overlay $tgz, branch $br, file list $lst, kit dir forge/kit/$kit"
    echo "sglang env $envf md5 $(lsum "$S/$envf"); mono env tep8_s5_b_mono_d5.env md5 $(lsum "$S/tep8_s5_b_mono_d5.env") (MUSE_DEADLINE_S=5); env tep8_s5_b.env $(lsum "$S/tep8_s5_b.env") startup tep8_s5_b_startup.env $(lsum "$S/tep8_s5_b_startup.env")"
    echo "session tep8_s5_session.sh $SESM (v10); sbench.py $(lsum "$S/sbench.py"); prof_client.py $(lsum "$S/prof_client.py"); kfdmon.py $(lsum "$S/kfdmon.py"); stage_e0.sh $(lsum "$D/stage_e0.sh"); chain_e0.sh $(lsum "$D/chain_e0.sh")"
    echo "S5_XCHK=1 S5_RUN_ONLY=0 cache srv8train1_B_tep8_rel1_6a64099; q step SIM 0 (REF + GSM8K), bench step SIM 1 (4.05); fsup3 S5_FSUP=1; admin key per step (redacted, hold dir only); sbench sampling agentx (T 1.0 top_k 64 top_p 1.0)"
    echo "health policy: lean (TP8S 15:45Z, user): no lane / CE wait, no CE-burst stop, no XN1_GATE, no per-hold parity / expect; fab probes once + after an RCCL/fabric failure (retries:${RETRIES:- none}); CE/ACA + lane counts = info"
    GDM=$(grep -ohE 'GSM8K start: dataset \S+ md5 [0-9a-f]{12}' "${q:-/nonexistent}/n0/session_n0.log" 2> /dev/null | tail -1 | sed 's/GSM8K start: dataset //')
    echo "GSM8K dataset: ${GDM:-none} (want md5 $GSMW$([ -n "$GDM" ] && { [ "${GDM##* }" = "${GSMW:0:12}" ] && echo ': match' || echo ': MISMATCH'; }))${GL:+ | $GL}"
    echo "$RG"; echo "$GG"; echo "$PV"; echo "RANKCAL sample: ${RCAL:-none}"
    for x in $q $o; do echo "-- $(basename "$x") ($(basename "$(dirname "$x")"))"; ocl "$x" "" start; ocl "$x" _end end; hinfo "$x"
      grep -hE 'XCHK|cache .*digest|transport:|XPORT n0|WARN transport|GSM8K \[M\]|REF sha|REF_AL_SUMMARY|SBENCH (client|thru|cycle|steptime)' "$x/n0/session_n0.log" | cut -c1-400 | sed 's/^/n0 /'
      grep -hE 'XCHK|XPORT n1|WARN transport' "$x/n1/session_n1.log" 2> /dev/null | cut -c1-300 | sed 's/^/n1 /'; done
  } | sed -E 's/--admin-api-key [0-9a-f]{8,}/--admin-api-key <redacted>/g' > "$M.tmp" && mv "$M.tmp" "$M"
done <<< "$ARMS"
if [ -n "${SD[e0p]:-}" ]; then  # A1 (TP8S 15:33Z): node 0's traces to this workstation (TP8K2 -> R6K)
  hp=$(basename "$(dirname "${SD[e0p]}")"); AT=$OUT/a1_traces/$hp; mkdir -p "$AT"
  timeout 1200 $SCP -q -r "$H0:tp4mono/tp8s/b11/kf/logs/serve/${hp}_e0p/traces" "$AT/" 2> /dev/null
  echo "A1 TRACE ($hp e0p, arm c config, prof_client --sampling agentx, decode ISL 120720, 25 steps, GPU-only): $AT/traces ($(find "$AT" -type f 2> /dev/null | wc -l) files, $(du -sh "$AT" 2> /dev/null | cut -f1)); $(grep -hE 'prof decode rc=' "${SD[e0p]}/n0/session_n0.log" | tail -1 | cut -c1-260)" >> "$RT"
else echo "A1 TRACE: none (e0p not run or no session log; WARN, non-fatal)" >> "$RT"; fi
$SCP -q "$H1:$KD/kfd_cal.txt" "$OUT/kfd_cal_pod-08.txt" 2> /dev/null && echo "kfdmon RANKCAL (host, node-a1): $(wc -l < "$OUT/kfd_cal_pod-08.txt") lines; first: $(head -1 "$OUT/kfd_cal_pod-08.txt" | cut -c1-240)" >> "$RT"
echo "lane / fabric events during the chain (INFO, log only): $(wc -l < "$LEV") ($(basename "$LEV"))" >> "$RT"
mv "$RT" "$OUT/e0_results.txt"; cleanup
R=$OUT/e0_results.txt
say "e0_results.txt: REF $(grep -c 'REF GATE .* PASS' "$R") PASS / $(grep -c 'REF GATE .* FAIL' "$R") FAIL; GSM8K $(grep -c 'GSM8K \[M\]' "$R") runs, $(grep -c 'GSM8K SKIPPED' "$R") skipped, $(grep -c 'NOT TRAIN-ELIGIBLE' "$R") not eligible; proofs $(grep -c '  PROOF . PASS' "$R") PASS / $(grep -c '  PROOF . FAIL' "$R") FAIL; $(grep -c 'SBENCH cycle' "$R") cycle lines; one-cache $(grep -c '  one-cache' "$R") == / $(grep -c 'WARN one-cache' "$R") WARN; manifests $(ls "$OUT"/RUN_MANIFEST_E0_* 2> /dev/null | wc -l); logs $OUT/logs"
grep -E '^  (REF|GSM8K|PROOF)|^A1 TRACE' "$R" | cut -c1-400 | sed 's/^/  /'
say "CHAIN_E0 DONE rc=$RC ($WHY${RETRIES:+; retries:$RETRIES}) holds${HIDS:- none}"
exit $RC
