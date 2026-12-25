#!/bin/bash
# chain_xag.sh [--dry-print] (TP8S2 12-24 18:xZ): DRH H1 "xag" (kit lanes/DRH/xfab_ag/KIT_XAG.txt 142d151b6fb2) on node-a0 (node 0)
# + node-a1 (node 1), chain_e0.sh v2.5 a999133801b1's flow trimmed to this one arm. NO retry anywhere (main 18:1xZ: XFAB's first pod
# cross-node probe; the 12-22 pod 4+4 smoke ended in a reboot + a dead-SMU GPU): any fault, hang, gate miss or failed step = STOP
# and report; nothing is killed (one-SIGTERM rule stays with the operator).
#  0. window 14:30-02:05Z; pins: the staged payload (lanes/TP8S2/stage_xag/x) + the TP8S assets this arm reuses (session v10
#     b18d3ad54d68, sglenv s1 651ee8f8264d, pfchk_b58 de75a9703e99, stage_xag.sh, xag_health.sh)
#  1. install (temp + mv; an existing different copy = STOP) + push58 EXACTLY the xag paths; model presence on both nodes
#  2. step 0: CPU dry-run on node-a0 (kf/tp8s/xag_dry0.sh: xfab_dryrun.py in the 12-15 image, --network none, no GPU) -> DRY_XAG PASS
#  3. CPU preflight (pfchk_b58.sh, the session's own preflight) of xagq's exact env on both nodes: T1CHK, KITCHK union 51/51,
#     fsup, sglenv s1, mono env d5_xag, transport fabric CUMEM=1 MNNVL=1, no raw admin key
#  4. quiet (no other node-a0/08 coordinator here, no yyq_xl_ / yyq_tp8s_ container on either node) + read-only health PRE
#     (xag_health.sh; any GPU event in the last 30 min, SMU not answering, or a GPU process = STOP)
#  5. hold A (stage_xag "fab0 fab3 xagp8 xagp8dl", id tp8s_s5xag_XAGP_*): fabric probes + XFAB x8 + x8dl. FAIL = no server.
#  6. read-only health POST (kernel log since hold A's start): any GPU event = STOP
#  7. hold B (stage_xag "xagq xag [xagprof]" (XAG_PROF=1 adds xagprof), id tp8s_s5xag_XAGS_*); kfdmon on node-a1 (RANKTERM)
#  8. collect + gates -> xag/xag_results.txt: probes, xfab on/off, REF == 1c7c6aaf0fab77e8, GSM8K-200 >= 0.945, rank env XFAB
#     words, deadline 5 s on n0 + n1, cache growth (xag_pre CACHEGROW), one-cache n0 == n1 (info), SBENCH vs arm c (5.406 / 5.530 ms,
#     742.2 tok/s/user, accept 4.05): KEEP iff all gates green and cycle median <= 5.376 ms; else DROP / VOID.
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H0=${NODE_A0_SSH}; H1=${NODE_A1_SSH}
SX=${XAG_SX:-${WS}/tp4mono/campaign/lanes/TP8S2/stage_xag/x/forge}; B=$D/bundle/x/forge; S=$B/work/s5
OUT=$D/xag; mkdir -p "$OUT"; SSH="ssh $SSHO"; SCP="scp -O $SSHO"
say() { echo "[chain_xag $(date -u +%T)] $*"; }
umin() { echo $(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); }
inwin() { local m; m=$(umin); [ $m -ge 870 ] || [ $m -lt 125 ]; }
DRY=0; [ "${1:-}" = --dry-print ] && DRY=1
[ $DRY = 1 ] || inwin || { say "refusing: $(date -u +%T) is outside 14:30Z-02:05Z (node-a0/08 window)"; exit 6; }
want() { [ "$(md5sum < "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || { say "STOP: $1 md5 $(md5sum < "$1" 2> /dev/null | cut -c1-12) != $2"; exit 3; }; }
# 0. pins
TR=s5trees/drhxag_1811fb9
want "$SX/$TR/sgl_amd_mono/common/xfab.py" 29db0e5ea468; want "$SX/$TR/sgl_amd_mono/common/xfab_kernels.py" 40e4409dc790
want "$SX/$TR/sgl_amd_mono/common/xfab_layout.py" 645cef059ad8; want "$SX/$TR/test/kernels/xfab_probe.py" ca057959d9d1
want "$SX/$TR/test/kernels/xfab_cpuc.py" b58fb4c95bb6
diff -rq -x __pycache__ -x TREE_ID -x xfab.py -x xfab_kernels.py -x xfab_layout.py -x xfab_cpuc.py -x xfab_probe.py "$B/s5trees/tep8_rel1_6a64099" "$SX/$TR" > /dev/null || { say "STOP: staged tree != rel1 6a64099 + the 5 xfab files"; exit 3; }
want "$SX/kit/bstxag.files.md5" 157e3ea88238; ( cd "$SX/kit/bstxag" && sed 's|  sglang/python/|  python/|' ../bstxag.files.md5 | md5sum -c --quiet ) || { say "STOP: staged kit bstxag != its md5 list"; exit 3; }
want "$SX/kit/bstxag/python/sglang/srt/distributed/parallel_state.py" 88d64687901c; want "$SX/kit/bstxag/python/sglang/srt/kernel_plugins/amd/binding.py" 4e5eadf6eb4d
want "$SX/work/s5/tep8_s5_b_mono_d5_xag.env" 27bc07ccecee; want "$SX/tp8s/xag/xfab_dryrun.py" 836aa4b2eb20; want "$SX/tp8s/xag/run_xfab_xnode.sh" 24aed6592504
want "$SX/tp8s/xag_pre.sh" "d4ab5feaeaa0"; want "$SX/tp8s/xag_probe.sh" "ed0846a3383f"; want "$SX/tp8s/xag_dry0.sh" "22c2c24411cf"
want "$D/stage_xag.sh" "13623283bfee"; want "$D/xag_health.sh" "2978aa08e550"
want "$S/tep8_s5_session.sh" b18d3ad54d68; want "$S/bstack_t1_lmh_s1.env" 651ee8f8264d; want "$S/tep8_s5_b_mono_d5.env" d924f6c7f285
want "$D/pfchk_b58.sh" de75a9703e99; [ -s "$B/tp8s/mres.sh" ] && [ -s "$B/tp8s/m816_files.txt" ] || { say "STOP: bundle tp8s/mres.sh / m816_files.txt missing"; exit 3; }
grep -q "^MUSE_DEADLINE_CAP_S = 5.0" "$SX/kit/bstxag/python/sglang/srt/kernel_plugins/amd/binding.py" || { say "STOP: kit bstxag has no 5 s deadline clamp (binding.py)"; exit 3; }
PATHS="forge/$TR forge/kit/bstxag forge/work/s5/tep8_s5_b_mono_d5_xag.env forge/tp8s/xag_pre.sh forge/tp8s/xag_probe.sh forge/tp8s/xag_dry0.sh forge/tp8s/xag"
PROF=""; [ "${XAG_PROF:-0}" = 1 ] && PROF=" xagprof"
if [ $DRY = 1 ]; then
  echo "== chain_xag plan (no install, no push, no node access). pins OK. push: $PATHS"
  echo "== step 0: ssh node-a0 bash ~/tp4mono/tp8s/b11/kf/tp8s/xag_dry0.sh -> DRY_XAG PASS required (DRY_ALL printed, expected FAIL on overlay + hook 7: arm c's sequence_parallel.py)"
  echo "== pfchk xagq env on both nodes; quiet; health PRE (30 min); hold A; health POST; hold B; collect + gates; NO retry"
  echo "== hold A:"; S5_STEPS="fab0 fab3 xagp8 xagp8dl" bash "$D/stage_xag.sh" --dry-print
  echo "== hold B:"; S5_STEPS="xagq xag$PROF" bash "$D/stage_xag.sh" --dry-print; exit $?
fi
pgrep -f 'xl/xlock_a0\.sh' > /dev/null && { say "STOP: another xlock coordinator runs here"; exit 3; }
# 1. install + push
inst() {  # inst <src> <dst>: file or dir, temp + mv; an existing different copy = STOP
  if [ -e "$2" ]; then diff -rq -x __pycache__ "$1" "$2" > /dev/null || { say "STOP: $2 exists and differs from the staged copy"; exit 3; }; return 0; fi
  mkdir -p "$(dirname "$2")"; cp -a "$1" "$(dirname "$2")/.$(basename "$2").xagtmp" && mv "$(dirname "$2")/.$(basename "$2").xagtmp" "$2" || { say "STOP: install $2"; exit 3; }; }
inst "$SX/$TR" "$B/$TR"; inst "$SX/kit/bstxag" "$B/kit/bstxag"; inst "$SX/work/s5/tep8_s5_b_mono_d5_xag.env" "$S/tep8_s5_b_mono_d5_xag.env"
for f in xag_pre.sh xag_probe.sh xag_dry0.sh xag; do inst "$SX/tp8s/$f" "$B/tp8s/$f"; done
( cd "$B/kit/bstxag" && sed 's|  sglang/python/|  python/|' "$SX/kit/bstxag.files.md5" | md5sum -c --quiet ) || { say "STOP: installed kit bstxag != its md5 list"; exit 3; }
bash "$D/push58.sh" $PATHS > "$OUT/push_xag.out" 2>&1; r=$?; say "PUSH rc=$r: $(tail -1 "$OUT/push_xag.out" | cut -c1-200)"; [ $r = 0 ] || { say "STOP: push ($OUT/push_xag.out)"; exit 3; }
for h in $H0 $H1; do mo=$($SSH $h 'for m in Muse-Spark-Open-816B-A42B-Quark-MXFP4 Muse-Spark-Open-DFlash2; do d=~/tp4mono/tp8s/models/$m; [ -s $d/config.json ] && [ -d "$(readlink -f $d)" ] || { echo "MISSING $m ($(readlink $d))"; continue; }; echo "OK $m -> $(readlink -f $d) files $(find -L $d -type f | wc -l)"; done' 2>&1)
  say "MODEL ${h#*node-}: $(echo "$mo" | tr '\n' ' ' | sed "s/${HOST_DOMAIN:-.example}//g")"; [ "$(echo "$mo" | grep -c '^OK')" = 2 ] || { say "STOP: model / bind source on ${h#*node-}"; exit 3; }; done
# 2. step 0 (CPU dry-run on node-a0)
timeout 700 $SSH $H0 'bash ~/tp4mono/tp8s/b11/kf/tp8s/xag_dry0.sh' > "$OUT/dry0.out" 2>&1
grep -E '^(DRY |DRY_ALL|DRY_XAG|XAGDRY)' "$OUT/dry0.out" | cut -c1-260 | sed 's/^/  /'
grep -q '^DRY_XAG PASS' "$OUT/dry0.out" || { say "STOP: step 0 DRY_XAG not PASS ($OUT/dry0.out)"; exit 3; }
# 3. CPU preflight (the session's own preflight, xagq's exact env) on both nodes
for h in $H0 $H1; do $SCP -q "$D/pfchk_b58.sh" "$h:tp4mono/tp8s/.pfchk_b58.sh.new" && $SSH $h 'mv ~/tp4mono/tp8s/.pfchk_b58.sh.new ~/tp4mono/tp8s/pfchk_b58.sh' || { say "STOP: pfchk_b58.sh copy to $h"; exit 3; }; done
PB="S5_TREE=$TR S5_ENV=tep8_s5_b.env S5_STARTUP=tep8_s5_b_startup.env S5_MONO_ENV=tep8_s5_b_mono_d5_xag.env S5_CACHE_TAG=srv8xag_B S5_SEED= S5_PHASES=smoke,ref,gsm8k S5_SIM=0 S5_RUN_ONLY=0 S5_AKEY=1 S5_AKDIR=/tmp S5_FSUP=1 S5_N1_STOPN=100 S5_XPORT=fabric S5_NCHAN=unset S5_PFGRAPH=1 S5_PROF_ISL=120720 S5_PFCHK_PY=work/s5/t1chk.py S5_PFCHK_ARG=t1 S5_KIT=bstxag S5_SGLENV=bstack_t1_lmh_s1.env"
timeout 960 $SSH $H0 "PF_TAG=xagq PF_STEP=xagq bash ~/tp4mono/tp8s/pfchk_b58.sh 0 $PB" > "$OUT/pfchk_xagq_n0.out" 2>&1 &
timeout 960 $SSH $H1 "PF_TAG=xagq PF_STEP=xagq bash ~/tp4mono/tp8s/pfchk_b58.sh 1 $PB" > "$OUT/pfchk_xagq_n1.out" 2>&1 &
wait
ok=1; for n in 0 1; do f=$OUT/pfchk_xagq_n$n.out
  grep -E 'T1CHK RESULT|KITCHK (union|mismatch)|fsup:|sglenv|transport:|mono env|PFCHK END|S5 STOP|refusing' "$f" | cut -c1-200 | sed "s/^/  [pf n$n] /"
  grep -q "T1CHK RESULT arm=t1 PASS" "$f" && grep -q 'PFCHK END .* rc=0 ' "$f" || { say "pfchk n$n: T1CHK / rc not PASS"; ok=0; }
  grep -q "KITCHK union PASS n=51 kit=51 carry=0 " "$f" || { say "pfchk n$n: no KITCHK union PASS n=51 kit=51 carry=0"; ok=0; }
  grep -q "fsup: SGLANG_FOLLOWER_SUPERVISOR=1" "$f" || { say "pfchk n$n: no fsup line"; ok=0; }
  grep "sglenv bstack_t1_lmh_s1.env md5 651ee8f8264d: " "$f" | grep -q SGLANG_OPT_DFLASH_SPARSE_VERIFY=1 || { say "pfchk n$n: sglenv s1 line"; ok=0; }
  grep -q "mono env tep8_s5_b_mono_d5_xag.env" "$f" || { say "pfchk n$n: mono env d5_xag not in use"; ok=0; }
  grep -q "transport: S5_XPORT=fabric .*CUMEM=1 MNNVL=1" "$f" || { say "pfchk n$n: transport not fabric CUMEM=1 MNNVL=1"; ok=0; }
  ! grep -qE -- '--admin-api-key [0-9a-f]{8}' "$f" || { say "pfchk n$n: raw admin key in output"; ok=0; }; done
[ $ok = 1 ] || { say "STOP: pfchk xagq not PASS"; exit 3; }; say "pfchk xagq PASS on both nodes"
# 4. quiet + health PRE
quiet() { local i h n bad
  for i in $(seq 1 ${XAG_WAIT_N:-120}); do bad=""
    n=$(pgrep -af 'xl/xlock_a0\.sh' 2> /dev/null | grep -cE 'node-a[58]'); [ "${n:-0}" = 0 ] || bad="$bad local-xlock:$n"
    for h in $H0 $H1; do n=$($SSH $h 'l=$(docker ps --format "{{.Names}}") || exit 1; echo "N=$(grep -cE "^yyq_(xl|tp8s)_" <<< "$l")"' 2> /dev/null)
      [ "${n%% *}" = N=0 ] || bad="$bad ${h#*node-}:[${n:-ssh failed}]"; done
    [ -z "$bad" ] && return 0; [ $((i % 8)) = 1 ] && say "waiting: other hold / compile:${bad///}"; sleep 15; done
  say "STOP: another hold / compile still live after $(( ${XAG_WAIT_N:-120} * 15 / 60 )) min:${bad///}"; return 1; }
quiet || exit 3
bash "$D/xag_health.sh" pre "$(date -u -d '-30 min' '+%F %T')" > "$OUT/health_pre.txt" 2>&1; r=$?; grep -E 'XAGHEALTH|HEALTH_(BAD|PROC|EV|SSH)|SMU' "$OUT/health_pre.txt" | cut -c1-220 | sed 's/^/  /'
[ $r = 0 ] && ! grep -q 'HEALTH_PROC' "$OUT/health_pre.txt" || { say "STOP: health PRE not clean (rc $r): no probe on these nodes"; exit 3; }
# 5. hold A (probes)
TA=$(date -u '+%F %T'); LA=$OUT/xag_holdA_$(date -u +%H%M).log; say "hold A: fab0 fab3 xagp8 xagp8dl -> $(basename "$LA")"
S5_STEPS="fab0 fab3 xagp8 xagp8dl" S5_TAG=XAGP bash "$D/stage_xag.sh" > "$LA" 2>&1; ra=$?
HA=$(grep -m1 -oE "tp8s_s5xag_XAGP_[0-9]{4}_[0-9]{6}" "$LA"); LLA=$(grep -oE 'END run .* logs \S+' "$LA" | tail -1 | awk '{print $NF}')
say "hold A rc=$ra ${HA:-no id}: $(grep -E 'END run|refusing' "$LA" | tail -1 | cut -c1-240)"
{ echo "#### hold A ${HA:-?} rc=$ra (probes)"; grep -hE "FSMOKE VERDICT|XAGP |RESULT (build|check|graph_eq_eager|skew|time|deadline|diag|judge)|XF_(PASS|FAIL|STUCK)|RCCL_XNODE|Traceback|fault" ${LLA:+$LLA/step*_*.log} 2> /dev/null | cut -c1-260 | awk '!s[$0]++'; } > "$OUT/xag_probe_results.txt"
grep -E "XAGP x8(dl)? (PASS|FAIL)|XF_(PASS|FAIL|STUCK)|RCCL_XNODE " "$OUT/xag_probe_results.txt" | cut -c1-200 | sed 's/^/  /'
bash "$D/xag_health.sh" post "$TA" > "$OUT/health_post.txt" 2>&1; rh=$?; grep -E 'XAGHEALTH|HEALTH_(BAD|EV|SSH)|SMU' "$OUT/health_post.txt" | cut -c1-220 | sed 's/^/  /'
[ $rh = 0 ] || { say "STOP: health POST not clean after the probes (rc $rh): report to main; nothing killed"; exit 4; }
case $(grep -E 'END run' "$LA" | tail -1) in *"possible hang"*|*"not done"*|*HANG*) say "STOP: hold A reported a hang; ranks left as they are; report to main"; exit 4;; esac
[ $ra = 0 ] && grep -q '^XAGP x8 PASS node 0' "$OUT/xag_probe_results.txt" && grep -q '^XAGP x8dl PASS node 0' "$OUT/xag_probe_results.txt" || { say "STOP: probe hold failed (rc $ra; XAGP x8 / x8dl PASS lines $(grep -cE '^XAGP x8(dl)? PASS' "$OUT/xag_probe_results.txt")/2): no server (KIT_XAG step 1)"; exit 1; }
# 6-7. hold B (servers)
quiet || exit 3
KD=tp4mono/tp8s/b11/kf/logs/serve/kfdmon; m=$(umin); if [ $m -ge 870 ]; then ENDE=$(date -u -d "$(date -u -d '+1 day' +%F) 02:25:00" +%s); else ENDE=$(date -u -d "$(date -u +%F) 02:25:00" +%s); fi
kfdstart() {  # kfdmon on node-a1's host for the session's RANKTERM; prefix yyq_xl_tp8s_s5 covers s5e0 and s5xag holds
  $SSH $H1 "mkdir -p ~/$KD && p=\$(cat ~/$KD/kfdmon.pid 2> /dev/null); if [ -n \"\$p\" ] && kill -0 \$p 2> /dev/null && grep -qa kfdmon.py /proc/\$p/cmdline; then if tr '\\0' ' ' < /proc/\$p/cmdline | grep -qE -- '--ctr-prefix (yyq_xl_tp8s_s5 |yyq_xl_tp8s_s5xag)'; then echo kfdmon already running pid \$p with a covering prefix; exit 0; fi; touch ~/$KD/STOP; for i in \$(seq 1 20); do kill -0 \$p 2> /dev/null || break; sleep 1; done; echo kfdmon pid \$p stopped via STOP (prefix did not cover s5xag); fi; rm -f ~/$KD/STOP; nohup setsid python3 ~/tp4mono/tp8s/b11/kf/work/s5/kfdmon.py --out ~/$KD --ctr-prefix yyq_xl_tp8s_s5 --until $ENDE > ~/$KD/kfdmon_\$(date -u +%H%M%S).out 2>&1 < /dev/null & echo \$! > ~/$KD/kfdmon.pid; echo kfdmon pid \$!" 2>&1 | sed "s/^/  [node-a1 $(date -u +%T)] /"; }
LB=$OUT/xag_holdB_$(date -u +%H%M).log; say "hold B: xagq xag$PROF -> $(basename "$LB")"
S5_STEPS="xagq xag$PROF" S5_TAG=XAGS bash "$D/stage_xag.sh" > "$LB" 2>&1 & SP=$!; KS=0
while kill -0 $SP 2> /dev/null; do [ $KS = 0 ] && grep -qE 'nodes hold their GPUs|pre-go condition met' "$LB" && { kfdstart; KS=1; }; sleep 5; done
wait $SP; rb=$?; HB=$(grep -m1 -oE "tp8s_s5xag_XAGS_[0-9]{4}_[0-9]{6}" "$LB")
say "hold B rc=$rb ${HB:-no id}: $(grep -E 'END run|refusing' "$LB" | tail -1 | cut -c1-240)"
# 8. collect + gates
RT=$OUT/.xag_results.tmp; cat "$OUT/xag_probe_results.txt" > "$RT"; echo "#### hold B ${HB:-?} rc=$rb" >> "$RT"
declare -A SD
for st in xagq xag xagprof; do [ -n "$HB" ] || break
  for n in 0 1; do h=$H0; [ $n = 1 ] && h=$H1; o=$OUT/logs/$HB/$st/n$n; mkdir -p "$o"; P="tp4mono/tp8s/b11/kf/logs/serve/${HB}_$st"
    timeout 900 $SCP -q "$h:$P/{session_n$n.log,server_n$n.log,kitchk_n$n.txt,rank_env_n$n.txt,cache_n$n.md5,cache_n${n}_end.md5}" "$o/" 2> /dev/null
    [ $n = 0 ] && { timeout 300 $SCP -q "$h:$P/{sbench.txt,sbench.json,server_info_sb.json,gsm8k.txt}" "$o/" 2> /dev/null; timeout 300 $SCP -q -r "$h:$P/ref" "$o/" 2> /dev/null; }
    [ $n = 0 ] && [ $st = xagprof ] && timeout 1200 $SCP -q -r "$h:$P/traces" "$o/" 2> /dev/null; done
  [ -s "$OUT/logs/$HB/$st/n0/session_n0.log" ] && SD[$st]=$OUT/logs/$HB/$st; done
LLB=$(grep -oE 'END run .* logs \S+' "$LB" | tail -1 | awk '{print $NF}')
G=1; gate() { if [ "$1" = ok ]; then echo "  GATE ok   $2"; else echo "  GATE FAIL $2"; G=0; fi; }
{ q=${SD[xagq]:-}; b=${SD[xag]:-}
  echo "== xag_pre (in-hold gates)"; grep -hE "XAGPRE" ${LLB:+$LLB/step*_*.log} 2> /dev/null | cut -c1-260 | awk '!s[$0]++' | sed 's/^/  /'
  if [ -n "$q" ]; then
    on=$(grep -a '\[AR\] xfab on: own fabric' "$q/n0/server_n0.log" | head -1)
    case $on in *"(8 ranks, 2 nodes, peer memory fabric,"*"deadline 5.0 s,"*"; ops ag, max 1024 KB a call)"*) gate ok "xfab on: $(echo "$on" | grep -oE '\[AR\] xfab on: .*' | cut -c1-200)";; *) gate fail "no '[AR] xfab on ... ops ag' line on rank 0";; esac
    for n in 0 1; do grep -aq '\[AR\] xfab off\|xfab self-test failed' "$q/n$n/server_n$n.log" && gate fail "xfab off / self-test failed on n$n" || gate ok "no xfab off on n$n"; done
    ref=$(grep -aoE 'REF sha [0-9a-f]{16}' "$q/n0/session_n0.log" | tail -1 | awk '{print $3}'); [ "$ref" = 1c7c6aaf0fab77e8 ] && gate ok "REF $ref == arm c" || gate fail "REF ${ref:-none} != arm c 1c7c6aaf0fab77e8"
    acc=$(grep -aoE 'GSM8K \[M\] accuracy=[0-9.]+' "$q/n0/session_n0.log" | tail -1 | cut -d= -f2)
    python3 -c 'import sys; sys.exit(0 if float(sys.argv[1] or 0) >= 0.945 else 1)' "${acc:-0}" && gate ok "GSM8K-200 $acc >= 0.945 (c 0.965)" || gate fail "GSM8K-200 ${acc:-none} < 0.945"
    for n in 0 1; do e=$q/n$n/rank_env_n$n.txt; w="$(grep -E '^SGLANG_AMD_MONO_XFAB' "$e" 2> /dev/null | tr '\n' ' ')"
      [ "$w" = "SGLANG_AMD_MONO_XFAB=1 SGLANG_AMD_MONO_XFAB_MAX_KB=1024 SGLANG_AMD_MONO_XFAB_OPS=ag " ] && gate ok "rank env n$n: $w" || gate fail "rank env n$n XFAB words '$w'"; done
  else gate fail "xagq not run / not collected"; fi
  for st in xagq xag; do o=${SD[$st]:-}; [ -n "$o" ] || continue
    for n in 0 1; do f=$o/n$n/server_n$n.log; d5=$(grep -ac 'wait deadline 5 s' "$f"); dx=$(grep -aoE 'wait deadline [0-9.]+ s' "$f" | grep -vc 'wait deadline 5 s')
      [ "$d5" -ge 4 ] && [ "$dx" = 0 ] && gate ok "$st n$n wait deadline 5 s x$d5, other 0" || gate fail "$st n$n wait deadline 5 s x$d5, other $dx"; done
    a=$(md5sum < "$o/n0/cache_n0_end.md5" 2> /dev/null | cut -c1-12); c=$(md5sum < "$o/n1/cache_n1_end.md5" 2> /dev/null | cut -c1-12); echo "  INFO $st one-cache end n0 ${a:-none} n1 ${c:-none} ($([ "$a" = "$c" ] && echo equal || echo DIFFER))"; done
  if [ -n "$b" ]; then
    grep -hE 'SBENCH (client|thru|cycle)|RESULT s5' "$b/n0/session_n0.log" | sed -E 's/^[^ ]+ \[s5 node 0\] //' | cut -c1-300 | sed 's/^/  /'
    cyc=$(grep -aoE 'SBENCH cycle .* all n=[0-9]+ med=[0-9.]+ p90=[0-9.]+' "$b/n0/session_n0.log" | tail -1); med=$(echo "$cyc" | grep -oE 'med=[0-9.]+' | head -1 | cut -d= -f2); p90=$(echo "$cyc" | grep -oE 'p90=[0-9.]+' | head -1 | cut -d= -f2)
    tps=$(grep -aoE 'tok/s/user@p90itl=[0-9.]+' "$b/n0/session_n0.log" | tail -1 | cut -d= -f2)
    echo "  SBENCH xag vs arm c: cycle med ${med:-?} (c 5.406) p90 ${p90:-?} (c 5.530) ms, P90 tok/s/user ${tps:-?} (c 742.2)"
    grep -aq 'RESULT s5 node0 rc=0' "$b/n0/session_n0.log" && gate ok "xag RESULT rc=0" || gate fail "xag RESULT not rc=0"
    [ -n "$med" ] && python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= 5.376 else 1)' "$med" && KEEP=1 || KEEP=0
  else gate fail "xag (SIM 1) not run / not collected"; KEEP=0; fi
  [ -n "${SD[xagprof]:-}" ] && echo "  A1 xagprof traces: ${SD[xagprof]}/n0/traces ($(find "${SD[xagprof]}/n0/traces" -type f 2> /dev/null | wc -l) files): count ncclDevKernel / dda:: per steady cycle there"
  if [ $G = 1 ] && [ "${KEEP:-0}" = 1 ]; then echo "VERDICT xag KEEP (gates green, cycle med $med <= 5.376 ms)"; elif [ $G = 1 ]; then echo "VERDICT xag DROP-speed (gates green, cycle med ${med:-?} > 5.376 ms)"; else echo "VERDICT xag VOID/FAIL (a gate failed; see GATE FAIL lines)"; fi
} >> "$RT" 2>&1
mv "$RT" "$OUT/xag_results.txt"; $SSH $H1 "touch ~/$KD/STOP" 2> /dev/null
grep -E 'GATE FAIL|VERDICT|SBENCH xag' "$OUT/xag_results.txt" | sed 's/^/  /'; say "CHAIN_XAG DONE holds A ${HA:-none} (rc $ra) B ${HB:-none} (rc $rb) -> $OUT/xag_results.txt"
