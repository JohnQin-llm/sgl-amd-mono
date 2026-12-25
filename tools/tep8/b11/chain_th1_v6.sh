#!/bin/bash
# chain_th1.sh [--dry-print] (TP8S2 12-24 18:5xZ): DRH T-H1 (KIT_TH1.txt e90cb353b94d) [+ T-H2a (KIT_TH2.txt 3b62e27035b4) with TH2=1]
# (TP8S4 12-24 21:2xZ) v6 = v5 d5604eb1fc56 + Train-2 (TH_ARMS word t2; main 20:4xZ order, DRH2 20:5xZ: xfab out of the timed arms):
#   ONE hold fab0 fab3 th1sr ctl1 th1sb th2q th2 ctl2 lprof [xagp8 xagp8dl th1pd] via stage_th1c.sh (th_pre2.sh hooks, session v12,
#   XN1_GATE_RELEASE=1 deadlines: the hold ends <= 02:05Z); the chain writes the host decisions while the hold runs: after ctl1
#   th_fam (go iff th1sr REF + SREF == ctl1's, pack 4/4) + th_ref (= ctl1 REF), after ctl2 th_pa (th2 iff T-H2a keeps, else th1s),
#   via t2dec.sh into h3/thdec on both nodes (temp + mv); report t2rep.py (every arm: P90, median, cycle, TTFT cold / cached /
#   fresh 32K, throughput/chip out + total, GSM8K + latency, REF, SREF). Also: HID = the first match only (v3-v5 collected nothing).
# (TP8S4 12-24 20:5xZ) v5 = v4 faed89b669c7 + REF before SREF (main / DRH2 20:3xZ: v11's SREF-first moved th1sq's REF basis):
#   session v12 tep8_s5_session_thr.sh 026cadb5b467 (staged in SX, pushed) + stage_th1b.sh ecdf95982836 (q / ctl steps run
#   smoke,ref,sref[,gsm8k]); TH_ARMS word th1b = th1sr (REF basis: th1s env, cache srv8th1s_B) + ctl1 + th1qr (th1q on the existing
#   srv8th1_B) + th1 + th1prof; PA1 proof read on TP0 only (rank-0 log line, DRH2 20:3xZ); BASIS lines (REF / SREF per step).
# (TP8S3 12-24 20:2xZ) v4 = v3 + kfdstart: the echo's unquoted '(' broke the remote bash -c (20:11:59Z: kfdmon not started).
# (TP8S3 12-24 19:5xZ) v3 = v2 + th_cpu.sh pin 53508e74b339 (DRY step: SGLANG_AMD_MONO_ARCH=gfx1250 SGLANG_AMD_MONO_BLOCKS=256; plugin asserted "a wave a peer" under the gfx950 fallback).
# on node-a0 (node 0) + node-a1 (node 1), chain_e0 v2.5's flow for ONE hold (main 18:3xZ / 18:4xZ; DRH confirmed the probe launcher,
# DRY_XAG and XF_RCCL=0 at 18:4xZ). No retry anywhere; any fault / hang / failed step = STOP and report; nothing is killed.
#  0. window 14:30-02:05Z; pins of the staged payload (lanes/TP8S2/stage_th1/x) + the TP8S assets this reuses
#  1. install (temp + mv; an existing different copy = STOP) + push58 EXACTLY the T-H paths; model presence on both nodes
#  2. CPU gates on node-a0 (kf/tp8s/th_cpu.sh): FK12 S3_OK (+ PG_OK for TH2), overlay py-compile, xfab dry-run DRY_XAG per arm
#  3. session preflight (pfchk_b58.sh: the session's own preflight, v10 == v11 up to the phases) of th1q's [th2q's] exact env on both
#     nodes: T1CHK, KITCHK union 54/54 [65/65] carry 0, fsup, sglenv md5 line, mono env d5, transport fabric CUMEM=1 MNNVL=1
#  4. quiet + read-only health PRE (xag_health.sh 2978aa08e550; GPU event in the last 30 min / SMU / GPU process = STOP)
#  5. ONE hold (stage_th1.sh, id tp8s_s5th_TH_*): fab0 fab3 xagp8 xagp8dl th1q th1 ctl1 th1prof [th2q th2 ctl2 [th2prof]];
#     kfdmon on node-a1 (prefix yyq_xl_tp8s_s5) for the session's RANKTERM
#  6. read-only health POST (kernel log since the hold's start)
#  7. collect + gates -> th1/th1_results.txt: probe verdict (H1 on/off), th1q gates (REF == 1c7c6aaf0fab77e8, GSM8K-200 >= 0.945,
#     H2 pack lines, xfab on/off as the verdict says), th1 proofs (PA1 line TP0-3 + TP4-7, dflash_sparse_verify_ct > 0, deadline 5 s
#     both nodes), SREF(th1q) == SREF(ctl1) (the sampled token-exact gate), SBENCH vs arm c (5.406 / 5.530 ms, 742.2):
#     T-H1 KEEP iff every gate green and cycle med <= 5.346 ms; T-H2a KEEP iff green, ED2 proofs + no poll ERR / guard stop, its SREF
#     == ctl2's, and cycle med <= T-H1's - 0.030 ms.
# TH_PHASE (TP8S2 18:5xZ, so the GPUs do not sit idle through the pre-hold work; CPU jobs only in a build window, never in a timed hold):
#   pre   steps 0-3 only (pins; install + push of the T-H paths; th_cpu.sh CPU gates; pfchk on both nodes) -> th1/PRE_OK (temp + mv):
#         the manifest digest + per-file md5 of every pinned payload file, ARMS, the push rc, the THCPU / pfchk verdict lines. rc 0 only
#         if all pass (a failed pre leaves no PRE_OK; a previous one is moved to PRE_OK.prev first).
#   hold  step 0 pins, then th1/PRE_OK must match the current manifest and cover ARMS (else STOP "pre not run / stale"), then 4-7.
#   (unset) all steps, as before.
# Push: push58 is idempotent (tar re-extracts identical files; parity of exactly these paths). Other lanes' files installed into
# bundle/x but not yet pushed make push58's FULL-expect check fail (rc 7, "holds N file(s) that b11_expect lists") AFTER the
# parity of our paths passed ("PARITY OK"): tolerated as a WARN (our paths are verified on both nodes); any other push failure = STOP.
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H0=${NODE_A0_SSH}; H1=${NODE_A1_SSH}
SX=${TH_SX:-${WS}/tp4mono/campaign/lanes/TP8S2/stage_th1/x/forge}; B=$D/bundle/x/forge; S=$B/work/s5
OUT=$D/th1; mkdir -p "$OUT"; SSH="ssh $SSHO"; SCP="scp -O $SSHO"
say() { echo "[chain_th1 $(date -u +%T)] $*"; }
umin() { echo $(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); }
inwin() { local m; m=$(umin); [ $m -ge 870 ] || [ $m -lt 125 ]; }
DRY=0; [ "${1:-}" = --dry-print ] && DRY=1
[ $DRY = 1 ] || inwin || { say "refusing: $(date -u +%T) is outside 14:30Z-02:05Z (node-a0/08 window)"; exit 6; }
want() { [ "$(md5sum < "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || { say "STOP: $1 md5 $(md5sum < "$1" 2> /dev/null | cut -c1-12) != $2"; exit 3; }; }
TH2=${TH2:-0}; ARMS="th1"; [ "$TH2" = 1 ] && ARMS="th1 th2"
# 0. pins
TR=s5trees/drhxag_1811fb9
want "$SX/$TR/sgl_amd_mono/common/xfab.py" 29db0e5ea468; want "$SX/$TR/sgl_amd_mono/common/xfab_kernels.py" 40e4409dc790
want "$SX/$TR/sgl_amd_mono/common/xfab_layout.py" 645cef059ad8; want "$SX/$TR/test/kernels/xfab_probe.py" ca057959d9d1
diff -rq -x __pycache__ -x TREE_ID -x xfab.py -x xfab_kernels.py -x xfab_layout.py -x xfab_cpuc.py -x xfab_probe.py "$B/s5trees/tep8_rel1_6a64099" "$SX/$TR" > /dev/null || { say "STOP: staged tree != rel1 6a64099 + the 5 xfab files"; exit 3; }
want "$SX/kit/bstth1.files.md5" 087d0f8f0a22; want "$SX/kit/bstth2.files.md5" dd662c8847ad
for k in bstth1 bstth2; do ( cd "$SX/kit/$k" && sed 's|  sglang/python/|  python/|' ../$k.files.md5 | md5sum -c --quiet ) || { say "STOP: staged kit $k != its md5 list"; exit 3; }
  want "$SX/kit/$k/python/sglang/srt/distributed/parallel_state.py" 88d64687901c; want "$SX/kit/$k/python/sglang/srt/kernel_plugins/amd/binding.py" 4e5eadf6eb4d
  grep -q "^MUSE_DEADLINE_CAP_S = 5.0" "$SX/kit/$k/python/sglang/srt/kernel_plugins/amd/binding.py" || { say "STOP: kit $k has no 5 s deadline clamp"; exit 3; }; done
want "$SX/work/s5/bstack_th1.env" 2c28c3002d03; want "$SX/work/s5/bstack_th1_noh1.env" 925be9da39b3
want "$SX/work/s5/bstack_th2a.env" 9dacbeebba47; want "$SX/work/s5/bstack_th2a_noh1.env" 2cedf1b02692
want "$SX/work/s5/tep8_s5_session_th.sh" b0917e2b8a5b; want "$SX/work/s5/tep8_s5_session_thr.sh" 026cadb5b467; want "$SX/tp8s/xag/xfab_dryrun.py" 836aa4b2eb20
want "$SX/tp8s/th_pre.sh" "6e68a80e86e3"; want "$SX/tp8s/th_probe.sh" "4693743474ad"; want "$SX/tp8s/th_cpu.sh" "53508e74b339"
want "$D/stage_th1.sh" "f1cf21e60007"; want "$D/stage_th1b.sh" "ecdf95982836"; want "$D/stage_th1c.sh" "778b96195f49"; want "$D/t2dec.sh" "5a47fa03378b"; want "$D/t2rep.py" "70b68db68692"; want "$SX/tp8s/th_pre2.sh" "53ffe52aac39"; want "$D/xag_health.sh" 2978aa08e550
want "$S/tep8_s5_session.sh" b18d3ad54d68; want "$S/bstack_t1_lmh_s1.env" 651ee8f8264d; want "$S/tep8_s5_b_mono_d5.env" d924f6c7f285
want "$D/pfchk_b58.sh" de75a9703e99; [ -s "$B/tp8s/mres.sh" ] && [ -s "$B/tp8s/m816_files.txt" ] || { say "STOP: bundle tp8s/mres.sh / m816_files.txt missing"; exit 3; }
( cd "$SX/tp8s/fk12/s1s3" && md5sum -c --quiet MANIFEST.md5 ) && ( cd "$SX/tp8s/fk12/s1ed2" && md5sum -c --quiet MANIFEST.md5 ) || { say "STOP: FK12 gate kits != their MANIFEST"; exit 3; }
PATHS="forge/$TR forge/kit/bstth1 forge/work/s5/bstack_th1.env forge/work/s5/bstack_th1_noh1.env forge/work/s5/tep8_s5_session_th.sh forge/work/s5/tep8_s5_session_thr.sh forge/tp8s/th_pre.sh forge/tp8s/th_pre2.sh forge/tp8s/th_probe.sh forge/tp8s/th_cpu.sh forge/tp8s/xag forge/tp8s/fk12"
[ "$TH2" = 1 ] && PATHS="$PATHS forge/kit/bstth2 forge/work/s5/bstack_th2a.env forge/work/s5/bstack_th2a_noh1.env"
STEPS="fab0 fab3 xagp8 xagp8dl th1q th1 ctl1 th1prof"; [ "$TH2" = 1 ] && STEPS="$STEPS th2q th2 ctl2$([ "${TH2_PROF:-0}" = 1 ] && echo " th2prof")"
PHASE=${TH_PHASE:-all}; case $PHASE in all|pre|hold) ;; *) say "refusing: TH_PHASE=$PHASE (pre | hold | unset)"; exit 5;; esac
# TH_ARMS (TP8S2 19:1xZ, hold phase only): run order from th1s th1 th2. th1s = DRH bstack_th1s.env 66bb4d288387 (T-H1 minus the 3 XFAB
# lines; its SGLANG lines == our pushed bstack_th1_noh1.env, which serves it: nothing new to push), kit bstth1, own fresh cache srv8th1s_B
# seeded from arm c's; steps th1sq (SIM 0: SREF, smoke, REF, GSM8K) th1s (SIM 1). The xfab probe runs before th1 / th2 only; ctl1
# (th1's cache) once if th1 is held, else ctl1s (th1s's cache). Default: "th1" (+ th2 with TH2=1). th1s is covered by th1's pre + a
# th1s mini-pre (pfchk of its exact env, both nodes) at the start of the hold phase -> PRE_OK_th1s.
if [ -n "${TH_ARMS:-}" ]; then
  [ $PHASE = hold ] || { say "refusing: TH_ARMS is for TH_PHASE=hold only"; exit 5; }
  STEPS="fab0 fab3"; PRB=0; ARMS=""; seen=""; T2=0
  for a in $TH_ARMS; do case " $seen " in *" $a "*) say "refusing: TH_ARMS has $a twice"; exit 5;; esac; seen="$seen $a"
    case $a in
      th1s) STEPS="$STEPS th1sq th1s"; case " $ARMS " in *" th1 "*) ;; *) ARMS="$ARMS th1";; esac ;;
      th1)  [ $PRB = 1 ] || { STEPS="$STEPS xagp8 xagp8dl"; PRB=1; }; STEPS="$STEPS th1q th1"; case " $ARMS " in *" th1 "*) ;; *) ARMS="$ARMS th1";; esac ;;
      t2) [ "$TH_ARMS" = t2 ] || { say "refusing: TH_ARMS t2 is Train-2 alone"; exit 5; }; STEPS="$STEPS th1sr ctl1 th1sb th2q th2 ctl2 lprof xagp8 xagp8dl th1pd"; PRB=1; ARMS="th1 th2"; T2=1 ;;
      th1b) STEPS="$STEPS th1sr"; [ $PRB = 1 ] || { STEPS="$STEPS xagp8 xagp8dl"; PRB=1; }; STEPS="$STEPS ctl1 th1qr th1 th1prof"; case " $ARMS " in *" th1 "*) ;; *) ARMS="$ARMS th1";; esac ;;
      th2)  [ $PRB = 1 ] || { STEPS="$STEPS xagp8 xagp8dl"; PRB=1; }; STEPS="$STEPS th2q th2 ctl2$([ "${TH2_PROF:-0}" = 1 ] && echo " th2prof")"; ARMS="$ARMS th2" ;;
      *) say "refusing: TH_ARMS word '$a' (th1s th1 th1b th2 t2)"; exit 5 ;;
    esac; done
  case " $TH_ARMS " in *" th1b "*) ;; *" th1 "*) STEPS="$(echo "$STEPS" | sed -E 's/ th1q th1( |$)/ th1q th1 ctl1 th1prof\1/')";; *" th1s "*) STEPS="$(echo "$STEPS" | sed -E 's/ th1sq th1s( |$)/ th1sq th1s ctl1s\1/')";; esac
  ARMS=${ARMS# }; TH2=0; case " $ARMS " in *" th2 "*) TH2=1;; esac
fi
HELD=" ${TH_ARMS:-th1$([ "$TH2" = 1 ] && echo " th2")} "; T2=${T2:-0}; STG=stage_th1b.sh; [ "$T2" = 1 ] && STG=stage_th1c.sh
manifest() {  # every pinned payload file: staged T-H paths (both arms), FK12 kits, and the workstation scripts / TP8S assets used
  { ( cd "$SX" && find s5trees/drhxag_1811fb9 kit tp8s work/s5 -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum )
    for f in "$D/stage_th1.sh" "$D/xag_health.sh" "$D/pfchk_b58.sh" "$S/tep8_s5_session.sh" "$S/bstack_t1_lmh_s1.env" "$S/tep8_s5_b_mono_d5.env"; do echo "$(md5sum < "$f" | cut -c1-32)  ${f#$D/}"; done; } | sed 's#  bundle/x/forge/#  forge/#'; }
PREF=$OUT/PRE_OK
if [ $DRY = 1 ]; then
  echo "== chain_th1 plan TH_PHASE=$PHASE (no install, no push, no node access). pins OK (manifest $(manifest | md5sum | cut -c1-12), $(manifest | wc -l) files). arms [$ARMS]. push: $PATHS"
  case $PHASE in pre) echo "== pre: install + push + CPU gates + pfchk -> $PREF, then exit (no hold)"; exit 0;;
    hold) echo "== hold: verify $PREF == the current manifest (+ arms) else STOP; then quiet, health PRE, the hold below, health POST, collect + gates";; esac
  [ $PHASE = hold ] || echo "== CPU gates: ssh node-a0 bash ~/tp4mono/tp8s/b11/kf/tp8s/th_cpu.sh $ARMS -> THCPU <arm> PASS each (S3_OK [], ISA f24ec29d20ad$([ "$TH2" = 1 ] && echo ', PG_OK []'), PYC, DRY_XAG)"
  [ $PHASE = hold ] || echo "== pfchk (session preflight) per arm q env on both nodes; quiet; health PRE (30 min); ONE hold; health POST; collect + gates; NO retry"
  [ $PHASE = hold ] || echo "== CPU / pfchk as above, then the hold"
  echo "== hold ($STG):"; S5_STEPS="$STEPS" bash "$D/$STG" --dry-print; exit $?
fi
pgrep -f 'xl/xlock_a0\.sh' > /dev/null && { say "STOP: another xlock coordinator runs here"; exit 3; }
if [ $PHASE != hold ]; then  # ---- steps 1-3 (TH_PHASE all | pre)
[ -e "$PREF" ] && mv -f "$PREF" "$PREF.prev"
# 1. install + push
inst() { if [ -e "$2" ]; then diff -rq -x __pycache__ "$1" "$2" > /dev/null && return 0
    [ -f "$1" ] && [ -f "$2" ] && { cp -a "$1" "$2.thtmp" && mv "$2.thtmp" "$2" && say "updated our $2 (temp + mv)" && return 0; }
    say "STOP: $2 exists and differs from the staged copy"; exit 3; fi
  mkdir -p "$(dirname "$2")"; cp -a "$1" "$(dirname "$2")/.$(basename "$2").thtmp" && mv "$(dirname "$2")/.$(basename "$2").thtmp" "$2" || { say "STOP: install $2"; exit 3; }; }
for p in $PATHS; do inst "$SX/${p#forge/}" "$B/${p#forge/}"; done
for k in bstth1 $([ "$TH2" = 1 ] && echo bstth2); do ( cd "$B/kit/$k" && sed 's|  sglang/python/|  python/|' "$SX/kit/$k.files.md5" | md5sum -c --quiet ) || { say "STOP: installed kit $k != its md5 list"; exit 3; }; done
bash "$D/push58.sh" $PATHS > "$OUT/push_th1.out" 2>&1; PR=$?; say "PUSH rc=$PR: $(tail -1 "$OUT/push_th1.out" | cut -c1-200)"
PUSHV="PUSH rc=$PR OK"
if [ $PR != 0 ]; then
  if [ $PR = 7 ] && grep -q '^PARITY OK ' "$OUT/push_th1.out" && grep -q '^PUSH FAIL: .* holds [0-9]* file(s) that b11_expect lists' "$OUT/push_th1.out" && ! grep -qE '^PUSH FAIL: (parity|tar|expect file|.* not in the bundle)' "$OUT/push_th1.out"; then
    PUSHV="PUSH rc=7 WARN: our paths pushed + parity OK on both nodes; full-expect miss = other bundle files not yet pushed ($(grep '^PUSH FAIL' "$OUT/push_th1.out" | tail -1 | cut -c12-140))"; say "$PUSHV"
  else say "STOP: push ($OUT/push_th1.out)"; exit 3; fi; fi
for h in $H0 $H1; do mo=$($SSH $h 'for m in Muse-Spark-Open-816B-A42B-Quark-MXFP4 Muse-Spark-Open-DFlash2; do d=~/tp4mono/tp8s/models/$m; [ -s $d/config.json ] && [ -d "$(readlink -f $d)" ] || { echo "MISSING $m ($(readlink $d))"; continue; }; echo "OK $m -> $(readlink -f $d) files $(find -L $d -type f | wc -l)"; done' 2>&1)
  say "MODEL ${h#*node-}: $(echo "$mo" | tr '\n' ' ' | sed "s/${HOST_DOMAIN:-.example}//g")"; [ "$(echo "$mo" | grep -c '^OK')" = 2 ] || { say "STOP: model / bind source on ${h#*node-}"; exit 3; }; done
# 2. CPU gates (node-a0, no device)
timeout 3600 $SSH $H0 "bash ~/tp4mono/tp8s/b11/kf/tp8s/th_cpu.sh $ARMS" > "$OUT/th_cpu.out" 2>&1
grep -E '^(THCPU|S3_OK|S3_BAD|S3_ISA_MD5|PG_OK|PG_BAD|PYC|DRY)' "$OUT/th_cpu.out" | cut -c1-240 | sed 's/^/  /'
for a in $ARMS; do grep -q "^THCPU $a PASS" "$OUT/th_cpu.out" || { say "STOP: CPU gates $a not PASS ($OUT/th_cpu.out)"; exit 3; }; done
grep -q '^THCPU S3 PASS' "$OUT/th_cpu.out" || { say "STOP: FK12 S3 not PASS"; exit 3; }
[ "$TH2" = 1 ] && { grep -q '^THCPU PG PASS' "$OUT/th_cpu.out" || { say "STOP: FK12 PG not PASS"; exit 3; }; }
# 3. session preflight per arm (both nodes)
for h in $H0 $H1; do $SCP -q "$D/pfchk_b58.sh" "$h:tp4mono/tp8s/.pfchk_b58.sh.new" && $SSH $h 'mv ~/tp4mono/tp8s/.pfchk_b58.sh.new ~/tp4mono/tp8s/pfchk_b58.sh' || { say "STOP: pfchk_b58.sh copy to $h"; exit 3; }; done
PB="S5_TREE=$TR S5_ENV=tep8_s5_b.env S5_STARTUP=tep8_s5_b_startup.env S5_MONO_ENV=tep8_s5_b_mono_d5.env S5_SEED= S5_PHASES=sref,smoke,ref,gsm8k S5_SIM=0 S5_RUN_ONLY=0 S5_AKEY=1 S5_AKDIR=/tmp S5_FSUP=1 S5_N1_STOPN=100 S5_XPORT=fabric S5_NCHAN=unset S5_PFGRAPH=1 S5_PROF_ISL=120720 S5_PFCHK_PY=work/s5/t1chk.py S5_PFCHK_ARG=t1"
for a in $ARMS; do case $a in th1) K=bstth1; E=bstack_th1.env; N=54; EM=2c28c3002d03;; th2) K=bstth2; E=bstack_th2a.env; N=65; EM=9dacbeebba47;; esac
  for n in 0 1; do h=$H0; [ $n = 1 ] && h=$H1
    timeout 960 $SSH $h "PF_TAG=${a}q PF_STEP=${a}q bash ~/tp4mono/tp8s/pfchk_b58.sh $n $PB S5_KIT=$K S5_SGLENV=$E S5_CACHE_TAG=srv8${a}_B" > "$OUT/pfchk_${a}q_n$n.out" 2>&1 & done; wait
  ok=1; for n in 0 1; do f=$OUT/pfchk_${a}q_n$n.out
    grep -E 'T1CHK RESULT|KITCHK (union|mismatch)|fsup:|sglenv|transport:|mono env|PFCHK END|S5 STOP|refusing' "$f" | cut -c1-200 | sed "s/^/  [pf $a n$n] /"
    grep -q "T1CHK RESULT arm=t1 PASS" "$f" && grep -q 'PFCHK END .* rc=0 ' "$f" || { say "pfchk $a n$n: T1CHK / rc not PASS"; ok=0; }
    grep -q "KITCHK union PASS n=$N kit=$N carry=0 " "$f" || { say "pfchk $a n$n: no KITCHK union PASS n=$N kit=$N carry=0"; ok=0; }
    grep -q "fsup: SGLANG_FOLLOWER_SUPERVISOR=1" "$f" || { say "pfchk $a n$n: no fsup line"; ok=0; }
    grep "sglenv $E md5 $EM: " "$f" | grep -q 'SGLANG_AMD_MONO_XFAB_OPS=ag' || { say "pfchk $a n$n: sglenv $E $EM line"; ok=0; }
    grep -q "mono env tep8_s5_b_mono_d5.env" "$f" || { say "pfchk $a n$n: mono env d5 not in use"; ok=0; }
    grep -q "transport: S5_XPORT=fabric .*CUMEM=1 MNNVL=1" "$f" || { say "pfchk $a n$n: transport not fabric CUMEM=1 MNNVL=1"; ok=0; }
    ! grep -qE -- '--admin-api-key [0-9a-f]{8}' "$f" || { say "pfchk $a n$n: raw admin key"; ok=0; }; done
  [ $ok = 1 ] || { say "STOP: pfchk ${a}q not PASS"; exit 3; }; say "pfchk ${a}q PASS on both nodes"; done
if [ $PHASE = pre ]; then
  { echo "PRE_OK $(date -u +%FT%TZ) manifest $(manifest | md5sum | cut -c1-32) files $(manifest | wc -l)"; echo "ARMS $ARMS"; echo "$PUSHV"
    grep -E '^THCPU (S3|PG|th1|th2) ' "$OUT/th_cpu.out"; for a in $ARMS; do echo "PFCHK ${a}q PASS n0 n1"; done; echo "## manifest"; manifest; } > "$PREF.tmp" && mv "$PREF.tmp" "$PREF"
  say "TH_PHASE=pre DONE: $PREF (manifest $(manifest | md5sum | cut -c1-12), arms [$ARMS]); run TH_PHASE=hold after the timed hold"; exit 0; fi
fi  # ---- end steps 1-3
if [ $PHASE = hold ]; then
  [ -s "$PREF" ] || { say "STOP: pre not run / stale (no $PREF)"; exit 3; }
  # the recorded per-file list (payload + TP8S assets) must equal the current one; stage_th1.sh / xag_health.sh are pinned by want above
  ML() { grep -vE '  (stage_th1|xag_health)\.sh$'; }
  [ "$(sed -n '/^## manifest$/,$p' "$PREF" | tail -n +2 | ML | md5sum)" = "$(manifest | ML | md5sum)" ] || { say "STOP: pre not run / stale ($PREF payload list != the current pins)"; exit 3; }
  for a in $ARMS; do grep -q "^ARMS .*\b$a\b" "$PREF" && grep -q "^THCPU $a PASS" "$PREF" && grep -q "^PFCHK ${a}q PASS" "$PREF" || { say "STOP: pre not run / stale (arm $a not covered by $PREF)"; exit 3; }; done
  say "PRE_OK verified: $(head -1 "$PREF" | cut -c1-120); $(grep '^PUSH' "$PREF" | cut -c1-100)"
  case "$HELD" in *" th1s "*|*" th1b "*|*" t2 "*)  # th1s mini-pre (th1b: th1sr serves the same env): the session preflight of its exact env (CPU only, both nodes; same overlay: CPU gates carry over)
    for h in $H0 $H1; do $SCP -q "$D/pfchk_b58.sh" "$h:tp4mono/tp8s/.pfchk_b58.sh.new" && $SSH $h 'mv ~/tp4mono/tp8s/.pfchk_b58.sh.new ~/tp4mono/tp8s/pfchk_b58.sh' || { say "STOP: pfchk_b58.sh copy to $h"; exit 3; }; done
    PB="S5_TREE=$TR S5_ENV=tep8_s5_b.env S5_STARTUP=tep8_s5_b_startup.env S5_MONO_ENV=tep8_s5_b_mono_d5.env S5_SEED= S5_PHASES=sref,smoke,ref,gsm8k S5_SIM=0 S5_RUN_ONLY=0 S5_AKEY=1 S5_AKDIR=/tmp S5_FSUP=1 S5_N1_STOPN=100 S5_XPORT=fabric S5_NCHAN=unset S5_PFGRAPH=1 S5_PROF_ISL=120720 S5_PFCHK_PY=work/s5/t1chk.py S5_PFCHK_ARG=t1"
    for n in 0 1; do h=$H0; [ $n = 1 ] && h=$H1
      timeout 960 $SSH $h "PF_TAG=th1sq PF_STEP=th1sq bash ~/tp4mono/tp8s/pfchk_b58.sh $n $PB S5_KIT=bstth1 S5_SGLENV=bstack_th1_noh1.env S5_CACHE_TAG=srv8th1s_B" > "$OUT/pfchk_th1sq_n$n.out" 2>&1 & done; wait
    ok=1; for n in 0 1; do f=$OUT/pfchk_th1sq_n$n.out
      grep -E 'T1CHK RESULT|KITCHK (union|mismatch)|sglenv|mono env|PFCHK END|S5 STOP|refusing' "$f" | cut -c1-200 | sed "s/^/  [pf th1s n$n] /"
      grep -q "T1CHK RESULT arm=t1 PASS" "$f" && grep -q 'PFCHK END .* rc=0 ' "$f" || { say "pfchk th1s n$n: T1CHK / rc not PASS"; ok=0; }
      grep -q "KITCHK union PASS n=54 kit=54 carry=0 " "$f" || { say "pfchk th1s n$n: no KITCHK union PASS n=54"; ok=0; }
      grep "sglenv bstack_th1_noh1.env md5 925be9da39b3: " "$f" | grep 'SGLANG_MUSE_R6K_PA1=1' | grep -vq 'XFAB' || { say "pfchk th1s n$n: sglenv noh1 line (PA1 on, no XFAB)"; ok=0; }
      grep -q "transport: S5_XPORT=fabric .*CUMEM=1 MNNVL=1" "$f" || { say "pfchk th1s n$n: transport"; ok=0; }; done
    [ $ok = 1 ] || { say "STOP: th1s mini-pre (pfchk) not PASS"; exit 3; }
    echo "PRE_OK_th1s $(date -u +%FT%TZ) pfchk th1sq PASS n0 n1 (bstack_th1_noh1.env 925be9da39b3 == DRH bstack_th1s.env 66bb4d288387 SGLANG lines; kit bstth1 54)" > "$PREF.th1s.tmp" && mv "$PREF.th1s.tmp" "${PREF}_th1s"; say "th1s mini-pre PASS -> ${PREF}_th1s";;
  esac
fi
  if [ "$T2" = 1 ]; then  # (v6) T-H2a runs on bstack_th2a_noh1.env (DRH2 20:5xZ): the session preflight of that exact env (CPU only, both nodes)
    PB="S5_TREE=$TR S5_ENV=tep8_s5_b.env S5_STARTUP=tep8_s5_b_startup.env S5_MONO_ENV=tep8_s5_b_mono_d5.env S5_SEED= S5_PHASES=smoke,ref,sref,gsm8k S5_SIM=0 S5_RUN_ONLY=0 S5_AKEY=1 S5_AKDIR=/tmp S5_FSUP=1 S5_N1_STOPN=100 S5_XPORT=fabric S5_NCHAN=unset S5_PFGRAPH=1 S5_PROF_ISL=120720 S5_PFCHK_PY=work/s5/t1chk.py S5_PFCHK_ARG=t1"
    for n in 0 1; do h=$H0; [ $n = 1 ] && h=$H1
      timeout 960 $SSH $h "PF_TAG=th2nq PF_STEP=th2nq bash ~/tp4mono/tp8s/pfchk_b58.sh $n $PB S5_KIT=bstth2 S5_SGLENV=bstack_th2a_noh1.env S5_CACHE_TAG=srv8th2_B" > "$OUT/pfchk_th2nq_n$n.out" 2>&1 & done; wait
    ok=1; for n in 0 1; do f=$OUT/pfchk_th2nq_n$n.out
      grep -E 'T1CHK RESULT|KITCHK (union|mismatch)|sglenv|PFCHK END|S5 STOP|refusing' "$f" | cut -c1-200 | sed "s/^/  [pf th2n n$n] /"
      grep -q "T1CHK RESULT arm=t1 PASS" "$f" && grep -q 'PFCHK END .* rc=0 ' "$f" || { say "pfchk th2n n$n: T1CHK / rc not PASS"; ok=0; }
      grep -q "KITCHK union PASS n=65 kit=65 carry=0 " "$f" || { say "pfchk th2n n$n: no KITCHK union PASS n=65"; ok=0; }
      grep "sglenv bstack_th2a_noh1.env md5 2cedf1b02692: " "$f" | grep -vq 'XFAB' || { say "pfchk th2n n$n: sglenv th2a noh1 line (no XFAB)"; ok=0; }
      grep -q "transport: S5_XPORT=fabric .*CUMEM=1 MNNVL=1" "$f" || { say "pfchk th2n n$n: transport"; ok=0; }; done
    [ $ok = 1 ] || { say "STOP: th2 noh1 mini-pre (pfchk) not PASS"; exit 3; }; say "th2 noh1 mini-pre PASS"
    for h in $H0 $H1; do $SSH $h 'mkdir -p ~/tp4mono/tp8s/b11/h3/thdec' || { say "STOP: h3/thdec on ${h#*@}"; exit 3; }; done
  fi
# 4. quiet + health PRE
quiet() { local i h n bad
  for i in $(seq 1 ${TH_WAIT_N:-120}); do bad=""
    n=$(pgrep -af 'xl/xlock_a0\.sh' 2> /dev/null | grep -cE 'node-a[58]'); [ "${n:-0}" = 0 ] || bad="$bad local-xlock:$n"
    for h in $H0 $H1; do n=$($SSH $h 'l=$(docker ps --format "{{.Names}}") || exit 1; echo "N=$(grep -cE "^yyq_(xl|tp8s)_" <<< "$l")"' 2> /dev/null)
      [ "${n%% *}" = N=0 ] || bad="$bad ${h#*node-}:[${n:-ssh failed}]"; done
    [ -z "$bad" ] && return 0; [ $((i % 8)) = 1 ] && say "waiting: other hold / compile:${bad///}"; sleep 15; done
  say "STOP: another hold / compile still live after $(( ${TH_WAIT_N:-120} * 15 / 60 )) min:${bad///}"; return 1; }
quiet || exit 3
bash "$D/xag_health.sh" pre "$(date -u -d '-30 min' '+%F %T')" > "$OUT/health_pre.txt" 2>&1; r=$?; grep -E 'XAGHEALTH|HEALTH_(BAD|PROC|EV|SSH)|SMU' "$OUT/health_pre.txt" | cut -c1-220 | sed 's/^/  /'
[ $r = 0 ] && ! grep -q 'HEALTH_PROC' "$OUT/health_pre.txt" || { say "STOP: health PRE not clean (rc $r)"; exit 3; }
# 5. the hold (+ kfdmon on node-a1)
KD=tp4mono/tp8s/b11/kf/logs/serve/kfdmon; m=$(umin); if [ $m -ge 870 ]; then ENDE=$(date -u -d "$(date -u -d '+1 day' +%F) 02:25:00" +%s); else ENDE=$(date -u -d "$(date -u +%F) 02:25:00" +%s); fi
kfdstart() {  # prefix yyq_xl_tp8s_s5 covers s5e0 / s5xag / s5th holds; a running kfdmon with a narrower prefix is stopped via its STOP file
  $SSH $H1 "mkdir -p ~/$KD && p=\$(cat ~/$KD/kfdmon.pid 2> /dev/null); if [ -n \"\$p\" ] && kill -0 \$p 2> /dev/null && grep -qa kfdmon.py /proc/\$p/cmdline; then if tr '\\0' ' ' < /proc/\$p/cmdline | grep -qE -- '--ctr-prefix (yyq_xl_tp8s_s5 |yyq_xl_tp8s_s5th)'; then echo kfdmon already running pid \$p with a covering prefix; exit 0; fi; touch ~/$KD/STOP; for i in \$(seq 1 20); do kill -0 \$p 2> /dev/null || break; sleep 1; done; echo 'kfdmon pid '\$p' stopped via STOP: prefix did not cover s5th'; fi; rm -f ~/$KD/STOP; nohup setsid python3 ~/tp4mono/tp8s/b11/kf/work/s5/kfdmon.py --out ~/$KD --ctr-prefix yyq_xl_tp8s_s5 --until $ENDE > ~/$KD/kfdmon_\$(date -u +%H%M%S).out 2>&1 < /dev/null & echo \$! > ~/$KD/kfdmon.pid; echo kfdmon pid \$!" 2>&1 | sed "s/^/  [node-a1 $(date -u +%T)] /"; }
TA=$(date -u '+%F %T'); LH=$OUT/th_hold_$(date -u +%H%M).log; say "hold: $STEPS -> $(basename "$LH")"
t2write() {  # (v6) $1 fam | pa: host decision (t2dec.sh, read-only greps) -> th_<w>_<hold id> (+ th_ref) in h3/thdec on both nodes
  local out l1 l2="" h; out=$(timeout 240 bash "$D/t2dec.sh" "$1" "$HID0" 2>&1); l1=$(echo "$out" | head -1 | tr -cd 'A-Za-z0-9 ._:=<>/;()+-' | cut -c1-400)
  [ -n "$l1" ] || l1="stop no decision output (t2dec)"; [ "$1" = fam ] && l2=$(echo "$out" | sed -n 2p | grep -oE '^REF [0-9a-f]{16}' | awk '{print $2}')
  echo "$(date -u +%T) $1: $l1${l2:+ | basis REF $l2}" >> "$OUT/t2dec_$HID0.txt"; say "T2 decision $1: $l1${l2:+ | basis REF $l2}"
  for h in $H0 $H1; do
    [ -n "$l2" ] && { $SSH $h "d=~/tp4mono/tp8s/b11/h3/thdec; echo $l2 > \$d/.th_ref_$HID0.tmp && mv \$d/.th_ref_$HID0.tmp \$d/th_ref_$HID0" || say "WARN th_ref not written on ${h#*node-}"; }
    $SSH $h "d=~/tp4mono/tp8s/b11/h3/thdec; echo $(printf '%q' "$l1") > \$d/.th_$1_$HID0.tmp && mv \$d/.th_$1_$HID0.tmp \$d/th_$1_$HID0" || say "WARN th_$1 not written on ${h#*node-}"; done; }
S5_STEPS="$STEPS" S5_TAG=TH bash "$D/$STG" > "$LH" 2>&1 & SP=$!; KS=0; DF=0; DP=0; HID0=""
while kill -0 $SP 2> /dev/null; do [ $KS = 0 ] && grep -qE 'nodes hold their GPUs|pre-go condition met' "$LH" && { kfdstart; KS=1; }
  if [ "$T2" = 1 ]; then [ -n "$HID0" ] || HID0=$(grep -m1 -oE 'tp8s_s5th_TH_[0-9]{4}_[0-9]{6}' "$LH" | head -1)
    [ -n "$HID0" ] && [ $DF = 0 ] && grep -qE '^\[xlock [0-9:]+\] step [0-9]+ \(ctl1\) done on all nodes' "$LH" && { DF=1; t2write fam; }
    [ -n "$HID0" ] && [ $DP = 0 ] && grep -qE '^\[xlock [0-9:]+\] step [0-9]+ \(ctl2\) done on all nodes' "$LH" && { DP=1; t2write pa; }; fi
  sleep 5; done
wait $SP; rh=$?; HID=$(grep -m1 -oE "tp8s_s5th_TH_[0-9]{4}_[0-9]{6}" "$LH" | head -1); LLD=$(grep -oE 'END run .* logs \S+' "$LH" | tail -1 | awk '{print $NF}')
say "hold rc=$rh ${HID:-no id}: $(grep -E 'END run|refusing' "$LH" | tail -1 | cut -c1-240)"
# 6. health POST
bash "$D/xag_health.sh" post "$TA" > "$OUT/health_post.txt" 2>&1; rp=$?; grep -E 'XAGHEALTH|HEALTH_(BAD|EV|SSH)|SMU' "$OUT/health_post.txt" | cut -c1-220 | sed 's/^/  /'
[ $rp = 0 ] || say "WARN health POST not clean (rc $rp): report to main"
case $(grep -E 'END run' "$LH" | tail -1) in *"possible hang"*|*"not done"*|*HANG*) say "HANG reported by the hold; ranks left as they are; report to main";; esac
# 7. collect + gates
RT=$OUT/.th1_results.tmp; : > "$RT"; declare -A SD
{ echo "#### hold ${HID:-?} rc=$rh steps [$STEPS] health POST rc=$rp"; grep -hE "FSMOKE VERDICT|XAGP |XF_(PASS|FAIL|STUCK)|RESULT (check|graph_eq_eager|skew|time|deadline)|THPRE" ${LLD:+$LLD/step*_*.log} 2> /dev/null | cut -c1-260 | awk '!s[$0]++'; } >> "$RT"
for st in th1sq th1sr th1s ctl1s th1q th1qr th1 ctl1 th1prof th2q th2 ctl2 th2prof th1sb lprof th1pd; do [ -n "$HID" ] || break; case " $STEPS " in *" $st "*) ;; *) continue;; esac
  for n in 0 1; do h=$H0; [ $n = 1 ] && h=$H1; o=$OUT/logs/$HID/$st/n$n; mkdir -p "$o"; P="tp4mono/tp8s/b11/kf/logs/serve/${HID}_$st"
    timeout 900 $SCP -q "$h:$P/{session_n$n.log,server_n$n.log,kitchk_n$n.txt,rank_env_n$n.txt,cache_n$n.md5,cache_n${n}_end.md5}" "$o/" 2> /dev/null
    [ $n = 0 ] && { timeout 300 $SCP -q "$h:$P/{sbench.txt,sbench.json,server_info_sb.json,gsm8k.txt}" "$o/" 2> /dev/null; timeout 300 $SCP -q -r "$h:$P/ref" "$h:$P/sref" "$o/" 2> /dev/null; }
    [ $n = 0 ] && case $st in *prof|th1pd) timeout 1200 $SCP -q -r "$h:$P/traces" "$o/" 2> /dev/null;; esac; done
  [ -s "$OUT/logs/$HID/$st/n0/session_n0.log" ] && SD[$st]=$OUT/logs/$HID/$st; done
G1=1; G2=1; G3=1; gate() { local w=$1; shift; if [ "$1" = ok ]; then echo "  GATE ok   $2"; else echo "  GATE FAIL $2"; case $w in 1) G1=0;; 2) G2=0;; 3) G3=0;; esac; fi; }
sref() { grep -aoE '\] SREF sha [0-9a-f]{16}' "${SD[$1]:-/nonexistent}/n0/session_n0.log" 2> /dev/null | tail -1 | awk '{print $4}'; }
cyc() { grep -aoE 'SBENCH cycle .* all n=[0-9]+ med=[0-9.]+ p90=[0-9.]+' "${SD[$1]:-/nonexistent}/n0/session_n0.log" 2> /dev/null | tail -1; }
H1V=$(grep -hoE 'XAGP x8(dl)? (PASS|FAILVERDICT|SKIP)' "$RT" | tr '\n' ' ')
armblock() {  # armblock <w 1|2> <q> <bench> <ctl> <arm label>
  local w=$1 q=${SD[$2]:-} b=${SD[$3]:-} c=${SD[$4]:-} lab=$5 x n f ref acc s1 s2 cy med tps pa
  echo "== $lab: q ${q:+ok} bench ${b:+ok} ctl ${c:+ok}"
  [ -n "$q" ] || { gate $w fail "$2 not run / not collected"; return; }
  ref=$(grep -aE '\] REF sha [0-9a-f]{16}' "$q/n0/session_n0.log" | tail -1 | grep -oE 'REF sha [0-9a-f]{16}' | awk '{print $3}')
  [ "$ref" = 1c7c6aaf0fab77e8 ] && gate $w ok "REF $ref == arm c" || gate $w fail "REF ${ref:-none} != arm c 1c7c6aaf0fab77e8"
  acc=$(grep -aoE 'GSM8K \[M\] accuracy=[0-9.]+' "$q/n0/session_n0.log" | tail -1 | cut -d= -f2)
  python3 -c 'import sys; sys.exit(0 if float(sys.argv[1] or 0) >= 0.945 else 1)' "${acc:-0}" && gate $w ok "GSM8K-200 $acc >= 0.945" || gate $w fail "GSM8K-200 ${acc:-none} < 0.945"
  s1=$(sref $2); s2=$(sref $4)
  if [ -n "$s1" ] && [ "$s1" = "$s2" ]; then gate $w ok "SREF $2 $s1 == $4 (sampled token-exact, seed 11, same phase history)"; else gate $w fail "SREF $2 ${s1:-none} vs $4 ${s2:-none}"; fi
  for st in $2 $3; do o=${SD[$st]:-}; [ -n "$o" ] || continue
    for n in 0 1; do f=$o/n$n/server_n$n.log; x=$(grep -ac 'wait deadline 5 s' "$f"); y=$(grep -aoE 'wait deadline [0-9.]+ s' "$f" | grep -vc 'wait deadline 5 s')
      [ "$x" -ge 4 ] && [ "$y" = 0 ] && gate $w ok "$st n$n wait deadline 5 s x$x" || gate $w fail "$st n$n wait deadline 5 s x$x other $y"
      grep -aqE 'poll ERR|guard stop' "$f" && gate $w fail "$st n$n poll ERR / guard stop"; done; done
  [ -n "$b" ] || { gate $w fail "$3 (SIM 1) not run / not collected"; return; }
  grep -aq 'RESULT s5 node0 rc=0' "$b/n0/session_n0.log" && gate $w ok "$3 RESULT rc=0" || gate $w fail "$3 RESULT not rc=0"
  for n in 0 1; do pa=$(grep -aF "R6K PA1: a sparse sampled verify's merge, accept and commit run in one launch" "$b/n$n/server_n$n.log" | grep -oE ' TP[0-9]+ ' | sort -u | wc -l)
    [ $n = 1 ] && continue; [ "$pa" -ge 1 ] && grep -aF "R6K PA1: a sparse sampled verify's merge, accept and commit run in one launch" "$b/n0/server_n0.log" | grep -qE ' TP0 ' && gate $w ok "$3 n0 PA1 proof on TP0 ($pa rank(s) log it; rank-0 line by design)" || gate $w fail "$3 n0 no PA1 proof on TP0"; done
  if [ $w = 3 ]; then for n in 0 1; do grep -aqF '[AR] xfab' "$q/n$n/server_n$n.log" "$b/n$n/server_n$n.log" 2> /dev/null && gate 3 fail "th1s n$n has an [AR] xfab line (H1 must be absent)" || gate 3 ok "th1s n$n no [AR] xfab line"
      x=$(grep -aF 'DFLASH sparse pack: HIP top-k kernel built for gfx1250' "$q/n$n/server_n$n.log" | grep -oE ' TP[0-9]+ ' | sort -u | wc -l); [ "$x" = 4 ] && ! grep -aq 'HIP kernel disabled' "$q/n$n/server_n$n.log" && gate 3 ok "th1s n$n H2 pack 4/4" || gate 3 fail "th1s n$n H2 pack $x/4 or disabled"; done; fi
  x=$(grep -aoE 'dflash_sparse_verify_ct=[0-9]+' "$b/n0/session_n0.log" | tail -1 | cut -d= -f2); [ "${x:-0}" -gt 0 ] && gate $w ok "dflash_sparse_verify_ct $x > 0" || gate $w fail "dflash_sparse_verify_ct ${x:-absent}"
  [ $w = 2 ] && { grep -aE 'E0PROOF n0 ed2' "$b/n0/session_n0.log" | tail -1 | sed -E 's/^[^ ]+ \[s5 node 0\] /  /' | cut -c1-300
    grep -aqE 'E0PROOF n0 ed2: E-D inbox ranks 4/4' "$b/n0/session_n0.log" && gate $w ok "ED2 E-D inbox 4/4 (node 0)" || gate $w fail "ED2 E-D inbox not 4/4"; }
  grep -hE 'SBENCH (client|thru|cycle)' "$b/n0/session_n0.log" | sed -E 's/^[^ ]+ \[s5 node 0\] //' | cut -c1-300 | sed 's/^/  /'
  cy=$(cyc $3); med=$(echo "$cy" | grep -oE 'med=[0-9.]+' | head -1 | cut -d= -f2); tps=$(grep -aoE 'tok/s/user@p90itl=[0-9.]+' "$b/n0/session_n0.log" | tail -1 | cut -d= -f2)
  echo "  SBENCH $lab: cycle med ${med:-?} p90 $(echo "$cy" | grep -oE 'p90=[0-9.]+' | head -1 | cut -d= -f2) ms (arm c 5.406 / 5.530), P90 tok/s/user ${tps:-?} (c 742.2)"
  eval "MED$w=${med:-}"; }
refl() { grep -aE '\] REF sha [0-9a-f]{16}' "${SD[$1]:-/nonexistent}/n0/session_n0.log" 2> /dev/null | tail -1 | sed -E 's/^.*\] (REF sha [0-9a-f]{16}).*per prompt: ([0-9a-f ]+)\).*$/\1 per prompt \2/'; }
srefl() { grep -aE '\] SREF sha [0-9a-f]{16}' "${SD[$1]:-/nonexistent}/n0/session_n0.log" 2> /dev/null | tail -1 | sed -E 's/^.*\] (SREF sha [0-9a-f]{16}).*per prompt: ([0-9a-f ]+)\).*$/\1 per prompt \2/'; }
if [ "$T2" = 1 ]; then { echo "== probe / H1: ${H1V:-no verdict}"; [ -n "$HID" ] && python3 -I "$D/t2rep.py" "$OUT/logs/$HID" "$OUT/t2dec_$HID.txt"; } >> "$RT" 2>&1; else
{ echo "== probe / H1: ${H1V:-no verdict}"
  for st in th1sr ctl1 th1qr th1q th1sq; do [ -n "${SD[$st]:-}" ] || continue; r=$(refl $st); echo "BASIS $st: ${r:-REF none} | $(srefl $st)"
    case $st in th1sr|ctl1|th1qr) case "$r" in "REF sha 1c7c6aaf0fab77e8"*) echo "  GATE ok   BASIS $st REF == arm c 1c7c6aaf0fab77e8 (smoke,ref first)";; *) echo "  GATE FAIL BASIS $st REF ${r:-none} != arm c 1c7c6aaf0fab77e8 (smoke,ref first)";; esac;; esac; done
  if [ -n "${SD[th1sr]:-}" ] && [ -n "${SD[ctl1]:-}" ]; then a=$(sref th1sr); c=$(sref ctl1); [ -n "$a" ] && [ "$a" = "$c" ] && echo "  GATE ok   BASIS SREF th1sr $a == ctl1 (T-H1s sampled token-exact; bench = th1s of hold tp8s_s5th_TH_1224_201039)" || echo "  GATE FAIL BASIS SREF th1sr ${a:-none} vs ctl1 ${c:-none}"; fi
  if [ -n "${SD[th1sq]:-}" ]; then CS=ctl1; [ -n "${SD[ctl1]:-}" ] || CS=ctl1s; armblock 3 th1sq th1s $CS "T-H1s"
    if [ $G3 = 1 ] && [ -n "${MED3:-}" ] && python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= 5.346 else 1)' "$MED3"; then echo "VERDICT T-H1s KEEP-bar (gates green, cycle med $MED3 <= 5.346 ms; H2 + H4 only)"
    elif [ $G3 = 1 ]; then echo "VERDICT T-H1s above-bar (gates green, cycle med ${MED3:-?} > 5.346 ms; H2 + H4 only)"; else echo "VERDICT T-H1s VOID/FAIL (see GATE FAIL)"; fi; fi
  case "$HELD" in *" th1 "*) armblock 1 th1q th1 ctl1 "T-H1";; *" th1b "*) armblock 1 th1qr th1 ctl1 "T-H1";; esac
  [ -n "${SD[th1prof]:-}" ] && echo "  A1-style profile traces: ${SD[th1prof]}/n0/traces ($(find "${SD[th1prof]}/n0/traces" -type f 2> /dev/null | wc -l) files): DRH readout (topk x11 -> pack x1; ncclDevKernel + dda:: -> xfab_ag x3; PA1 x1)"
  case "$HELD" in *" th1 "*|*" th1b "*) if [ $G1 = 1 ] && [ -n "${MED1:-}" ] && python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= 5.346 else 1)' "$MED1"; then echo "VERDICT T-H1 KEEP (gates green, cycle med $MED1 <= 5.346 ms; H1: ${H1V:-?})"
  elif [ $G1 = 1 ]; then echo "VERDICT T-H1 DROP-speed (gates green, cycle med ${MED1:-?} > 5.346 ms)"; else echo "VERDICT T-H1 VOID/FAIL (see GATE FAIL)"; fi;; esac
  if [ "$TH2" = 1 ]; then armblock 2 th2q th2 ctl2 "T-H2a"
    LIM=$(python3 -c 'import sys; print(f"{float(sys.argv[1]) - 0.030:.3f}")' "${MED1:-5.346}" 2> /dev/null)
    if [ $G2 = 1 ] && [ -n "${MED2:-}" ] && python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$MED2" "$LIM"; then echo "VERDICT T-H2a KEEP (gates green, cycle med $MED2 <= T-H1 - 0.030 = $LIM ms)"
    elif [ $G2 = 1 ]; then echo "VERDICT T-H2a DROP-speed (cycle med ${MED2:-?} > $LIM ms)"; else echo "VERDICT T-H2a VOID/FAIL (see GATE FAIL)"; fi; fi
} >> "$RT" 2>&1; fi
mv "$RT" "$OUT/th1_results.txt"; $SSH $H1 "touch ~/$KD/STOP" 2> /dev/null
grep -E 'GATE FAIL|VERDICT|SBENCH T-|probe / H1' "$OUT/th1_results.txt" | sed 's/^/  /'; say "CHAIN_TH1 DONE hold ${HID:-none} rc $rh -> $OUT/th1_results.txt"
