#!/bin/bash
# chain12.sh (TP8S 08:5xZ; TP8K2 queue §1a Q3, main "one multi-lane L4 hold, each lane with its static diff first; no FK3-only
# hold"): after chain11b (cyc8 end -> CPU gap 2 -> per-node gap probe hold; it rewrites c11_gates.txt in place), ONE np8 hold on
# node-b0+node-b1 (stage_b11 v6 = v5 rebased onto 0568f9c8a811, image sgl-dev 12-21, B11_TAG=Q3),
# steps in this order (B11_ORDER=steps), every lane slot T=1500 s, a lane only if its compile gate PASSed and its static diff is on file:
#   R1S   (TP8X) bitwise chain + graph of a8x2s / a8r1s / a8s1s vs r1b0s chain / graph, traced trb3 (trb) + ONE rank-rotation twin (trbrot)
#   R1L4  (TP8X) ABBA r1b0s / a8x2s / a8r1s / a8s1s + A-A (r1b0s first vs last), D lines
#   SPL4  (TP8X) FANOUT=split a8sps: chain + graph, ABBA vs r1b0s + A-A, traced trsp (twin of trb in R1S)
#   FK3R2 (FK3)  b8sm / b8smk chains, ABBA r8s / r8sm / b8sm / b8smk, D lines (R2 + KT)
#   FK3J1 (FK3)  J1' only (TP8S 09:36Z): b8sm / gb8sm2 chains (gate: gb8sm2 digest == b8sm digest, bitwise), ABBA b8sm / gb8sm2,
#                D b8sm -> gb8sm2; gb8sm and trgb8m are gone. Runs only if (a) c11_gates.txt has "GATE fk3j1 PASS gb8sm2 ..."
#                (fk3d_side.sh), (b) K/.q3_j1prime_ok exists (TP8S: FK3's node-c abba3 base vs J1' not slower, main's rule),
#                (c) bundle FK3 np8 keys = fk3np8_keys 5bc91e312487 + j1_keys 74a42771bb2d; checked when the lanes are built
#                (after CHAIN11B DONE, the fdrcp gap and a <= 10 min wait for a live fk3d_side); else dropped with a log line.
#   cp8   (FDR)  fdr8r.sh cp: check8 / replay8 c1p_d8_cp, digest8 base == c1p_d8_cp, bench c1p_d8 vs c1p_d8_cp ABBA
#   FK3TR (FK3)  traced twins trr8m / trb8m / trb8mk
# v2 09:1xZ (TP8S 09:04Z + review a872b75a): (H1) idle() = chain14's rule before cb12 (no local xlock_a0.sh, no live xl step, no
# yyq_tp8s_ container); (H2) the compile-container refusal sits in hold() right before stage_b11 (Q3 and Q3b); (M3) the chain11b
# wait and the cb12 wait STOP unless their done markers are there; (L4) cb12 rc checked, an RC= line counts only from an output
# file written after this launch (node mtime >= node epoch at launch); wait target CHAIN11B DONE; FDR DIG rule; q3_r1_arms.txt.
# Gates read: c11_gates.txt (after CHAIN11B DONE only: GATE fk3 / fk3j1 / r1 / r1pf_a8s1s / sp / c8 / gap [/ fdrcp]); fdrcp missing ->
# a short CPU gap here (cb12.sh fdrcp on both hosts, no hold runs during it): RC=0 x2, DIG 11 == 12 (or, with FDR's STATUS line
# "Q3 FDRCP S8-ONLY OK", equal rows-8 ddraft md5 of the arm AND of the off arm on both hosts), fdr_n8_base rows-8 ddraft md5 equal on
# both hosts (FDR 09:1xZ, always required), DIFF vs c1p_d8, 0 spill, and
# FDR's md5 rule (08:5xZ): arm ISA has node-c canon d8b84bf96c7c -> ok; else if this host's c1p_d8 (off) still has its canon
# 7b1fe8414261 -> FAIL (only the arm moved: send FDR both md5s, no override); else (host codegen moved both) ok only with FDR's
# LDO confirmation recorded as K/.fdrcp_ldo_ok. The runtime correctness gate stays digest8 base == c1p_d8_cp (fdr8r.sh cp).
# Static diffs (owners' records, read-only greps; overrides in K/q3_sdiff.txt "SDIFF <lane> OK <source>"):
#   FK3J1  recorded: lanes/FK3/R2AB_HANDOFF.md J1 "Static diff: none" (env token SGLANG_AMD_MONO_K3W_RING_UG=3); J1' gb8sm2 =
#          same TREE_R2, + env token SGLANG_AMD_MONO_K3_UGPRE=2 (j1_keys 74a42771bb2d)
#   R1, SP (TP8X), FK3R2 / FK3TR (FK3), cp8 (FDR): object/CPU gates recorded in STATUS, explicit static-diff line asked for
#   08:5xZ; owners answer with a line "SDIFF-Q3 <lane> OK" in their STATUS.md (or TP8S writes it into q3_sdiff.txt).
#   Q3_SDIFF_STRICT=1 (default): a lane without one when chain11 ends is left out (reported); 0 = run it, marked "no sdiff".
# Hold: pwrsamp (amd-smi power + sclk, 2 s) on both hosts for the whole hold (rotation arm: trb3 vs trbrot on the same samples);
# R1 arm set (TP8K2 08:58Z, M0 FAIL->F1): optional K/q3_r1_arms.txt, lines "DROP <arm>" / "SWAP <old> <new>" (# comments),
# applied to R1S + R1L4 only (runs and D lines); absent at submit -> R1 as staged + a WARN line.
# GPUMAP lines = the physical map (manifest). Failure: a fault / HANG stops (nothing killed, report); any other failed step
# (LR FAIL / KEYS_REFUSED / FDR8 FAIL) -> ONE resubmit of the steps after it in a fresh hold (Q3b). Results: q3_results.txt,
# BITWISE lines (rank-0 DIGEST of every chain / graph run vs the base arm's run of the same kind), dumps + rank logs -> q3dumps/<XID>/,
# RUN_MANIFEST.
# v3 09:2xZ (TP8S 09:20Z + review a447e405): (M2) every lane slot T=1500 s (B11_LANE_T .. B11_LANE6_T, Q3_LANE_T), est bench 85 /
# trace 130; (M3) frozen copy (below); (S1) R1S runs r1b0s:graph, BITWISE compares X:chain vs base:chain and X:graph vs base:graph
# (base digests kept across Q3 / Q3b in q3_bitref.json).
# v4 09:5xZ (TP8S 09:41Z / 09:44Z / 09:46Z; main 09:40Z lanes drop ~every 30 min, 09:4xZ CE burst node-b0 0004): SHORT HOLDS in
# value order C8D (cyc8 c8r2..c8r4, 12-15 image) -> X2 -> SPL4 -> SPF -> FK3R2 -> CP8 -> TR -> [FK3J1 only with GATE fk3j1 PASS gb8sm2
# AND K/.q3_j1prime_ok] -> FK3TR. Every hold (and retry): cross-node gate (lanes all-ones >= 120 s on both nodes, newest sample
# < 40 s; newest ACALINE STATUS (CE) >= 600 s old; <= 30 min; CE never clear -> "CE GATE 30 MIN", exit 5), stop file archived,
# XL_STOPFILE, first step fab with B11_FABG=3 (GPU3<->GPU3). VOID = a LANEDROP sample inside a step's go..done window +-10 s
# (timing void, digests count). Retry (<= 2 a hold, only the steps not done or VOID) after a lane-sampler stop, an ABORT or a VOID
# lane step; config refusals (KEYS_REFUSED / CACHE CHANGED / parity / refusing) are not retried; HANG / fault text stops all.
# The section-0 STOP marker is "[chain11b HH:MM:SS] STOP:" only (an xlock "LANE SAMPLER STOP" line in chain11b.out is not one).
# v5 15:0xZ (= TP8S 10:23Z "chain12 v2"; main 10:2xZ after the node-b1 0001 CE burst 10:13-10:16Z):
# (P) every hold and every retry starts with step fab2 = BOTH 1+1 probes in one step, fsmoke 0 0 --label F00, then (only if it
#     passed) fsmoke 3 3 --label F33 (stage_b11 v7 = v6 722c90ff06c5 + fab2 + fdrtr; every v6 step unchanged). A failed probe fails
#     the step and xlock runs no further step, so no lane step runs without both probes PASS.
# (C) in-hold CE-burst stop: a watcher (own child, ends with the hold or with this script) reads the ACALINE ... STATUS= lines of the
#     newest 2 soak logs (either node, any domain; key = host + PCI domain; one event = one STATUS line, deduped; kernel time >= hold
#     submit). >= 3 events on one key within 300 s -> one line appended to that hold's XL_STOPFILE (xlock stops after the current
#     step, nothing killed), raw lines to q3_ceburst_<tag>.txt and to chain12.out. After that hold: "CE BURST STOP", no retry,
#     results collected, exit 6. A final scan right after the hold catches a burst in the hold window the watcher missed.
# (G) pre-hold gates unchanged (lanes >= 120 s, no CE on any domain >= 600 s, 30-min rule, two lane skips -> STOP; VOID retry <= 2;
#     XN1_FABRIC_INFO / XN1_CEQ_WARN unset). Single-GPU slots (node-b0 GPUs 0-2, node-b1 GPUs 1-3) are not used here: holds are np8.
# (R) restart: q3_gates.txt is kept (GATE fdrcp PASS -> no recompile); old non-empty q3_results / q3_void / q3_holds are copied to
#     <name>_prev_<HHMMSS>.txt first; stage_b11.sh accepted as 0568f9c8a811 / v6 722c90ff06c5 / v7, v7 installed (temp+mv).
# (W) refuses outside 02:30-14:05Z (at start and before every hold); stage_b11 / xlock keep their own 14:25Z refusals.
# LAUNCH (M3; bash reads a script while it runs, so a live run must never see an edit of chain12.sh):
#   cd K && cp chain12.sh .c12run.tmp && mv .c12run.tmp .c12run.sh && nohup setsid bash .c12run.sh > chain12.out 2>&1 < /dev/null &
# (= TP8S's "cp chain12.sh .c12run.sh && nohup setsid bash .c12run.sh", with temp+mv so a live .c12run.sh is never rewritten in place).
# A plain "bash chain12.sh" freezes itself the same way and re-execs; a second live run exits 4 on .chain12.lock. cb12.sh,
# stage_b11.sh, pwrsamp.sh, the v6 file and the gate / sdiff / arm files are read when used.
# v3b 09:3xZ (TP8S 09:31Z, main 09:2xZ): stage_b11 v6 = .stage_b11_v6.tmp (v5's lane3..6 / B11_LANE<n>_T / cp8 / B11_ORDER=steps /
# PAR triggers on top of 0568f9c8a811's gap / FAILGAP / c8s1d / B11_FABG); installed only while stage_b11.sh is still 0568f9c8a811
# (else STOP: rebase first). FK3J1 = J1' gb8sm2 only, under (a)-(c) above (TP8S 09:36Z); SKIP / FAIL / no file = dropped, logged.
set -u
case "$(basename "$0")" in
  .c12run.sh) ;;
  *) d0=$(cd "$(dirname "$0")" && pwd); cp "$0" "$d0/.c12run.tmp" && mv "$d0/.c12run.tmp" "$d0/.c12run.sh" && exec bash "$d0/.c12run.sh" "$@"
     echo "[chain12] cannot freeze a copy to .c12run.sh: exit"; exit 4;;
esac
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
exec 9> "$D/.chain12.lock"; flock -n 9 || { echo "[chain12 $(date -u +%T)] another chain12 run holds .chain12.lock: exit"; exit 4; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
LANES=${WS}/tp4mono/campaign/lanes
V7=.stage_b11_v7.tmp; V7MD5=${Q3_V7MD5:-07c3f91ea175}; V6MD5=722c90ff06c5; V6BASE=0568f9c8a811   # (v5) v7 file; v6; v6's base
say() { echo "[chain12 $(date -u +%T)] $*"; }
inwin() { [ -n "${Q3_STUB_NOWIN:-}" ] && return 0; local m; m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); [ $m -ge 150 ] && [ $m -lt 845 ]; }  # 02:30-14:05Z (Q3_STUB_NOWIN: stub tests only)
inwin || { say "STOP: $(date -u +%T) is outside the node-b0/12 hold window 02:30-14:05Z: exit"; exit 3; }
ce_last() {
  local t; t=$(grep -h 'ACANEW' $(ls -t "$D"/soak_1224_*.log 2>/dev/null | head -3) /dev/null 2>/dev/null | grep -oE '^SOAK node-b[12] [0-9:]{8}' | awk '{print $3}' | sort | tail -1)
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
# 0. chain11b end: CHAIN11B DONE is required (M3); a chain11b STOP ends the wait and stops here (report)
for i in $(seq 1 2400); do grep -qE "CHAIN11B DONE|\[chain11b [0-9:]+\] STOP:" chain11b.out 2>/dev/null && break; sleep 5; done
say "chain11b: $(grep -E 'CHAIN11B DONE|\[chain11b [0-9:]+\] STOP:' chain11b.out 2>/dev/null | tail -1 | cut -c1-160)"
grep -q "CHAIN11B DONE" chain11b.out 2>/dev/null || { say "STOP: no CHAIN11B DONE (chain11b stopped or 3.3 h wait ran out): report"; exit 3; }
unset XN1_CEQ_WARN XN1_FABRIC_INFO   # TP8S 09:56Z: Q3 holds keep the full fabric / CE gates
argv_live() {  # argv_live <argv[1] glob> [cwd]: a live "bash <script>" process (argv check, so other shells' text never matches)
  local p a; for p in $(pgrep -f "${1//\*/.*}"); do a=$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | sed -n 2p)
    case "$a" in $1) [ -z "${2:-}" ] || [ "$(readlink /proc/$p/cwd)" = "$2" ] && return 0;; esac; done; return 1; }
xl_live() { argv_live "${Q3_XL_GLOB:-*xlock_a0.sh}"; }
for i in $(seq 1 180); do argv_live '*.c11[a-z]run.sh' "$D" || break; [ $i = 1 ] && say "waiting (<= 30 min) for the live chain11 continuation to end"; sleep 10; done
argv_live '*.c11[a-z]run.sh' "$D" && { say "STOP: a chain11 continuation (.c11?run.sh) still runs after 30 min: report"; exit 3; }
say "chain11 markers: $(grep -oE 'CHAIN11[A-Z]? DONE' chain11b.out | tr '\n' ' ')"
[ -s c11_gates.txt ] || { say "STOP: no c11_gates.txt: report"; exit 3; }
sed 's/^/  /' c11_gates.txt
g() { grep -qE "^GATE $1 PASS" c11_gates.txt q3_gates.txt 2>/dev/null; }
touch q3_gates.txt; [ -s q3_gates.txt ] && say "q3_gates.txt kept (v5 restart rule): $(tr '\n' ';' < q3_gates.txt | cut -c1-220)"
idle() {  # chain14's rule: no local xlock coordinator (a hold, also between steps), no live xl step, no yyq_tp8s_ container
  xl_live && return 1
  local h o; for h in $H11 $H12; do
    o=$(timeout 60 ssh $SSHO $h 'n=0; for c in $(docker ps --format "{{.Names}}" | grep "^yyq_xl_"); do
      docker top $c -o args 2>/dev/null | tail -n +2 | grep -vqxE "/sbin/docker-init -- sleep infinity|sleep infinity" && n=$((n+1)); done
      echo "$n $(docker ps --format "{{.Names}}" | grep -c "^yyq_tp8s_")"')
    [ "$o" = "0 0" ] || return 1
  done; return 0; }
declare -A T0
# 1. FDR CP cache (only if the gates file has no fdrcp line)
[ "${Q3_FDRCP:-build}" = skip ] && ! g fdrcp && { echo "GATE fdrcp SKIP (Q3_FDRCP=skip at launch: no CPU gap, CP8 hold out)" >> q3_gates.txt; say "$(tail -1 q3_gates.txt)"; }
if ! g fdrcp && [ "${Q3_FDRCP:-build}" != skip ]; then
  for i in $(seq 1 60); do idle && break; [ $i = 1 ] && say "waiting: a hold or compile container is live on 11/12"; sleep 20; done
  idle || { say "STOP: 11/12 not idle after 20 min (no compile beside a hold): report"; exit 3; }   # (H1)
  ok=1; why=""
  for h in 11 12; do HH=$H11; [ $h = 12 ] && HH=$H12
    T0[$h]=$(timeout 60 ssh $SSHO $HH 'date +%s'); [ -n "${T0[$h]}" ] || { say "STOP: no node epoch from pod-$h"; exit 3; }
    bash cb12.sh pod-$h fdrcp > cb12_$h.out 2>&1; rb=$?                                              # (L4) rc checked
    [ $rb = 0 ] || { ok=0; why="$why cb12-rc$rb@$h"; say "cb12 pod-$h rc=$rb: $(tail -2 cb12_$h.out | tr '\n' ' ' | cut -c1-160)"; }
  done
  say "fdrcp compile started: $(grep -hE 'CACHE(PRESENT|MISSING)|yyq_tp8s_fdr' cb12_11.out cb12_12.out | tr '\n' ' ' | cut -c1-220)"
  for i in $(seq 1 60); do
    a=$(timeout 60 ssh $SSHO $H11 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_fdr(cp|off|base)"'); b=$(timeout 60 ssh $SSHO $H12 'docker ps --format "{{.Names}}" | grep -cE "^yyq_tp8s_fdr(cp|off|base)"')
    [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 15; done
  [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] || { say "STOP: fdrcp/fdroff/fdrbase containers still up after 15 min (11:${a:-?} 12:${b:-?}): report"; exit 3; }  # (M3)
  for h in 11 12; do HH=$H11; [ $h = 12 ] && HH=$H12
    for bn in fdrcp fdroff fdrbase; do  # (L4) only an output file written after this launch counts: node mtime >= node epoch at launch
      timeout 60 ssh $SSHO $HH "f=~/tp4mono/tp8s/wcl/${bn}_$h/${bn}_$h.out; [ -s \$f ] && echo \"MTIME \$(stat -c %Y \$f)\" && cat \$f" > ${bn}_$h.raw
      mt=$(sed -n '1s/^MTIME //p' ${bn}_$h.raw); tail -n +2 ${bn}_$h.raw > ${bn}_$h.out
      [ -n "$mt" ] && [ "$mt" -ge "${T0[$h]}" ] || { ok=0; why="$why stale-or-missing-${bn}@$h(mtime ${mt:-none} < launch ${T0[$h]})"; : > ${bn}_$h.out; }
    done; done
  grep -hE "^KC .*(COMPILED|DIG)|WARM_FAIL|ISA_SPILL|GATE|SAME|DIFF|RC=" fdrcp_11.out | cut -c1-200 | sed 's/^/  [11] /'
  for h in 11 12; do
    grep -q '^RC=0' fdrcp_$h.out || { ok=0; why="$why RC!=0@$h"; }
    grep -q '^RC=0' fdroff_$h.out || { ok=0; why="$why off-RC!=0@$h"; }
    grep -q '^RC=0' fdrbase_$h.out || { ok=0; why="$why base-RC!=0@$h"; }
    grep -qE '^DIFF diff-expected' fdrcp_$h.out || { ok=0; why="$why no-DIFF-vs-c1p_d8@$h"; }
    grep -q 'CACHEMISSING' cb12_$h.out && { ok=0; why="$why $(grep -o 'CACHEMISSING [^ ]* [^ ]*' cb12_$h.out | tr '\n' ' ')"; }
    grep -q '^ISA_SPILL fdr_n8_c1p_d8_cp' fdrcp_$h.out && { ok=0; why="$why spill@$h"; }
    am=$(grep -oE '^ISA fdr_n8_c1p_d8_cp md5 [0-9a-f]+' fdrcp_$h.out | awk '{print substr($4,1,12)}' | tr '\n' ,)
    om=$(grep -oE '^ISA offref md5 [0-9a-f]+' fdroff_$h.out | awk '{print substr($4,1,12)}' | tr '\n' ,)
    if grep -qE '^ISA fdr_n8_c1p_d8_cp md5 d8b84bf96c7c.*ddraft_s8' fdrcp_$h.out; then :
    elif [ -z "$om" ]; then ok=0; why="$why arm-md5!=canon@$h[$am]+no-off-md5"
    elif grep -qE '^ISA offref md5 7b1fe8414261.*ddraft_s8' fdroff_$h.out; then ok=0; why="$why ONLY-ARM-MOVED@$h arm[$am] off[$om](send FDR both, no override)"
    elif [ -e .fdrcp_ldo_ok ]; then why="$why both-moved@$h arm[$am] off[$om] accepted(.fdrcp_ldo_ok)"
    else ok=0; why="$why both-moved@$h arm[$am] off[$om] needs FDR LDO confirm (.fdrcp_ldo_ok)"; fi
  done
  d11=$(grep -hE '^KC .* DIG ' fdrcp_11.out | cut -d' ' -f4-); d12=$(grep -hE '^KC .* DIG ' fdrcp_12.out | cut -d' ' -f4-)
  s8() { grep -oE "^ISA $1 md5 [0-9a-f]+ .*ddraft_s8" $2 | awk '{print substr($4,1,12)}' | head -1; }
  a11=$(s8 fdr_n8_c1p_d8_cp fdrcp_11.out); a12=$(s8 fdr_n8_c1p_d8_cp fdrcp_12.out); o11=$(s8 offref fdroff_11.out); o12=$(s8 offref fdroff_12.out)
  b11=$(s8 baseref fdrbase_11.out); b12=$(s8 baseref fdrbase_12.out)
  [ -n "$b11" ] && [ "$b11" = "$b12" ] || { ok=0; why="$why base-s8-11!=12($b11/$b12; FDR 09:1xZ: cp8 out)"; }   # FDR: base rows-8 equal on both hosts
  if [ -n "$d11" ] && [ "$d11" = "$d12" ]; then :
  elif grep -q "Q3 FDRCP S8-ONLY OK" $LANES/FDR/STATUS.md 2>/dev/null && [ -n "$a11" ] && [ "$a11" = "$a12" ] && [ -n "$o11" ] && [ "$o11" = "$o12" ]; then
    why="$why DIG-11!=12 accepted rows-8-only (FDR 'Q3 FDRCP S8-ONLY OK'; s8 arm $a11 == , off $o11 ==)"
  else ok=0; why="$why DIG-11!=12 (s8 arm $a11/$a12 off $o11/$o12; strict: no FDR S8-ONLY line)"; fi
  echo "GATE fdrcp $([ $ok = 1 ] && echo PASS || echo FAIL)${why:+ $why}" >> q3_gates.txt; say "$(tail -1 q3_gates.txt)"
fi
# 2. static diffs on file (read once here; chain12 is started long before CHAIN11 DONE, so owners have had the time)
sd() { grep -qE "^SDIFF $1 OK" q3_sdiff.txt 2>/dev/null || grep -qE "SDIFF-Q3 $1 OK" $LANES/$2/STATUS.md 2>/dev/null; }
grep -q '^SDIFF FK3J1 OK' q3_sdiff.txt 2>/dev/null || echo "SDIFF FK3J1 OK lanes/FK3/R2AB_HANDOFF.md J1 static diff none; J1' gb8sm2 = same TREE_R2 as b8sm, env tokens only (RING_UG=3, K3_UGPRE=2; j1_keys 74a42771bb2d)" >> q3_sdiff.txt
need="R1:TP8X SP:TP8X FK3R2:FK3 FK3J1:FK3 FK3TR:FK3 FDRCP:FDR"
miss=""; for p in $need; do sd ${p%%:*} ${p#*:} || miss="$miss ${p%%:*}"; done
say "static diffs on file: $(for p in $need; do sd ${p%%:*} ${p#*:} && printf '%s ' ${p%%:*}; done)| missing:${miss:- none} (strict=${Q3_SDIFF_STRICT:-1})"
use() {  # use <lane> <sdiff key> <gate...>: 0 if the lane runs
  local l=$1 k=$2 x; shift 2
  for x in "$@"; do g $x || { say "lane $l OUT: gate $x not PASS"; return 1; }; done
  if ! sd $k $(case $k in R1|SP) echo TP8X;; FDRCP) echo FDR;; *) echo FK3;; esac); then
    [ "${Q3_SDIFF_STRICT:-1}" = 1 ] && { say "lane $l OUT: no static diff on file ($k)"; return 1; }
    say "lane $l IN without a static diff on file ($k; Q3_SDIFF_STRICT=0)"; fi
  return 0
}
# 3. short holds (TP8S 09:41Z / 09:44Z / 09:46Z, main 09:40Z + 09:4xZ: lanes drop ~every 30 min, CE burst on node-b0 0004):
# one hold of <= ~15 min per lane group, value order; every hold = [cross-node gate] -> stop file archived -> pwrsamp ->
# stage_b11 v7 "fab2 (F00 then F33, 1+1) + the group's step(s)" (B11_ORDER=steps, XL_STOPFILE, CE-burst watcher) -> results + VOID check.
# est: setup 180 s + fab2 110 s + per lane (resid 20 + chain/graph 40, bench 85, trace 130) + 50 s between steps + end 60 s.
R1K=/k/tp8s/r1l4_keys.sh; SPK=/k/tp8s/spl4_keys.sh; FKK=/k/FK3/np8/fk3np8_keys.sh
r1edit() {  # r1edit <lane line>: apply K/q3_r1_arms.txt (DROP <arm> / SWAP <old> <new>) to runs and D lines
  python3 - "$1" q3_r1_arms.txt <<'EOF'
import sys
line, f = sys.argv[1].split(), sys.argv[2]
drop, swap = set(), {}
for l in open(f):
    w = l.split("#")[0].split()
    if len(w) == 2 and w[0] == "DROP": drop.add(w[1])
    elif len(w) == 3 and w[0] == "SWAP": swap[w[1]] = w[2]
    elif w: sys.exit(f"bad line in {f}: {l.strip()}")
head, out = line[:3], []
for t in line[3:]:
    p = t.split(":")
    if p[0] == "D":
        if p[1] in drop or p[2] in drop: continue
        p[1], p[2] = swap.get(p[1], p[1]), swap.get(p[2], p[2])
    else:
        if p[0] in drop: continue
        p[0] = swap.get(p[0], p[0])
    out.append(":".join(p))
print(" ".join(head + out))
EOF
}
est() { local s=0 w; for w in $1; do case $w in *:chain|*:graph) s=$((s + 40));; *:bench) s=$((s + 85));; *:trace) s=$((s + 130));; esac; done; echo $((s + 20)); }
HN=(); declare -A HSTEP HLANE HIMG HEST HSE
hest() { local n0 n1; n0=$(echo ${HSTEP[$1]} | wc -w); n1=$(echo $2 | wc -w); echo $(( 180 + 110 + 60 + 50 * n1 + HSE[$1] * n1 / n0 )); }  # hest <hold> <steps>
addh() { HN+=("$1"); HSTEP[$1]=$2; HLANE[$1]=$3; HIMG[$1]=$4; HSE[$1]=$5; HEST[$1]=$(hest $1 "$2"); }
IMGB=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; IMGA=rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221
# H0 C8D: cyc8 continuation (c8s4 warmed train1 at 09:37:50; c8r1 base_1.json is on the nodes in h3/out/cyc8)
if g c8; then addh C8D "c8r2 c8r3 c8r4" "" $IMGB 330; else say "hold C8D OUT: gate c8 not PASS"; fi
# H1 X2: a8x2s ABBA + its chain / graph bitwise vs r1b0s (TP8K2 value order 1)
if use X2 R1 r1; then L="$R1K mono X2 r1b0s:chain a8x2s:chain r1b0s:graph a8x2s:graph r1b0s:bench a8x2s:bench a8x2s:bench r1b0s:bench D:r1b0s:a8x2s"
  if [ -s q3_r1_arms.txt ]; then say "R1 arm set from q3_r1_arms.txt ($(md5sum < q3_r1_arms.txt | cut -c1-12)): $(grep -vE '^\s*(#|$)' q3_r1_arms.txt | tr '\n' ';')"
    L=$(r1edit "$L") || { say "STOP: q3_r1_arms.txt not parsable"; exit 3; }
  else say "WARN: no q3_r1_arms.txt: X2 runs as staged"; fi
  addh X2 "lane" "$L" $IMGA $(est "$L"); fi
# H2 SPL4 a8sps, H2b SPF a8spf (split fanout; spl4 keys source r1l4)
if use SPL4 SP r1 sp; then L="$SPK mono SPL4 a8sps:chain a8sps:graph r1b0s:bench a8sps:bench a8sps:bench r1b0s:bench D:r1b0s:a8sps"; addh SPL4 "lane" "$L" $IMGA $(est "$L")
  L="$SPK mono SPF a8spf:chain r1b0s:bench a8spf:bench a8spf:bench r1b0s:bench D:r1b0s:a8spf"; addh SPF "lane" "$L" $IMGA $(est "$L"); fi
# H3 FK3R2: r8s / b8sm / b8smk ABBA (R2 + KT), bench only (r8sm and the digest-only chains left out to stay <= 15 min)
if use FK3R2 FK3R2 fk3; then L="$FKK mono FK3R2 r8s:bench b8sm:bench b8smk:bench b8smk:bench b8sm:bench r8s:bench D:r8s:b8sm D:b8sm:b8smk D:r8s:b8smk"; addh FK3R2 "lane" "$L" $IMGA $(est "$L"); fi
# H4 FDR CP
use cp8 FDRCP fdrcp && addh CP8 "cp8" "" $IMGA 360
# H5 TP8X traces: trb3 + rank-rotation twin + trsp (one spl4 keys line)
if use TR R1 r1 sp && use TR SP r1 sp; then L="$SPK mono TR trb:trace trbrot:trace trsp:trace"; addh TR "lane" "$L" $IMGA $(est "$L"); fi
# H6 J1' gb8sm2 only with BOTH GATE fk3j1 PASS gb8sm2 (fk3d_side) AND K/.q3_j1prime_ok (TP8S 09:36Z; 09:46Z: J1' NO -> no file)
fk3d_live() { local p a; for p in $(pgrep -f '\.fk3drun\.sh'); do a=$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | sed -n 2p)
  case "$a" in *.fk3drun.sh) [ "$(readlink /proc/$p/cwd)" = "$D" ] && return 0;; esac; done; return 1; }   # bash <..>/.fk3drun.sh in this K only
for i in $(seq 1 60); do fk3d_live || break; [ $i = 1 ] && say "waiting (<= 10 min) for fk3d_side (gb8sm2 gate line)"; sleep 10; done
fk3d_live && say "WARN: fk3d_side still runs after 10 min: J1' decided on the current c11_gates line"
j1why=""
grep -qE '^GATE fk3j1 PASS gb8sm2' c11_gates.txt || j1why="$j1why (a) c11: [$(grep -h '^GATE fk3j1 ' c11_gates.txt 2>/dev/null | head -1 | cut -c1-90)]"
[ -e .q3_j1prime_ok ] || j1why="$j1why (b) no K/.q3_j1prime_ok"
k1=$(md5sum < bundle/x/forge/FK3/np8/fk3np8_keys.sh | cut -c1-12); k2=$(md5sum < bundle/x/forge/FK3/np8/j1_keys.sh | cut -c1-12)
[ "$k1" = 5bc91e312487 ] && [ "$k2" = 74a42771bb2d ] || j1why="$j1why (c) bundle keys fk3np8 $k1 / j1 $k2 (need 5bc91e312487 / 74a42771bb2d)"
if [ -n "$j1why" ]; then say "hold FK3J1 (J1' gb8sm2) OUT:$j1why"
elif use FK3J1 FK3J1 fk3; then L="$FKK mono FK3J1 b8sm:chain gb8sm2:chain b8sm:bench gb8sm2:bench gb8sm2:bench b8sm:bench D:b8sm:gb8sm2"; addh FK3J1 "lane" "$L" $IMGA $(est "$L"); fi
# H6/H7 FK3 traced twins
if use FK3TR FK3TR fk3; then L="$FKK mono FK3TR trr8m:trace trb8m:trace trb8mk:trace"; addh FK3TR "lane" "$L" $IMGA $(est "$L"); fi
[ ${#HN[@]} -ge 1 ] || { say "STOP: no Q3 hold passed its gates (report)"; exit 3; }
export B11_LANE_T=${Q3_LANE_T:-1500}   # (M2) every lane slot 1500 s: an overrun is no HANG
tot=0; say "Q3 holds (each: gate -> fab2 F00+F33 -> steps; est incl. ~3 min setup + fab2 + ~1 min end):"
for h in "${HN[@]}"; do tot=$((tot + HEST[$h])); say "  HOLD $h: fab2 ${HSTEP[$h]} ~$((HEST[$h] / 60)) min${HLANE[$h]:+ | ${HLANE[$h]#* mono }}${HIMG[$h]:+ | img ${HIMG[$h]##*:}}"; done
say "Q3 total ~$((tot / 60)) min of holds + gate waits"
[ "$(md5sum < $V7 | cut -c1-12)" = "$V7MD5" ] || { say "STOP: $V7 md5 is not $V7MD5"; exit 3; }
: > q3_dry.txt; for h in "${HN[@]}"; do echo "### $h" >> q3_dry.txt
  IMG=${HIMG[$h]} B11_LANE="${HLANE[$h]}" B11_ORDER=steps B11_STEPS="fab2 ${HSTEP[$h]}" B11_TAG=Q3$h bash $V7 --dry-print >> q3_dry.txt 2>&1 || { say "STOP: v7 dry-print failed for $h (q3_dry.txt)"; exit 3; }; done
# 4. install v7 (temp+mv; a live stage_b11 run keeps its old inode), then the holds
cur=$(md5sum < stage_b11.sh | cut -c1-12)
case "$cur" in "$V6BASE"|"$V6MD5"|"$V7MD5") ;; *) say "STOP: stage_b11.sh is $cur, not $V6BASE / v6 $V6MD5 / v7 $V7MD5 (changed since the rebase: rebase v7 first)"; exit 3;; esac
if [ "$cur" != "$V7MD5" ]; then
  cp $V7 .stage_b11.sh.c12tmp && chmod --reference=stage_b11.sh .stage_b11.sh.c12tmp && mv .stage_b11.sh.c12tmp stage_b11.sh
  say "installed stage_b11 v7 $(md5sum < stage_b11.sh | cut -c1-12) (was $cur)"
else say "stage_b11.sh is v7 $cur already"; fi
[ "$(md5sum < stage_b11.sh | cut -c1-12)" = "$V7MD5" ] || { say "STOP: stage_b11.sh is not v7 after the install"; exit 3; }
soakf() { ls -t "$D"/soak_*.log 2>/dev/null | head -1; }
lanes_ok() { python3 - "$(soakf)" "${Q3_CLEAN_S:-120}" <<'EOF'
import sys, datetime as dt
now = dt.datetime.now(dt.timezone.utc); day = now.date(); need = float(sys.argv[2])
last = {}; bad = {}
for l in open(sys.argv[1], errors="replace"):
    p = l.split()
    if len(p) < 4 or p[0] != "SOAK" or p[1] not in ("node-b0", "node-b1"): continue
    try: t = dt.datetime.combine(day, dt.time.fromisoformat(p[2]), dt.timezone.utc)
    except ValueError: continue
    last[p[1]] = t
    if p[3] != "OK": bad[p[1]] = t
ok = True; out = []
for h in ("node-b0", "node-b1"):
    if h not in last: ok = False; out.append(f"{h}:nosample"); continue
    age = (now - last[h]).total_seconds(); clean = (now - bad[h]).total_seconds() if h in bad else 1e9
    out.append(f"{h}:age{age:.0f}s,clean{min(clean, 99999):.0f}s")
    if age > 40 or clean < need: ok = False
print(("LANES_OK " if ok else "LANES_WAIT ") + " ".join(out)); sys.exit(0 if ok else 1)
EOF
}
ce_ok() { python3 - "$(soakf)" "${Q3_CE_S:-600}" <<'EOF'
import re, sys, datetime as dt
now = dt.datetime.now(dt.timezone.utc); need = float(sys.argv[2]); new = None
rx = re.compile(r"ACALINE (node-b[12]) \[\w{3} (\w{3}) +(\d+) (\d\d:\d\d:\d\d) (\d{4})\].*STATUS=")
for l in open(sys.argv[1], errors="replace"):
    m = rx.search(l)
    if m:
        t = dt.datetime.strptime(f"{m[2]} {m[3]} {m[4]} {m[5]}", "%b %d %H:%M:%S %Y").replace(tzinfo=dt.timezone.utc)
        if new is None or t > new[0]: new = (t, m[1])
if new is None: print("CE_OK no ACALINE STATUS"); sys.exit(0)
age = (now - new[0]).total_seconds()
print(("CE_OK" if age >= need else "CE_WAIT") + f" newest CE {new[1]} {new[0]:%H:%M:%S} ({age:.0f} s ago, need {need:.0f})"); sys.exit(0 if age >= need else 1)
EOF
}
xgate() {  # cross-node gate (main 09:4xZ): lanes all-ones >= 120 s AND no CE >= 600 s, wait <= 30 min. rc 0 open, 5 CE never clear, 6 lanes
  local i a b ra rb ceok=0
  for i in $(seq 1 ${Q3_GATE_N:-120}); do
    a=$(lanes_ok); ra=$?; b=$(ce_ok); rb=$?; [ $rb = 0 ] && ceok=1
    [ $ra = 0 ] && [ $rb = 0 ] && { say "GATE $1 open: $a | $b"; return 0; }
    [ $((i % 8)) = 1 ] && say "GATE $1 wait: $a | $b"; sleep ${Q3_GATE_SLEEP:-15}; done
  say "GATE $1 shut after 30 min: $a | $b"; [ $ceok = 0 ] && return 5; return 6; }
pws() { for h in $H11 $H12; do timeout 60 scp $SSHO -q pwrsamp.sh "$h:tp4mono/tp8s/pwrsamp.sh" &&
  timeout 30 ssh $SSHO $h "nohup setsid bash ~/tp4mono/tp8s/pwrsamp.sh $1 $2 > /dev/null 2>&1 < /dev/null & echo started \$!" | sed "s/^/  [pwr ${h#*pod-} $1] /"; done; }
pwe() { for h in $H11 $H12; do timeout 30 ssh $SSHO $h "touch ~/tp4mono/tp8s/pwr/$1.stop"; done; sleep 4; mkdir -p "$2"; for h in $H11 $H12; do timeout 60 scp $SSHO -q "$h:tp4mono/tp8s/pwr/pwr_$1_*.log" "$2/"; done; }
ceburst_scan() {  # ceburst_scan <t0 epoch>: rc 0 + "CEBURST ..." line + raw lines if >= 3 STATUS events on one host+domain within 300 s
  python3 - "$1" $(ls -t "$D"/soak_*.log 2>/dev/null | head -2) <<'EOF'
import re, sys, datetime as dt
t0 = float(sys.argv[1]); seen = set(); ev = {}
rx = re.compile(r"ACALINE (node-b[12]) \[\w{3} (\w{3}) +(\d+) (\d\d:\d\d:\d\d) (\d{4})\] amdgpu (\w{4}):\S* .*STATUS=")
for f in sys.argv[2:]:
    for l in open(f, errors="replace"):
        m = rx.search(l)
        if not m: continue
        t = dt.datetime.strptime(f"{m[2]} {m[3]} {m[4]} {m[5]}", "%b %d %H:%M:%S %Y").replace(tzinfo=dt.timezone.utc).timestamp()
        raw = l.strip(); k = (m[1], m[6])
        if t < t0 or raw in seen: continue
        seen.add(raw); ev.setdefault(k, []).append((t, raw))
for k, v in sorted(ev.items()):
    v.sort()
    for i in range(len(v) - 2):
        if v[i + 2][0] - v[i][0] <= 300:
            w = [e for e in v if v[i][0] <= e[0] <= v[i][0] + 300]
            f = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%H:%M:%S")
            print(f"CEBURST {k[0]} {k[1]} n={len(w)} in 300 s from {f(v[i][0])} ({len(v)} STATUS events on this domain since hold submit)")
            for e in w: print(e[1])
            sys.exit(0)
sys.exit(1)
EOF
}
cemon() {  # cemon <tag> <t0> <stop file> <burst file> <end flag>: own child; ends on the flag, on this script's exit, or after 2 h
  local i=0
  while [ $i -lt 720 ]; do
    if o=$(ceburst_scan $2 2>/dev/null); then printf '%s\n' "$o" > "$4"
      echo "CE BURST STOP (chain12 in-hold CE stop $(date -u +%T)): $(head -1 "$4")" >> "$3"
      say "CE BURST during hold $1: appended to XL_STOPFILE $3 (xlock stops after the current step, nothing killed); raw lines:"
      sed 's/^/    /' "$4"; return 0; fi
    [ -e "$5" ] && return 0; kill -0 $$ 2>/dev/null || return 0
    sleep ${Q3_CEMON_SLEEP:-10}; i=$((i + 1)); done; }
hold() {  # hold <tag> <log> <steps...>: compile-container refusal (H2) right before the submit, then stage_b11 v7 + CE-burst watcher
  local t=$1 lg=$2 h n; shift 2
  for h in $H11 $H12; do n=$(timeout 60 ssh $SSHO $h 'docker ps --format "{{.Names}}" | grep -c "^yyq_tp8s_"')
    [ "${n:-1}" = 0 ] || { say "hold $t REFUSED: ${n:-?} yyq_tp8s_ compile container(s) on ${h#*node-} (no hold beside a compile)"; echo "STAGE_B11 EXIT rc=9 (compile container live) $(date -u +%T)" > $lg; return 9; }; done
  local t0 fl wp o; t0=$(date +%s); fl=$D/.q3_cemon_${t}_$t0.end; CEBF=$D/q3_ceburst_${t}_$(date -u +%H%M%S).txt
  cemon "$t" $t0 "$SF" "$CEBF" "$fl" & wp=$!
  XL_STOPFILE=$SF B11_ORDER=steps B11_STEPS="$*" B11_TAG=$t bash stage_b11.sh > $lg 2>&1; local r=$?
  touch "$fl"; wait $wp
  if [ ! -s "$CEBF" ] && o=$(ceburst_scan $t0 2>/dev/null); then printf '%s\n' "$o" > "$CEBF"
    say "CE BURST in hold $t found by the final scan (hold already ended); raw lines:"; sed 's/^/    /' "$CEBF"; fi
  say "hold $t rc=$r: $(grep -E 'END run|EXIT|refus' $lg | tail -1 | cut -c1-220)"; return $r
}
voidchk() {  # voidchk <hold log> <xid>: a step whose go..done window (+-10 s) holds a LANEDROP sample -> timing VOID
  python3 - "$1" "$(soakf)" "$2" <<'EOF'
import re, sys, datetime as dt
lg, sk, x = sys.argv[1:4]
def ts(s): h, m, s2 = map(int, s.split(":")); return h * 3600 + m * 60 + s2
drops = []
for l in open(sk, errors="replace"):
    p = l.split()
    if len(p) >= 4 and p[0] == "SOAK" and p[3] == "LANEDROP" and re.match(r"\d\d:\d\d:\d\d$", p[2]): drops.append((ts(p[2]), p[1], p[2]))
go, done, last = {}, {}, None
for l in open(lg, errors="replace"):
    m = re.match(r"\s*\[xlock (\d\d:\d\d:\d\d)\] (.*)", l)
    if not m: continue
    t, body = ts(m[1]), m[2]; last = t
    g = re.match(r"go step (\d+) \(([a-z0-9]+)", body)
    if g: go[int(g[1])] = (g[2], t)
    d = re.match(r"step (\d+) \(([a-z0-9]+)\) done on all nodes", body)
    if d: done[int(d[1])] = t
for k, (name, t0) in sorted(go.items()):
    t1 = done.get(k, last); hit = [f"{h} {s}" for (t, h, s) in drops if t0 - 10 <= t <= t1 + 10]
    st = "done" if k in done else "NOT DONE"
    print(f"{'VOID' if hit else 'TIMING_OK'} {x} step {k} ({name}) {st} window {t0 // 3600:02d}:{t0 % 3600 // 60:02d}:{t0 % 60:02d}+{t1 - t0}s" + (f" LANEDROP {', '.join(hit[:4])}" if hit else ""))
EOF
}
FAULT='Memory access fault|page fault|illegal instruction|HSA_STATUS_ERROR|Segmentation|core dumped|deadline_hit=[1-9]|fault_word=[1-9]|ranks_with_fault_text=[1-9]|torn=[1-9]'
C8RE="FSMOKE|fsmoke .*(PASS|FAIL|ok)|RESULT fsmoke|POINT|MATCH|SEGT|RESULT cyc8|DIGEST_|EAGER_REPLAY|RCCL_XNODE|CACHE CHANGED|CYC8NP8 .*(ok|FAIL)"
for f in q3_results q3_void q3_holds; do [ -s $f.txt ] && cp $f.txt ${f}_prev_$(date -u +%H%M%S).txt; done   # (R) restart keeps the old ones
: > q3_results.txt; : > q3_void.txt; : > q3_holds.txt; XIDS=""; ENDRC=0; GFAIL=0; CEBF=""; CEB=""
for H in "${HN[@]}"; do
  rest="${HSTEP[$H]}"; att=0
  while :; do
    tag=Q3$H$([ $att -gt 0 ] && echo r$att); lg=q3_${H,,}_a$att.log
    e=$(hest $H "$rest"); say "HOLD $H attempt $att: fab2 $rest, est ~$((e / 60)) min -> ETA end ~$(date -u -d "+$((e + 30)) sec" +%H:%M)Z if the gate is open now"
    inwin || { say "STOP: $(date -u +%T) is outside the hold window 02:30-14:05Z: hold $H not submitted"; ENDRC=3; break 2; }
    for i in $(seq 1 180); do xl_live || break; [ $i = 1 ] && say "HOLD $H: another xlock coordinator runs: waiting (<= 30 min)"; sleep 10; done
    if xl_live; then gr=6; say "HOLD $H: an xlock coordinator still runs after 30 min"; else xgate "$H"; gr=$?; fi
    if [ $gr = 5 ]; then say "CE GATE 30 MIN"; echo "HOLD $H CE GATE 30 MIN (not run)" >> q3_holds.txt; ENDRC=5; break 2; fi
    if [ $gr != 0 ]; then GFAIL=$((GFAIL + 1)); echo "HOLD $H SKIPPED: lanes not clean within 30 min" >> q3_holds.txt
      [ $GFAIL -ge 2 ] && { say "STOP: lanes not clean within 30 min twice in a row: report"; ENDRC=3; break 2; }; break; fi
    GFAIL=0
    SF=$(cat .cur_stopf 2>/dev/null); if [ -s "$SF" ]; then mv "$SF" "${SF%.txt}_arch_$(date -u +%H%M%S).txt"; say "stop file archived (gate open)"; fi
    [ -n "$SF" ] || { SF=$D/q3_xlstop_${tag}_$(date -u +%H%M%S).txt; say "WARN: no .cur_stopf: hold uses $SF as XL_STOPFILE (CE-burst stop only, no lane-sampler stop)"; }
    PT=q3${H,,}_$(date -u +%H%M%S); pws $PT 1500
    CEBF=""; IMG=${HIMG[$H]} B11_LANE="${HLANE[$H]}" hold $tag $lg fab2 $rest; r=$?
    LD=$(grep -oE 'logs /[^ ]+' $lg | tail -1 | cut -c6-); x=$(basename "${LD:-none}" | sed 's/^xlock_//')
    pwe $PT q3out/$x; [ "$x" != none ] && XIDS="$XIDS $x"
    [ "$x" != none ] && voidchk $lg $x | tee -a q3_void.txt | sed 's/^/  /'
    { echo "## $H attempt $att $x rc=$r steps: fab2 $rest"; [ -n "$LD" ] && grep -hE "^LR |BENCH |^D |GPUMAP|TRX |LR (FAIL|done)|KEYS_REFUSED|ERRLINE|FDR8 |RESID_SUMMARY|FSMOKE|RESULT fsmoke|##### " $LD/step*_*.log 2>/dev/null | cut -c1-400; } >> q3_results.txt
    if [ $H = C8D ] && [ -n "$LD" ]; then { echo "## C8D $x (fab2 F00+F33, ${rest})"; grep -rhE "$C8RE" $LD 2>/dev/null | cut -c1-400; } >> c8_results.txt
      mkdir -p c8out/$x; timeout 120 scp $SSHO -q "$H11:tp4mono/tp8s/b11/h3/out/cyc8/*.json" c8out/$x/ 2>&1 | tail -1; fi
    # classify: HANG / fault -> stop everything; config refusals -> no retry; else (lane sampler stop, ABORT, VOID lane step) retry
    done_n=$(grep -oE 'step [0-9]+ \(([a-z0-9]+)\) done on all nodes' $lg | grep -oE '\([a-z0-9]+\)' | tr -d '()' | tr '\n' ' ')
    void_n=$(grep -E "^VOID $x " q3_void.txt | grep -oE '\(([a-z0-9]+)\)' | tr -d '()' | tr '\n' ' ')
    nr=""; for s in $rest; do case " $done_n " in *" $s "*) case " $void_n " in *" $s "*) nr="$nr $s";; esac;; *) nr="$nr $s";; esac; done; nr=${nr# }
    [ -n "$CEBF" ] && [ -s "$CEBF" ] && say "CE burst file for hold $H: $CEBF ($(head -1 "$CEBF"))"
    if grep -q 'HANG' $lg; then cls=HANG
    elif [ -n "$LD" ] && grep -qhE "$FAULT" $LD/step*_*.log 2>/dev/null; then cls=FAULT
    elif [ -n "$CEBF" ] && [ -s "$CEBF" ]; then cls=CEBURST
    elif grep -qE 'STAGE_B11 EXIT rc=[567]|^refusing|could run past 14:25Z' $lg || { [ -n "$LD" ] && grep -qhE 'KEYS_REFUSED|CACHE CHANGED' $LD/step*_*.log 2>/dev/null; }; then cls=NORETRY
    elif [ -z "$nr" ]; then cls=DONE
    elif grep -qiE 'lane sampler stop' $lg; then cls=LANESTOP
    elif [ $r = 0 ]; then cls=VOIDRETRY
    else cls=ABORT; fi
    echo "HOLD $H attempt $att $x rc=$r $cls done:[${done_n% }] void:[${void_n% }] left:[$nr]" | tee -a q3_holds.txt | sed "s/^/[chain12 $(date -u +%T)] /"
    case $cls in
      HANG) say "STOP: HANG flagged in hold $H (nothing killed; locks may be held): report to main"; ENDRC=4; break 2;;
      CEBURST) CEB=$(head -1 "$CEBF"); say "CE BURST STOP: hold $H, no retry ($CEB); raw lines ($CEBF):"; sed 's/^/    /' "$CEBF"
         echo "HOLD $H CE BURST STOP: $CEB" >> q3_holds.txt; ENDRC=6; break 2;;
      FAULT) say "STOP: fault text in hold $H step logs: $(grep -hoE "$FAULT" $LD/step*_*.log | sort | uniq -c | tr '\n' ' ')"; ENDRC=3; break 2;;
      DONE) break;;
      NORETRY) say "hold $H: config / window refusal, no retry: $(grep -hE 'EXIT|refusing|KEYS_REFUSED|CACHE CHANGED|14:25Z' $lg $LD/step*_*.log 2>/dev/null | head -2 | tr '\n' ' ' | cut -c1-200)"; break;;
      *) if [ $att -ge 2 ]; then say "hold $H: still $cls after 2 retries: moving on (left: $nr)"; break; fi
         att=$((att + 1)); rest=$nr; say "hold $H: $cls -> retry $att with: $rest";;
    esac
  done
done
# 5. results, bitwise, dumps + rank logs (every hold attempt)
echo '{}' > q3_bitref.json
for x in $XIDS; do
  L=$D/../a0/xl/logs/xlock_$x; [ -d "$L" ] || continue
  mkdir -p q3dumps/$x/ranks0
  timeout 300 scp $SSHO -q "$H11:tp4mono/tp8s/b11/h3/logs/ranks/$x.*_chain_r0.log" "$H11:tp4mono/tp8s/b11/h3/logs/ranks/$x.*_graph_r0.log" q3dumps/$x/ranks0/ 2>&1 | tail -1
  for n in 0 1; do h=$H11; [ $n = 1 ] && h=$H12
    timeout 1200 scp $SSHO -q -r "$h:tp4mono/tp8s/b11/h3/out/lr8tr/$x/*" q3dumps/$x/ 2>&1 | tail -1
    mkdir -p q3dumps/$x/rl$n; timeout 600 scp $SSHO -q "$h:tp4mono/tp8s/b11/h3/logs/ranks/$x.*_trace_r*.log" q3dumps/$x/rl$n/ 2>&1 | tail -1
    for f in q3dumps/$x/rl$n/*.log; do [ -e "$f" ] || continue  # rank stdout (TPNBUD line) next to its run's raw dumps
      b=$(basename "$f"); t=${b#$x.}; t=${t%_trace_r*.log}; mkdir -p q3dumps/$x/$t/n$n; cp "$f" q3dumps/$x/$t/n$n/rank_${b##*_trace_}; done
  done
  python3 - q3dumps/$x/ranks0 "$x" q3_bitref.json >> q3_results.txt <<'EOF'
import glob, json, os, re, sys
d, x, rf = sys.argv[1:4]
dig = {}
for f in sorted(glob.glob(os.path.join(d, f"{x}.*_r0.log"))):
    m = re.match(rf"{re.escape(x)}\.([A-Z0-9]+)_(\d+)_(.+)_(chain|graph)_r0\.log$", os.path.basename(f))
    if not m:
        continue
    for l in open(f, errors="replace"):
        if l.startswith("DIGEST "):
            dig[(m[1], int(m[2]), m[3], m[4])] = json.dumps(json.loads(l[7:]).get("digest"), sort_keys=True); break
base = {"X2": "r1b0s", "R1S": "r1b0s", "SPL4": "r1b0s", "FK3J1": "b8sm"}
nb = set(os.environ.get("Q3_NONBITWISE", "a8f1xs foldx_s").split())  # (TP8X 09:06Z: F1 foldx is speed-only, NOT bitwise)
ref = json.load(open(rf))  # "<base arm>:<chain|graph>" -> digest; first run wins, kept across holds (S1: graph vs base graph)
for (lb, n, a, w), v in sorted(dig.items()):
    if a == base.get(lb):
        ref.setdefault(f"{a}:{w}", v)
json.dump(ref, open(rf, "w"), sort_keys=True)
for (lb, n, a, w), v in sorted(dig.items(), key=lambda t: (t[0][0], t[0][1])):
    b = base.get(lb)
    if not b:
        print(f"BITWISE {x} {lb} {n} {a}:{w} digest {v[:48]} (no bitwise base for this lane)")
    elif f"{b}:{w}" in ref:
        sd = "SAME" if v == ref[f"{b}:{w}"] else ("DIFF(expected: speed-only arm)" if a in nb else "DIFF")
        print(f"BITWISE {x} {lb} {n} {a}:{w} vs {b}:{w} {sd} {v[:48]}")
        if lb == "FK3J1" and a == "gb8sm2" and w == "chain":  # TP8S 09:36Z: J1' gate = gb8sm2 chain digest == b8sm chain digest
            print(f"GATE_J1P {x} " + ("PASS gb8sm2:chain == b8sm:chain (bitwise)" if sd == "SAME" else "FAIL gb8sm2:chain != b8sm:chain: D:b8sm:gb8sm2 NOT valid"))
    else:
        print(f"BITWISE {x} {lb} {n} {a}:{w} digest {v[:48]} (no base {b}:{w} in Q3 so far)")
        if lb == "FK3J1" and a == "gb8sm2" and w == "chain":
            print(f"GATE_J1P {x} FAIL no b8sm:chain digest to compare: D:b8sm:gb8sm2 NOT valid")
EOF
done
sed 's/^/  /' q3_holds.txt; grep -E "^VOID" q3_void.txt | sed 's/^/  /'
grep -E "BENCH |^D |BITWISE|GATE_J1P|GPUMAP|TRX n[01] [a-z0-9]+ bench|LR (FAIL|done)|FDR8 (bench_|eq|.*FAIL|done)" q3_results.txt | head -80 | sed 's/^/  /'
# 6. manifest (no secrets: these holds have no admin key)
M=RUN_MANIFEST_Q3_$(date -u +%H%M%S).md
{ echo "# RUN_MANIFEST Q3 short holds ($(echo $XIDS))"; echo "- images: Q3 holds $IMGA (ca0185b57f5a); C8D $IMGB; stage_b11 v7 $V7MD5 (= v6 $V6MD5 + fab2 + fdrtr; v6 = v5 rebased onto $V6BASE); B11_ORDER=steps; first step fab2 = fsmoke 0 0 F00 then fsmoke 3 3 F33 (1+1, both must PASS); lane slot T=$B11_LANE_T s"
  echo "- gate per hold (and retry): lanes all-ones >= ${Q3_CLEAN_S:-120} s both nodes, newest sample < 40 s; no ACALINE STATUS (CE) for >= ${Q3_CE_S:-600} s; <= 30 min; stop file archived before submit, XL_STOPFILE"
  echo "- in-hold CE-burst stop: >= 3 ACALINE STATUS events on one host + PCI domain within 300 s during a hold -> line appended to XL_STOPFILE, no retry, exit 6; burst files: $(ls q3_ceburst_*.txt 2>/dev/null | tr '\n' ' ')"
  echo "- lr8 $(md5sum < bundle/x/forge/tp8s/lr8.sh 2>/dev/null | cut -c1-12), r1l4 $(md5sum < bundle/x/forge/tp8s/r1l4_keys.sh 2>/dev/null | cut -c1-12), spl4 $(md5sum < bundle/x/forge/tp8s/spl4_keys.sh 2>/dev/null | cut -c1-12), fk3np8 $(md5sum < bundle/x/forge/FK3/np8/fk3np8_keys.sh 2>/dev/null | cut -c1-12), fdr8r $(md5sum < bundle/x/forge/FDR/fdr8r.sh 2>/dev/null | cut -c1-12)"
  echo "- gates:"; sed 's/^/  - /' c11_gates.txt q3_gates.txt; echo "- static diffs:"; sed 's/^/  - /' q3_sdiff.txt
  echo "- holds (plan):"; for h in "${HN[@]}"; do echo "  - $h: fab2 ${HSTEP[$h]} ~$((HEST[$h] / 60)) min${HLANE[$h]:+ | ${HLANE[$h]}}"; done
  echo "- holds (run):"; sed 's/^/  - /' q3_holds.txt
  echo "- timing VOID rule (step window +-10 s vs soak LANEDROP samples):"; sed 's/^/  - /' q3_void.txt
  echo "- physical GPU map (rotation arm trbrot: local rank g -> GPU (g+1)%4):"; grep -E "GPUMAP" q3_results.txt | sort -u | sed 's/^/  - /'
  echo "- amd-smi power/sclk per hold: q3out/<XID>/pwr_*.log (2 s)"
  echo "- results q3_results.txt (+ c8_results.txt ## C8D); dumps + rank logs q3dumps/<XID>/<LB>_<n>_<arm>/n<node>/"; } > "$M"
say "manifest $M; dumps $(du -sh q3dumps 2>/dev/null | cut -f1)"
say "CHAIN12 DONE rc=$ENDRC holds $(echo $XIDS)"
[ $ENDRC = 6 ] && say "CE BURST STOP: $CEB"
exit $ENDRC
