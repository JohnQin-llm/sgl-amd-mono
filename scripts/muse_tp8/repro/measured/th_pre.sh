#!/bin/bash
# th_pre.sh <mode> <arm th1|th2> [q step] (TP8S2 12-24 18:4xZ, DRH T-H1 / T-H2a; main 18:3xZ): in-container prelude of every T-H
# hold step (as /kt8s/tp8s/th_pre.sh; the E0 hold binds kf at /kt8s, each step links /k -> /kt8s as stage_e0's PRE). Fail-closed
# lines carry "S5 STOP" (in every T-H failon). Modes:
#   probe              /k link; BOTH model binds (816B: all m816_files.txt entries size-equal; DFlash2 safetensors)
#   seed  <arm>        + arm c's FlyDSL cache srv8train1_B_tep8_rel1_6a64099 has the session digest 884dacafea84c7bf, and the arm's
#                      run cache srv8<arm>_B_drhxag_1811fb9 is absent or empty (fresh; the session seeds only an EMPTY run cache);
#                      the H1 verdict of this hold's probe exists (/w/t8/xrun/th_h1_<xlock id>: on | off)
#   warm  <arm> <q>    (SIM 1 / prof steps, after the arm's SIM 0 step <q> in the SAME hold) run cache present + the <q> gates:
#                      no "[AR] xfab off" / "xfab self-test failed" (both nodes); H1 on: rank 0 "[AR] xfab on: own fabric ... (8 ranks,
#                      2 nodes, peer memory fabric, ... deadline 5.0 s, ...; ops ag, max 1024 KB a call)"; H1 off: no "xfab on";
#                      H2: "DFLASH sparse pack: HIP top-k kernel built for gfx1250" on this node's 4 ranks, no "HIP kernel disabled";
#                      node 0: S1 TP0 line, REF == 1c7c6aaf0fab77e8, GSM8K-200 >= 0.945, an SREF line, RESULT rc=0; node 1:
#                      >= 4 'wait deadline 5 s' and no other value; th2: E-D inbox "(deadline 5 s)" on this node's 4 ranks, side
#                      stream True, host stamp ring on, no "poll ERR" / "guard stop"; cache: every seed entry unchanged; new
#                      entries outside arm c's launcher dirs (th1: fatal, xfab only; th2: info, ED2 adds its own launchers)
#   ctl   <arm>        (control SREF step) run cache present
#   envname <arm> [ctl]  prints the S5_SGLENV file for the step: ctl -> arm c's bstack_t1_lmh_s1.env (the DRH lines off); else
#                      H1 on -> bstack_th1.env / bstack_th2a.env, off -> *_noh1.env (the 3 XFAB lines dropped, main 18:3xZ)
set -u
MODE=${1:?mode}; ARM=${2:?arm}; NR=${XLOCK_NODE:-x}; XID=${XLOCK_ID:?}
case $ARM in th1) EB=bstack_th1 ;; th2) EB=bstack_th2a ;; *) echo "S5 STOP: TH arm $ARM"; exit 3 ;; esac
HM=/w/t8/xrun/th_h1_$XID; H1=$(cat "$HM" 2> /dev/null)
if [ "$MODE" = envname ]; then
  [ "${3:-}" = ctl ] && { echo bstack_t1_lmh_s1.env; exit 0; }
  case $H1 in on) echo $EB.env ;; off) echo ${EB}_noh1.env ;; *) echo "S5 STOP: THPRE n$NR no H1 verdict $HM" >&2; exit 3 ;; esac; exit 0
fi
[ ! -e /k ] || [ -L /k ] || { echo "S5 STOP: /k is a real path in this container"; exit 3; }
ln -sfn /kt8s /k || { echo "S5 STOP: /k link"; exit 3; }
M=/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4; DR=/models/Muse-Spark-Open-DFlash2
[ -s $M/config.json ] && [ -s $DR/model.safetensors ] || { echo "S5 STOP: THPRE n$NR model bind missing / unreadable"; exit 3; }
L816=/kt8s/tp8s/m816_files.txt; nl=0; ok=0
if [ -s $L816 ]; then while read -r sz p; do nl=$((nl + 1)); [ "$(stat -L -c %s "$M/$p" 2> /dev/null)" = "$sz" ] && ok=$((ok + 1)); done < $L816; fi
[ "$nl" -gt 0 ] && [ "$ok" = "$nl" ] || { echo "S5 STOP: THPRE n$NR 816B bind: $ok of $nl listed files present with the listed size"; exit 3; }
echo "THPRE n$NR $MODE $ARM modelbind 816B $ok/$nl size-equal, DFlash2 $(find -L $DR -maxdepth 1 -type f | wc -l) files (both binds readable); H1 verdict ${H1:-none}"
cdig() { (cd "$1" && find . -type f ! -name '*.lock' -print0 | LC_ALL=C sort -z | xargs -0 -r md5sum) | md5sum | cut -c1-16; }
SEED=/kt8s/cache/srv8train1_B_tep8_rel1_6a64099; RUN=/kt8s/cache/srv8${ARM}_B_drhxag_1811fb9
case $MODE in
  probe) ;;
  seed)
    case $H1 in on|off) ;; *) echo "S5 STOP: THPRE n$NR no H1 verdict $HM (the probe steps run first in this hold)"; exit 3 ;; esac
    [ -d "$SEED" ] || { echo "S5 STOP: THPRE n$NR seed $SEED missing"; exit 3; }
    sd=$(cdig "$SEED"); sn=$(find "$SEED" -type f ! -name '*.lock' | wc -l)
    [ "$sd" = 884dacafea84c7bf ] || { echo "S5 STOP: THPRE n$NR seed digest $sd ($sn files) != arm c's 884dacafea84c7bf"; exit 3; }
    if [ -d "$RUN" ] && [ -n "$(ls -A "$RUN")" ]; then echo "S5 STOP: THPRE n$NR run cache $RUN not fresh ($(find "$RUN" -type f | wc -l) files)"; exit 3; fi
    echo "THPRE n$NR seed digest $sd ($sn entries) == arm c; run cache $RUN fresh ($( [ -d "$RUN" ] && echo empty || echo absent))" ;;
  ctl)
    [ -d "$RUN" ] && [ -n "$(ls -A "$RUN")" ] || { echo "S5 STOP: THPRE n$NR run cache $RUN missing / empty"; exit 3; }
    echo "THPRE n$NR ctl $ARM run cache digest $(cdig "$RUN")" ;;
  warm)
    Q=${3:?q step}; [ -d "$RUN" ] && [ -n "$(ls -A "$RUN")" ] || { echo "S5 STOP: THPRE n$NR run cache $RUN missing / empty"; exit 3; }
    D=/kt8s/logs/serve/${XID}_$Q; SL=$D/server_n$NR.log
    [ -s "$SL" ] || { echo "S5 STOP: THPRE n$NR no $Q server log $SL ($Q did not run in this hold)"; exit 3; }
    grep -aq '\[AR\] xfab off\|xfab self-test failed' "$SL" && { echo "S5 STOP: THPRE n$NR $Q: $(grep -a '\[AR\] xfab off\|xfab self-test failed' "$SL" | head -1 | cut -c1-200)"; exit 3; }
    rk() { grep -aF "$1" "$SL" | grep -oE ' TP[0-9]+ ' | sort -u | wc -l; }
    np=$(rk 'DFLASH sparse pack: HIP top-k kernel built for gfx1250')
    [ "$np" = 4 ] && ! grep -aq 'HIP kernel disabled' "$SL" || { echo "S5 STOP: THPRE n$NR $Q H2: 'HIP top-k kernel built' on $np/4 ranks or 'HIP kernel disabled' present"; exit 3; }
    if [ "$ARM" = th2 ]; then
      ne=$(rk 'DFlash2 E-D: draft inbox on (deadline 5 s)'); ns=$(grep -acF 'side stream (SGLANG_MUSE_APPEND_SIDE): True' "$SL"); nh=$(grep -acF 'Host stamp ring on' "$SL")
      [ "$ne" = 4 ] && [ "$ns" -ge 1 ] && [ "$nh" -ge 1 ] || { echo "S5 STOP: THPRE n$NR $Q ED2 proofs: E-D inbox (deadline 5 s) ranks $ne/4, side stream True $ns, host stamp ring $nh"; exit 3; }
      grep -aqE 'poll ERR|guard stop' "$SL" && { echo "S5 STOP: THPRE n$NR $Q poll ERR / guard stop: $(grep -aE 'poll ERR|guard stop' "$SL" | head -1 | cut -c1-200)"; exit 3; }
      echo "THPRE n$NR $Q ED2 proofs: E-D inbox ranks 4/4 (deadline 5 s), side stream True $ns, host stamp ring $nh, no poll ERR / guard stop"
    fi
    if [ "$NR" = 0 ]; then
      on=$(grep -a '\[AR\] xfab on: own fabric' "$SL" | head -1)
      if [ "$H1" = on ]; then
        case $on in *"(8 ranks, 2 nodes, peer memory fabric,"*"deadline 5.0 s,"*"; ops ag, max 1024 KB a call)"*) ;;
          *) echo "S5 STOP: THPRE n0 $Q H1 on but no '[AR] xfab on: ... ops ag, max 1024 KB a call' line (got: ${on:-none})"; exit 3 ;; esac
        echo "THPRE n0 XFABON $(echo "$on" | grep -oE '\[AR\] xfab on: .*' | cut -c1-240)"
      else [ -z "$on" ] || { echo "S5 STOP: THPRE n0 $Q H1 off but '[AR] xfab on' present"; exit 3; }; echo "THPRE n0 H1 off: no xfab on line (as expected)"; fi
      grep -aF 'DFLASH sparse verify enabled for sampled batches with top_k <= 64.' "$SL" | grep -qE '^\[[^]]* TP0 ' || { echo "S5 STOP: THPRE n0 $Q no S1 line on TP0"; exit 3; }
      SS=$D/session_n0.log
      ref=$(grep -aE '\] REF sha [0-9a-f]{16}' "$SS" | tail -1 | grep -oE 'REF sha [0-9a-f]{16}' | awk '{print $3}')
      [ "$ref" = 1c7c6aaf0fab77e8 ] || { echo "S5 STOP: THPRE n0 $Q REF sha ${ref:-none} != arm c 1c7c6aaf0fab77e8"; exit 3; }
      acc=$(grep -aoE 'GSM8K \[M\] accuracy=[0-9.]+' "$SS" | tail -1 | cut -d= -f2)
      python3 -c 'import sys; sys.exit(0 if float(sys.argv[1] or 0) >= 0.945 else 1)' "${acc:-0}" || { echo "S5 STOP: THPRE n0 $Q GSM8K-200 ${acc:-none} < 0.945"; exit 3; }
      sref=$(grep -aoE '\] SREF sha [0-9a-f]{16}' "$SS" | tail -1 | awk '{print $4}')
      [ -n "$sref" ] || { echo "S5 STOP: THPRE n0 $Q no SREF sha line"; exit 3; }
      grep -aq 'RESULT s5 node0 rc=0' "$SS" || { echo "S5 STOP: THPRE n0 $Q no 'RESULT s5 node0 rc=0'"; exit 3; }
      echo "THPRE n0 $Q gates: H2 pack 4/4, S1 TP0, REF $ref == arm c, GSM8K-200 $acc >= 0.945, SREF $sref, RESULT rc=0"
    else
      d5=$(grep -ac 'wait deadline 5 s' "$SL"); dx=$(grep -aoE 'wait deadline [0-9.]+ s' "$SL" | grep -vc 'wait deadline 5 s')
      [ "$d5" -ge 4 ] && [ "$dx" = 0 ] || { echo "S5 STOP: THPRE n$NR $Q 'wait deadline 5 s' lines $d5 (need >= 4), other values $dx"; exit 3; }
      echo "THPRE n$NR $Q gates: H2 pack 4/4, wait deadline 5 s x$d5, other 0"
    fi
    python3 - "$SEED" "$RUN" "$NR" "$ARM" <<'PY' || exit 3
import hashlib, os, sys
seed, run, nr, arm = sys.argv[1:5]
def lst(d):
    out = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            if f.endswith(".lock"): continue
            p = os.path.relpath(os.path.join(r, f), d)
            out[p] = hashlib.md5(open(os.path.join(r, f), "rb").read()).hexdigest()
    return out
a, b = lst(seed), lst(run)
changed = [p for p in a if b.get(p) != a[p]]
sdirs = {p.split(os.sep)[0] for p in a}
new = sorted(set(b) - set(a)); bad = [p for p in new if p.split(os.sep)[0] in sdirs]
nd = sorted({p.split(os.sep)[0] for p in new})
msg = f"seed {len(a)} entries, missing/changed {len(changed)}, +{len(new)} new in dirs {nd}, new in arm c launcher dirs {len(bad)} {bad[:3]}"
if changed or (bad and arm == "th1"):
    print(f"S5 STOP: THPRE n{nr} CACHEGROW {msg}"); sys.exit(1)
print(f"THPRE n{nr} CACHEGROW {'ok' if not bad else 'INFO (th2: ED2 launchers)'}: {msg}")
PY
    ;;
  *) echo "S5 STOP: THPRE mode $MODE"; exit 3 ;;
esac
exit 0
