#!/bin/bash
# t2dec.sh <fam|pa> <hold id> (TP8S4 12-24 21:1xZ, Train-2 host decisions, DRH2 20:4xZ / 20:5xZ rules; read-only ssh greps of the
# hold's session / server logs on node-a0 (+ node-a1 for the per-node pack / poll lines)). Prints ONE line "<word> <why>":
#   fam: "go ..." iff th1sr REF == ctl1 REF, th1sr SREF == ctl1 SREF, th1sr pack line on 4/4 ranks of both nodes, no "HIP kernel
#        disabled" (rule 2); else "stop ...". Also prints a second line "REF <ctl1 REF>" (the basis, rule 1).
#   pa:  "th2 ..." iff T-H2a keeps: th2q REF == ctl1 REF, th2q SREF == ctl2 SREF, GSM8K-200 >= 0.945, "E0PROOF n0 ed2: E-D inbox
#        ranks 4/4" in th2, th2 RESULT rc=0, no poll ERR / guard stop in th2q + th2 (both nodes), th2 cycle med <= base - 0.030 ms
#        (base = same-hold th1sb cycle med, else T-H1s [M] 5.340); else "th1s ..." (rule 5: landed = T-H1s).
set -u
W=$1; HID=$2; SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H0=${NODE_A0_SSH}; H1=${NODE_A1_SSH}; P="tp4mono/tp8s/b11/kf/logs/serve/$HID"
r0() { timeout 60 ssh $SSHO $H0 "$1" < /dev/null 2> /dev/null; }; r1() { timeout 60 ssh $SSHO $H1 "$1" < /dev/null 2> /dev/null; }
ref() { r0 "grep -aoE '\] REF sha [0-9a-f]{16}' ~/${P}_$1/session_n0.log | tail -1 | awk '{print \$4}'"; }
sref() { r0 "grep -aoE '\] SREF sha [0-9a-f]{16}' ~/${P}_$1/session_n0.log | tail -1 | awk '{print \$4}'"; }
cyc() { r0 "grep -aoE 'SBENCH cycle .* all n=[0-9]+ med=[0-9.]+' ~/${P}_$1/session_n0.log | tail -1 | grep -oE 'med=[0-9.]+' | cut -d= -f2"; }
pk() { local c="f=~/${P}_$1/server_n$2.log; echo \$(grep -aF 'DFLASH sparse pack: HIP top-k kernel built for gfx1250' \$f | grep -oE ' TP[0-9]+ ' | sort -u | wc -l) \$(grep -ac 'HIP kernel disabled' \$f)"; [ $2 = 0 ] && r0 "$c" || r1 "$c"; }
pe() { local c="cat ~/${P}_$1/server_n$2.log 2> /dev/null | grep -acE 'poll ERR|guard stop'"; [ $2 = 0 ] && r0 "$c" || r1 "$c"; }
le() { python3 -c 'import sys; a, b = sys.argv[1:3]; sys.exit(0 if a and b and float(a) <= float(b) + 1e-9 else 1)' "$1" "$2"; }
case $W in
  fam)
    a=$(ref th1sr); b=$(ref ctl1); c=$(sref th1sr); d=$(sref ctl1); p0=$(pk th1sr 0); p1=$(pk th1sr 1); why=""
    [ -n "$a" ] && [ "$a" = "$b" ] || why="$why REF th1sr ${a:-none} != ctl1 ${b:-none};"
    [ -n "$c" ] && [ "$c" = "$d" ] || why="$why SREF th1sr ${c:-none} != ctl1 ${d:-none};"
    [ "$p0" = "4 0" ] && [ "$p1" = "4 0" ] || why="$why pack n0 [${p0:-?}] n1 [${p1:-?}] (want 4 ranks, 0 disabled);"
    [ -z "$why" ] && echo "go th1sr REF $a SREF $c == ctl1; pack 4/4 both nodes; basis ctl1 REF $b $([ "$b" = 1c7c6aaf0fab77e8 ] && echo '== arm c' || echo '!= arm c 1c7c6aaf0fab77e8 (FLAG: the kit/tree moved the basis)')" || echo "stop$why"
    echo "REF ${b:-none}" ;;
  pa)
    rc=$(ref ctl1); a=$(ref th2q); c=$(sref th2q); d=$(sref ctl2); why=""
    g=$(r0 "grep -aoE 'GSM8K \[M\] accuracy=[0-9.]+' ~/${P}_th2q/session_n0.log | tail -1 | cut -d= -f2")
    e=$(r0 "grep -acE 'E0PROOF n0 ed2: E-D inbox ranks 4/4' ~/${P}_th2/session_n0.log"); k=$(r0 "grep -ac 'RESULT s5 node0 rc=0' ~/${P}_th2/session_n0.log")
    m2=$(cyc th2); mb=$(cyc th1sb); bs="th1sb $mb"; [ -n "$mb" ] || { mb=5.340; bs="T-H1s [M] 5.340 (no th1sb)"; }
    lim=$(python3 -c 'import sys; print(f"{float(sys.argv[1]) - 0.030:.3f}")' "$mb"); pe=0
    for s in th2q th2; do for n in 0 1; do x=$(pe $s $n); pe=$((pe + ${x:-1})); done; done
    [ -n "$a" ] && [ "$a" = "$rc" ] || why="$why REF th2q ${a:-none} != ctl1 ${rc:-none};"
    [ -n "$c" ] && [ "$c" = "$d" ] || why="$why SREF th2q ${c:-none} != ctl2 ${d:-none};"
    python3 -c 'import sys; sys.exit(0 if float(sys.argv[1] or 0) >= 0.945 else 1)' "${g:-0}" || why="$why GSM8K ${g:-none} < 0.945;"
    [ "${e:-0}" -ge 1 ] || why="$why no ED2 E-D inbox 4/4 proof;"; [ "${k:-0}" -ge 1 ] || why="$why th2 RESULT not rc=0;"
    [ "$pe" = 0 ] || why="$why poll ERR / guard stop lines $pe;"
    le "$m2" "$lim" || why="$why cycle med ${m2:-none} > $lim ($bs - 0.030);"
    [ -z "$why" ] && echo "th2 T-H2a KEEP: cycle med $m2 <= $lim ($bs - 0.030); REF == ctl1, SREF == ctl2, GSM8K $g, ED2 4/4" || echo "th1s T-H2a not kept:$why" ;;
  *) echo "refusing: t2dec.sh fam|pa <hold id>"; exit 5 ;;
esac
