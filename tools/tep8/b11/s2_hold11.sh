#!/bin/bash
# s2_hold11.sh (HARN 12-24 23:xZ, pairB queue pair) = s2_hold.sh for node-b0 + node-b1: stage11x.sh in place of stage58x.sh, the
# twin fetch from 11/12, and the 11/12 lane rules (main 12-24: GPU3 UALink lane drops; recover-and-retry, a fault only on NEW
# amdgpu fault lines): (1) LANE GATE before the hold: the newest soak11 log (q1112loop.sh keeps soak11.sh running with
# SOAK_STOPF = b11/.s2stop11_live) shows BOTH nodes all-ones for >= 120 s with a sample < 40 s old; wait <= LANE_WAIT_S
# (900) s, else "LANES_NOT_READY" and exit 11 (nothing ran; xq.py requeues the job). (2) during the hold every new LANEDROP /
# STATE line of the live stop file is copied to this hold's XL_STOPFILE (xlock: the running step finishes, no further step).
# (from) s2_hold.sh (TP8S2 12-24 18:5xZ): ONE stage58x hold (lean gates, xlock_a0, id tp8s_b58_<HT>) from a PLAN file, multi-lane.
# PLAN lines: "<lane code>_<short> <timeout s> <c8|c8d|gen> <command...>" ('#' / blank skipped); the hold's step names are
# x<NN>_<lane code>_<short> in PLAN order ([fab2] first when FAB=1). After the hold: results grep, then per lane in LANES
# ("<lane code>:<base arm> ...") the s2_c8tab.py table (S2LANE filter). Twin dumps: TWFETCH="<label>:<arms comma>" lines are
# fetched from both nodes' h3/out/lr8tr/<xlock id>/<label>_*_<arm>/n<node>/ into s2_tw_<xlock id>/<arm>/n<node>/.
# env: HT, PLAN, FAB (0|1, default 0), LANES, TWFETCH (optional), DRY=1 (stage58x --dry-print only).
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
: "${HT:?}" "${PLAN:?}"; FAB=${FAB:-0}; LANES=${LANES:-}; TWFETCH=${TWFETCH:-}
say() { echo "[s2_hold $HT $(date -u +%T)] $*"; }
[ -s "$PLAN" ] || { say "STOP: PLAN $PLAN missing"; exit 3; }
X=$D/.s2x_$HT.steps; : > "$X.tmp"; n=0
while read -r nm t fc cmd; do case $nm in ''|'#'*) continue;; esac; n=$((n + 1)); printf 'x%02d_%s %s %s %s\n' $n "$nm" "$t" "$fc" "$cmd" >> "$X.tmp"; done < "$PLAN"
mv "$X.tmp" "$X"
ST=""; [ "$FAB" = 1 ] && ST="fab2"; ST="$ST $(cut -d' ' -f1 "$X" | tr '\n' ' ')"; ST=$(echo $ST)
say "plan $PLAN ($(md5sum < "$PLAN" | cut -c1-12)) steps ($(echo $ST | wc -w)): $ST"
if [ "${DRY:-0}" = 1 ]; then B11_XFILE=$X B11_STEPS="$ST" B11_ORDER=steps B11_TAG=$HT bash stage11x.sh --dry-print; exit $?; fi
pgrep -f "xlock_a0.sh" > /dev/null && { say "STOP: another xlock coordinator runs"; exit 3; }
HL=$D/s2_${HT}hold.log
# (TP8S4 12-24 21:1xZ) between-step STOP: a non-empty $D/.s2stop_$HT ends the hold before its next step (xlock XL_STOPFILE:
# the running step is left to finish, nothing is killed, rc 2). Used to cut a hold to SCREEN form (main 21:1xZ).
export XL_STOPFILE=$D/.s2stop_$HT; rm -f "$XL_STOPFILE"
# (11/12) lane gate, then the live stop-file feed for this hold
SOAK=$(ls -t "$D"/soak_*.log 2>/dev/null | head -1)
lanes_ok() { [ -n "$SOAK" ] || { echo "LANES_WAIT no soak11 log (q1112loop.sh starts soak11.sh)"; return 1; }; python3 - "$SOAK" <<'EOF'
import sys, datetime as dt
now = dt.datetime.now(dt.timezone.utc); day = now.date()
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
    if age > 40 or clean < 120: ok = False
print(("LANES_OK " if ok else "LANES_WAIT ") + " ".join(out)); sys.exit(0 if ok else 1)
EOF
}
LW=0; while :; do L=$(lanes_ok); [ $? = 0 ] && break; [ $LW -ge ${LANE_WAIT_S:-900} ] && break; [ $((LW % 120)) = 0 ] && say "$L"; sleep 15; LW=$((LW + 15)); SOAK=$(ls -t "$D"/soak_*.log 2>/dev/null | head -1); done
say "$L"
case $L in LANES_OK*) ;; *) say "LANES_NOT_READY: lanes not all-ones for 120 s within ${LANE_WAIT_S:-900} s (nothing ran; requeue)"; exit 11;; esac
LIVE=$D/.s2stop11_live; touch "$LIVE"
( tail -n0 -F "$LIVE" 2>/dev/null | while IFS= read -r l; do echo "$l" >> "$XL_STOPFILE"; done ) & FEED=$!
B11_XFILE=$X B11_STEPS="$ST" B11_ORDER=steps B11_TAG=$HT bash stage11x.sh > "$HL" 2>&1; r=$?
kill $FEED 2>/dev/null; pkill -P $FEED 2>/dev/null; wait $FEED 2>/dev/null
[ -s "$XL_STOPFILE" ] && { say "LANEDROP during the hold (XL_STOPFILE): $(head -c 300 "$XL_STOPFILE" | tr '\n' ' ')"; cp "$XL_STOPFILE" "$D/s2_${HT}_lanes.txt"; }
say "hold rc=$r: $(grep -E 'END run|EXIT' "$HL" | tail -1 | cut -c1-220)"
LD=$(grep -oE 'logs /[^ ]+' "$HL" | tail -1 | cut -c6-)
if [ -n "$LD" ]; then
  echo "$LD" > "$D/s2_${HT}.logdir"
  grep -rhE "FSMOKE VERDICT|POINT cyc8|MATCH cyc8|SEGT cyc8 \S+ layers|pf real|RESULT|CYC8NP8|DIGEST|DLCHK|DEADLINE_BAD|KITCHK|KEYS_REFUSED|KEYSRC|ARM_INVALID|ARM_RC|ARM_RUN_FAIL|CACHE CHANGED|RCCL_XNODE|Traceback|FAIL|LR |TRX|digests_equal|us_per_layer|routing differs|NaN" "$LD"/step* 2>/dev/null | cut -c1-400 | awk '!s[$0]++' > "$D/s2_${HT}_results.txt"
  grep -E "pf real" "$D/s2_${HT}_results.txt" | grep -vq "59/59" && say "PF LOW: a pf real line is not 59/59"
  grep -E "ARM_INVALID|KEYSRC" "$D/s2_${HT}_results.txt" | cut -c1-250 | sed 's/^/  /'
  : > "$D/s2_${HT}_table.txt"
  for lb in $LANES; do lc=${lb%%:*}; ba=${lb#*:}
    echo "== lane $lc (base $ba)" >> "$D/s2_${HT}_table.txt"
    S2LANE=$lc PYTHONHASHSEED=0 python3 -I s2_c8tab.py "$LD" "$ba" "$(echo $ST | tr ' ' ,)" >> "$D/s2_${HT}_table.txt" 2>&1
  done
  cat "$D/s2_${HT}_table.txt"
fi
if [ -n "$TWFETCH" ] && [ -n "${LD:-}" ]; then
  SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
  x=$(basename "$LD" | sed 's/^xlock_//'); TD=$D/s2_tw_$x
  for spec in $TWFETCH; do lab=${spec%%:*}; for a in $(echo ${spec#*:} | tr , ' '); do
    for nn in 0 1; do h=${NODE_B0_SSH}; [ $nn = 1 ] && h=${NODE_B1_SSH}
      dst=$TD/$a/n$nn; mkdir -p "$dst"
      timeout 1200 scp -O $SSHO -q -r "$h:tp4mono/tp8s/b11/h3/out/lr8tr/$x/${lab}_*_${a}/n$nn/*" "$dst/" 2>&1 | tail -1
    done
    echo "TWDUMP $x $lab $a n0 $(find $TD/$a/n0 -type f | wc -l) files n1 $(find $TD/$a/n1 -type f | wc -l) files -> $TD/$a" | tee -a "$D/s2_${HT}_results.txt"
  done; done
fi
say "S2_HOLD DONE rc=$r"
exit $r
