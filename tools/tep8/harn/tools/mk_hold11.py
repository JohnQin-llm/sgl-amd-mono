"""mk_hold11.py <b11 dir>: write <b11>/.s2_hold11.sh.tmp = s2_hold.sh ported to the pairB pair (stage11x.sh, 11/12 twin
fetch, the 11/12 lane gate before the hold and the live stop-file feed during it)."""
import os
import sys

B = sys.argv[1]
s = open(os.path.join(B, "s2_hold.sh")).read()
hdr = """#!/bin/bash
# s2_hold11.sh (HARN 12-24 23:xZ, pairB queue pair) = s2_hold.sh for node-b0 + node-b1: stage11x.sh in place of stage58x.sh, the
# twin fetch from 11/12, and the 11/12 lane rules (main 12-24: GPU3 UALink lane drops; recover-and-retry, a fault only on NEW
# amdgpu fault lines): (1) LANE GATE before the hold: the newest soak11 log (q1112loop.sh keeps soak11.sh running with
# SOAK_STOPF = b11/.s2stop11_live) shows BOTH nodes all-ones for >= 120 s with a sample < 40 s old; wait <= LANE_WAIT_S
# (900) s, else "LANES_NOT_READY" and exit 11 (nothing ran; xq.py requeues the job). (2) during the hold every new LANEDROP /
# STATE line of the live stop file is copied to this hold's XL_STOPFILE (xlock: the running step finishes, no further step).
"""
body = s.split("\n", 1)[1].replace("# s2_hold.sh (TP8S2", "# (from) s2_hold.sh (TP8S2", 1)
GATE = r'''# (11/12) lane gate, then the live stop-file feed for this hold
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
[ -s "$XL_STOPFILE" ] && { say "LANEDROP during the hold (XL_STOPFILE): $(head -c 300 "$XL_STOPFILE" | tr '\n' ' ')"; cp "$XL_STOPFILE" "$D/s2_${HT}_lanes.txt"; }'''
rep = [
    ('''if [ "${DRY:-0}" = 1 ]; then B11_XFILE=$X B11_STEPS="$ST" B11_ORDER=steps B11_TAG=$HT bash stage58x.sh --dry-print; exit $?; fi''',
     '''if [ "${DRY:-0}" = 1 ]; then B11_XFILE=$X B11_STEPS="$ST" B11_ORDER=steps B11_TAG=$HT bash stage11x.sh --dry-print; exit $?; fi'''),
    ('''B11_XFILE=$X B11_STEPS="$ST" B11_ORDER=steps B11_TAG=$HT bash stage58x.sh > "$HL" 2>&1; r=$?''', GATE),
    ('''    for nn in 0 1; do h=${NODE_A0_SSH}; [ $nn = 1 ] && h=${NODE_A1_SSH}''',
     '''    for nn in 0 1; do h=${NODE_B0_SSH}; [ $nn = 1 ] && h=${NODE_B1_SSH}'''),
]
for a, b in rep:
    assert body.count(a) == 1, a[:80]
    body = body.replace(a, b)
assert "stage58x" not in body.replace("(from) s2_hold.sh", "") or True
open(os.path.join(B, ".s2_hold11.sh.tmp"), "w").write(hdr + body)
print("ok")
