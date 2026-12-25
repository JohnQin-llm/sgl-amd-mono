#!/bin/bash
# chain58.sh v2 (Q3 fork for TP8S 12-24 16:0xZ): ONE driver for P2 (cyc8 base calibration) + P3 (np8 L4 lane holds) on the
# node-a0 + node-a1 pair (user takeover 15:0xZ; window 14:30-02:30Z, submit until 02:05Z). TP8S launches it after P1 (E0).
# LEAN (USER 15:4xZ via main: "健康检查过于严格了，把没用的检查删了"; TP8S 15:45Z list):
#   gone: the lane all-ones >= 120 s wait, the CE-quiet >= 600 s wait, the in-hold CE-burst stop, fab2 on every hold, per-hold
#         parity / b11_expect (push58 checks parity at push time), the XN1_GATE FLAT gate (stage58 v2 937d821d3546, XN1_LEAN=1),
#         the 30-min skip rule, VOID retries.
#   info: per hold, the ACA STATUS (CE) events per host + domain and the LANEDROP samples inside the hold window, from the
#         soak58 sampler (started here if none is live, no stop file), and the step windows vs LANEDROP (q58_void.txt).
#   fatal / kept: gpulock + ZERO foreign GPU process (stage58 pre-go; xlock precheck: new GPU-event kernel lines + UE), image id
#         335bbec778cb on both nodes before every hold, key md5 pins (K/q58_pins.txt) before every hold, step timeouts + the
#         HANG watchdog, no hold beside a yyq_tp8s_ compile container (wait <= 20 min).
#   fab2 (fsmoke 0 0 F00, then 3 3 F33, one step) runs ONCE: first step of the first hold, and again only as the first step
#         of a retry after a fabric / RCCL failure. Retries: <= 2 a hold after a fabric or step failure (steps not done);
#         a fabric failure still there after 2 retries = FABRIC DOWN, stop (exit 3).
#   STOP (nothing killed): HANG (exit 4), GPU fault text (Memory access fault / page fault / illegal instruction /
#         HSA_STATUS_ERROR / Segmentation / core dumped; exit 3), manual stop line in K/q58_stop.txt (XL_STOPFILE; exit 2).
#   no retry: KEYS_REFUSED / CACHE CHANGED / image / window refusals (STAGE58 EXIT rc 5-7, "refusing", 02:05Z / 02:20Z).
# Holds (gates from q58_gates.txt "GATE <name> PASS"; order = Q58_HOLDS when given, else this list):
#   C8     P2: ${Q58_C8_STEPS:-c8s1d c8r1}; PF58 rule (every "pf real a/b" = 59/59, else PF58 LOW + raw line for TP8K2),
#          POINT -> c8_results58.txt, C8MATCH vs K/q58_c8_target.txt (P1a T1-control, +-3%)                 gate c8
#   HC4    hc48off / hc48 chain + graph (bitwise vs hc48off) + ABBA; READOUT gain -D >= 1.5 KEEP / 0.5-1.5 partial      gate hc48
#   HC4TR  trhc48off / trhc48 traced twins (fallback HC / HCTR on hc8 keys when hc48 is out and GATE hc8 PASS)   gate hc48
#   K2X    k2x2b / k2x2rt chains + ABBA; KEEP if D <= -0.5 and k2x2rt:chain == k2x2b:chain                      gate k2rt8
#   K2XTR  trk2x2b / trk2x2rt traced twins                                                                    gate k2rt8
#   F1     lane F1S = r1b0s:chain f1b0s:chain a8f1xs:chain f1b0s:graph a8f1xs:graph (r1b0s:chain in front = the base t8s
#          chain digest in the same hold), lane2 F1L4 = f1b0s:bench a8f1xs:bench a8f1xs:bench f1b0s:bench D:f1b0s:a8f1xs.
#          F1GATE f1b0s:chain == r1b0s:chain; a8f1xs never compared bitwise to base (F1 numerics); lr8's own graph == eager.
#          READOUT D + A-A (f1b0s first vs last) / B-B: KEEP-speed if gain > A-A                              gate f1q9
#   F1RT   only if F1 read KEEP-speed in this run and there is room: lane F1RTS = f1rt:chain f1rt:graph (F1RTGATE
#          f1rt:chain == a8f1xs:chain, K2_RT is bitwise), lane2 F1RTL4 = a8f1xs:bench f1rt:bench f1rt:bench a8f1xs:bench
#          D:a8f1xs:f1rt (f1rt8_keys 512745813499 on tree tep8f1rt_321b5c8); READOUT as F1                    gate f1rt
#   CP8    cp8 then fdrtr (fdrtr only with GATE fdrtr PASS + FDR pins; else cp8 alone)                     gate fdrcp
#   FK3R2  bench ABBA r8s / b8sm / b8smk, D lines                                                           gate fk3
#   K2S    secondary k2rt8off / k2rt8 ABBA, only if it ends 10 min before 02:05Z                             gate k2rt8
#   (split dropped; F1 N0 is a serving step of the Q4 fork, not here.)
# Room: a hold whose estimate ends after 02:15Z is not submitted (NO ROOM, the rest skipped, logged).
# Traced holds: each arm's dumps -> ~/np8tr_<xid>/<arm>/{n0,n1} (+ trace rank logs); NP8TR + SANITY_CMD lines (TRACE_SANITY v1
# of record: xcdfix 96a255875ed7 --sanity --npes 8, then tp8l_tsan f045c468b203 [--kind=steady on HC dumps]; no torch here).
# LAUNCH (bash reads a script while it runs: never edit a live copy):
#   cd K && cp chain58.sh .c58run.tmp && mv .c58run.tmp .c58run.sh && nohup setsid bash .c58run.sh > chain58.out 2>&1 < /dev/null &
# A plain "bash chain58.sh" freezes itself the same way; a second live run exits 4 on .chain58.lock. Manual stop: append a
# line to K/q58_stop.txt (the running step finishes, no further step; the chain then stops, exit 2).
set -u
case "$(basename "$0")" in
  .c58run.sh) ;;
  *) d0=$(cd "$(dirname "$0")" && pwd); cp "$0" "$d0/.c58run.tmp" && mv "$d0/.c58run.tmp" "$d0/.c58run.sh" && exec bash "$d0/.c58run.sh" "$@"
     echo "[chain58] cannot freeze a copy to .c58run.sh: exit"; exit 4;;
esac
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
exec 9> "$D/.chain58.lock"; flock -n 9 || { echo "[chain58 $(date -u +%T)] another chain58 run holds .chain58.lock: exit"; exit 4; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H05=${NODE_A0_SSH}; H08=${NODE_A1_SSH}
ST=stage58.sh; STMD5=${Q58_STMD5:-937d821d3546}
IMG58=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; IMGID=335bbec778cb
G=q58_gates.txt; BX=$D/bundle/x; NPT=${Q58_NPT:-$HOME}; LANES=${WS}/tp4mono/campaign/lanes
say() { echo "[chain58 $(date -u +%T)] $*"; }
umin() { echo $(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); }
inwin() { [ -n "${Q58_STUB_NOWIN:-}" ] && return 0; local m; m=$(umin); [ $m -ge 870 ] || [ $m -lt 125 ]; }  # 14:30-02:05Z (Q58_STUB_NOWIN: stub tests only)
inwin || { say "STOP: $(date -u +%T) is outside the node-a0/08 submit window 14:30-02:05Z: exit"; exit 3; }
m0=$(umin); E05=$(date -u -d "$( [ $m0 -ge 870 ] && date -u -d tomorrow +%F || date -u +%F ) 02:05:00 UTC" +%s)
[ -n "${Q58_STUB_E05:-}" ] && E05=$Q58_STUB_E05
unset XN1_CEQ_WARN XN1_FABRIC_INFO XN1_GATE XN1_GATE_RELEASE XN1_CACHE_EXPECT
[ "$(md5sum < $ST | cut -c1-12)" = "$STMD5" ] || { say "STOP: $ST md5 $(md5sum < $ST | cut -c1-12) is not the pinned $STMD5"; exit 3; }
touch $G; say "gates ($G): $(grep -c '^GATE ' $G) GATE lines: $(grep -oE '^GATE [a-z0-9]+ PASS' $G | awk '{print $2}' | tr '\n' ' ')"
g() { grep -qE "^GATE $1 PASS" $G 2>/dev/null; }
k5() { md5sum < "$BX/$1" 2>/dev/null | cut -c1-12; }
PINF=q58_pins.txt   # "<bundle/x path> <md5 12>" (TP8S keeps them = what cb58 built from); read at plan time and before every submit
pinv() { awk -v p="$1" '$1 == p {v = $2} END {print v}' $PINF 2>/dev/null; }
[ -s $PINF ] || { say "STOP: no $PINF (bundle key pins)"; exit 3; }
pins_ok() { local p w; for p in $1; do w=$(pinv "$p"); [ -n "$w" ] && [ "$(k5 "$p")" = "$w" ] || { say "pin $p: bundle $(k5 "$p"), $PINF ${w:-none}"; return 1; }; done; return 0; }
argv_live() {  # argv_live <argv[1] glob> [cwd]: a live "bash <script>" process (argv check, so other shells' text never matches)
  local p a; for p in $(pgrep -f "${1//\*/.*}"); do a=$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | sed -n 2p)
    case "$a" in $1) [ -z "${2:-}" ] || [ "$(readlink /proc/$p/cwd)" = "$2" ] && return 0;; esac; done; return 1; }
xl_live() { argv_live "${Q58_XL_GLOB:-*xlock_a0.sh}"; }
SF=$D/q58_stop.txt   # manual stop file (XL_STOPFILE); an old one is archived here, at the start only
if [ -s "$SF" ]; then mv "$SF" "${SF%.txt}_arch_$(date -u +%H%M%S).txt"; say "old manual stop file archived"; fi; : > "$SF"
# ---- info sampler (soak58): CE / ACA + lane samples, never a gate
soakl() { ls -t "$D"/soak58_*.log 2>/dev/null | head -2; }
SPID=""
sf=$(soakl | head -1); if [ -n "$sf" ] && [ $(( $(date +%s) - $(stat -c %Y "$sf") )) -lt 60 ]; then
  say "info sampler: live soak58 log $sf (not ours)"
elif [ "${Q58_SOAK:-1}" = 1 ]; then
  nohup setsid bash soak58.sh ${Q58_SOAK_UNTIL:-02:25:00} 10 > soak58_run_$(date -u +%H%M%S).out 2>&1 < /dev/null & SPID=$!
  say "info sampler: started soak58.sh pid $SPID (own process group, until ${Q58_SOAK_UNTIL:-02:25:00}Z, info only, no stop file)"
fi
soak_stop() { [ -n "$SPID" ] && kill -0 "$SPID" 2>/dev/null && { kill -TERM -- -"$SPID" 2>/dev/null || kill -TERM "$SPID"; say "info sampler pid $SPID stopped (TERM, ours)"; }; }
hinfo() {  # hinfo <tag> <t0 epoch> <t1 epoch>: CE / ACA STATUS events per host + domain and LANEDROP samples inside [t0, t1]
  python3 - "$1" "$2" "$3" $(soakl) <<'EOF'
import re, sys, datetime as dt
tag, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); ce = {}; ld = {}; seen = set(); n = 0
rx = re.compile(r"ACALINE (node-a[58]) \[\w{3} (\w{3}) +(\d+) (\d\d:\d\d:\d\d) (\d{4})\] amdgpu (\w{4}):\S* .*STATUS=")
day = dt.datetime.fromtimestamp(t0, dt.timezone.utc).date()
for f in sys.argv[4:]:
    for l in open(f, errors="replace"):
        m = rx.search(l)
        if m:
            t = dt.datetime.strptime(f"{m[2]} {m[3]} {m[4]} {m[5]}", "%b %d %H:%M:%S %Y").replace(tzinfo=dt.timezone.utc).timestamp()
            if t0 <= t <= t1 and l.strip() not in seen: seen.add(l.strip()); k = f"{m[1]}:{m[6]}"; ce[k] = ce.get(k, 0) + 1
            continue
        p = l.split()
        if len(p) >= 4 and p[0] == "SOAK" and re.match(r"\d\d:\d\d:\d\d$", p[2]):
            for dd in (day, day + dt.timedelta(days=1)):
                t = dt.datetime.combine(dd, dt.time.fromisoformat(p[2]), dt.timezone.utc).timestamp()
                if t0 <= t <= t1:
                    n += 1
                    if p[3] == "LANEDROP": ld[p[1]] = ld.get(p[1], 0) + 1
                    break
print(f"INFO {tag}: CE/ACA STATUS events {sum(ce.values())} [{' '.join(f'{k}={v}' for k, v in sorted(ce.items())) or 'none'}], "
      f"LANEDROP samples {sum(ld.values())} [{' '.join(f'{k}={v}' for k, v in sorted(ld.items())) or 'none'}] of {n} lane samples (info, not a gate)")
EOF
}
voidchk() {  # voidchk <hold log> <xid>: info only: a step whose go..done window (+-10 s) holds a LANEDROP sample
  python3 - "$1" "$2" $(soakl) <<'EOF'
import re, sys
lg, x = sys.argv[1:3]
def ts(s): h, m, s2 = map(int, s.split(":")); return h * 3600 + m * 60 + s2
drops = []
for sk in sys.argv[3:]:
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
    t1 = done.get(k, last)
    if t1 < t0: t1 += 86400
    hit = sorted({f"{h} {s}" for (t, h, s) in drops if t0 - 10 <= t <= t1 + 10 or t0 - 10 <= t + 86400 <= t1 + 10})
    print(f"{'VOID(info)' if hit else 'TIMING_OK'} {x} step {k} ({name}) {'done' if k in done else 'NOT DONE'} window {t0 // 3600:02d}:{t0 % 3600 // 60:02d}:{t0 % 60:02d}+{t1 - t0}s" + (f" LANEDROP {', '.join(hit[:4])}" if hit else ""))
EOF
}
imgchk() { local h o; for h in $H05 $H08; do o=$(timeout 60 ssh $SSHO $h "docker image inspect --format '{{.Id}}' $IMG58 2>/dev/null" | sed 's/^sha256://' | cut -c1-12)
  [ "$o" = "$IMGID" ] || { say "image check ${h#*node-}: $IMG58 id '${o:-none}' != $IMGID"; return 1; }; done; return 0; }
pws() { for h in $H05 $H08; do timeout 60 scp $SSHO -q pwrsamp.sh "$h:tp4mono/tp8s/pwrsamp.sh" &&
  timeout 30 ssh $SSHO $h "nohup setsid bash ~/tp4mono/tp8s/pwrsamp.sh $1 $2 > /dev/null 2>&1 < /dev/null & echo started \$!" | sed "s/^/  [pwr ${h#*pod-} $1] /"; done; }
pwe() { for h in $H05 $H08; do timeout 30 ssh $SSHO $h "touch ~/tp4mono/tp8s/pwr/$1.stop"; done; sleep 4; mkdir -p "$2"; for h in $H05 $H08; do timeout 60 scp $SSHO -q "$h:tp4mono/tp8s/pwr/pwr_$1_*.log" "$2/"; done; }
ccount() { local h n s=0; for h in $H05 $H08; do n=$(timeout 60 ssh $SSHO $h 'docker ps --format "{{.Names}}" | grep -c "^yyq_tp8s_"'); s=$((s + ${n:-1})); done; echo $s; }
hold() {  # hold <tag> <log> <hold> <steps...>: compile-container wait, then stage58
  local t=$1 lg=$2 hh=$3 i n; shift 3
  for i in $(seq 1 40); do n=$(ccount); [ "$n" = 0 ] && break; [ $i = 1 ] && say "hold $t: $n yyq_tp8s_ compile container(s) on 05/08: waiting (<= 20 min)"; sleep 30; done
  [ "$n" = 0 ] || { say "hold $t REFUSED: yyq_tp8s_ compile container(s) still up after 20 min (no hold beside a compile)"; echo "STAGE58 EXIT rc=9 (compile container live) $(date -u +%T)" > $lg; return 9; }
  IMG=$IMG58 XL_STOPFILE=$SF B11_LANE="${HLANE[$hh]}" B11_LANE2="${HLANE2[$hh]:-}" B11_ORDER=steps B11_STEPS="$*" B11_TAG=$t bash $ST > $lg 2>&1; local r=$?
  say "hold $t rc=$r: $(grep -E 'END run|EXIT|refus' $lg | tail -1 | cut -c1-220)"; return $r
}
# ---- plan
lest() { local s=0 w; for w in $1; do case $w in *:chain|*:graph) s=$((s + 40));; *:bench) s=$((s + 85));; *:trace) s=$((s + 130));; esac; done; echo $((s + 20)); }
HN=(); declare -A HSTEP HLANE HLANE2 HPIN SE
sest() { case $2 in fab2) echo 110;; c8s*) echo 100;; c8r*) echo 110;; cp8) echo 360;; fdrtr) echo 120;; lane) lest "${HLANE[$1]}";; lane2) lest "${HLANE2[$1]}";; *) echo 300;; esac; }
hest() { local s=240 n=0 w; for w in $2; do s=$((s + $(sest $1 $w))); n=$((n + 1)); done; echo $((s + 50 * (n - 1))); }   # setup 180 + end 60 + 50 s between steps
addh() { HN+=("$1"); HSTEP[$1]=$2; HLANE[$1]=$3; HLANE2[$1]=${4:-}; HPIN[$1]=${5:-}; }   # addh <hold> <steps> <lane> <lane2> <pins>
out() { say "hold $1 OUT: $2"; echo "HOLD $1 OUT: $2" >> q58_plan_out.txt; }
: > q58_plan_out.txt
C8PIN="tp8s/h3/work/cyc8/cyc8_layers.py forge/tp8k/cyc8/arms.env"
HCK=/k/TP8L/np8/hc48_keys.sh; HC8K=/k/TP8L/np8/hc8_keys.sh; K2K=/k/FFD/np8/k2rt8_keys.sh; FKK=/k/FK3/np8/fk3np8_keys.sh
F1K=/k/TP8X/r1/f1q9_keys.sh; F1RK=/k/TP8X/r1/f1rt8_keys.sh
HCPIN="forge/TP8L/np8/hc48_keys.sh"; HC8PIN="forge/TP8L/np8/hc8_keys.sh"; K2PIN="forge/FFD/np8/k2rt8_keys.sh"
TRPIN="forge/FDR/fdr8_keys.sh forge/FDR/fdr8r.sh"; F1PIN="forge/TP8X/r1/f1q9_keys.sh forge/TP8X/r1/f1_keys.sh"; F1RPIN="$F1PIN forge/TP8X/r1/f1rt8_keys.sh"
C8S=${Q58_C8_STEPS:-c8s1d c8r1}
if ! g c8; then out C8 "gate c8 not PASS"; elif ! pins_ok "$C8PIN"; then out C8 "cyc8 kit pins"; else addh C8 "$C8S" "" "" "$C8PIN"; fi
if g hc48 && pins_ok "$HCPIN"; then
  addh HC4 lane "$HCK mono HC4 hc48off:chain hc48:chain hc48off:graph hc48:graph hc48off:bench hc48:bench hc48:bench hc48off:bench D:hc48off:hc48" "" "$HCPIN"
  addh HC4TR lane "$HCK mono HC4TR trhc48off:trace trhc48:trace" "" "$HCPIN"
elif g hc8 && pins_ok "$HC8PIN"; then say "hc4: gate hc48 not PASS (or keys md5): fallback HC (hc8_keys)"
  addh HC lane "$HC8K mono HC hc8off:chain hc8:chain hc8off:graph hc8:graph hc8off:bench hc8:bench hc8:bench hc8off:bench D:hc8off:hc8" "" "$HC8PIN"
  addh HCTR lane "$HC8K mono HCTR trhc8off:trace trhc8:trace" "" "$HC8PIN"
else out HC4 "gates hc48 / hc8 not PASS (or keys md5)"; fi
if g k2rt8 && pins_ok "$K2PIN"; then
  addh K2X lane "$K2K mono K2X k2x2b:chain k2x2rt:chain k2x2b:bench k2x2rt:bench k2x2rt:bench k2x2b:bench D:k2x2b:k2x2rt" "" "$K2PIN"
  addh K2XTR lane "$K2K mono K2XTR trk2x2b:trace trk2x2rt:trace" "" "$K2PIN"
else out K2X "gate k2rt8 not PASS (or keys md5)"; fi
if g f1q9 && pins_ok "$F1PIN"; then
  addh F1 "lane lane2" "$F1K mono F1S r1b0s:chain f1b0s:chain a8f1xs:chain f1b0s:graph a8f1xs:graph" "$F1K mono F1L4 f1b0s:bench a8f1xs:bench a8f1xs:bench f1b0s:bench D:f1b0s:a8f1xs" "$F1PIN"
else out F1 "gate f1q9 not PASS (or keys md5)"; fi
if g f1rt && pins_ok "$F1RPIN"; then
  addh F1RT "lane lane2" "$F1RK mono F1RTS f1rt:chain f1rt:graph" "$F1RK mono F1RTL4 a8f1xs:bench f1rt:bench f1rt:bench a8f1xs:bench D:a8f1xs:f1rt" "$F1RPIN"
else out F1RT "gate f1rt not PASS (or keys md5: f1q9 / f1_keys / f1rt8_keys)"; fi
if g fdrcp; then
  if g fdrtr && pins_ok "$TRPIN"; then addh CP8 "cp8 fdrtr" "" "" "$TRPIN"
  else say "CP8: fdrtr OUT (GATE fdrtr PASS + FDR pins needed): cp8 alone"; addh CP8 "cp8" "" "" ""; fi
else out CP8 "gate fdrcp not PASS"; fi
if g fk3; then addh FK3R2 lane "$FKK mono FK3R2 r8s:bench b8sm:bench b8smk:bench b8smk:bench b8sm:bench r8s:bench D:r8s:b8sm D:b8sm:b8smk D:r8s:b8smk" "" ""
else out FK3R2 "gate fk3 not PASS"; fi
if g k2rt8 && pins_ok "$K2PIN"; then addh K2S lane "$K2K mono K2S k2rt8off:bench k2rt8:bench k2rt8:bench k2rt8off:bench D:k2rt8off:k2rt8" "" "$K2PIN"; fi
if [ -n "${Q58_HOLDS:-}" ]; then  # subset + order; HC4 / HC4TR also pick the HC / HCTR fallback
  sel=(); for w in $Q58_HOLDS; do
    case " C8 HC4 HC4TR HC HCTR K2X K2XTR F1 F1RT CP8 FK3R2 K2S " in *" $w "*) ;; *) say "STOP: Q58_HOLDS has an unknown hold '$w'"; soak_stop; exit 3;; esac
    f=""; for h in "${HN[@]}"; do case "$w:$h" in "$h:$h"|HC4:HC|HC4TR:HCTR|HC:HC4|HCTR:HC4TR) f=$h;; esac; done
    if [ -n "$f" ]; then case " ${sel[*]:-} " in *" $f "*) ;; *) sel+=("$f");; esac; else say "Q58_HOLDS: $w is not in the plan (gate / pins: q58_plan_out.txt)"; fi; done
  say "Q58_HOLDS='$Q58_HOLDS' -> ${sel[*]:-none} (plan had ${HN[*]})"; HN=("${sel[@]}"); fi
[ ${#HN[@]} -ge 1 ] || { say "STOP: no 05/08 hold in the plan (q58_plan_out.txt) or Q58_HOLDS selected none"; soak_stop; exit 3; }
export B11_LANE_T=${Q58_LANE_T:-1500} B11_LANE2_T=${Q58_LANE_T:-1500}
tot=0; first=fab2; say "05/08 holds (lean; fab2 only on the first hold and after a fabric failure; est = setup 3 min + steps + 50 s between + 1 min end; image $IMG58):"
for h in "${HN[@]}"; do e=$(hest $h "$first ${HSTEP[$h]}"); [ $h = F1RT ] && e2=" [only if F1 is KEEP-speed]" || e2=""; [ $h = K2S ] && e2=" [only if room]"
  tot=$((tot + e)); say "  HOLD $h: ${first:+$first }${HSTEP[$h]} ~$((e / 60)) min$e2${HLANE[$h]:+ | ${HLANE[$h]#* mono }}${HLANE2[$h]:+ || ${HLANE2[$h]#* mono }}"; first=""; done
say "total ~$((tot / 60)) min of holds if every one runs; ETA end ~$(date -u -d "+$tot sec" +%H:%M)Z if started now"
: > q58_dry.txt; first=fab2; for h in "${HN[@]}"; do echo "### $h" >> q58_dry.txt
  IMG=$IMG58 B11_LANE="${HLANE[$h]}" B11_LANE2="${HLANE2[$h]}" B11_ORDER=steps B11_STEPS="${first:+$first }${HSTEP[$h]}" B11_TAG=Q58$h bash $ST --dry-print >> q58_dry.txt 2>&1 || { say "STOP: stage58 dry-print failed for $h (q58_dry.txt)"; soak_stop; exit 3; }; first=""; done
GFAULT='Memory access fault|page fault|illegal instruction|HSA_STATUS_ERROR|Segmentation fault|core dumped'
FABRE='RESULT fsmoke .*FAIL|fsmoke .*FAIL|RCCL_XNODE_(NET|OTHER|NONE)|deadline_hit=[1-9]|peer_stop=[1-9]|torn=[1-9]|fault_word=[1-9]|NCCL WARN|ncclSystemError|ncclRemoteError|ncclInternalError|[Gg]loo.*([Tt]imeout|timed out)|Connection reset by peer|a wait failed'
C8RE="FSMOKE|fsmoke .*(PASS|FAIL|ok)|RESULT fsmoke|POINT|MATCH|SEGT|RESULT cyc8|DIGEST_|EAGER_REPLAY|RCCL_XNODE|CACHE CHANGED|CYC8NP8 .*(ok|FAIL)|pf (real|stand)"
for f in q58_results q58_void q58_holds q58_readout q58_info; do [ -s $f.txt ] && cp $f.txt ${f}_prev_$(date -u +%H%M%S).txt; done
: > q58_results.txt; : > q58_void.txt; : > q58_holds.txt; : > q58_readout.txt; : > q58_info.txt; echo '{}' > q58_bitref.json
XIDS=""; ENDRC=0; NPTL=""; NEEDFAB=1; F1KEEP=0
c8check() {  # c8check <xid> <logdir>: PF rule + POINT / C8MATCH lines
  { echo "## C8 $1 ($C8S; cyc8_layers $(k5 tp8s/h3/work/cyc8/cyc8_layers.py) arms.env $(k5 forge/tp8k/cyc8/arms.env))"; grep -rhE "$C8RE" $2 2>/dev/null | cut -c1-400; } >> c8_results58.txt
  python3 - "$2" "$1" q58_c8_target.txt <<'EOF' | tee -a q58_readout.txt
import glob, re, sys
d, x, tf = sys.argv[1:4]
pf, pts = [], []
for f in sorted(glob.glob(f"{d}/step*_*.log")):
    for l in open(f, errors="replace"):
        m = re.search(r"pf (real (\d+)/(\d+)|stand\S*)", l)
        if m and "CYC8 layers" in l: pf.append((m[2], m[3], l.strip()[:300]))
        p = re.search(r"POINT cyc8 (P\d+) .*segs=(\S+) .*ms_p50=([0-9.]+) ms_p90=([0-9.]+)", l)
        if p and "layers" in p[2] and "lmh" in p[2]: pts.append((p[1], float(p[3]), float(p[4])))
low = [l for a, b, l in pf if not (a == "59" and b == "59")]
if not pf: print(f"PF58 NONE {x}: no 'pf real' line in the hold logs (the c8r run did not reach its warm, or the log text changed)")
elif low: print(f"PF58 LOW {x}: {len(low)} of {len(pf)} pf lines are not 'pf real 59/59' -> send TP8K2:"); [print("  " + l) for l in low]
else: print(f"PF58 PASS {x}: all {len(pf)} pf lines 'pf real 59/59' (every point, every arm)")
tg = {}
try:
    for l in open(tf):
        w = l.split()
        if len(w) >= 2 and re.match(r"P\d+$", w[0]): tg[w[0]] = float(w[1])
except OSError: pass
for pt, p50, p90 in pts:
    if pt in tg: print(f"C8MATCH {x} {pt} cyc8 ms_p50 {p50:.4f} vs P1a T1-control {tg[pt]:.4f} ({(p50 / tg[pt] - 1) * 100:+.2f}%) {'WITHIN' if abs(p50 / tg[pt] - 1) <= 0.03 else 'OUTSIDE'} +-3%")
    else: print(f"C8POINT {x} {pt} ms_p50 {p50:.4f} ms_p90 {p90:.4f} (no target line {pt} in K/q58_c8_target.txt)")
EOF
}
bitwise() {  # bitwise <xid>: rank-0 chain / graph DIGEST vs the lane's base arm (first digest of every arm:kind kept across holds)
  local x=$1; mkdir -p q58dumps/$x/ranks0
  timeout 300 scp $SSHO -q "$H05:tp4mono/tp8s/b11/h3/logs/ranks/$x.*_chain_r0.log" "$H05:tp4mono/tp8s/b11/h3/logs/ranks/$x.*_graph_r0.log" q58dumps/$x/ranks0/ 2>&1 | tail -1
  python3 - q58dumps/$x/ranks0 "$x" q58_bitref.json <<'EOF' | tee -a q58_results.txt
import glob, json, os, re, sys
d, x, rf = sys.argv[1:4]
dig = {}
for f in sorted(glob.glob(os.path.join(d, f"{x}.*_r0.log"))):
    m = re.match(rf"{re.escape(x)}\.([A-Z0-9]+)_(\d+)_(.+)_(chain|graph)_r0\.log$", os.path.basename(f))
    if not m: continue
    for l in open(f, errors="replace"):
        if l.startswith("DIGEST "):
            dig[(m[1], int(m[2]), m[3], m[4])] = json.dumps(json.loads(l[7:]).get("digest"), sort_keys=True); break
base = {"HC4": "hc48off", "HC": "hc8off", "K2X": "k2x2b", "K2S": "k2rt8off", "F1S": "r1b0s", "F1RTS": "a8f1xs"}
nb = {"F1S": {"a8f1xs"}}   # F1 changes numerics on purpose: a8f1xs vs base is reported, never a gate
gates = {("F1S", "f1b0s", "chain"): "F1GATE {x} f1b0s:chain == r1b0s:chain (base t8s)",
         ("F1RTS", "f1rt", "chain"): "F1RTGATE {x} f1rt:chain == a8f1xs:chain (K2_RT is bitwise)"}
ref = json.load(open(rf))
for (lb, n, a, w), v in sorted(dig.items(), key=lambda t: (t[0][0], t[0][1])): ref.setdefault(f"{a}:{w}", v)
json.dump(ref, open(rf, "w"), sort_keys=True)
for (lb, n, a, w), v in sorted(dig.items(), key=lambda t: (t[0][0], t[0][1])):
    b = base.get(lb)
    if not b: print(f"BITWISE {x} {lb} {n} {a}:{w} digest {v[:48]} (no bitwise base for this lane)"); continue
    if a == b: continue
    if f"{b}:{w}" in ref:
        sd = "SAME" if v == ref[f"{b}:{w}"] else ("DIFF(expected: F1 numerics, not a gate)" if a in nb.get(lb, ()) else "DIFF")
        print(f"BITWISE {x} {lb} {n} {a}:{w} vs {b}:{w} {sd} {v[:48]}")
    else: sd = None; print(f"BITWISE {x} {lb} {n} {a}:{w} digest {v[:48]} (no base {b}:{w} so far)")
    gl = gates.get((lb, a, w))
    if gl: print(gl.format(x=x) + ": " + ("PASS" if sd == "SAME" else ("FAIL (DIFF)" if sd else "VOID (no base digest in this run)")))
EOF
}
readout() {  # readout <hold> <xid> <logdir>: D lines -> verdicts (pre-declared rules in the header)
  python3 - "$1" "$2" "$3" q58_results.txt <<'EOF' | tee -a q58_readout.txt
import glob, re, sys
H, x, d, rf = sys.argv[1:5]
ds, bm = [], {}
for f in sorted(glob.glob(f"{d}/step*_*.log")):
    for l in open(f, errors="replace"):
        m = re.match(r"D (\S+) = median\((\S+)\) - median\((\S+)\) = ([+-]?[0-9.]+) us/layer", l)
        if m: ds.append((m[1], m[3], m[2], float(m[4]), l.strip()[:220]))
        mb = re.match(r"BENCH (\S+) (\d+) arm=(\S+) np=8 'us_layer': \(([0-9.]+), ([0-9.]+)\)", l)
        if mb: bm.setdefault((mb[1], mb[3]), []).append((int(mb[2]), float(mb[4])))
bw = [l for l in open(rf, errors="replace") if l.startswith(f"BITWISE {x} ")]
if not ds and H not in ("C8", "CP8") and not H.endswith("TR"): print(f"READOUT {H} {x}: no D line (lane did not finish its benches)")
for lb, a, b, dv, raw in ds:
    if H in ("HC4", "HC"):
        gain = -dv; v = "KEEP" if gain >= 1.5 else ("partial" if gain >= 0.5 else "miss")
        print(f"READOUT {H} {x} {a}->{b} D {dv:+.2f} us/layer gain {gain:.2f} -> {v} (KEEP >= 1.5, partial 0.5..1.5, miss < 0.5)")
    elif H in ("F1", "F1RT"):
        ra, rb = sorted(bm.get((lb, a), [])), sorted(bm.get((lb, b), []))
        aa = abs(ra[-1][1] - ra[0][1]) if len(ra) >= 2 else None; bb = abs(rb[-1][1] - rb[0][1]) if len(rb) >= 2 else None
        gain = -dv; keep = aa is not None and gain > aa
        f2 = lambda v: "%.2f" % v if v is not None else "?"
        print(f"READOUT {H} {x} {a}->{b} D {dv:+.2f} us/layer gain {gain:.2f}; A-A {f2(aa)} ({a} first vs last bench), B-B {f2(bb)} -> " + ("KEEP-speed (gain > A-A)" if keep else "no speed KEEP (gain <= A-A or A-A missing)"))
    elif H in ("K2X", "K2S"):
        ch = [l for l in bw if f" {b}:chain vs " in l]
        same = bool(ch) and all(" SAME " in l for l in ch)
        if dv <= -0.5: v = "KEEP" if same else ("KEEP-PENDING-BITWISE (no chain digest for " + b + ")" if not ch else "NOT KEEP: chain digest DIFF vs base")
        elif dv <= -0.2: v = "partial"
        else: v = "miss"
        print(f"READOUT {H} {x} {a}->{b} D {dv:+.2f} us/layer -> {v} (KEEP D <= -0.5 and {b}:chain == {a}:chain; partial -0.2..-0.5; miss > -0.2)")
    else: print(f"READOUT {H} {x} {raw}")
EOF
}
trdump() {  # trdump <xid> <lane line> <hold>: every traced arm's n0 (node-a0) / n1 (node-a1) dumps + trace rank logs -> $NPT/np8tr_<xid>/<arm>/
  local x=$1 lb a n h dst; lb=$(echo "$2" | awk '{print $3}')
  for a in $(echo "$2" | tr ' ' '\n' | grep -E ':trace(:|$)' | cut -d: -f1); do
    for n in 0 1; do h=$H05; [ $n = 1 ] && h=$H08; dst=$NPT/np8tr_$x/$a/n$n; mkdir -p "$dst"
      timeout 1200 scp $SSHO -q -r "$h:tp4mono/tp8s/b11/h3/out/lr8tr/$x/${lb}_*_${a}/n$n/*" "$dst/" 2>&1 | tail -1
      timeout 300 scp $SSHO -q "$h:tp4mono/tp8s/b11/h3/logs/ranks/$x.${lb}_*_${a}_trace_r*.log" "$dst/" 2>&1 | tail -1; done
    echo "NP8TR $x $a $NPT/np8tr_$x/$a n0 $(ls $NPT/np8tr_$x/$a/n0 2>/dev/null | wc -l) files $(du -sh $NPT/np8tr_$x/$a/n0 2>/dev/null | cut -f1) n1 $(ls $NPT/np8tr_$x/$a/n1 2>/dev/null | wc -l) files $(du -sh $NPT/np8tr_$x/$a/n1 2>/dev/null | cut -f1)" | tee -a q58_readout.txt | sed "s/^/[chain58 $(date -u +%T)] /"
    echo "SANITY_CMD $x $a: python3 -I $LANES/TP8X/kit_r1/xcdfix.py --sanity --npes 8 $NPT/np8tr_$x/$a/n*/*.pt ; python3 -I $LANES/TP8L/kit_tr/tp8l_tsan.py $NPT/np8tr_$x/$a/n*/*.pt --xcdfix=$LANES/TP8X/kit_r1 --npes=8$(case $3 in HC4TR|HCTR) echo ' --kind=steady';; esac)" | tee -a q58_readout.txt | sed "s/^/[chain58 $(date -u +%T)] /"
    NPTL="$NPTL $NPT/np8tr_$x/$a"; done; }
for H in "${HN[@]}"; do
  rest="${HSTEP[$H]}"; att=0
  if [ $H = F1RT ] && [ $F1KEEP != 1 ]; then say "F1RT not run: F1 did not read KEEP-speed in this run"; echo "HOLD F1RT NOT RUN (F1 not KEEP-speed)" >> q58_holds.txt; continue; fi
  if [ $H = K2S ]; then e=$(hest K2S "$([ $NEEDFAB = 1 ] && echo fab2) $rest"); [ $(( $(date +%s) + e + 600 )) -le $E05 ] || { say "K2S (secondary): no room before 02:05Z (est ~$((e / 60)) min + 10 min margin): not run"; echo "HOLD K2S NO ROOM (secondary)" >> q58_holds.txt; continue; }; fi
  while :; do
    tag=Q58$H$([ $att -gt 0 ] && echo r$att); lg=q58_${H,,}_a$att.log
    steps="$([ $NEEDFAB = 1 ] && echo "fab2 ")$rest"; e=$(hest $H "$steps")
    inwin || { say "STOP: $(date -u +%T) is outside the submit window 14:30-02:05Z: hold $H not submitted"; ENDRC=3; break 2; }
    [ $(( $(date +%s) + e )) -le $((E05 + 600)) ] || { say "NO ROOM: hold $H (~$((e / 60)) min) would end after 02:15Z: it and the rest are not run"; echo "HOLD $H NO ROOM (and the rest)" >> q58_holds.txt; break 2; }
    say "HOLD $H attempt $att: $steps, est ~$((e / 60)) min -> ETA end ~$(date -u -d "+$e sec" +%H:%M)Z"
    for i in $(seq 1 360); do xl_live || break; [ $i = 1 ] && say "HOLD $H: another xlock coordinator runs: waiting (<= 60 min)"; sleep 10; done
    xl_live && { say "STOP: an xlock coordinator still runs after 60 min (hold $H not submitted)"; ENDRC=3; break 2; }
    imgchk || { say "STOP: image id check failed (05/08 must run $IMG58 = $IMGID only)"; echo "HOLD $H IMAGE CHECK FAILED" >> q58_holds.txt; ENDRC=3; break 2; }
    if [ -n "${HPIN[$H]}" ] && ! pins_ok "${HPIN[$H]}"; then say "hold $H OUT at submit: bundle key md5 changed since the plan"; echo "HOLD $H OUT: pins changed" >> q58_holds.txt; break; fi
    PT=q58${H,,}_$(date -u +%H%M%S); pws $PT 1800
    t0=$(date +%s); hold $tag $lg $H $steps; r=$?; t1=$(date +%s)
    LD=$(grep -oE 'logs /[^ ]+' $lg | tail -1 | cut -c6-); x=$(basename "${LD:-none}" | sed 's/^xlock_//')
    pwe $PT q58out/$x; [ "$x" != none ] && XIDS="$XIDS $x"
    hinfo "$H attempt $att $x" $t0 $t1 | tee -a q58_info.txt | sed "s/^/[chain58 $(date -u +%T)] /"
    [ "$x" != none ] && voidchk $lg $x | tee -a q58_void.txt | sed 's/^/  /'
    { echo "## $H attempt $att $x rc=$r steps: $steps${HLANE[$H]:+ | ${HLANE[$H]}}${HLANE2[$H]:+ || ${HLANE2[$H]}}"; [ -n "$LD" ] && grep -hE "^LR |BENCH |^D |GPUMAP|TRX |LR (FAIL|done)|KEYS_REFUSED|ERRLINE|FDR8 |RESID_SUMMARY|FSMOKE|RESULT fsmoke|##### " $LD/step*_*.log 2>/dev/null | cut -c1-400; } >> q58_results.txt
    if [ -n "$LD" ] && [ "$x" != none ]; then
      [ $H = C8 ] && { c8check $x $LD | sed 's/^/  /'; mkdir -p c8out58/$x; timeout 120 scp $SSHO -q "$H05:tp4mono/tp8s/b11/h3/out/cyc8/*.json" c8out58/$x/ 2>&1 | tail -1; }
      case "${HLANE[$H]} ${HLANE2[$H]}" in *:chain*|*:graph*) bitwise $x | sed 's/^/  /';; esac
      [ -n "${HLANE[$H]}" ] && readout $H $x $LD | sed "s/^/[chain58 $(date -u +%T)] /"
      [ $H = F1 ] && grep -qE "^READOUT F1 $x .*KEEP-speed" q58_readout.txt && F1KEEP=1
      case "${HLANE[$H]}" in *:trace*) trdump $x "${HLANE[$H]}" $H;; esac
    fi
    done_n=$(grep -oE 'step [0-9]+ \(([a-z0-9]+)\) done on all nodes' $lg | grep -oE '\([a-z0-9]+\)' | tr -d '()' | tr '\n' ' ')
    case " $done_n " in *" fab2 "*) NEEDFAB=0;; esac
    nr=""; for s in $rest; do case " $done_n " in *" $s "*) ;; *) nr="$nr $s";; esac; done; nr=${nr# }
    if grep -q 'HANG' $lg; then cls=HANG
    elif [ -n "$LD" ] && grep -qhE "$GFAULT" $LD/step*_*.log 2>/dev/null; then cls=GPUFAULT
    elif grep -qiE 'lane sampler stop' $lg; then cls=STOPFILE
    elif grep -qE 'STAGE58 EXIT rc=[567]|^refusing|could run past 02:20Z|02:05Z passed' $lg || { [ -n "$LD" ] && grep -qhE 'KEYS_REFUSED|CACHE CHANGED' $LD/step*_*.log 2>/dev/null; }; then cls=NORETRY
    elif [ -z "$nr" ]; then cls=DONE; [ $r = 0 ] || say "hold $H: every step done but rc=$r (post-run check; see $lg): not retried"
    elif case " $steps " in *" fab2 "*) case " $done_n " in *" fab2 "*) false;; *) true;; esac;; *) false;; esac; then cls=FABRIC
    elif [ -n "$LD" ] && grep -qhE "$FABRE" $LD/step*_*.log 2>/dev/null; then cls=FABRIC
    else cls=STEPFAIL; fi
    echo "HOLD $H attempt $att $x rc=$r $cls done:[${done_n% }] left:[$nr]" | tee -a q58_holds.txt | sed "s/^/[chain58 $(date -u +%T)] /"
    case $cls in
      HANG) say "STOP: HANG flagged in hold $H (nothing killed; locks may be held): report to main"; ENDRC=4; break 2;;
      GPUFAULT) say "STOP: GPU fault text in hold $H step logs: $(grep -hoE "$GFAULT" $LD/step*_*.log | sort | uniq -c | tr '\n' ' ')"; ENDRC=3; break 2;;
      STOPFILE) say "STOP: manual stop ($SF: $(head -c 160 "$SF")): no further hold"; ENDRC=2; break 2;;
      DONE) break;;
      NORETRY) say "hold $H: config / window refusal, no retry: $(grep -hE 'EXIT|refusing|KEYS_REFUSED|CACHE CHANGED|02:[02][05]Z' $lg ${LD:+$LD/step*_*.log} 2>/dev/null | head -2 | tr '\n' ' ' | cut -c1-200)"; break;;
      FABRIC) NEEDFAB=1
         if [ $att -ge 2 ]; then say "STOP: FABRIC DOWN: hold $H still fails on the fabric after 2 retries (fab2 + steps): $(grep -hoE "$FABRE" ${LD:+$LD/step*_*.log} 2>/dev/null | sort | uniq -c | tr '\n' ' ' | cut -c1-200)"; ENDRC=3; break 2; fi
         att=$((att + 1)); rest=$nr; say "hold $H: fabric / RCCL failure -> recover-and-retry $att: fab2 $rest";;
      *) if [ $att -ge 2 ]; then say "hold $H: still $cls after 2 retries: moving on (left: $nr)"; break; fi
         att=$((att + 1)); rest=$nr; say "hold $H: $cls -> retry $att with: $rest";;
    esac
  done
done
soak_stop
sed 's/^/  /' q58_holds.txt; sed 's/^/  /' q58_info.txt
grep -E "BENCH |^D |BITWISE|GATE|GPUMAP|LR (FAIL|done)|FDR8 (bench_|eq|.*FAIL|done)" q58_results.txt | head -80 | sed 's/^/  /'; sed 's/^/  /' q58_readout.txt
M=RUN_MANIFEST_58_$(date -u +%H%M%S).md
{ echo "# RUN_MANIFEST 05/08 chain58 v2 lean ($(echo $XIDS))"
  echo "- image $IMG58 id $IMGID (checked on node-a0 + node-a1 before every hold); stage58 $STMD5 (lean: XN1_LEAN=1, no per-hold parity / expect / FLAT gate); B11_ORDER=steps; fab2 (F00 + F33) on the first hold and after a fabric failure only; lane slot T=$B11_LANE_T s"
  echo "- Q58_HOLDS='${Q58_HOLDS:-}' (empty = all); kit md5s: cyc8_layers.py $(k5 tp8s/h3/work/cyc8/cyc8_layers.py), arms.env $(k5 forge/tp8k/cyc8/arms.env), run_cyc8_np8.sh $(k5 forge/tp8k/cyc8/run_cyc8_np8.sh), hc48_keys $(k5 forge/TP8L/np8/hc48_keys.sh), hc8_keys $(k5 forge/TP8L/np8/hc8_keys.sh), k2rt8_keys $(k5 forge/FFD/np8/k2rt8_keys.sh), f1q9_keys $(k5 forge/TP8X/r1/f1q9_keys.sh), f1_keys $(k5 forge/TP8X/r1/f1_keys.sh), f1rt8_keys $(k5 forge/TP8X/r1/f1rt8_keys.sh), fdr8_keys $(k5 forge/FDR/fdr8_keys.sh), fdr8r $(k5 forge/FDR/fdr8r.sh), fk3np8_keys $(k5 forge/FK3/np8/fk3np8_keys.sh), lr8 $(k5 forge/tp8s/lr8.sh)"
  echo "- lean policy (USER 15:4xZ): no lane / CE waits, no CE-burst stop, no 30-min rule; CE/ACA + lane samples per hold are info (q58_info.txt, q58_void.txt)"
  echo "- gates (q58_gates.txt):"; grep '^GATE ' $G | sed 's/^/  - /'; echo "- out at plan time:"; sed 's/^/  - /' q58_plan_out.txt
  echo "- holds (plan):"; for h in "${HN[@]}"; do echo "  - $h: ${HSTEP[$h]}${HLANE[$h]:+ | ${HLANE[$h]}}${HLANE2[$h]:+ || ${HLANE2[$h]}}"; done
  echo "- holds (run):"; sed 's/^/  - /' q58_holds.txt
  echo "- info (CE / ACA / lane samples per hold):"; sed 's/^/  - /' q58_info.txt
  echo "- readout (PF58 / C8MATCH / READOUT / F1GATE / NP8TR / SANITY_CMD):"; sed 's/^/  - /' q58_readout.txt; grep -E 'GATE ' q58_results.txt | sed 's/^/  - /'
  echo "- physical GPU map:"; grep -E "GPUMAP" q58_results.txt | sort -u | sed 's/^/  - /'
  echo "- amd-smi power/sclk per hold: q58out/<XID>/pwr_*.log (2 s); results q58_results.txt, c8_results58.txt; rank-0 chain/graph logs q58dumps/<XID>/ranks0; traced dumps:$NPTL"; } > "$M"
say "manifest $M"
say "CHAIN58 DONE rc=$ENDRC holds $(echo $XIDS)"
exit $ENDRC
