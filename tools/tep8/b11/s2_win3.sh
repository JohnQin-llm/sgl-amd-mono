#!/bin/bash
# s2_win3.sh (TP8S2 12-24 19:4xZ): after R3 (already running under the old s2_win2 parent, which is stopped; R3's own driver
# .s2hR3run.sh goes on): the R3 -> next boundary window, then the holds back to back on node-a0/08. Main 19:39Z order:
# T-H1 (th1s -> probe -> th1, if its pre passes) -> L1 (HOB, MONO-C 0b, DRH tr/stack/stacktr, R7-on-F1) -> T-H2a.
#  1. wait for R3's driver (s2_R3.out "S2_HOLD DONE"); HANG (rc 4) = stop
#  2. CPU-only boundary work (no timed hold runs): one-cache drh_n8_c1p_d8_cp_bar2_r3 05 -> 08 (s2_onecache.sh); the failed HOB
#     buddy caches (19:17Z, empty dirs) moved aside by a --rm root container; push hobw_keys.sh v2; rebuild hob_bud hob_hob
#     hob_hobF + hobrel; gate. In parallel, if s2_thpre.go exists (ONE line: "<frozen chain copy> <env words>"), the T-H pre
#     phase: env <env words> TH_PHASE=pre bash <copy>; wait for it to end.
#  3. holds: T-H1 (s2_th1.go, as s2_win2) -> L1 (s2_hold.sh PLAN=s2_L1.plan; the H_* steps are dropped if HOB's gate failed)
#     -> T-H2a (s2_th2.go) -> pending T-H go files (wait <= 20 min each).
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[s2_win3 $(date -u +%T)] $*"; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H5=${NODE_A0_SSH}; H8=${NODE_A1_SSH}
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
cnt() { timeout 60 ssh $SSHO $1 "docker ps --format '{{.Names}}' | grep -cE '^$2'"; }
quiet() { local i a b; for i in $(seq 1 60); do pgrep -f "xlock_a0.sh" > /dev/null || { a=$(cnt $H5 yyq_xl_); b=$(cnt $H8 yyq_xl_); [ "${a:-9}" = 0 ] && [ "${b:-9}" = 0 ] && return 0; }; sleep 15; done; return 1; }
hang() { [ "$1" = 4 ] && { say "STOP: HANG in $2 (report to main; nothing killed)"; exit 4; }; return 0; }
thold() {  # thold <go file> <label> [wait s]
  local g=$1 lb=$2 w=${3:-0} i fc ev r
  for i in $(seq 1 $((w / 15 + 1))); do [ -s "$g" ] && break; [ $w = 0 ] && break; sleep 15; done
  [ -s "$g" ] || { say "$lb not ready (no go file $g)"; return 0; }
  read -r fc ev < "$g"; [ -f "$fc" ] || { say "$lb skipped: frozen copy $fc missing"; return 0; }
  quiet || { say "STOP: nodes not quiet for $lb"; exit 3; }
  say "$lb hold start: env $ev TH_PHASE=hold bash $fc ($(md5sum < "$fc" | cut -c1-12))"
  eval "env $ev TH_PHASE=hold bash \"$fc\"" > "th1/chain_${lb}_hold.out" 2>&1; r=$?
  say "$lb hold rc=$r: $(tail -3 "th1/chain_${lb}_hold.out" | tr '\n' ' ' | cut -c1-260)"; hang $r "$lb"; mv "$g" "$g.done"
}
# 1. R3
for i in $(seq 1 480); do grep -q "S2_HOLD DONE" s2_R3.out 2>/dev/null && break; sleep 15; done
grep -q "S2_HOLD DONE" s2_R3.out || { say "STOP: R3 not done after 2 h"; exit 3; }
r=$(grep -oE "S2_HOLD DONE rc=[0-9]+" s2_R3.out | tail -1); say "R3 ended: $r"; hang ${r##*=} R3
quiet || { say "STOP: nodes not quiet after R3"; exit 3; }
# 2. boundary (CPU only)
bash s2_onecache.sh drh_n8_c1p_d8_cp_bar2_r3 2>&1 | tail -3 | sed 's/^/  /'
t=$(date -u +%H%M%S)
timeout 300 ssh $SSHO $H5 "cd ~/tp4mono/tp8s/b11 && docker run --rm --network none --name yyq_tp8s_mvh_$t -v \$PWD/h3:/h3 $IMG bash -c 'mkdir -p /h3/cache_failed_1224 && for c in monob_s5_bud monob_s5_hob monob_s5_hobF; do [ -e /h3/cache/\$c ] && mv /h3/cache/\$c /h3/cache_failed_1224/\$c.$t; done; ls /h3/cache | grep -c monob_s5_'" 2>&1 | tail -1 | sed 's/^/  05 monob_s5_ left: /'
timeout 300 ssh $SSHO $H8 "cd ~/tp4mono/tp8s/b11 && docker run --rm --network none --name yyq_tp8s_mvh_$t -v \$PWD/h3:/h3 $IMG bash -c 'mkdir -p /h3/cache_failed_1224 && for c in monob_s5_bud monob_s5_hob monob_s5_hobF; do [ -e /h3/cache/\$c ] && mv /h3/cache/\$c /h3/cache_failed_1224/\$c.$t; done; ls /h3/cache | grep -c monob_s5_'" 2>&1 | tail -1 | sed 's/^/  08 monob_s5_ left: /'
bash push58.sh forge/tp8s2 forge/MONO-B/m1 forge/trees/MONO-B/monob_8436c1c15373 > s2_push_w3.out 2>&1; say "push hobw v2 + MONO-B M1 v2 rc=$?: $(tail -1 s2_push_w3.out | cut -c1-120)"
# (the T-H pre pushes too: started only AFTER our push58 ended - push58 uses one fixed remote tar path)
thp=""; if [ -s s2_thpre.go ]; then read -r fc ev < s2_thpre.go; mkdir -p th1
  eval "env $ev TH_PHASE=pre nohup setsid bash \"$fc\"" > th1/chain_th1_pre2.out 2>&1 < /dev/null & thp=$!; say "T-H pre (2) started pid $thp: $ev $fc"; mv s2_thpre.go s2_thpre.go.done; fi
for h in node-a0 node-a1; do bash s2_cbm.sh $h hob_bud hob_hob hob_hobF mbm1_m6 mbm1_m1 mbm1_trm6 mbm1_trm1 > s2_cbm_launch_w3_$h.out 2>&1; done
for i in $(seq 1 90); do a=$(cnt $H5 "yyq_tp8s_(hob|mbm1)"); b=$(cnt $H8 "yyq_tp8s_(hob|mbm1)"); [ "${a:-1}" = 0 ] && [ "${b:-1}" = 0 ] && break; sleep 10; done
for h in node-a0 node-a1; do bash s2_cbm.sh $h hobrel mbm1rel > /dev/null 2>&1; done; sleep 20
bash s2_cbmgate.sh hob_m5 hob_bud hob_hob hob_hobF hobrel mbm1_m6 mbm1_m1 mbm1_trm6 mbm1_trm1 mbm1rel > s2_cbmgate_w3.out 2>&1; grep -E "S2GATE|\[05\]" s2_cbmgate_w3.out | cut -c1-230
m1ok=1; for g in mbm1_m6 mbm1_m1 mbm1_trm6 mbm1_trm1 mbm1rel; do grep -qE "S2GATE $g PASS" s2_cbmgate_w3.out || m1ok=0; done
hobok=1; for g in hob_m5 hob_bud hob_hob; do grep -qE "S2GATE $g PASS 05==08" s2_cbmgate_w3.out || hobok=0; done
grep -qE "S2GATE hobrel PASS" s2_cbmgate_w3.out || hobok=0
if [ -n "$thp" ]; then for i in $(seq 1 180); do kill -0 $thp 2>/dev/null || break; sleep 10; done
  kill -0 $thp 2>/dev/null && { say "STOP: T-H pre (2) still running after 30 min"; exit 5; }
  say "T-H pre (2) ended: $(grep -E 'chain_th1 .*(STOP|PRE_OK|DONE|PASS)' th1/chain_th1_pre2.out | tail -2 | tr '\n' ' ' | cut -c1-220)"; fi
# 3. holds: T-H1 -> L1a (MONO-B: M1 v2 then HOB) -> L1b (MONO-C 0b) -> L1c (DRH) -> T-H2a -> L1d (R7) -> pending T-H
lhold() {  # lhold <plan> <tag> [twfetch]
  local p=$1 t=$2 r
  [ -s "$p" ] && grep -qv "^#" "$p" || { say "$t skipped: empty plan $p"; return 0; }
  quiet || { say "STOP: nodes not quiet for $t"; exit 3; }
  say "$t hold start (plan $p $(md5sum < $p | cut -c1-12))"; cp s2_hold.sh .s2h$t.tmp && mv .s2h$t.tmp .s2h${t}run.sh
  HT=$t PLAN=$p LANES="" FAB=0 TWFETCH="${3:-}" bash .s2h${t}run.sh > s2_$t.out 2>&1; r=$?
  say "$t rc=$r: $(tail -1 s2_$t.out)"; hang $r $t
}
thold s2_th1.go TH1 0
P=s2_L1a.plan; { [ $hobok = 1 ] && [ $m1ok = 1 ]; } || { grep -vE "^$([ $hobok = 0 ] && echo 'H_')$([ $hobok = 0 ] && [ $m1ok = 0 ] && echo '|')$([ $m1ok = 0 ] && echo 'B_')" s2_L1a.plan > s2_L1a_x.plan; P=s2_L1a_x.plan; say "L1a reduced (hob gate $hobok, M1 gate $m1ok)"; }
lhold $P L1a "MBM1T:trm6,trm1"
lhold s2_L1b.plan L1b
lhold s2_L1c.plan L1c
thold s2_th2.go TH2 0
lhold s2_L1d.plan L1d
[ -e s2_th1.go.done ] || thold s2_th1.go TH1 1200
[ -e s2_th2.go.done ] || thold s2_th2.go TH2 1200
say "S2_WIN3 DONE"
