#!/bin/bash
# stage11x.sh (HARN 12-24 23:xZ for the pairB queue pair) = stage58x.sh (TP8S2 lean + B11_XFILE x-steps) with ONLY the pair lines
# changed back to node-b0 + node-b1: window 02:30-14:30Z (xlock_a0's pod rule: submit 02:30-14:05Z, no step past 14:25Z), deadlines /
# hold cap from today's 14:05Z (E11; cap ends 14:20Z), nodes node-b0:0-3 + node-b1:0-3, id tp8s_b11x_<TAG>, port 29860, exit lines
# "STAGE11X EXIT rc=N". Same image (335bbec778cb, present on both 11/12), same binds (~/tp4mono/tp8s/b11), same pre-go and failon.
# Lane drops (GPU3 UALink flap, 11/12): s2_hold11.sh gates lanes before the hold and feeds XL_STOPFILE from the soak11 sampler.
# stage58.sh [--dry-print] (Q3 fork for TP8S 12-24 15:1xZ) = stage_b11 v7 07c3f91ea175 ported to the node-a0 + node-a1 pair (user
# takeover 15:0xZ via TP8S; window 14:30-02:30Z; xlock_a0 submits 14:30-02:05Z only and refuses a step that could run past 02:20Z).
# Changes vs v7 (every step command unchanged): nodes node-a0:0-3 + node-a1:0-3 (xlock_a0 presets), parity + XN1_GATE on 05/08,
# ONE image lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 (id 335bbec778cb; main 15:09Z decision (c): any other IMG is refused),
# deadlines / hold cap from the coming 02:05Z (E05, right across midnight; cap ends 02:20Z), id tp8s_b58_<TAG>, exit lines
# "STAGE58 EXIT rc=N", PAR triggers for the TP8L np8 (hc48 / hc8) and FFD np8 (k2rt8) keys + their trees.
# v2 (TP8S 15:45Z, USER 15:4xZ via main "健康检查过于严格了，把没用的检查删了"): LEAN. No per-hold parity / b11_expect check (parity
# runs at push time only: push58.sh), no XN1_GATE FLAT gate, no XN1_CACHE_EXPECT; XN1_LEAN=1 (xlock_a0 1c6b5ea8c0df default).
# Kept (fatal): gpulock + the pre-go ZERO foreign GPU process / gfx / VRAM rule, xlock's precheck (new GPU-event kernel lines
# and UE), the image (IMG58 only), step timeouts + the HANG watchdog; failon per step as before.
# The text below is v7's (11/12 history kept for reference; hosts / image / window lines read 05/08 as above).
# stage_b11.sh [--dry-print]: lane TP8S np8 TEP8 holds on node-b0 + node-b1 (user ~00:25Z via main: "02:30Z 后在 node-b0/12 上跨机";
# window 02:30-14:30Z, xlock_a0 refuses outside 02:30-14:05 submit). One xlock_a0 hold, all 8 GPUs (node-b0:0-3 + node-b1:0-3),
# one container a node (sgl-dev 12-21 image + FlyDSL 0.5.0 from /k/pylib), binds = the S4 form on OUR private root
# ~/tp4mono/tp8s/b11 (relay11.sh): /w/t8 = b11/h3 (mono + work ro), /k = b11/kf DIRECT, /x = b11/xn1kit ro (probes).
# Step catalog (B11_STEPS picks, order kept as listed below):
#   resid  residency probe (main 01:5xZ): resid_probe on each GPU, the TEP8 layer's shape (256 WG x 512, 308 KiB LDS), 3 reps,
#          bounded 2 s polls; logs arrived/256, first-to-last and all-seen us. Also run at the head of every timed np8 step.
#   fab    1+1 fabric probe (main 02:31Z S0): fsmoke GPU1 <-> GPU1 pinned pp, 1000 rounds (XN1 S2a form, no accel pin)
#   s4wc   TEP8_PHASE=hit tep8_warmc.sh: run-only hit check of the 6 S4 v2 caches (CPU-compiled on THESE nodes before the hold
#          by cb11.sh) + XCHK onecache across the nodes (one cache)
#   v2chk  the 6 S4 cache digests == v2 (node-c / 05+08 = digest_all 9086fbea69137a4e); any difference stops the hold (main:
#          "if it differs, explain before timing")
#   tr8    TP8L traced row split (plan 18h: first measurement): tr8 cache run-only hit + XCHK, then /k/TP8L/tr8r.sh
#   s4pre / s4abs / s4fg / s4abf   tep8_s4.sh (clean nodes: p4 on both nodes, units on), resid at the head of each
#   c1p / d8   FDR np8 runner (/k/FDR/fdr8r.sh <phase>; FDR's SPEC / SPEC_D8 items, its own stop-at-first-failure)
#   lane   B11_LANE="<keys> <tree> <label> <runs...>" = one lr8.sh line (lane arms, A-A, base vs train1); lane2 = B11_LANE2 (2nd step)
#   (v6 09:3xZ) = v5 rebased onto stage_b11.sh 0568f9c8a811: keeps gap / FAILGAP, c8s1d and B11_FABG (FAB = fsmoke $FG $FG) from it
#   (v5 08:4xZ, Q3 multi-lane L4 hold) lane3..lane6 = B11_LANE3..B11_LANE6 (timeouts B11_LANE<n>_T, default 900), same refusal rule;
#   cp8    FDR np8 CP addendum (/k/FDR/fdr8r.sh cp: check8 / replay8 c1p_d8_cp, digest8 base == c1p_d8_cp, bench c1p_d8 vs c1p_d8_cp
#          ABBA; caches fdr_n8_{base,c1p_d8,c1p_d8_cp} kc-built on pod; trees /k/trees/FDR/tep8fdr_{19a33eb04038,a2e583312bd4})
#   B11_ORDER=steps (v5): the steps run in B11_STEPS order (default: catalog order); unknown names are refused
#   (v7 10:3xZ = v6 722c90ff06c5 + two steps; TP8S 10:23Z / main 10:2xZ)
#   fab2   BOTH 1+1 probes in one step, sequential: fsmoke 0 0 --label F00, then (only if it passed) fsmoke 3 3 --label F33; T=300
#   fdrtr  FDR np8 TR addendum: /k/FDR/fdr8r.sh tr (trace8 of c1p_d8_cp_tr, CP tree a2e583312bd4, fdr8_keys 0938dfd9f61a /
#          fdr8r ec35d5c4c96d), ~1-2 min, T=300; a trace: no timing claim
# Gates: pre-go (main 01:5xZ (1)): every GPU of both nodes shows ZERO foreign gfx activity and ZERO foreign processes (5 samples,
# 2 s apart, amd-smi), VRAM used <= 4 GiB, disk, the b11 kit present; else rc 8, nothing runs. S1 precheck before + after every
# step, 5-min ACA FLAT gate on all 8 GPU domains (XN1_GATE_RELEASE=1), expect file ~/tp4mono/tp8s/b11/b11_expect (every
# immutable kit file). Staged-file parity (main 01:4xZ) on both nodes vs the local bundle before submit, else rc 7.
# A deadline-guard fault (address-0 write) with no co-tenant: the hold stops (failon), np8 stops, report to main; MUSE_DEADLINE_S
# stays 5 (main 01:5xZ (3)). No retry, nothing killed (xlock's watchdog only reports HANG).
# stage58x.sh (TP8S2 12-24 18:0xZ) = stage58.sh v2 937d821d3546 + B11_XFILE extra steps (the catalog and every catalog
# step unchanged). B11_XFILE: one step a line '<name> <timeout s> <c8|gen> <command...>' ('#' lines skipped); names must not
# clash with the catalog (TP8S2 uses x..); B11_ORDER=steps + B11_STEPS pick them like catalog steps. failclass c8 = FAILC8 +
# DEADLINE_BAD, c8d = FAILC8D (v2), gen = FAIL + DEADLINE_BAD. Id tp8s_b58_<B11_TAG> as stage58 (same xlock coordinator, lean gates).
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG58=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; IMG=${IMG:-$IMG58}
[ "$IMG" = "$IMG58" ] || { echo "refusing: 11/12 x-holds run only $IMG58 (id 335bbec778cb), not $IMG"; echo "STAGE11X EXIT rc=5 (image) $(date -u +%T)"; exit 5; }
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='torn=[1-9]|MISMATCH|Segmentation|Aborted|core dumped|\] exit [1-9]|RESID_FAIL|RESID_BAD|RESID_SUMMARY .* ok=0|V2_DIFF|TR8 FAIL|FDR8 .* FAIL|LR FAIL|KEYS_REFUSED|RESULT .* FAIL|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|HANG|refusing|tpn_launch rc=[1-9]|CACHE CHANGED|DIGEST_MISMATCH|XCHK .* (SPLIT|NOPEER)|WARM_FAIL|XFER FAIL|unknown step|deadline_hit=[1-9]|peer_stop=[1-9]|fault_word=[1-9]|ranks_with_fault_text=[1-9]|SLOW_LAUNCH'
RES='for g in 0 1 2 3; do HIP_VISIBLE_DEVICES=$g timeout 60 /x/bin/resid_probe --reps 3 --limit-ms 2000 | sed "s/^/node$XLOCK_NODE /" || echo "RESID_BAD node$XLOCK_NODE gpu$g"; done'
B11_S4ENV=${B11_S4ENV-S4_NO_P4=1 S4_ORD=t8,t8,t8,t8}  # main 02:4xZ (user "注意只做tp8ep8，只做c1"): no TP4 arm on GPU; abs/abf = t8 A-A x4
S4="env TP8S_FP4_CHUNK=1 ${B11_S4ENV:+$B11_S4ENV }bash /w/t8/work/tep8_s4.sh"
V2='bad=0; for p in tep8g2_t8s:0c0f4134de900878 tep8g2_t8f:90ef623aeca9352f tep8g_p4s:2c71e1589715da6f tep8g_p4f:184a74a08238364a tep8g_k38:54e65cc454f0bf2a tep8g_k28:d9e6ba147af36e36; do c=${p%%:*}; w=${p#*:}; d=$(bash /k/tp8k/s4v2/cache_digest.sh /w/t8/cache/$c | awk "{print \$2}"); if [ "$d" = "$w" ]; then echo "V2CHK node$XLOCK_NODE $c SAME $d"; else echo "V2_DIFF node$XLOCK_NODE $c $d != v2 $w"; bad=1; fi; done; [ $bad = 0 ]'
TR8WC='RO=1 bash /k/tp8s/kc.sh /k/tp8s/trx_keys.sh tr8 && python3 /k/tp8k/s4/xchk.py $XLOCK_NODE $MASTER_ADDR $((MASTER_PORT + 12)) tr8cache "$(bash /k/tp8k/s4v2/cache_digest.sh /w/t8/cache/tp8l_tr8k3a | tr " " :)" 240'
FG=${B11_FABG:-1}  # (09:2xZ) B11_FABG = the GPU of the 1+1 pair on both nodes (0 = station 0001 after the 09:05Z LANEDROP)
FAB="XN1_LOGD=/w/t8/xrun/ranks bash /x/xn1_launch.sh fab fsmoke $FG $FG --label F$FG$FG "'--test pp --mem pinned --import seq --connect-s 120 --deadline-ms 200 --kernel-s 20 --rounds 1000'
FABP='--test pp --mem pinned --import seq --connect-s 120 --deadline-ms 200 --kernel-s 20 --rounds 1000'   # (v7) fab2 = F00 then F33
FAB2="XN1_LOGD=/w/t8/xrun/ranks bash /x/xn1_launch.sh fab fsmoke 0 0 --label F00 $FABP && XN1_LOGD=/w/t8/xrun/ranks bash /x/xn1_launch.sh fab fsmoke 3 3 --label F33 $FABP"
# m0 (TP8X M0 kit, main pod order item 3): 4+4 fob2 loaded round + role-split poll inflation, all 8 GPUs, <= 3 min; binary built on
#    pod (build_m0_pod.sh, BUILD_OK + G4 17 entry prefetches); own failon WITHOUT 'RESULT .* FAIL' (FAIL->F1 is a verdict, not a fault)
M0='XN1_LOGD=/w/t8/xrun/ranks bash /x/xn1_launch.sh m0 fob2 0,1,2,3 0,1,2,3 --tests xfo --xfo-sets allw,allwr,allwq2,allwq8 --bg auto --bg-kind async --bg-ms 30 --deadline-s 2'
FAILM0='torn=[1-9]|TIMEOUT|HANG|Segmentation|Aborted|core dumped|\] exit [1-9]|Traceback|illegal instruction|Memory access fault|page fault|HSA_STATUS_ERROR|refusi'
# c8s1..c8r4 (main 07:4xZ, user: 8-GPU microbenchmarks, not an E2E a lever): TP8K cyc8 np8 kit (arms.env 7cb88b5f6ab2), base vs
#    train1 one-cycle graph, README order (4 smokes, then ABBA runs); B image (IMG=lmsysorg 12-15) + the B tree copy with .rev
#    (/k/trees/TP8K/tep8_rel1_6a64099 == s5trees/tep8_rel1_6a64099 + .rev); caches cyc8_l_b6a64099 / fdr_n8_{base,c1p}_s5 kc-built
#    on pod in the 12-15 image (cb11 c8l / c8f). Own failon (the kit's stop words + faults).
C8="S5_TREE=/k/trees/TP8K/tep8_rel1_6a64099 bash /k/tp8k/cyc8/run_cyc8_np8.sh"
# gap (main 08:2xZ via TP8K2; TP8X kit 08:31Z): per-node dispatch-gap microbench, both nodes at once, npes 1 a GPU, no cross-node
#    traffic; rocprofv3 kernel-trace only; run-only from /w/t8/cache/tp8x_gap1_n1s (cb11 gap); tree = bundle rel1 copy (gapw_keys.sh)
GAP='bash /k/TP8X/gap/gap1.sh /k/tp8s/gapw_keys.sh gap prof; r=$?; bash /k/tp8s/ctlgap.sh /w/t8/logs/gap1/ctl_${XLOCK_ID:-manual}_$(hostname -s); c=$?; [ $r = 0 ] && [ $c = 0 ]'
#    + TP8S control graph (ctlgap.sh: 59 tiny add kernels a CUDA graph, 200 replays, same rocprofv3 kernel-trace) on the same 4 GPUs
FAILGAP='RESULT .* FAIL|KEYS_REFUSED|refusing|CACHE CHANGED|Traceback|Memory access fault|page fault|illegal instruction|HSA_STATUS_ERROR|core dumped|Segmentation|HANG'
FAILC8='RESULT .* FAIL|DIGEST_MISMATCH|EAGER_REPLAY_DIFF|CACHE CHANGED|RCCL_XNODE_(NET|OTHER|NONE)|KEYS_REFUSED|CYC8NP8 .* FAIL|Traceback|Memory access fault|page fault|illegal instruction|HSA_STATUS_ERROR|core dumped|Segmentation|HANG|refusi'
# (stage58x v2, TP8S2 18:5xZ) c8d = a timed arm run under c8step2.sh DROPOK=1: digest / guard-only failures make the arm
# INVALID and the hold goes on (main 18:37Z), so only faults / transport / cache / key / deadline-check words stop it
FAILC8D='EAGER_REPLAY_DIFF|CACHE CHANGED|RCCL_XNODE_(NET|OTHER|NONE)|KEYS_REFUSED|ARM_RUN_FAIL|DEADLINE_BAD|Traceback|Memory access fault|page fault|illegal instruction|HSA_STATUS_ERROR|core dumped|Segmentation|HANG|refusi'
names=(m0 gap resid fab fab2 s4wc v2chk tr8 s4pre s4abs s4fg s4abf c1p d8 cp8 fdrtr lane lane2 lane3 lane4 lane5 lane6 c8s1 c8s1d c8s2 c8s3 c8s4 c8r1 c8r2 c8r3 c8r4)
touts=(180 480 180 180 300 600 120 900 600 900 900 900 900 900 900 300 ${B11_LANE_T:-900} ${B11_LANE2_T:-900} ${B11_LANE3_T:-900} ${B11_LANE4_T:-900} ${B11_LANE5_T:-900} ${B11_LANE6_T:-900} 600 600 600 600 600 600 600 600 600)
cmds=("$M0" "$GAP" "$RES" "$FAB" "$FAB2" "TEP8_PHASE=hit bash /k/tp8k/s4/tep8_warmc.sh" "$V2" "$RES; $TR8WC && bash /k/TP8L/tr8r.sh"
      "$RES; $S4 pre" "$RES; $S4 abs" "$RES; $S4 fg" "$RES; $S4 abf"
      "$RES; bash /k/FDR/fdr8r.sh c1p" "$RES; bash /k/FDR/fdr8r.sh d8" "$RES; bash /k/FDR/fdr8r.sh cp" "$RES; bash /k/FDR/fdr8r.sh tr"
      "$RES; bash /k/tp8s/lr8.sh ${B11_LANE:-NO_LANE_GIVEN}" "$RES; bash /k/tp8s/lr8.sh ${B11_LANE2:-NO_LANE_GIVEN}"
      "$RES; bash /k/tp8s/lr8.sh ${B11_LANE3:-NO_LANE_GIVEN}" "$RES; bash /k/tp8s/lr8.sh ${B11_LANE4:-NO_LANE_GIVEN}"
      "$RES; bash /k/tp8s/lr8.sh ${B11_LANE5:-NO_LANE_GIVEN}" "$RES; bash /k/tp8s/lr8.sh ${B11_LANE6:-NO_LANE_GIVEN}"
      "$C8 smoke base l0 l61 lmh draft edges" "$C8 smoke base draft edges" "$C8 smoke base layers" "$C8 smoke base all" "$C8 smoke train1 all"
      "$C8 run base base_1" "$C8 run train1 train1_1 base_1 warn" "$C8 run train1 train1_2 train1_1" "$C8 run base base_2 base_1")
declare -A XFC=()
if [ -n "${B11_XFILE:-}" ]; then
  [ -s "$B11_XFILE" ] || { echo "refusing: B11_XFILE $B11_XFILE missing or empty"; echo "STAGE58 EXIT rc=5 (xfile) $(date -u +%T)"; exit 5; }
  while read -r xn xt xf xc; do
    case $xn in ''|'#'*) continue;; esac
    for e in "${names[@]}"; do [ "$e" = "$xn" ] && { echo "refusing: x step $xn clashes with a step name"; exit 5; }; done
    case $xn in *,*) echo "refusing: x step name $xn has a comma"; exit 5;; esac
    case $xt in [1-9][0-9]|[1-9][0-9][0-9]|[1-9][0-9][0-9][0-9]) ;; *) echo "refusing: x step $xn timeout '$xt'"; exit 5;; esac
    case $xf in c8|c8d|gen) ;; *) echo "refusing: x step $xn failclass '$xf' (c8 | c8d | gen)"; exit 5;; esac
    [ -n "$xc" ] || { echo "refusing: x step $xn has no command"; exit 5; }
    names+=("$xn"); touts+=("$xt"); cmds+=("$xc"); XFC[$xn]=$xf
  done < "$B11_XFILE"
fi
B11_STEPS=${B11_STEPS:-resid fab s4wc s4pre s4abs s4abf}  # main 02:1xZ baseline order; add v2chk only when the 12-21 digests == v2
n2=(); t2=(); c2=()
if [ "${B11_ORDER:-catalog}" = steps ]; then  # (v5) B11_STEPS order; every name must be in the catalog, none twice
  for w in $B11_STEPS; do f=""; for i in "${!names[@]}"; do [ "${names[$i]}" = "$w" ] && f=$i; done
    [ -n "$f" ] || { echo "refusing: unknown step $w"; exit 5; }
    case " ${n2[*]:-} " in *" $w "*) echo "refusing: step $w twice"; exit 5;; esac
    n2+=("${names[$f]}"); t2+=("${touts[$f]}"); c2+=("${cmds[$f]}"); done
else
  for i in "${!names[@]}"; do case " $B11_STEPS " in *" ${names[$i]} "*) n2+=("${names[$i]}"); t2+=("${touts[$i]}"); c2+=("${cmds[$i]}");; esac; done
fi
names=("${n2[@]}"); touts=("${t2[@]}"); cmds=("${c2[@]}")
[ ${#names[@]} -ge 1 ] || { echo "refusing: B11_STEPS selects nothing"; exit 5; }
case " $B11_STEPS " in *" lane "*) [ -n "${B11_LANE:-}" ] || { echo "refusing: lane step without B11_LANE"; exit 5; };; esac
case " $B11_STEPS " in *" lane2 "*) [ -n "${B11_LANE2:-}" ] || { echo "refusing: lane2 step without B11_LANE2"; exit 5; };; esac
for n in 3 4 5 6; do lv=B11_LANE$n
  case " $B11_STEPS " in *" lane$n "*) [ -n "${!lv:-}" ] || { echo "refusing: lane$n step without $lv"; exit 5; };; esac; done
ALL_LANES="${B11_LANE:-} | ${B11_LANE2:-} | ${B11_LANE3:-} | ${B11_LANE4:-} | ${B11_LANE5:-} | ${B11_LANE6:-}"
fails=(); for i in "${!cmds[@]}"; do xf=${XFC[${names[$i]}]:-}
  if [ "$xf" = c8 ]; then fails+=("$(b64 "$FAILC8|DEADLINE_BAD")"); continue; elif [ "$xf" = c8d ]; then fails+=("$(b64 "$FAILC8D")"); continue; elif [ "$xf" = gen ]; then fails+=("$(b64 "$FAIL|DEADLINE_BAD")"); continue; fi
  case ${names[$i]} in m0) fails+=("$(b64 "$FAILM0")");; gap) fails+=("$(b64 "$FAILGAP")");; c8*) fails+=("$(b64 "$FAILC8")");; *) fails+=("$(b64 "$FAIL")");; esac; done
m11=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) ))   # E05 = (11/12) today's 14:05Z (xlock_a0's pod submit close)
{ [ "${1:-}" = --dry-print ] || { [ $m11 -ge 150 ] && [ $m11 -lt 845 ]; }; } || { echo "refusing: node-b0/12 x-holds submit only 02:30Z-14:05Z; now $(date -u +%H:%MZ)"; echo "STAGE11X EXIT rc=6 (window) $(date -u +%T)"; exit 6; }
E05=$(date -u -d "$(date -u +%F) 14:05:00 UTC" +%s)
DL=""; for i in "${!names[@]}"; do DL="$DL ${names[$i]}=$((E05 - touts[$i] - 120))"; done
R='~/tp4mono/tp8s/b11'
BINDS=("$R/h3:/w/t8" "$R/h3/mono:/w/t8/mono:ro" "$R/h3/work:/w/t8/work:ro" "$R/kf:/k" "$R/xn1kit:/x:ro")
# pre-go (host side, once all 8 GPUs are held, before step 1): disk, kit, ZERO foreign GPU activity / processes (main 01:5xZ (1))
PG='fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9); fh=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9); [ "$fr" -ge 20 ] && [ "$fh" -ge 20 ] && [ -d ~/tp4mono/tp8s/b11/kf/pylib/flydsl ] && [ -x ~/tp4mono/tp8s/b11/kf/work/cgwrap_canon/bin/mlir-opt ] && [ -x ~/tp4mono/tp8s/b11/xn1kit/bin/resid_probe ] && [ -s ~/tp4mono/tp8s/b11/h3/mono/.rev ] && python3 -c "
import json,subprocess,sys,time
def j(a):
    o=subprocess.run([\"timeout\",\"40\",\"amd-smi\"]+a+[\"--json\"],capture_output=True,text=True).stdout
    d=json.loads(o); return d.get(\"gpu_data\",d) if isinstance(d,dict) else d
bad=[]; gfx={}; vr={}
for s in range(5):
    for g in j([\"metric\",\"-u\",\"-m\"]):
        u=g.get(\"usage\",{}).get(\"gfx_activity\",0); u=u.get(\"value\",0) if isinstance(u,dict) else u
        m=g.get(\"mem_usage\",{}).get(\"used_vram\",{}).get(\"value\",0)
        k=g.get(\"gpu\"); gfx[k]=max(gfx.get(k,0),float(u or 0)); vr[k]=max(vr.get(k,0),float(m or 0))
    time.sleep(2)
pr=[]
for g in j([\"process\"]):
    for p in (g.get(\"process_list\") or []):
        pi=p.get(\"process_info\",p) if isinstance(p,dict) else {}
        if isinstance(pi,dict) and pi.get(\"pid\"): pr.append((g.get(\"gpu\"),pi.get(\"pid\"),pi.get(\"name\")))
print(\"pre-go S0 gpus=%d max gfx%% %s max used MB %s foreign procs %s\"%(len(gfx),gfx,vr,pr))
ok=len(gfx)==4 and max(gfx.values())==0 and max(vr.values())<=4096 and not pr
print(\"pre-go S0 \"+(\"CLEAN\" if ok else \"NOT CLEAN\")); sys.exit(0 if ok else 1)"'
if [ "${1:-}" = --dry-print ]; then
  echo "== image $IMG steps: ${names[*]} deadlines (UTC):$(for x in $DL; do printf ' %s=%s' "${x%%=*}" "$(date -u -d @"${x#*=}" +%H:%M:%S)"; done)"
  printf '== bind %s\n' "${BINDS[@]}"; echo "== pre-go: $PG"
  for i in "${!names[@]}"; do echo "== ${names[$i]} T=${touts[$i]}"; echo "   ${cmds[$i]}"; done; echo "== failon: $FAIL"
  echo "== (lean: no per-hold parity / expect / FLAT gate; XN1_LEAN=1) parity paths at push time: $(case "$ALL_LANES" in *FK3*) printf 'FK3 ';; esac)$(case "$ALL_LANES" in *r1l4*|*spl4*) printf 'TP8X ';; esac)$(case "$ALL_LANES" in *:trace*) printf 'TP8L/kit_tr ';; esac)$(case " $B11_STEPS " in *" cp8 "*) printf 'FDR-trees ';; esac)$(case " $B11_STEPS " in *" fdrtr "*) printf 'FDR-CP-tree ';; esac)$(case "$ALL_LANES" in *TP8L/np8/*) printf 'TP8L-np8 ';; esac)$(case "$ALL_LANES" in *FFD/np8/*) printf 'FFD-np8 ';; esac)$(case " $B11_STEPS " in *" gap "*) printf 'gap ';; esac)$(case " $B11_STEPS " in *" c8"*) printf 'c8-tree ';; esac)"; exit 0
fi
cap=$(( E05 + 900 - $(date +%s) )); [ $cap -gt 900 ] || { echo "refusing: less than 15 min to 14:20Z"; echo "STAGE11X EXIT rc=6 (window) $(date -u +%T)"; exit 6; }
[ "${B11_CAP:-0}" -gt 0 ] 2>/dev/null && [ "$B11_CAP" -lt $cap ] && cap=$B11_CAP
# staged-file parity (main 01:4xZ): both nodes == each other == the local bundle for every kit dir the steps read
PAR=("tp4mono/tp8s/b11/kf/tp8s/=$B/forge/tp8s/" "tp4mono/tp8s/b11/kf/tp8k/=$B/forge/tp8k/" "tp4mono/tp8s/b11/h3/work/=$B/tp8s/h3/work/"
     "tp4mono/tp8s/b11/kf/FDR/=$B/forge/FDR/" "tp4mono/tp8s/b11/kf/TP8L/tr_keys.sh=$B/forge/TP8L/tr_keys.sh"
     "tp4mono/tp8s/b11/kf/TP8L/tr8r.sh=$B/forge/TP8L/tr8r.sh" "tp4mono/tp8s/b11/xn1kit/bin/=$B/tp8s/xn1kit/bin/" "tp4mono/tp8s/b11/xn1kit/xn1_launch.sh=$B/tp8s/xn1kit/xn1_launch.sh" "tp4mono/tp8s/b11/b11_expect=$D/b11_expect")
case " $B11_STEPS " in *" gap "*) PAR+=("tp4mono/tp8s/b11/kf/TP8X/gap/=$B/forge/TP8X/gap/" "tp4mono/tp8s/b11/kf/trees/TP8K/tep8_rel1_6a64099/=$B/forge/trees/TP8K/tep8_rel1_6a64099/");; esac
case " $B11_STEPS " in *" c8"*) PAR+=("tp4mono/tp8s/b11/kf/trees/TP8K/tep8_rel1_6a64099/=$B/forge/trees/TP8K/tep8_rel1_6a64099/");; esac
case "$ALL_LANES" in *FK3*) PAR+=("tp4mono/tp8s/b11/kf/FK3/=$B/forge/FK3/" "tp4mono/tp8s/b11/kf/trees/FK3/=$B/forge/trees/FK3/");; esac
case "$ALL_LANES" in *r1l4*|*spl4*) PAR+=("tp4mono/tp8s/b11/kf/TP8X/=$B/forge/TP8X/" "tp4mono/tp8s/b11/kf/trees/TP8X/=$B/forge/trees/TP8X/");; esac
case "$ALL_LANES" in *:trace*) PAR+=("tp4mono/tp8s/b11/kf/TP8L/kit_tr/=$B/forge/TP8L/kit_tr/");; esac
case "$ALL_LANES" in *TP8L/np8/*) PAR+=("tp4mono/tp8s/b11/kf/TP8L/np8/=$B/forge/TP8L/np8/" "tp4mono/tp8s/b11/kf/trees/TP8L/=$B/forge/trees/TP8L/");; esac   # (58) hc48 / hc8
case "$ALL_LANES" in *FFD/np8/*) PAR+=("tp4mono/tp8s/b11/kf/FFD/np8/=$B/forge/FFD/np8/" "tp4mono/tp8s/b11/kf/trees/FFD/=$B/forge/trees/FFD/");; esac   # (58) k2rt8
case " $B11_STEPS " in *" cp8 "*) PAR+=("tp4mono/tp8s/b11/kf/trees/FDR/tep8fdr_19a33eb04038/=$B/forge/trees/FDR/tep8fdr_19a33eb04038/" "tp4mono/tp8s/b11/kf/trees/FDR/tep8fdr_a2e583312bd4/=$B/forge/trees/FDR/tep8fdr_a2e583312bd4/");; esac
case " $B11_STEPS " in *" fdrtr "*) PAR+=("tp4mono/tp8s/b11/kf/trees/FDR/tep8fdr_a2e583312bd4/=$B/forge/trees/FDR/tep8fdr_a2e583312bd4/");; esac
echo "[stage11x $(date -u +%T)] lean: no per-hold parity (push58 checks parity at push time; PAR list = ${#PAR[@]} paths, info only)"
args=(--node node-b0:0-3 --node node-b1:0-3 --image "$IMG" ${B11_CUTOFF:+--env A0_CUTOFF_EPOCH=$B11_CUTOFF}
      --label "yyq tp8s np8 TEP8 layer harness node-b0+node-b1 (mb8 / lane arms / cyc8${B11_TAG:+, $B11_TAG}), gated, <=25 min a step"
      --id tp8s_b11x${B11_TAG:+_$B11_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 29860 --hold-cap "$cap"
      --names "$(IFS=,; echo "${names[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --pre-go "$(b64 "$PG")")
for b in "${BINDS[@]}"; do args+=(--bind "$b"); done
for c in "${cmds[@]}"; do args+=(--step "$c"); done
[ "${B11_PREONLY:-0}" = 1 ] && args+=(--precheck-only)
echo "[stage11x $(date -u +%T)] xlock_a0 ${#cmds[@]} steps: ${names[*]} hold-cap ${cap}s"
unset XN1_GATE XN1_GATE_RELEASE XN1_CACHE_EXPECT XN1_FABRIC_INFO XN1_CEQ_WARN
XN1_LEAN=1 XN1_PROC_ALLOW="" XN1_STEP_DEADLINES="${DL# }" exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
