#!/bin/bash
# stage_1g.sh [--dry-print]: lane TP8S 1-GPU kits on node-b0 GPU0 only (main 02:58Z: during the lane soak, no fabric traffic):
# FK12 lm_head 12-21 gate (lmh) then FK12 n2l1 ED2 loopback gates (n2l1), one xlock_a0 hold on ONE node / ONE GPU, image
# rocm/sgl-dev 12-21, /kt8s = b11/kf. S1 precheck before + after each step (lane / vPod V check included), FLAT gate on
# node-b0:0001, expect file b11_expect, parity of both kits on node-b0 vs the local bundle. Steps log their start / end.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='R6S_[A-Z_]+ .*FAIL|r6sim rc [1-9]|LOG_[A-Z_]+ .*FAIL|lmhog rc [1-9]|LMH_[A-Z0-9_]+ FAIL|MANIFEST MISMATCH|MANIFEST mismatch|_LOOPBACK.* FAIL|ED_SMOKE.* FAIL|_loop rc [1-9]|lmh_gate rc [1-9]|Traceback|Memory access fault|illegal instruction|HSA_STATUS_ERROR|HANG|refusing'
names=(lmh n2l1 r6s lmhog); touts=(300 600 300 300)
dirs=(FK12/lmh_gate_1221 FK12/n2l1_1221 FK12/r6sim1 FK12/lmhog1)
cmds=('echo "1G lmh start $(date -u +%T) gpu $HIP_VISIBLE_DEVICES"; bash /kt8s/FK12/lmh_gate_1221/run_lmh_gate.sh; r=$?; echo "1G lmh end $(date -u +%T) rc=$r"; exit $r'
      'echo "1G n2l1 start $(date -u +%T) gpu $HIP_VISIBLE_DEVICES"; bash /kt8s/FK12/n2l1_1221/run_n2l1.sh; r=$?; echo "1G n2l1 end $(date -u +%T) rc=$r"; exit $r'
      'echo "1G r6s start $(date -u +%T) gpu $HIP_VISIBLE_DEVICES"; bash /kt8s/FK12/r6sim1/r6sim/run_r6sim.sh; r=$?; echo "1G r6s end $(date -u +%T) rc=$r"; exit $r'
      'echo "1G lmhog start $(date -u +%T) gpu $HIP_VISIBLE_DEVICES"; bash /kt8s/FK12/lmhog1/lmhog/run_lmhog.sh; r=$?; echo "1G lmhog end $(date -u +%T) rc=$r"; exit $r')
G1_STEPS=${G1_STEPS:-lmh n2l1}
n2=(); t2=(); c2=(); PAR=(); for i in "${!names[@]}"; do case " $G1_STEPS " in *" ${names[$i]} "*) n2+=("${names[$i]}"); t2+=("${touts[$i]}"); c2+=("${cmds[$i]}"); PAR+=("tp4mono/tp8s/b11/kf/${dirs[$i]}/=$B/forge/${dirs[$i]}/");; esac; done
names=("${n2[@]}"); touts=("${t2[@]}"); cmds=("${c2[@]}")
fails=(); for c in "${cmds[@]}"; do fails+=("$(b64 "$FAIL")"); done
if [ "${1:-}" = --dry-print ]; then for i in "${!names[@]}"; do echo "== ${names[$i]} T=${touts[$i]}"; echo "   ${cmds[$i]}"; done; exit 0; fi
bash "$A/parity.sh" node-b0 "${PAR[@]}" "tp4mono/tp8s/b11/b11_expect=$D/b11_expect" || { echo "STAGE_1G EXIT rc=7 (parity)"; exit 7; }
args=(--node node-b0:0 --image "$IMG" ${G1_CUTOFF:+--env A0_CUTOFF_EPOCH=$G1_CUTOFF}
      --label "yyq tp8s 1-GPU FK12 gates (${G1_STEPS// /+}) node-b0 GPU0, no fabric traffic"
      --id tp8s_1g${G1_TAG:+_$G1_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 29870 --hold-cap 1500
      --names "$(IFS=,; echo "${names[*]}")" --timeouts "$(IFS=,; echo "${touts[*]}")" --failons "$(IFS=,; echo "${fails[*]}")"
      --bind '~/tp4mono/tp8s/b11/kf:/kt8s')
for c in "${cmds[@]}"; do args+=(--step "$c"); done
echo "[stage_1g $(date -u +%T)] xlock_a0 node-b0:0 steps: ${names[*]}"
XN1_FABRIC_INFO=${XN1_FABRIC_INFO:-1} XN1_PROC_ALLOW="" XN1_GATE="node-b0:0001" XN1_GATE_RELEASE=1 XN1_CACHE_EXPECT='~/tp4mono/tp8s/b11/b11_expect' \
  exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
