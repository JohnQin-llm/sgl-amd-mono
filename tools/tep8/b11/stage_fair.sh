#!/bin/bash
# stage_fair.sh [--dry-print]: FK12 fairness fix 1-GPU screen (fair_kit.tgz 3f57d924a482; branch yyq/tep8-serve-fair
# b13c132a46 overlay = 48 paths) on node-b1 GPU0 only (TP8K2/FK12 09:5xZ: run while the fabric is down; no peers, no RCCL,
# no inbox; main 09:4xZ: never node-b0 GPU3). One xlock_a0 hold on ONE node / ONE GPU, image = served 12-15 (2081) image,
# SGL_PY = /sgl-workspace/sglang/python (the kit's overlay goes first inside fair_check.py). /kt8s = b11/kf.
# 1-GPU farm rule (main 03:3xZ): XN1_FABRIC_INFO=1 (V/i/F-link/F-diff info); every GPU / kernel-log / CE check stays fatal.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='FAIR_BAD|FAIR_IMPORT_FAIL|FAIR_[A-Z_]+ .*FAIL|MANIFEST mismatch|fair: |Traceback|Memory access fault|illegal instruction|HSA_STATUS_ERROR|fair rc [1-9]'
CMD='echo "1G fair start $(date -u +%T) gpu $HIP_VISIBLE_DEVICES host $(hostname -s) image sglang $(git -C /sgl-workspace/sglang log -1 --format=%h 2>/dev/null)"; bash /kt8s/FK12/fair_kit/fair/run_fair.sh /sgl-workspace/sglang/python gpu; r=$?; echo "fair rc $r"; echo "1G fair end $(date -u +%T) rc=$r"; exit $r'
if [ "${1:-}" = --dry-print ]; then echo "== fair T=300"; echo "   $CMD"; exit 0; fi
bash "$A/parity.sh" node-b1 "tp4mono/tp8s/b11/kf/FK12/fair_kit/=$B/forge/FK12/fair_kit/" "tp4mono/tp8s/b11/b11_expect=$D/b11_expect" || { echo "STAGE_FAIR EXIT rc=7 (parity)"; exit 7; }
args=(--node node-b1:0 --image "$IMG"
      --label "yyq tp8s 1-GPU FK12 fairness screen node-b1 GPU0, no fabric traffic"
      --id tp8s_1g_FAIR --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 29870 --hold-cap 600
      --names fair --timeouts 300 --failons "$(b64 "$FAIL")"
      --bind '~/tp4mono/tp8s/b11/kf:/kt8s' --step "$CMD")
echo "[stage_fair $(date -u +%T)] xlock_a0 node-b1:0 step fair"
XN1_FABRIC_INFO=1 XN1_PROC_ALLOW="" XN1_CACHE_EXPECT='~/tp4mono/tp8s/b11/b11_expect' exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
