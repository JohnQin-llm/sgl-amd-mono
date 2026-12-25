#!/bin/bash
# stage_s1k.sh [--dry-print]: FK12 E-S1 sparse verify 1-GPU screen (s1_kit.tgz d88015e3dee5; branch yyq/tep8-serve-fair-s1 3a662b5fdc, 49 paths), cloned from stage_fair.sh (fair_kit 3f57d924a482; branch yyq/tep8-serve-fair
# b13c132a46 overlay = 48 paths) on node-b1 GPU0 only (TP8K2/FK12 09:5xZ: run while the fabric is down; no peers, no RCCL,
# no inbox; main 09:4xZ: never node-b0 GPU3). One xlock_a0 hold on ONE node / ONE GPU, image = served 12-15 (2081) image,
# SGL_PY = /sgl-workspace/sglang/python (the kit's overlay goes first inside fair_check.py). /kt8s = b11/kf.
# 1-GPU farm rule (main 03:3xZ): XN1_FABRIC_INFO=1 (V/i/F-link/F-diff info); every GPU / kernel-log / CE check stays fatal.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='S1_BAD|S1_IMPORT_FAIL|S1_[A-Z_]+ .*FAIL|MANIFEST mismatch|s1: |Traceback|Memory access fault|illegal instruction|HSA_STATUS_ERROR|s1 rc [1-9]'
CMD='echo "1G s1 start $(date -u +%T) gpu $HIP_VISIBLE_DEVICES host $(hostname -s) image sglang $(git -C /sgl-workspace/sglang log -1 --format=%h 2>/dev/null)"; bash /kt8s/FK12/s1_kit/s1/run_s1.sh /sgl-workspace/sglang/python gpu; r=$?; echo "s1 rc $r"; echo "1G s1 end $(date -u +%T) rc=$r"; exit $r'
if [ "${1:-}" = --dry-print ]; then echo "== s1 T=420"; echo "   $CMD"; exit 0; fi
bash "$A/parity.sh" node-b1 "tp4mono/tp8s/b11/kf/FK12/s1_kit/=$B/forge/FK12/s1_kit/" "tp4mono/tp8s/b11/b11_expect=$D/b11_expect" || { echo "STAGE_FAIR EXIT rc=7 (parity)"; exit 7; }
args=(--node node-b1:0 --image "$IMG"
      --label "yyq tp8s 1-GPU FK12 E-S1 screen node-b1 GPU0, no fabric traffic"
      --id tp8s_1g_S1 --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 29870 --hold-cap 600
      --names s1 --timeouts 420 --failons "$(b64 "$FAIL")"
      --bind '~/tp4mono/tp8s/b11/kf:/kt8s' --step "$CMD")
echo "[stage_fair $(date -u +%T)] xlock_a0 node-b1:0 step s1"
XN1_FABRIC_INFO=1 XN1_PROC_ALLOW="" XN1_CACHE_EXPECT='~/tp4mono/tp8s/b11/b11_expect' exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
