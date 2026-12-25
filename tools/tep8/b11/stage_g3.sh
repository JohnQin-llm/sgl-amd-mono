#!/bin/bash
# stage_g3.sh [--dry-print]: lane TP8S targeted fabric probe after the 02:54:25 GPU3 lane drop (main 02:58Z (2)): sustained
# 1+1 pinned pp ping-pong on GPU3 <-> GPU3 only (node-b0 0004 accel 43 <-> node-b1 0004 accel 47, --expect-accel pinned),
# G3_RUNS fsmoke runs x G3_ROUNDS rounds (fixed count on both nodes; each run = import + 100k rounds + teardown) ~= 2 min. One xlock_a0 hold on all 4 GPUs
# of both nodes (GPUs 0-2 idle), image 12-21, xn1kit at /x. S1 precheck (lane V + F-diff + ACA) before and after; the host-side
# lane sampler (soak11.sh, 5 s) runs during and 60 s after. Any FAIL / torn / HANG -> stop, nothing killed.
set -u
D=$(cd "$(dirname "$0")" && pwd); A=$D/../a0; B=$D/bundle/x
IMG=rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221
RUNS=${G3_RUNS:-40}; ROUNDS=${G3_ROUNDS:-100000}   # fsmoke caps rounds at 100000 (~0.5 s traffic + ~2 s setup a run) -> 40 runs ~= 2 min
b64() { printf '%s' "$1" | base64 -w0; }
FAIL='FAIL|HANG|refusing|MISMATCH|torn=[1-9]|Memory access fault|illegal instruction|Segmentation|Aborted|core dumped|\] exit [1-9]'
PAIRS=${G3_PAIRS:-"3:43,47 1:41,45"}   # main 03:3xZ retry: 2 pairs (GPU3<->GPU3, GPU1<->GPU1), G3_RUNS runs each
CMD="k=0; for pr in $PAIRS; do g=\${pr%%:*}; ea=\${pr#*:}; for i in \$(seq $RUNS); do k=\$((k + 1)); echo \"G3PP pair \$g run \$i start \$(date -u +%T)\"; MASTER_PORT=\$((MASTER_PORT + k)) bash /x/xn1_launch.sh g3pp\$k fsmoke \$g \$g --label G3PP\$k --test pp --mem pinned --import seq --expect-accel \$ea --connect-s 120 --deadline-ms 200 --kernel-s 20 --rounds $ROUNDS || exit 1; echo \"G3PP pair \$g run \$i end \$(date -u +%T)\"; done; done"
if [ "${1:-}" = --dry-print ]; then echo "== g3pp"; echo "   $CMD"; exit 0; fi
bash "$D/expchk11.sh" || { echo "STAGE_G3 EXIT rc=7 (expect)"; exit 7; }
bash "$A/parity.sh" node-b0,node-b1 "tp4mono/tp8s/b11/xn1kit/bin/=$B/tp8s/xn1kit/bin/" "tp4mono/tp8s/b11/xn1kit/xn1_launch.sh=$B/tp8s/xn1kit/xn1_launch.sh" \
  "tp4mono/tp8s/b11/b11_expect=$D/b11_expect" || { echo "STAGE_G3 EXIT rc=7 (parity)"; exit 7; }
args=(--node node-b0:0-3 --node node-b1:0-3 --image "$IMG" ${G3_CUTOFF:+--env A0_CUTOFF_EPOCH=$G3_CUTOFF}
      --label "yyq tp8s fabric probe GPU3<->GPU3 1+1 pp sustained ~2 min (lane drop follow-up), node-b0+node-b1"
      --id tp8s_g3pp${G3_TAG:+_$G3_TAG} --go-wait 300 --acquire-wait "${ACQ:-10m}" --abort-grace 60 --port 29890 --hold-cap 1200
      --names g3pp --timeouts 400 --failons "$(b64 "$FAIL")" --bind '~/tp4mono/tp8s/b11/xn1kit:/x:ro' --step "$CMD")
echo "[stage_g3 $(date -u +%T)] xlock_a0 node-b0+node-b1 GPU3<->GPU3 pp $RUNS x $ROUNDS rounds"
XN1_PROC_ALLOW="" XN1_GATE="node-b0:0001 node-b0:0002 node-b0:0003 node-b0:0004 node-b1:0001 node-b1:0002 node-b1:0003 node-b1:0004" XN1_GATE_RELEASE=1 \
  XN1_CACHE_EXPECT='~/tp4mono/tp8s/b11/b11_expect' exec bash "$A/xl/xlock_a0.sh" "${args[@]}"
