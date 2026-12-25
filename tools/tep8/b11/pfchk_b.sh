#!/bin/bash
# pfchk_b.sh NR [KEY=VAL...]: CPU-only run of the EXACT S5 session script's preflight (S5_PREFLIGHT_ONLY=1 exits right before
# the port check / server start) in the 12-15 image on this node: no GPU devices, --network none, the hold's binds, the hold's
# step CMD (B base s5ec) + the xlock step env for node NR. Main 04:4xZ lesson: a dry-run must execute the session's own preflight.
# Extra KEY=VAL args go after the base step vars (later wins: e.g. S5_MONO_ENV / S5_SGLENV / S5_KIT / S5_CACHE_TAG for train1).
set -u
NR=${1:?NR}; shift
IMG=${PF_IMG:-lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215}
R=$HOME/tp4mono/tp8s/b11
TS=$(date -u +%m%d_%H%M%S); ID=pfchk_B_${PF_TAG:-base}_$TS; CN=yyq_pfchk_n${NR}_$TS
STEP='[ ! -e /k ] || [ -L /k ] || { echo "S5 STOP: /k is a real path in this container"; exit 3; }; ln -sfn /kt8s /k && S5_TREE=s5trees/tep8_rel1_6a64099 S5_KIT=bst2081 S5_ENV=tep8_s5_b.env S5_STARTUP=tep8_s5_b_startup.env S5_MONO_ENV=tep8_s5_b_mono.env  S5_CACHE_TAG=srv8base_B S5_TP=8 S5_NNODES=2 S5_MTT=14647408 S5_KV_ASSERT=eq S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_SEED=cache/srv8base_tep8_bef2a79c6035_mn1  S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke,agentx S5_SIM=1 S5_AGX_DUR=600 S5_RUN_ONLY=0 S5_XCHK=0 S5_T_UP=2400 S5_N1_MAX=3900'
STEP="$STEP $* S5_PREFLIGHT_ONLY=1 timeout 600 bash /kt8s/work/s5/tep8_s5_session.sh"
echo "PFCHK $(hostname -s) NR=$NR id $ID ctr $CN img $(docker image inspect -f '{{.Id}}' "$IMG" 2>/dev/null | cut -c8-19)"
timeout 900 nice -n 10 docker run --rm --name "$CN" --init --ulimit core=0 --network none \
  -v "$R/kf:/kt8s" \
  -v /mnt/data/yyq_models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro \
  -v /mnt/data/yyq_models/Muse-Spark-Open-DFlash2:/models/Muse-Spark-Open-DFlash2:ro \
  -v "$HOME/tp4mono/tp8s/agx:/data/agentx1112" \
  -e XNODE_UNDER_LOCK=1 -e HIP_VISIBLE_DEVICES=0,1,2,3 -e XLOCK_NODE=$NR -e XLOCK_NNODES=2 -e XLOCK_WORLD=8 \
  -e XLOCK_ID=$ID -e XLOCK_STEP_NAME=s5ec -e MASTER_ADDR=${NODE_IP} -e MASTER_PORT=30050 \
  -w /tmp "$IMG" bash -c "$STEP"
rc=$?
echo "PFCHK END $(hostname -s) NR=$NR rc=$rc log $R/kf/logs/serve/${ID}_s5ec/session_n$NR.log"
exit $rc
