#!/bin/bash
# pfchk_b58.sh NR [KEY=VAL...]: pfchk_b.sh for node-a0/08 (TP8S E0, 15:2xZ): CPU-only run of the EXACT session's preflight
# (S5_PREFLIGHT_ONLY=1 exits before the port check / server start) in the 12-15 image on this node: no GPU devices,
# --network none, the hold's binds (only those present: no -v of a missing host path; no agx bind), the B base step vars +
# args (later wins) + the xlock step env for node NR. MASTER_ADDR is a placeholder (no network). Lives in ~/tp4mono/tp8s/.
set -u
NR=${1:?NR}; shift
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
R=$HOME/tp4mono/tp8s/b11
[ "$(docker images --no-trunc -q "$IMG" | head -1 | cut -c8-19)" = 335bbec778cb ] || { echo "PFCHK refusing: image 335bbec778cb missing on $(hostname -s)"; exit 3; }
for p in "$R/kf" $HOME/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4 $HOME/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2; do
  [ -d "$p" ] || { echo "PFCHK refusing: bind source $p missing on $(hostname -s)"; exit 3; }; done
TS=$(date -u +%m%d_%H%M%S); ID=pfchk_B_${PF_TAG:-base}_$TS; CN=yyq_pfchk_n${NR}_${PF_TAG:-base}_$TS
STEP='[ ! -e /k ] || [ -L /k ] || { echo "S5 STOP: /k is a real path in this container"; exit 3; }; ln -sfn /kt8s /k && S5_TREE=s5trees/tep8_rel1_6a64099 S5_KIT=bst2081 S5_ENV=tep8_s5_b.env S5_STARTUP=tep8_s5_b_startup.env S5_MONO_ENV=tep8_s5_b_mono.env  S5_CACHE_TAG=srv8base_B S5_TP=8 S5_NNODES=2 S5_MTT=14647408 S5_KV_ASSERT=eq S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=1 S5_CGBS=1 S5_CGREF_STEP=none S5_PHASES=smoke S5_SIM=1 S5_RUN_ONLY=0 S5_XCHK=0 S5_T_UP=2400 S5_N1_MAX=3900'
STEP="$STEP $* S5_XCHK=0 S5_PREFLIGHT_ONLY=1 timeout 600 bash /kt8s/work/s5/tep8_s5_session.sh"
echo "PFCHK $(hostname -s) NR=$NR id $ID ctr $CN img $(docker image inspect -f '{{.Id}}' "$IMG" 2>/dev/null | cut -c8-19)"
timeout 900 nice -n 10 docker run --rm --name "$CN" --init --ulimit core=0 --network none \
  -v "$R/kf:/kt8s" \
  -v $HOME/tp4mono/tp8s/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro \
  -v $HOME/tp4mono/tp8s/models/Muse-Spark-Open-DFlash2:/models/Muse-Spark-Open-DFlash2:ro \
  -e XNODE_UNDER_LOCK=1 -e HIP_VISIBLE_DEVICES=0,1,2,3 -e XLOCK_NODE=$NR -e XLOCK_NNODES=2 -e XLOCK_WORLD=8 \
  -e XLOCK_ID=$ID -e XLOCK_STEP_NAME=${PF_STEP:-e0} -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=30050 \
  -w /tmp "$IMG" bash -c "$STEP"
rc=$?
echo "PFCHK END $(hostname -s) NR=$NR rc=$rc log $R/kf/logs/serve/${ID}_${PF_STEP:-e0}/session_n$NR.log"
exit $rc
