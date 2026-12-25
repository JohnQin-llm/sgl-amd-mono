#!/bin/bash
# s3chk58.sh (TP8S 16:0xZ): FK12 E-S2 v3 CPU pre-check on node-a0 + node-a1 in the no-device 12-15 container (cpuc.sh, --rm,
# HIP_VISIBLE_DEVICES=-1, --network none): kit lanes/FK12/kit/s1s3_kit.tgz cf85d12bbe2e -> ~/tp4mono/tp8s/wcl/s3chk_<hs>/, (kit v2 cf85d12bbe2e 16:03Z = f99e5448 + S3_ISA_MD5 only; overlay/env unchanged, diffed by TP8S)
# then run_s3.sh /sgl-workspace/sglang/python cpu. Pass (TP8K2 16:06Z): "S3_OK []" + S3_HIPCC VGPR 86 / SGPR 68 / 0 spill / 0 scratch / LDS 8844. v3 16:08Z: no-device rocminfo has no gfx arch -> GPU_ARCHS/SGLANG_AMD_MONO_ARCH/FLYDSL_GPU_ARCH/PYTORCH_ROCM_ARCH=gfx1250 (as the ED2 check); waits for E0 to end.
set -u; D=$(cd "$(dirname "$0")" && pwd); cd "$D"
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
KIT=${WS}/tp4mono/campaign/lanes/FK12/kit/s1s3_kit.tgz
say() { echo "[s3chk58 $(date -u +%T)] $*"; }
[ "$(md5sum < $KIT | cut -c1-12)" = cf85d12bbe2e ] || { say "STOP: kit md5"; exit 3; }
for i in $(seq 1 720); do pgrep -f "\.e0run\.sh|xlock_a0.sh" > /dev/null || break; sleep 20; done; pgrep -f "\.e0run\.sh|xlock_a0.sh" > /dev/null && { say "STOP: E0 / an xlock coordinator still runs after 4 h"; exit 3; }; say "E0 and xlock gone: running the CPU check (main 16:0xZ: after E0)"
RUN='#!/bin/bash
cd /tmp && tar -xzf /wcl/s1s3_kit.tgz && cd /tmp/s1s3 && echo "kit MANIFEST $(md5sum < MANIFEST.md5 | cut -c1-12) env $(md5sum < bstack_t1_lmh_s1_s3.env | cut -c1-12)" &&
echo "hipcc: $(command -v hipcc) $(readlink -f $(command -v hipcc))" && export GPU_ARCHS=gfx1250 SGLANG_AMD_MONO_ARCH=gfx1250 FLYDSL_GPU_ARCH=gfx1250 PYTORCH_ROCM_ARCH=gfx1250; HIP_VISIBLE_DEVICES=-1 bash run_s3.sh /sgl-workspace/sglang/python cpu'
for h in 05 08; do HH=${SSH_USER}@node-pod-$h
  ( timeout 60 ssh $SSHO $HH "mkdir -p ~/tp4mono/tp8s/wcl/s3chk_$h" && timeout 120 scp $SSHO -q $KIT "$HH:tp4mono/tp8s/wcl/s3chk_$h/s1s3_kit.tgz" &&
    echo "$RUN" | timeout 60 ssh $SSHO $HH "cat > ~/tp4mono/tp8s/wcl/s3chk_$h/s3run.sh" &&
    timeout 60 ssh $SSHO $HH "cd ~/tp4mono/tp8s/b11 && [ \"\$(docker images --no-trunc -q lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 | head -1 | cut -c8-19)\" = 335bbec778cb ] && KF=\$HOME/tp4mono/tp8s/b11/kf H3=\$PWD/h3 nohup bash cpuc.sh s3chk_$h bash /wcl/s3run.sh > /dev/null 2>&1 & sleep 3; docker ps --format '{{.Names}} {{.Status}}' | grep s3chk" ) 2>&1 | sed "s/^/[$h] /"
done
for i in $(seq 1 80); do sleep 15; n=0; for h in 05 08; do timeout 60 ssh $SSHO ${SSH_USER}@node-pod-$h "tail -1 ~/tp4mono/tp8s/wcl/s3chk_$h/s3chk_$h.out 2>/dev/null" | grep -q "^RC=" && n=$((n+1)); done; [ $n = 2 ] && break; done
for h in 05 08; do timeout 60 ssh $SSHO ${SSH_USER}@node-pod-$h "cat ~/tp4mono/tp8s/wcl/s3chk_$h/s3chk_$h.out" > s3chk_$h.out 2>&1
  ok=1; grep -q "S3_OK \[\]" s3chk_$h.out || ok=0; grep -q "^RC=0" s3chk_$h.out || ok=0
  res=$(grep -E "S3_HIPCC|S3_ISA_MD5" s3chk_$h.out | head -3 | tr '\n' ' ' | cut -c1-300)
  say "S3CHK pod-$h $([ $ok = 1 ] && echo PASS || echo FAIL) | $(grep -E '^hipcc:' s3chk_$h.out | head -1) | $res | $(tail -1 s3chk_$h.out)"; done
say "S3CHK DONE"
