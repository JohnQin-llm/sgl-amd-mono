#!/bin/bash
# mkmanifest_b.sh <hold id> <local hold log> [arm=base|train1]: RUN_MANIFEST_<hold>.md for the B stack (the user's code), temp+mv,
# in kit/b11/ and on node-b0 next to the hold logs. The launch CMD is launch_tep8.sh's own DRY_RUN output (run locally on the
# parity-checked bundle copy with the session's exact env; the node log's "start (B launch, DRY_RUN CMD)" line is the executed one).
set -u
HID=$1; HLOG=$2; ARM=${3:-base}
D=$(cd "$(dirname "$0")" && pwd); F=$D/bundle/x/forge; W=$F/work/s5; TID=tep8_rel1_6a64099; T=$F/s5trees/$TID; L=$T/scripts/muse_spark_tp4
BS=${WS}/tp4mono/campaign/lanes/TP8K/bstack
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
m5() { md5sum "$1" | cut -c1-12; }
PFG=$(grep -oE 'S5_PFGRAPH=[01]' "$HLOG" | tail -1); PFG=${PFG#*=}; PFG=${PFG:-1}
XA="--max-total-tokens 14647408 --port 30300"; [ "$PFG" = 0 ] && XA="$XA --cuda-graph-backend-prefill disabled"
DRY=$(cd /tmp && env -i PATH=/usr/bin:/bin MODEL=/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4 DRAFT=/models/Muse-Spark-Open-DFlash2 \
  MONO_SRC=/k/s5trees/$TID NODE_RANK=0 NNODES=2 DIST_INIT=${NODE_IP}:30050 PORT=30300 SIM=1 "EXTRA_ARGS=$XA" DRY_RUN=1 \
  HIP_VISIBLE_DEVICES=0,1,2,3 bash $L/launch_tep8.sh c1 2>&1)
PAR=$(grep -E 'PARITY' "$HLOG" | tail -1)
OUT=$D/RUN_MANIFEST_$HID.md; TMP=$D/.RUN_MANIFEST_$HID.md.new
{
echo "# RUN_MANIFEST $HID (B stack = the user's code; TEP8 = TP8/EP8 over node-b0 + node-b1, 4 GPUs each; c=1; arm $ARM)"
echo
echo "Written $(date -u +%FT%TZ) by TP8S mkmanifest_b.sh from TP8K KIT.txt $(m5 $BS/KIT.txt). Label: **$(case $ARM in base) echo 'B stack (official base)';; train1) echo 'B stack train1';; t1nolmh) echo 'B stack train1-nolmh (lm_head gate failed fallback)';; *) echo "B stack $ARM";; esac)**, prefill graph $([ "$PFG" = 1 ] && echo 'ON as served' || echo 'off (fallback)'), HOIST as served."
echo
echo "| field | value |"
echo "|---|---|"
echo "| image | lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 (335bbec778cb; sglang afeee9ccff, aiter 0.1.30.dev254+g58b435276, torch 2.12.0+rocm10.1.0, native flydsl 0.5.0); same ID on both nodes (node-b1 pulled 04:2xZ) |"
if [ "$ARM" = base ] || [ "${MF_KIT:-}" = bst2081 ]; then
echo "| sglang | image afeee9ccff + sglang-amd yyq/tep8-serve = mi455x/tp4-serving 2081e76766 (zero TEP8 commits): 47 files copied over /sgl-workspace/sglang/python/sglang (kit bst2081, from sgl_tep8serve_2081e76766.tgz $(m5 $BS/sgl_tep8serve_2081e76766.tgz); per-file md5 == sgl_overlay_files.md5 $(m5 $BS/sgl_overlay_files.md5), 47/47) |"
else
echo "| sglang | image afeee9ccff + sglang-amd yyq/tep8-serve 366d67ef37 (= 2081e76766 + FK12 lm_head NCFG/ARGMAX_SUB port, both default off): 47 files over /sgl-workspace/sglang/python/sglang (kit bst366d, from t1/sgl_tep8serve_366d67ef37.tgz $(m5 $BS/t1/sgl_tep8serve_366d67ef37.tgz); per-file md5 == t1/sgl_overlay_files_t1.md5 $(m5 $BS/t1/sgl_overlay_files_t1.md5), 47/47; 46/47 == base, only kernels/ops/gemm/lmhead_splitk_fp32.py differs: 7bc8fd5e3974 -> 208ec31ac88a) |"
fi
echo "| plugin tree | sgl-amd-mono yyq/tep8-rel1 6a64099 (mono_tep8rel1_6a64099.tgz $(m5 $BS/mono_tep8rel1_6a64099.tgz)) at /k/s5trees/$TID; rel1 93a5837 is an ancestor; code == 9f2357b == mn1 tree (diff -rq: only muse_spark/README.md extra) |"
echo "| packaging-only deviation | plugin dist-info $T/sgl_amd_mono-0.1.0.dev0.dist-info (METADATA $(m5 $T/sgl_amd_mono-0.1.0.dev0.dist-info/METADATA), entry_points.txt $(m5 $T/sgl_amd_mono-0.1.0.dev0.dist-info/entry_points.txt), top_level.txt $(m5 $T/sgl_amd_mono-0.1.0.dev0.dist-info/top_level.txt)) copied from the A tree tep8_bef2a79c6035_mn1 (byte-identical); == rel1 pyproject.toml [project.entry-points.\"sglang.srt.plugins\"] sgl_amd_mono = sgl_amd_mono:register_specs, version 0.1.0.dev0. The user's TP4 checkout gets it from pip install -e; the git tgz drops it; 2081 load_plugins() finds the spec only through this entry point. No code change. |"
echo "| preflight | exact session preflight (S5_PREFLIGHT_ONLY=1, pfchk_b.sh) on CPU in the 12-15 container, no devices, --network none, both nodes: ${MF_PFCHK:-PASS (pfchk_B_base_1224_045151 n0 / _045152 n1; plugins ['sgl_amd_mono:register_specs'])} |"
echo "| launch | scripts/muse_spark_tp4/launch_tep8.sh $(m5 $L/launch_tep8.sh) c1 (sources env/mono_tep8.env $(m5 $L/env/mono_tep8.env) + env/sglang.env $(m5 $L/env/sglang.env), set -a) |"
echo "| session additions | EXTRA_ARGS \"$XA\"; env SGLANG_RECORD_STEP_TIME=1 (STEPTIME), PYTHONPATH /k/pylib (FlyDSL 0.5.0) behind MONO_SRC, FLYDSL_RUNTIME_CACHE_DIR, Triton/Inductor cache dirs (tep8_s5_b_startup.env $(m5 $W/tep8_s5_b_startup.env)); session env files tep8_s5_b.env $(m5 $W/tep8_s5_b.env) + tep8_s5_b_mono.env $(m5 $W/tep8_s5_b_mono.env) carry NO knobs |"
T1E=${MF_T1ENV:-bstack_t1_lmh.env}
echo "| train1 env | $([ "$ARM" != base ] && echo "S5_SGLENV $T1E $(m5 $W/$T1E): $(grep -E '^SGLANG_' $W/$T1E | tr '\n' ' ')(set -a after the session env; launch_tep8.sh's env/mono_tep8.env + env/sglang.env set none of these); $([ "$ARM" = train1 ] && echo 'gate lmh_gate_2081.tgz 251f075a3b4e (step lmhb at the hold head)' || echo 'arm t1nolmh = train1-nolmh: lmhb FAILED, so base overlay bst2081 + bstack_t1.env (TP8K2 pre-declared fallback; lm_head goes to Train-2)'); knob reach t1chk.py $(m5 $W/t1chk.py) T1CHK PASS on both nodes in the exact session preflight; FlyDSL cache own dir seeded from srv8base_B (served-object check objchk.py $(m5 $W/objchk.py): ddraft s8 must be c1p 5281c39f1de3, every arm-only object != base)" || echo 'n/a (base)') |"
NSESS=$(timeout 40 ssh $SSHO ${NODE_B0_SSH} "md5sum < ~/tp4mono/tp8s/b11/kf/work/s5/tep8_s5_session.sh" 2>/dev/null | cut -c1-12)
echo "| session script | tep8_s5_session.sh ${MF_SESS:-${NSESS:-?}} as executed (node copy; local bundle $(m5 $W/tep8_s5_session.sh)); S5_LAUNCH hook, kvchk.py final-pool KV check $(m5 $W/kvchk.py) |"
echo "| FlyDSL cache | /k/cache/srv8${ARM}_B_$TID $([ "$ARM" = base ] && echo '(seeded once from srv8base_tep8_bef2a79c6035_mn1 when empty; FlyDSL keys on config + traced IR, misses compile)' || echo '(seeded once from srv8base_B_tep8_rel1_6a64099 after the base run)') |"
AGX=$(grep -oE "S5_AGX_DUR=[0-9]+" "$HLOG" | tail -1); AGX=${AGX#*=}; AGX=${AGX:-600}
echo "| test | AgentX c=1 **${AGX} s window** $([ "$AGX" -ge 900 ] && echo '(= the official TP4 launch page protocol: 900 s, no --unsafe-override)' || echo '(600 s window, --unsafe-override; the official page protocol is 900 s)') (aiperf, agentx scenario), SIM 4.05 match-expected real-draft-token, STEPTIME |"
echo "| parity | $PAR + full b11_expect sha256 on both nodes (expchk11) before the hold |"
[ -n "${MF_NOTE:-}" ] && echo "| note | $MF_NOTE |"
echo
echo "## Launch CMD (launch_tep8.sh DRY_RUN, node 0; node 1: NODE_RANK=1)"
echo '```'
echo "$DRY" | tail -1
echo '```'
echo
echo "## Server env from launch_tep8.sh DRY_RUN (SGLANG/HSA/HIP)"
echo '```'
echo "$DRY" | sed '$d' | grep -E '^(SGLANG|HSA_|HIP_VIS|AITER)' | sort
echo '```'
} > "$TMP" && mv "$TMP" "$OUT"
timeout 40 ssh $SSHO ${NODE_B0_SSH} "d=~/tp4mono/xn1/run_$HID; [ -d \$d ] && cat > \$d/.RUN_MANIFEST.new && mv \$d/.RUN_MANIFEST.new \$d/RUN_MANIFEST_$HID.md && echo node copy ok" < "$OUT"
echo "$OUT"
