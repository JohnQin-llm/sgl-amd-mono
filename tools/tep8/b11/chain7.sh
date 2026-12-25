#!/bin/bash
# chain7.sh (main 05:09Z relaunch after the KV-assert false positive of _045229; = chain5 + wait for node-b1 free + manifest):
# chain5.sh (main 04:4xZ): B-stack base S5 on node-b0 + node-b1 = the user's code: image lmsysorg/sglang-rocm:...-20261215
# (335bbec778cb) + sglang-amd tp4-serving 2081e76766 overlay (kit bst2081, 47 files) + sgl-amd-mono yyq/tep8-rel1 6a64099
# (s5trees/tep8_rel1_6a64099) started by its scripts/muse_spark_tp4/launch_tep8.sh c1 (env/mono_tep8.env + env/sglang.env);
# session adds only EXTRA_ARGS --max-total-tokens 14647408 --port 30300. AgentX c=1 600 s, SIM 4.05, STEPTIME, prefill graph ON
# as served; BCG fallback (main ruling): if the prefill capture throws, rerun the same arm with --cuda-graph-backend-prefill
# disabled, labelled "prefill-graph off (fallback)". Recover-and-retry on lane drops via s5loop.sh. Train-1 only after the
# base number (separate decision). CE pause before the hold as chain4.
D=$(cd "$(dirname "$0")" && pwd); cd "$D"
say() { echo "[chain7 $(date -u +%T)] $*"; }
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
ce_last() {
  local t; t=$(grep -h 'ACANEW' "$D"/soak_1224_041442.log "$D"/soak_1224_032559.log 2>/dev/null | grep -oE '^SOAK node-b[12] [0-9:]{8}' | awk '{print $3}' | sort | tail -1)
  [ -n "$t" ] && date -u -d "$(date -u +%F) $t" +%s || echo 0
}
ce_pause() {
  local t0 now last; t0=$(date +%s)
  while :; do
    now=$(date +%s); last=$(ce_last)
    if [ $((now - last)) -ge 120 ]; then say "CE quiet $((now - last)) s -> go $1"; return 0; fi
    if [ $((now - t0)) -ge 300 ]; then say "CE still active after 300 s -> go $1 anyway (main: corrected-only, must run)"; return 0; fi
    sleep 10
  done
}
export IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 S5_TID=tep8_rel1_6a64099 S5_KITN=bst2081 S5_ENVF=tep8_s5_b.env \
  S5_STUPF=tep8_s5_b_startup.env S5_MENVF=tep8_s5_b_mono.env S5_STACK=B
while pgrep -f 'bash b11loop.sh' > /dev/null; do sleep 3; done
g12_busy() {  # our GPU processes on node-b1 GPUs 0-3 (read-only amd-smi); 99 on ssh error
  local n; n=$(timeout 60 ssh $SSHO ${NODE_B1_SSH} 'SMI=$(command -v amd-smi || echo /usr/local/bin/amd-smi); timeout 30 $SMI process -g 0 1 2 3 2>/dev/null | grep -c "PID: [0-9]"' 2>/dev/null)
  echo "${n:-99}"
}
until [ "$(g12_busy)" = 0 ]; do sleep 15; done
say "node-b1 GPUs 0-3: 0 processes -> relaunch"
ce_pause "B base"
PFG=1
for att in 1 2; do
  ( for i in $(seq 1 150); do
      sl=$(grep -oE '\-> s5base_[A-Za-z0-9_]+\.log' "$D/s5loop_baseB.out" 2>/dev/null | tail -1 | cut -c4-)
      [ -n "$sl" ] && hid=$(grep -m1 -oE 'tp8s_s5base_B2[0-9]+_[0-9]{4}_[0-9]{6}' "$sl" 2>/dev/null) && [ -n "$hid" ] && break
      sleep 2
    done
    [ -n "${hid:-}" ] && MF_PFCHK="PASS (pfchk_B_base_1224_045151 n0 / _045152 n1; session since then: kvchk.py final-pool KV check, replayed PASS on _045229 server_n0.log)" bash "$D/mkmanifest_b.sh" "$hid" "$D/$sl" base 2>&1 | tail -1 | sed 's/^/  [manifest] /' ) &
  S5_EXTRA="S5_LAUNCH=scripts/muse_spark_tp4/launch_tep8.sh S5_PFGRAPH=$PFG S5_SEED=cache/srv8base_tep8_bef2a79c6035_mn1" \
    S5_ARM=base LOOP_STEPS="s5ec" LOOP_TAG=B2$att bash "$D/s5loop.sh" > "$D/s5loop_baseB.out" 2>&1; r=$?
  wait; say "B base attempt $att (S5_PFGRAPH=$PFG) loop rc=$r"
  [ $r = 0 ] && { say "B BASE DONE (prefill graph $([ $PFG = 1 ] && echo 'ON as served' || echo 'off (fallback)'))"; exit 0; }
  [ $PFG = 0 ] && exit $r
  bcg=$(timeout 40 ssh $SSHO ${NODE_B0_SSH} 'W=$(ls -dt ~/tp4mono/tp8s/b11/kf/logs/serve/tp8s_s5base_B2'$att'*_s5ec 2>/dev/null | head -1); grep -cE "capture_prefill_graph|PrefillCudaGraphRunner|Unsupported BCG|breakable_cuda_graph_backend" $W/server_n0.log 2>/dev/null' 2>/dev/null)
  if [ "${bcg:-0}" -gt 0 ]; then say "prefill capture threw (BCG/prefill frames in server_n0.log: $bcg) -> rerun with prefill graph off (fallback), main ruling"; PFG=0; continue; fi
  say "STOP: B base failed without a prefill-capture signature (rc $r): report"; exit $r
done
