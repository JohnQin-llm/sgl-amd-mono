# T-H1s: Muse Spark Open 816B, TEP8 c=1 on 2 x 4 MI455X (served config, measured 2026-12-24)

This commit carries everything needed to start, measure and check the served TEP8 c=1 configuration "T-H1s". It needs no
loose tarball, lane directory or hand-made env edit: the mono kernels, the SGLang overlay, the env files, the launch,
bench and accuracy scripts, and the measured readouts are all in this commit.

## What T-H1s is

- **Layout.** TEP8 means TP=8 for attention and dense layers and EP=8 for the experts. It runs on 2 nodes x 4 MI455X
  (gfx1250): `--nnodes 2`, 4 GPUs a node, NODE_RANK 0 on the head node (which serves HTTP) and 1 on the other.
  Cross-node collectives use RCCL over the UALink fabric (P2P/CUMEMMNNVL). The mono kernels' own cross-GPU traffic uses
  fabric peer memory.
- **Decode.** The persistent FlyDSL mono-kernel layer (`--enable-amd-monokernel`) runs with the DFlash2 drafter at 8
  draft tokens. Max running requests is 1 (c=1). Acceptance is simulated at 4.05 (match-expected, real-draft-token)
  with a real sampled verify (AgentX sampling: temperature 1.0, top_k 64, top_p 1.0).
- **Members on top of the earlier served config ("arm c" = T1 + fair sampled verify + sparse verify S1):**
  - E-S2 v3: the sparse-verify top-k pack as one HIP kernel, `SGLANG_OPT_DFLASH_SPARSE_PACK_HIP=1`.
  - PA1 v2: the sampled verify's merge, accept and commit in one launch, `SGLANG_MUSE_R6K_PA1=1`.
  - The xfab all-gather (H1) stays **off**: `env/bstack_th1_noh1.env` has no XFAB line.

## Pairing

- **SGLang.** This mono commit pairs with sglang-amd commit `9a968fc5a0d22df8110dc461e79288d13316b6db`, local branch
  `yyq/tep8-th1s-served` = yyq/drh-th1 f52c89c4c9 + 2 files. Its 54 `python/sglang` files are exactly
  `repro/sglang_overlay/` (md5-equal). Mount them over the image's tree with `run/apply_overlay.sh`.
- **Image.** `lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215` (SGLang afeee9ccff underneath the overlay).
- **mi455x/tp4-mono.** The commit after the T-H1s snapshot adds `tools/tep8/`, a snapshot of the campaign's infra
  scripts. It does not run as is; see its README. `run/verify_snapshot.sh` ignores it.

## What this commit contains

| path | what |
|---|---|
| (everything outside `scripts/muse_tp8/repro/`) | The served mono tree `drhxag_1811fb9`: sgl-amd-mono 1811fb9 (= yyq/tep8-rel1 6a64099 + 5 xfab files) + `sgl_amd_mono-0.1.0.dev0.dist-info` (the plugin entry point the 12-15 SGLang loads it through) + `TREE_ID`. The launch script is `scripts/muse_spark_tp4/launch_tep8.sh` (md5 c637ae533765). The mono env is `scripts/muse_spark_tp4/env/mono_tep8.env` (01dca06b8cda) and the SGLang env is `env/sglang.env` (802fce18352e). |
| `repro/sglang_overlay/python/sglang/` + `sglang_overlay.files.md5` | The served SGLang overlay: 54 files copied over the image's `/sgl-workspace/sglang/python/sglang`. Same files as the served `sgl_th1_f52c89c4c9.tgz` (md5 9457fb368826343ed5613549b727f094; list md5 e38180891e77). Git source: sglang-amd yyq/drh-th1 f52c89c4c9 + 2 files (the 5 s deadline clamp in `binding.py`; the XFAB TP-group hook in `parallel_state.py`, inert with XFAB off). These are equal to the local sglang-amd branch yyq/tep8-th1s-served 9a968fc5a0 (54/54 md5). |
| `repro/env/` | `bstack_th1_noh1.env` (925be9da39b3): the arm's SGLang env, SGLANG_ lines only. `tep8_s5_b_mono_d5.env` (d924f6c7f285): MUSE_DEADLINE_S=5. `tep8_s5_b_startup.env` (8fa0b1398547): the persistent Triton / Inductor cache dirs. `tep8_s5_b.env`: empty. `bstack_th1.env` (2c28c3002d03): T-H1 = T-H1s + the 3 XFAB lines, for reference only, not this config. |
| `repro/run/` | `apply_overlay.sh`, `launch_node.sh` (both nodes), `cache_digest.sh`, `bench_c1.sh` (the measured bench), `gsm8k200.sh`, `verify_snapshot.sh`. |
| `repro/tools/sbench.py` | The measured c=1 bench client and readout (stdlib only). |
| `repro/measured/` | Copies of the scripts that ran the measured step, scrubbed (host names became variables or labels; logic unchanged): the session `tep8_s5_session_th.sh` (v11, the measured run) and `tep8_s5_session_thr.sh` (v12, the re-run form: REF before SREF), their helpers, the hold `stage_th1.sh`, the chain `chain_th1_v3.sh`, and the pre / probe / CPU gates. They need the cluster lock harness and do not run as is. |
| `repro/results/` | The measured readouts (session lines, sbench output, GSM8K) and the served tree's md5 list. `neutralised_lines.txt` lists the comment lines changed in this snapshot. |

## Provenance and verification

- This snapshot equals the served tarball `drhxag_1811fb9.tgz` (md5 442facedff17ef530a2296162f68e163, 557 files) **except**:
  - the added `scripts/muse_tp8/repro/` dir;
  - 8 comment / docstring lines where a host label was replaced by a neutral one (no code change). They are listed in
    `results/neutralised_lines.txt`: `sgl_amd_mono/common/xfab.py:61,66`, `sgl_amd_mono/muse_spark/ckpt_guard.py:10`,
    `sgl_amd_mono/muse_spark/gfx1250/stages/ffn.py:179,190,318,331,334`.
- Its parent is the fork's `mi455x/tp4-mono` 812cfcd. The full development history of the same served tree lives on the
  local, unpushed provenance branch `yyq/tep8-th1s-served-hist` (8ce44477cc37221c487e8ff6ffc373008c74fa14). That branch is the exact served tree: its
  parent is 1811fb9 and none of its lines are neutralised.
- To verify, from a checkout or an export of this commit, run:

```bash
git archive <this-sha> | tar -x -C /tmp/th1s && bash /tmp/th1s/scripts/muse_tp8/repro/run/verify_snapshot.sh /tmp/th1s
# expected: VERIFY PASS (557 served files present, no extra file outside the repro dir, md5 differences only in the 3 files above)
```

## Reproduce

Everything runs on 2 nodes with 4 MI455X each, in the image `lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215`
(sha256:335bbec778cb; SGLang afeee9ccff, aiter 58b43527, torch 2.12.0+rocm10.1.0). Measured with FlyDSL 0.5.0 (the cp312
manylinux_2_27 wheel installed with `pip install --target <dir>`; the dir goes first on PYTHONPATH through `FLYDSL_PYLIB`).

```bash
# 0. on BOTH nodes: this commit, the checkpoints, a fresh container
git clone <fork-url> sgl-amd-mono && cd sgl-amd-mono && git checkout <this-sha>      # MONO tree = this checkout
docker run -d --name tep8 --init --ulimit core=0 --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined --security-opt label=disable \
  --shm-size 64g -v <816B checkpoint>:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro \
  -v <DFlash2 checkpoint>:/models/Muse-Spark-Open-DFlash2:ro -v $PWD:/mono -v <local disk>:/k \
  lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 sleep infinity
docker exec -it tep8 bash
# check the checkpoints: 816B 236 files (repro/measured/m816_files.txt = "size path"), DFlash2 4 files

# 1. on BOTH nodes, inside the container: the SGLang overlay (54 files, md5-checked)
bash /mono/scripts/muse_tp8/repro/run/apply_overlay.sh

# 2. on BOTH nodes: start the server (node 0 first or together; both within a minute)
export NCCL_SOCKET_IFNAME=<front-end NIC> DIST_INIT=<node-0 front-end IP>:30080 FLYDSL_PYLIB=/k/pylib CACHE_ROOT=/k/cache
NODE_RANK=0 bash /mono/scripts/muse_tp8/repro/run/launch_node.sh > /k/server_n0.log 2>&1 &      # node 0
NODE_RANK=1 bash /mono/scripts/muse_tp8/repro/run/launch_node.sh > /k/server_n1.log 2>&1 &      # node 1
# ready when node 0 answers: python3 -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:30300/health_generate').status)"

# 3. one FlyDSL cache on both nodes (the first start compiles; codegen is not bit-stable across processes / hosts):
#    stop both servers (SIGTERM node 0; node 1 follows), copy node 0's $CACHE_ROOT/srv8th1s_B_drhxag_1811fb9 over node 1's,
#    check both print the same digest, then start both again for the timed run
bash /mono/scripts/muse_tp8/repro/run/cache_digest.sh /k/cache/srv8th1s_B_drhxag_1811fb9

# 4. transport proof (node 0 log): cross-node channels (rank 3 -> 4) "via P2P/CUMEMMNNVL", no "via NET"
#    (measured on node 0: 1010 cross-node P2P/CUMEMMNNVL channel lines, 0 NET)
grep 'via P2P/CUMEMMNNVL' /k/server_n0.log | grep -c '3\[3\] -> 4\[0\]'; grep -c 'via NET' /k/server_n0.log   # want > 0 / 0

# 5. the measured bench, node 0 (needs node 0's server log for the cycle readout)
SERVER_LOG=/k/server_n0.log OUT=/k/sbench_th1s bash /mono/scripts/muse_tp8/repro/run/bench_c1.sh

# 6. GSM8K-200: restart both nodes with SIM=0 (same everything else), then on node 0
SIM=0 NODE_RANK=0 bash /mono/scripts/muse_tp8/repro/run/launch_node.sh > /k/server_n0_sim0.log 2>&1 &   # (+ node 1 with SIM=0)
GSM8K_DATA=<GSM8K test.jsonl> bash /mono/scripts/muse_tp8/repro/run/gsm8k200.sh

# 7. optional, the AgentX 900 s form: the AgentX client (aiperf profile --scenario agentx, CONC=1, 900 s, dataset
#    semianalysis_cc_traces_weka_062126) against node 0, then the metric of record:
python3 /mono/scripts/muse_spark_tp4/agx_req.py --chips 8 --point c1 <aiperf export dir>
```

The resolved server command, as `launch_tep8.sh` prints it with `DRY_RUN=1` (node 0; node 1 has `--node-rank 1`):

```
python3 -m sglang.launch_server --model-path /models/Muse-Spark-Open-816B-A42B-Quark-MXFP4 --tp-size 8 --ep-size 8
  --nnodes 2 --node-rank 0 --dist-init-addr <node-0 IP>:30080 --attention-backend aiter --page-size 16
  --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.95 --max-running-requests 1 --cuda-graph-max-bs-decode 1
  --chunked-prefill-size 8192 --prefill-decode-interval 64 --min-free-slots-delay 1 --disable-cuda-graph-padding
  --stream-interval 20 --schedule-policy shortest-prefill-first --swa-full-tokens-ratio 0.2 --cuda-graph-max-bs-prefill 8192
  --cuda-graph-backend-prefill breakable --scheduler-recv-interval 1 --tokenizer-worker-num 4 --speculative-algorithm DFLASH
  --speculative-draft-model-path /models/Muse-Spark-Open-DFlash2 --speculative-draft-attention-backend triton
  --speculative-num-draft-tokens 8 --speculative-draft-window-size 2048 --mm-attention-backend triton_attn
  --reasoning-parser muse --tool-call-parser muse --watchdog-timeout 1800 --served-model-name amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4
  --enable-metrics --random-seed 42 --enable-amd-monokernel --max-total-tokens 14647408 --port 30300 --host 0.0.0.0 --port 30300
```

## Expected numbers [M]

Measured 2026-12-24 20:25:49-20:27:50 UTC on a 2 x 4 MI455X pair. The readout is in `results/th1s_session_readout.txt`
and `results/th1s_sbench.txt`.

**Basis.** This is not the AgentX mix. One 120,720-token prompt (the AgentX median input length) is resent back to back
for 120 s: 22 requests in a 121.4 s window, the first one a cold prefill and the rest prefix-cached. OSL is 4096 with
ignore_eos. Sampling is AgentX's: temperature 1.0, top_k 64, top_p 1.0, with a real sampled verify. Acceptance is
simulated at 4.05. After the window, one fresh 32K prefill runs.

| metric | T-H1s | previous served (arm c, same basis, same nodes) |
|---|---|---|
| P90 interactivity (tok/s/user) = 1000 / P90 per-request mean ITL | **750.1** | 742.2 |
| median interactivity (tok/s/user) | 759.3 | 750.4 |
| ITL median / P90 (ms) | 1.317 / 1.333 | |
| decode cycle median / P90 (ms, server log, 115-135K ctx) | **5.340** / 5.465 | 5.406 / 5.530 |
| output throughput (tok/s/GPU, 8 GPUs) | **92.81** | 90.76 |
| total throughput incl. cached prompt (tok/s/GPU) [C] | ~2,827 | |
| accept (tokens / verify, simulated) | 4.05 | 4.05 |
| TTFT: cold 120K / cached median / fresh 32K (s) | 1.899 / 0.030 / 0.326 | |
| GSM8K-200 (SIM 0, T 0, 5 shots) | **0.965** (invalid 0.000) | 0.965 |
| launch -> ready (s): fresh container / same container | 333 / 132 | |

## Known pitfalls

- **TCP instead of the fabric.** With NCCL_CUMEM_ENABLE unset, SGLang writes 0 and RCCL falls back to sockets. One such
  run measured 7.3 ms a cycle (P90 560). Check for "via P2P/CUMEMMNNVL" and zero "via NET" (step 4). The 8 "Using network
  Socket" lines in the log come from bootstrap / plugin init and appear in good runs too.
- **NCCL_MIN_NCHANNELS=112 from the image.** It makes every 16 KB collective run 112 channels. `launch_node.sh` unsets it.
- **KV pool.** Keep `--max-total-tokens 14647408`; TP8 auto-sizing gives a different pool. Measured pool full / swa =
  14647408 / 2929472 on every rank.
- **One cache.** Both nodes must run identical kernel objects: PYTHONHASHSEED=0 (set) and node 0's FlyDSL cache copied to
  node 1. The measured cache was 34 files (digest 884dacafea84c7bf on those hosts; the digest is host-specific).
- **xfab.** Never set SGLANG_AMD_MONO_XFAB=1 on this tree: with xfab on, 1811fb9 re-traces its launchers on every eager
  call, and decode ran 4-5x slower [M]. The fix is 54476c8 (in the md3 snapshot, yyq/tep8-md3-served).
- **GSM8K / REF only with SIM=0.** Simulated acceptance forces the accepted tokens. REF token comparisons also depend on
  phase order: the radix cache carries prefixes, so compare REF only at the same phase order on a fresh server.
- **MoE tile table.** `env/sglang.env` points AITER_CONFIG_GROUPED_FMOE at the TP4/EP4 CSV. At EP8 (32 local experts) no
  row matches, so prefill MoE uses aiter's default tiles. This affects TTFT / prefill, not decode.
- **Deadlines.** MUSE_DEADLINE_S=5 plus the overlay's 5 s clamp: a cross-node in-kernel wait gives up after 5 s instead of
  hanging. "wait deadline 5 s" appears once a rank at start.
- **Checkpoints.** Check both nodes have the full 816B (236 files) and DFlash2 (4 files) before a start. A node reboot once
  dropped the model mount.
