# Best TEP8 c=1 configuration: Muse Spark Open 816B, TEP8, c=1 (served and measured 2026-12-26)

Status: **current best served c=1 configuration**, measured end to end [M] on 2026-12-26. It is the C1 base of
2026-12-26 (`scripts/muse_spark_tp4/env/c1_d1226.env`) plus 13 levers (mono and SGLang), served by the tree's own
`scripts/muse_spark_tp4/launch_tep8.sh` with `ARM_ENV=<this dir>/arm.env`.

**`SGLANG_AMD_MONO_MUSE_NEXTL_FD` must stay 0 (unset), and so must `NEXTL_FDF`.** NEXTL_FD=1 can deadlock on short
contexts; it is not in this configuration and must not be added to it.

## Result [M]

Muse Spark Open 816B (Quark MXFP4) + DFlash2 on 2 nodes x 4 MI455X, TP 8 + EP 8, one request at a time.
AgentX c=1: the AgentX harness's `aiperf profile --scenario agentx` (public dataset `semianalysis_cc_traces_weka_062126`,
the scenario's defaults), a 900 s window, simulated acceptance (SIM 1: `SGLANG_SIMULATE_ACC_LEN=4.05`, match-expected,
real-draft-token), 8 draft tokens. Metric of record: `scripts/muse_spark_tp4/agx_req.py --chips 8 --point c1`.

| metric | value |
|---|---|
| P90 interactivity | **938.0 tok/s/user** (median 976.0) |
| throughput / chip (input + output) | **3,507 tok/s** (output 25.8, input 3,482) |
| cycle (STEPTIME median, `/get_server_info`) | **4.329 ms** (n = 1150) |
| ITL median / P90 / P99 | 1.025 / 1.066 / 1.091 ms |
| TTFT median / P90 | 0.13 / 0.46 s |
| requests | 149 in the window (11 warm-up), 0 errors; ISL median 122K (P90 373K) |
| acceptance (SIM 1, TP0 decode lines) | 4.052 |
| GSM8K-200 (SIM 0 server, same config) | **0.975** (real acceptance 4.964) |

- GSM8K-200: `../run/gsm8k200.sh` (sglang's few_shot_gsm8k, 200 questions, 5 shots, T 0) on a server started with SIM=0.
  The C1 base word on the same tree and nodes scored 0.975 too.
- One 900 s window, not a 3600 s run. The full-hour estimate from the same records is 882-976 tok/s/user.
- Before the window the server ran one smoke request and the short-request warm-up (`warmup.sh`) twice.

## Pairing

| part | where |
|---|---|
| sgl-amd-mono | this commit (branch `mi455x/tp4-mono`) |
| sglang-amd | branch `mi455x/tp4-serving`, commit `310bd2237062952d743d8a8398505665fdf6d162`, tree `ed32ea40843caa7e8d2d65c3dc0aa2f273d3d4c4` (the C1 base SGLang `mi455x/tep8-c1-d1226` 1ca572c13b + the fused simulated accept on HIP + `SGLANG_MUSE_PA1_RNG` + `SGLANG_MUSE_SK_HOST_WORDS`, all opt-in) |
| image | `lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215` (SGLang afeee9ccff). Replace only the 64 `python/sglang` files that differ from afeee9ccff (`apply_sglang.sh`, `sglang_files.md5`) |
| FlyDSL | 0.5.0 (`pip install --no-deps --target <dir> flydsl==0.5.0`, on PYTHONPATH before the tree) |

## The served word

`launch_tep8.sh` sources, in this order (set -a): `env/mono_tep8.env`, `env/sglang.env`, then `$ARM_ENV` = `arm.env`.
`word.txt` is the resolved monokernel word (every `SGLANG_AMD_MONO_` line of the served launch, 94 lines);
`served_env.txt` is the whole resolved env and command of the served launch.

`arm.env` = `env/c1_d1226.env` without its `SGLANG_MUSE_SIM_TOP1` line, plus:

```bash
SGLANG_USE_HEAD_MAJOR_FULL_KVCACHE=1            # head-major full-attention KV pool (bitwise)
SGLANG_AMD_MONO_ATTN_LV=5779248898238514239     # attention word + PRIO (bit 31) + TMX (bit 42)
SGLANG_AMD_MONO_K1_PACK=1                       # K1 packed tasks
SGLANG_AMD_MONO_K1_WL=1                         # K1 WL
SGLANG_AMD_MONO_MUSE_FFNJ=3                     # per-K-range mids hand-off in the dn K-split rounds
SGLANG_AMD_MONO_MUSE_K2_XND=1                   # K2's xn task once a die
SGLANG_AMD_MONO_K3_SENT=1                       # the unpooled rows as tagged pairs
SGLANG_AMD_MONO_MUSE_ATTNX_RIPF=32               # rte stage entry I$ window
SGLANG_AMD_MONO_MUSE_ATTNX_PFREP=2              # code prefetch per base die
SGLANG_AMD_MONO_MUSE_NEXTL_XSP=0                # K1's x poll: one round in flight (the base had 1)
SGLANG_AMD_MONO_MUSE_ONEOBJ=1                   # one object per MXFP4 verify layer kind
SGLANG_AMD_MONO_MUSE_DD_LAZY=1                  # draft kernel: arguments read where first used
SGLANG_AMD_MONO_MUSE_DFR=136                    # draft kernel: N (draft numerics class) + EH
SGLANG_MUSE_SIM_ACCEPT_FUSED=1                  # fused simulated accept on HIP (no effect at SIM 0)
SGLANG_JIT_CACHE_DIR=/k/cache/sglang_jit_1226   # a fresh SGLang JIT cache (any new directory)
SGLANG_MUSE_PA1_RNG=1                           # the pool's uniform draws inside PA1
SGLANG_MUSE_SK_HOST_WORDS=1                     # host words as a slice of the draft KV commit's launch
```

Session settings (unchanged from C1, in `launch_node.sh`): `../env/bstack_th1_noh1.env`, `MUSE_DEADLINE_S=5`,
`SGLANG_AMD_MONO_MUSE_TP=8`, `SGLANG_FOLLOWER_SUPERVISOR=1`, `SGLANG_RECORD_STEP_TIME=1`, fabric transport
(`NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1`, `NCCL_MIN_NCHANNELS` unset), `--max-total-tokens 14647408`.

## Reproduce (both nodes unless noted)

```bash
# 1. code
git clone -b mi455x/tp4-mono https://github.com/JohnQin-llm/sgl-amd-mono.git
git clone --filter=blob:none --single-branch -b mi455x/tp4-serving https://github.com/JohnQin-llm/sglang-amd.git
git -C sglang-amd checkout 310bd2237062952d743d8a8398505665fdf6d162
bash sgl-amd-mono/scripts/muse_tp8/repro/c1_best_1226/verify_tree.sh      # TREE PASS: the served mono tree

# 2. a fresh container from the image (sgl-amd-mono at /w/sgl-amd-mono, sglang-amd at /w/sglang-amd, checkpoints at
#    /models), then the 64 SGLang files and FlyDSL 0.5.0, inside it:
R=/w/sgl-amd-mono/scripts/muse_tp8/repro/c1_best_1226
bash $R/apply_sglang.sh /w/sglang-amd                                     # OVERLAY OK: 64 files
pip install -q --no-deps --target /w/pylib flydsl==0.5.0

# 3. server, inside the container (NODE_RANK 0 serves HTTP; start both nodes within a minute)
export NODE_RANK=<0|1> DIST_INIT=<node-0 IP>:30080 NCCL_SOCKET_IFNAME=<front-end NIC> PORT=30300 SIM=1
export FLYDSL_PYLIB=/w/pylib CACHE_ROOT=/w/cache FLYDSL_CACHE=/w/cache/flydsl_c1_best_1226   # a new cache dir
DRY_RUN=1 bash $R/launch_node.sh | tail -3                                # WORD OK, ENV OK
bash $R/launch_node.sh > /w/server_n$NODE_RANK.log 2>&1 &

# 4. node 0, once /health answers: warm-up, then the 900 s AgentX window
bash $R/warmup.sh && bash $R/warmup.sh
AIPERF=<AgentX harness aiperf> OUT=/w/agentx_c1 bash $R/bench_agentx.sh   # agx_req: P90, tok/s/chip; STEPTIME

# 5. GSM8K-200 (node 0): restart both nodes with SIM=0, then
GSM8K_DATA=<GSM8K test.jsonl> bash /w/sgl-amd-mono/scripts/muse_tp8/repro/run/gsm8k200.sh
```

- `DRY_RUN=1` checks the resolved launch against `word.txt` (WORD OK) and `served_env.txt` (ENV OK). Run it inside the
  image: outside it, the 9 `SGLANG_` lines the image's own ENV sets (SGLANG_USE_AITER, SGLANG_MOE_PADDING, ...) show
  as missing.
- Run `warmup.sh` before every timed window: it compiles 4 draft-attention Triton kernels that the server's own
  warm-up does not.
- Expected: P90 about 940 tok/s/user, about 3,500 tok/s/chip, cycle about 4.33 ms, GSM8K-200 about 0.97.

## Numerics

- Against the C1 base word on the same tree (same nodes, same day): the layer levers and the head-major pool are
  bitwise (TP8 layer-harness digests equal at contexts 24, 151 and 120720, chain and graph). DFR 136 carries the draft
  numerics class N (the coefficient GEMV's rounding point; approved class), so the token-exact references differ from
  the base word's: the real acceptance on the 8 reference prompts is 4.907 (base 4.896), and GSM8K-200 is 0.975
  (base 0.975).
- The fused simulated accept acts only with simulated acceptance (SIM 1). `SGLANG_MUSE_PA1_RNG` draws the same values
  as the separate launch (same generator state after); `SGLANG_MUSE_SK_HOST_WORDS` moves where the host words are stored.

## Provenance

- Parent: the C1 base `mi455x/tep8-c1-d1226` 5ba4e74 (kept as committed). This commit holds the 13 levers' code
  (all opt-in, default off) and this directory.
- Its tree equals the measured tree `271dbee3747b3b7034e64804497563ad35c85e9b` (served tarball md5
  abc0f09fbe4a445dd12ae8e02b4dc9e0, `git archive` of that tree; 843 files, `served_tree.files.md5`) except 39 lines
  where an internal label was replaced (`neutralised_lines.txt`: 37 comment lines, 1 docstring line, 1 assertion
  message; token-compared: no code change), plus this directory. `verify_tree.sh` checks a checkout.
- FlyDSL cache keys hash the kernel sources, so the edited files give new cache keys; the compiled code is the same.
- The SGLang commit's 64 files equal the served overlay (manifest md5 4035044fb7c749b5d5ee4f973f3b9a57) except 4
  comment / docstring lines (engine.py, environ.py, binding.py, dflash_worker_v2.py).
- The tree's `TREE_ID` file still names an earlier snapshot; it is kept as served.
