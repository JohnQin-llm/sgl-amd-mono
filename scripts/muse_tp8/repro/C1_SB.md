# C1 + attention stack (sB): Muse Spark Open 816B, TEP8, c=1 (served and measured 2026-12-25)

Status: **KEEP**, measured end to end [M]. sB is the C1 configuration (`env/c1_opt.env`) plus the attention stack and
ATTNX rte. It is served by this commit's own `scripts/muse_spark_tp4/launch_tep8.sh`, with one changed line:
`ARM_ENV=$MONO_SRC/scripts/muse_spark_tp4/env/c1stack_sB.env`.

## Result [M]

Same workload as C1: Muse Spark Open 816B (Quark MXFP4) + DFlash2 on 2 nodes x 4 MI455X, TP 8 + EP 8, one request at a
time. AgentX c=1 bench: `run/bench_c1.sh`, one 120 s round on one 120720-token prompt, OSL 4096, temperature 1.0, top_k 64,
8 draft tokens, simulated acceptance length 4.05. GSM8K-200: `run/gsm8k200.sh` on a SIM=0 server (real acceptance).
Two holds on the same two nodes, the same day:

| hold | arm | ARM_ENV | P90 tok/s/user | median | cycle med (ms) | out tok/s/chip | in+out tok/s/chip | GSM8K-200 |
|---|---|---|---|---|---|---|---|---|
| 1 | C1 (control) | `env/c1stack_ctl.env` (= C1's served word) | 852.2 | 860.6 | 4.704 | 104.62 | 3,189 | 0.960 |
| 1 | sA | `env/c1stack_sA.env` | 890.0 | 898.5 | 4.510 | 109.18 | 3,328 | 0.960 |
| 1b | sA (control) | `env/c1stack_sA.env` | 888.3 | 896.1 | 4.518 | 108.98 | 3,322 | 0.960 |
| 1b | **sB** | `env/c1stack_sB.env` | **899.9** | 912.4 | **4.442** | **110.80** | 3,378 | **0.970** |

- in+out tok/s/chip = out tok/s/chip x (120720 + 4096) / 4096.
- sA vs C1: -194 us a cycle (-4.1%), P90 +4.4%. Output is bit-identical to C1 (REF / SREF / GSM equal).
- sB vs sA: -76 us a cycle (-1.7%), P90 +1.3%. Real acceptance (SIM 0, 8 reference prompts) 4.990 vs sA's 4.862.
- sB vs C1 on the same nodes: P90 852.2 -> 899.9 (+5.6%), cycle 4.704 -> 4.442 ms (-5.6%).

## Pairing

| part | where |
|---|---|
| sgl-amd-mono | this commit (branch `mi455x/tep8-c1-sb-1225`; also the tip of `mi455x/tp4-mono`) |
| sglang-amd | branch `mi455x/c1opt-serving-1225`, commit `b1d79da59423f47ed8cf81fa1cb78da32e5d9de8`, tree `4030e666d8ae39b318548ef79d8e32aea1f142d7` (the C1 SGLang: `mi455x/tp8ep8-serving` 8bd4ae0 + the expert placement hook + `SGLANG_MUSE_GLUE_FOLD`) |
| image | `lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215` (SGLang afeee9ccff). Replace only the `python/sglang` files that differ from afeee9ccff (60 files) |
| FlyDSL | 0.5.0 (`pip install --no-deps --target <dir> flydsl==0.5.0`, on PYTHONPATH before the tree) |

## The served word

`launch_tep8.sh` sources, in this order (set -a): `env/mono_tep8.env`, `env/sglang.env`, then `$ARM_ENV`.

- `env/mono_tep8.env`: the md3 word with m3k1 (MSPLIT 4, MGAP 0, ATTN_LV 14636975010284607).
- `env/c1stack_sB.env`: C1's 12 mono switches + `SGLANG_MUSE_GLUE_FOLD=127` (verbatim from `env/c1_opt.env`), plus:

```bash
SGLANG_AMD_MONO_ATTN_LV=5779244498044519487   # m3k1 + bit 60 (sliding-task I$ window) + bit 62 (full-task I$ window)
SGLANG_AMD_MONO_MUSE_NEXTL_FD=1               # merged launches start any-order, wait on K1's k1_done
SGLANG_AMD_MONO_MUSE_NEXTL_XS=1               # K1 polls the boundary's sentinel x copy
SGLANG_AMD_MONO_MUSE_CRFIX_OGR=1              # the o tasks' og B operands straight into VGPRs
SGLANG_AMD_MONO_MUSE_CRFIX_K1F=1              # K1 ring A fragments into VGPRs before the x poll
SGLANG_AMD_MONO_MUSE_CRFIX_DOMH=1             # K1 head / gate tasks and partials by die
SGLANG_AMD_MONO_MUSE_ATTNX_RTE=1              # sliding attention at c=1 in per-32-key-block form (sB only)
```

- The other arms in `env/`: `c1_opt.env` (C1), `c1stack_ctl.env` (C1 on this tree), `c1stack_sA.env` (sB without
  ATTNX_RTE). `c1stack_sA0.env`, `c1stack_sB0.env` and `c1stack_sBo.env` are unused fallbacks.
- SGLang settings of the session (unchanged from C1): `repro/env/bstack_th1_noh1.env`, `MUSE_DEADLINE_S=5`,
  `SGLANG_AMD_MONO_MUSE_TP=8`, `SGLANG_FOLLOWER_SUPERVISOR=1`, `SGLANG_RECORD_STEP_TIME=1`.

## Reproduce (both nodes unless noted)

```bash
# 1. code
git clone -b mi455x/tep8-c1-sb-1225 https://github.com/JohnQin-llm/sgl-amd-mono.git
git clone --filter=blob:none --single-branch -b mi455x/c1opt-serving-1225 https://github.com/JohnQin-llm/sglang-amd.git
[ "$(git -C sglang-amd rev-parse 'HEAD^{tree}')" = 4030e666d8ae39b318548ef79d8e32aea1f142d7 ] && echo "sglang-amd OK"

# 2. container from the image above (sgl-amd-mono at /w/sgl-amd-mono, checkpoints at /models), then the 60 SGLang files:
(cd sglang-amd && git diff --name-only --no-renames --diff-filter=d afeee9ccff HEAD -- python/sglang | tar -cf - -T -) \
  | docker exec -i <container> tar -C /sgl-workspace/sglang --no-same-owner -xf -
docker exec <container> pip install -q --no-deps --target /w/pylib flydsl==0.5.0

# 3. server, inside the container (NODE_RANK 0 serves HTTP; start both nodes within a minute; SIM=1 bench, SIM=0 GSM8K)
export NODE_RANK=<0|1> DIST_INIT=<node-0 IP>:30080 NCCL_SOCKET_IFNAME=<front-end NIC> PORT=30300 SIM=1
export FLYDSL_PYLIB=/w/pylib CACHE_ROOT=/w/cache ARM_CACHE=flydsl_c1_sB   # a new cache dir per word
export ARM_ENV=/w/sgl-amd-mono/scripts/muse_spark_tp4/env/c1stack_sB.env
bash /w/sgl-amd-mono/scripts/muse_tp8/repro/run/launch_node.sh > /w/server_n$NODE_RANK.log 2>&1 &

# 4. bench (node 0, SIM=1 server) and GSM8K-200 (node 0, after restarting both nodes with SIM=0)
SERVER_LOG=/w/server_n0.log OUT=/w/bench_sB bash /w/sgl-amd-mono/scripts/muse_tp8/repro/run/bench_c1.sh
GSM8K_DATA=<GSM8K test.jsonl> bash /w/sgl-amd-mono/scripts/muse_tp8/repro/run/gsm8k200.sh
```

`launch_node.sh` sets the session env above and runs `launch_tep8.sh c1`. Its NCCL settings: fabric transport
(`NCCL_CUMEM_ENABLE=1 NCCL_MNNVL_ENABLE=1`, `NCCL_MIN_NCHANNELS` unset). `DRY_RUN=1` prints the resolved env and command
without starting a server: its `SGLANG_` lines must contain every assignment in `env/c1stack_sB.env`.

Expected: P90 about 900 tok/s/user, cycle median about 4.44 ms, about 111 output tok/s/chip, GSM8K-200 about 0.97.
The server needs about 49 GB more per GPU than before C1 (expert copies 47.8 GiB, first-layer table 0.87 GB).

## Numerics

- sA is bit-identical to C1. sB changes the reduction order of the sliding softmax (ATTNX rte). Approved class: fp64
  rel_rms within md3 + 1% (measured +0.23%), GSM8K drop <= 2 points (measured +1 point), acceptance not lower.
- C1 itself is not bit-identical to md3: expert copies (fp32 sum order), GLUE_FOLD bits 16 and 64.

## Provenance

- Parent: the four C1 patches (ARM_ENV launcher, K3_BUD2, harness, `env/c1_opt.env`) on dfa59ffb, kept as committed.
- The snapshot commit before this README has the tree of the measured commit 4f51782a (tarball md5
  13cef91003ef0457305ff33a842d8210 = `git archive --prefix=c1stack_9bb1c9ace38b/ 4f51782a`), except 6 comment lines
  where a host label was replaced (no code change):
  `sgl_amd_mono/muse_spark/gfx1250/device.py:65,240`, `sgl_amd_mono/muse_spark/gfx1250/nextl_launch.py:17`,
  `sgl_amd_mono/muse_spark/gfx1250/stages/attention.py:899,906,917`.
- FlyDSL cache keys hash the kernel sources, so these comment edits give new cache keys; the compiled code is the same.
