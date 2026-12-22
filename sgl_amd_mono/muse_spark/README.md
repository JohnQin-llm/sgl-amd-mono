# Muse Spark: TP4 on 4x MI455X (gfx1250)

This branch (`mi455x/tp4-mono`) runs the gfx1250 Muse Spark monokernels at **TP4 / EP4**, where upstream runs them at
TP8 / EP8. The target is one node of 4x MI455X (SPX) serving Muse Spark Open 816B (Quark MXFP4) with the DFlash2
draft. It goes with the SGLang branch `mi455x/tp4-serving` of the `sglang-amd` fork, which holds the SGLang-side
kernels and glue. The launch scripts and configs are in [`scripts/muse_spark_tp4/`](../../scripts/muse_spark_tp4/).

- Base: this repository's `main` at `b7d3f9d5`.
- SGLang: `afeee9ccff`, from the image `lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215` (aiter `58b43527`).
- TP8: the TP4 defaults below apply at TP4 only. TP8 keeps `main`'s defaults, except for the peer-poll sleep and
  the draft's TP sums, which take one hop at TP8 (`RS_NPES` 16; the same arithmetic in the same rank order). The
  past-TP4 K3 forms are opt-in. TP8 was not measured on this branch.

## What the launches cover

A routed step is DFlash2's **target verify**: 8 rows a request (8 draft tokens), at a width of 8 or 16 rows, that
is 1 or 2 running requests. Such a step runs on the kernels as follows:

| Part | Launch | Notes |
| --- | --- | --- |
| Each of the 62 decoder layers | one merged launch per layer, covering K1 (RMSNorm + QKV / gate projection), K-attention (paged FP8 KV, full and sliding layers), K2 (o_proj + all-reduce + router / pooler), K3 (MXFP4 experts, unpooler, FFN boundary) and the next layer's K1 | `SGLANG_AMD_MONO_MUSE_COVER=layer`. Layers 0 and 61, which have BF16 experts, are merged launches as well (`SGLANG_AMD_MONO_MUSE_BF16_MONO`, default 1). |
| DFlash2 draft (5 layers) | one launch, D-draft (attention half, attention, o projection, MLP, TP sums) | `SGLANG_AMD_MONO_DRAFT_KERNELS=1`, 16 rows at most |
| Embedding, logits, sampling, eager section | SGLang | The eager section (verify commit, draft prep, KV commit) runs the SGLang branch's folded launches. With the SGLang branch's normalized embedding table (`SGLANG_MUSE_DRAFT_FULL_EMBED=1`) the step's prologue launch reads the token rows from it, with no vocab-parallel lookup, all-reduce or norm (the table is checked against the lookup at every built width) |

Every other step runs SGLang's own code: prefill, a verify of more than 16 rows, and any batch with multimodal
inputs. Each wait on another workgroup or GPU runs inside the package's guard. The wait is bounded, and a missed
deadline flags every rank so that the launch stops on all of them.

## Supported setup

- 4x MI455X (gfx1250, SPX), `--tp-size 4 --ep-size 4`.
- `SGLANG_AMD_MONO_MUSE_TP=4` must equal `--tp-size`. The spec refuses any other setup at startup and names the
  reason.
- Muse Spark Open 816B Quark MXFP4 checkpoint, DFlash2 draft, `--speculative-num-draft-tokens 8`.
- `--kv-cache-dtype fp8_e4m3 --page-size 16 --attention-backend aiter`.
- Page faults must not be replayed: the amdgpu module with `noretry=1` and `HSA_XNACK` unset or 0. The runner refuses
  to start otherwise (the gfx1250 kernels' async LDS copies are only safe when a fault is fatal).
- Widths: the served steps use 8 and 16 verify rows. `SGLANG_AMD_MONO_MUSE_WIDTHS` defaults to 1-16. K2 and K3 do
  not build at 32 or 64 rows at TP4.

## Launch

You need two checkouts: this branch (`MONO_SRC`) and the `mi455x/tp4-serving` branch of the `sglang-amd` fork
(`SGLANG_SRC`). The SGLang branch is the image's SGLang commit plus 47 changed or added files under
`python/sglang`. Either mount those files over the image's tree, as the measured runs did, or check the branch out
in the image's `/sgl-workspace/sglang`.

```bash
IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
MODELS=/path/to/models            # holds Muse-Spark-Open-816B-A42B-Quark-MXFP4 and Muse-Spark-Open-DFlash2
MONO_SRC=/path/to/sgl-amd-mono    # this branch
SGLANG_SRC=/path/to/sglang-amd    # mi455x/tp4-serving
docker run -d --name muse-tp4 --init --network host --ipc host --device /dev/kfd --device /dev/dri \
  --group-add video --shm-size 64g --security-opt seccomp=unconfined \
  -v $MODELS:/models:ro -v $MONO_SRC:/opt/sgl-amd-mono:ro \
  $(bash $MONO_SRC/scripts/muse_spark_tp4/sglang_overlay.sh $SGLANG_SRC) \
  --entrypoint sleep $IMAGE infinity
docker exec -e MODEL=/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4 -e DRAFT=/models/Muse-Spark-Open-DFlash2 \
  muse-tp4 bash /opt/sgl-amd-mono/scripts/muse_spark_tp4/launch.sh c1     # or c8, c32
```

`launch.sh` does three things:

1. It puts `MONO_SRC` on `PYTHONPATH` and sources [`env/mono.env`](../../scripts/muse_spark_tp4/env/mono.env).
2. It sources the knobs of the point: [`env/c1_c8.env`](../../scripts/muse_spark_tp4/env/c1_c8.env) (the c=1 / c=8
   monokernel and SGLang knobs) or [`env/c32.env`](../../scripts/muse_spark_tp4/env/c32.env).
3. It starts the server with `--enable-amd-monokernel`.

| Point | Scheduler | Steps on the kernels |
| --- | --- | --- |
| `c1` | MRR 1, decode graph bs 1, chunk 16384, prefill-decode interval 0, stream interval 20 | every decode step runs the monokernel graph |
| `c8` | MRR 1, decode graph bs 1, chunk 16384, prefill-decode interval 128 (min bs 1), stream interval 40, no graph padding | same as `c1` |
| `c32` | MRR 8, decode graphs bs 1-8, chunk 8192, prefill-decode interval 64, min-free-slots delay 4, stream interval 20, no graph padding | the monokernel graph at 1-2 running requests; at 3-8, SGLang's path with the branch's per-layer kernels |

Other settings:

- `SIM=1` is the default. It sets the InferenceX golden simulated acceptance (4.05) and is for benchmarks only. Use
  `SIM=0` for any accuracy or quality check.
- `DRY_RUN=1` prints the environment and the server command instead of starting the server.

The scripts reproduce the environment variables and server flags of the measured runs, with one addition:
`SGLANG_ROCM_MUSE_GFX1250_MOE_WARMUP=0` at c1 / c8. The SGLang tree measured at c1 / c8 had no MoE warm-up at load,
and this setting keeps it off. The c=32 environment is the one of the c=32 run, which used other code (see Measured).

## AgentX benchmark (InferenceX metric)

[`agentx.sh`](../../scripts/muse_spark_tp4/agentx.sh) runs the AgentX harness against a running server. It calls
aiperf with `--scenario agentx` and the scenario's own defaults, on the dataset
`semianalysis_cc_traces_weka_062126`. It then runs [`agx_req.py`](../../scripts/muse_spark_tp4/agx_req.py) on the
export:

```bash
AIPERF=/path/to/agentx-venv/bin/aiperf TOKENIZER=$MODELS/Muse-Spark-Open-816B-A42B-Quark-MXFP4 \
  CONC=8 DURATION=900 POINT=c8 bash scripts/muse_spark_tp4/agentx.sh
```

`agx_req.py` computes the metrics the way InferenceX does:

- **P90 interactivity** = 1 / P90 of the per-request mean ITL. It uses records from the profiling phase only, drops
  errored records, and counts only ITL > 0.
- **Throughput per chip** = (Σ ISL + Σ OSL) / (last request end − first request start) / chips. ISL includes the
  cached prefix. Chips = 4 here.

InferenceX's official runs use a 3600 s window. A window below 900 s needs `--unsafe-override`, which the script
adds.

### Measured (4x MI455X, short windows, SIM=1)

- c=1 and c=8: the `launch.sh c1` / `c8` environment on the official agentx scenario. The code is this branch pair
  except the last mono code commit (draft down-GEMV head order, TP8 one-hop sums, K3 guard), which passed the token
  gate in Numerics but has no speed run yet, and except the SGLang one-gather guard and c=32 pieces, which are inert
  at c=1 / c=8.
- c=32: the earlier measurement of the c=32 launch on the previous code (the 12-21 mono code and the c=32 SGLang
  tree, which is the 12-21 SGLang code plus the c=32 pieces). c=32 was not re-measured on this code.
- Stock is stock SGLang from the same image, run on the same harness and node.

| Point | Scenario | Window | P90 tok/s/user | vs stock | Throughput / chip (output only) | vs stock |
| --- | --- | --- | --- | --- | --- | --- |
| c=1 | agentx (official) | 900 s | 632.4 | - | 6,727 (40.7) | - |
| c=8 | agentx (official) | 900 s | 652.9 | - | 11,958 (101.0) | - |
| c=32 | mvp | 928 s, 1278 req | 276.4 | 1.05x (263.0) | 33,397 (276.7) | 1.01x (33,163) |

- **agentx (official)** is the scenario `agentx.sh` runs: trajectory start 25-75%, 10 warm-up requests a lane. Both
  points run one request at a time (MRR 1); at c=8 the other requests queue. No stock run exists on that scenario
  yet, so its ratio columns are empty.
- **mvp** is the harness's earlier `inferencex-agentx-mvp` scenario. Its prompts differ, so its throughput per chip
  does not compare with the agentx rows.
- `SIM=1` fixes the acceptance at InferenceX's golden 4.05, so these numbers do not depend on the draft's real
  acceptance (see Numerics).
- Short windows read differently from the full hour.

## Numerics

**The monokernels are not bitwise identical to stock SGLang.** The kernels use their own reduction orders. Each stage
is graded against float64 references: `ref64.py`, `moe_ref.py` and `draft_ref.py`, plus check mode
(`SGLANG_AMD_MONO_CHECK=1`).

- K2's top-8 routing matches the float64 top-8 on 957 of 960 rows. Stock matches on 947 of 960.
- K-attention's head cosine against exact softmax is at least 0.9995.
- K3 equals aiter's A8W4 experts on the same input.

End to end:

- Graph replay equals eager on 24 prefixes of 1 to 350K tokens.
- This code at real acceptance: on 22 probe prompts the same greedy tokens as the reference build and graph replay
  equal to eager; GSM8K (50 long-generation questions) 49 of 50.
- GSM8K-200 at real acceptance scores 0.970, against 0.975 for stock (an earlier whole-layer build). Each later tree
  produced the same greedy tokens as its predecessor on 22-24 probe prompts.
- Real acceptance length with the mono draft is 5.06. The stock draft gives 5.05-5.11.

**Bit-identical TP4 defaults.** The code documents these TP4 defaults as bit-identical to their off forms: the tagged
og hand-off (`OG_TAG`), the merge split (`MSPLIT`), `OG_SKEW`, `K2_BFREE`, `K2_RSKIP`, `K2_RW_EARLY`, `K3_SENT=3`,
`K3_UNPW_BAR`, `K3_XFIRST` and the poll sleeps. `ATTN_LV` and `K3_BAL` change the reduction order and are graded as
above. The served non-default knobs are bit-identical to their off forms too: `ATTN_LV` bits 28 (CO) and 30 (LA),
`K3_PFX=2` (issue order only), `MUSE_AUX_FOLD` (the same bits as the copy) and `PEER_MEM=fabric` (the memory kind
only).

**Draft.** `DOWN_HEAD_LATE_ROWS` 8 (this update, was 16): bitwise vs the previous draft at every draft width (8 rows
bit-equal across prefixes 100-13500; 16 rows compile to the same binary).

**SGLang side.**

- At c=1 / c=8 the decode-side knobs are all bitwise against stock. The prefill knobs change rounding in prefill
  only:
  - the FP8 extend over cached prefixes: not bitwise against the Triton extend, the same error against float64;
  - split-KV with FP32 partials: relative L2 error against float64 0.17 %, as the unsplit kernel;
  - the FP8 Ulysses projections: FP8 rounding of the prefill QKV + gate / O projections, as MI355X's prefill FP8
    recipe;
  - the TunableOp rows and the MoE tile table: GEMM solution and tile choice.
- The c=32 knobs differ from stock in rounding only:
  - the decode GEMM table: its float64 error equals stock's;
  - the verify splits: full layers in exact BF16, with error about 12x lower than stock's;
  - the sharded pooler fast mode: error against float64 about 6x lower than stock's;
  - two draft-only changes: split-KV attention (at most 1 BF16 ulp) and the row-major FC.
- The FP8 joint router (`SGLANG_MUSE_FP8_JOINT_GFX1250`) changes the numerics and stays off.

## Knobs

The Served column gives the value as served; bold marks a value other than the TP4 default. "(env)" marks values
the env files set: `ATTN_LV`, `K3_PFX`, `MUSE_AUX_FOLD` and `PEER_MEM` at c=1 / c=8 only (`env/c1_c8.env`), the
others at every point (`env/mono.env`).
"TP4 default" is the code default when `SGLANG_AMD_MONO_MUSE_TP=4`. TP8 keeps the upstream defaults.

| Knob | TP4 default | Served | What |
| --- | --- | --- | --- |
| `SGLANG_AMD_MONO_MUSE_TP` | 8 | **4** (env) | the TP / EP size the kernels build for |
| `SGLANG_AMD_MONO_ATTN_PLAN` | 1 | **0** (env) | the K-attention plan_in launch |
| `SGLANG_AMD_MONO_MUSE_COVER` | layer | layer (env) | `moe`: SGLang attention, with kernels for K2 / K3 only |
| `SGLANG_AMD_MONO_K3_WAVE` | 2 (set by the spec) | 2 (env) | K3's item form: a wave streams whole items through its own LDS ring |
| `SGLANG_AMD_MONO_MUSE_OG_TAG`, `_MSPLIT` | 1, 2 | 1, 2 (env) | merged launch: the tagged og hand-off and merge jobs per row tile |
| `SGLANG_AMD_MONO_DRAFT_KERNELS` | 1 | 1 (env) | runs the DFlash2 draft on D-draft |
| `SGLANG_AMD_MONO_ATTN_LV` | 196671 | **1342373951** (env) | K-attention loop variant bits (TP8: 0, the reference loop); served: the default plus bit 28 (CO, the key-split merge tree on LDS of its own) and bit 30 (LA, the tree's addresses from an opaque lane) |
| `SGLANG_AMD_MONO_K3_PFX` | 0 | **2** (env) | K3 plans from the tagged picks and issues the ug ring prologue before the expert input's wait; 2: wave 0 polls with no copies of its own in flight |
| `SGLANG_AMD_MONO_MUSE_AUX_FOLD` | 0 | **1** (env) | the DFlash aux capture stored by the merged launch's FFN boundary, not copied after the launch |
| `SGLANG_AMD_MONO_PEER_MEM` | ipc | **fabric** (env) | peer memory: `ipc`, hipIpc buffers (one host); `fabric`, VMM buffers with FABRIC handles (the hosts of one UALink / UALoE pod). Every rank must set the same |
| `SGLANG_AMD_MONO_MUSE_K2_BFREE`, `_K2_RSKIP`, `_K2_RW_EARLY`, `_OG_SKEW` | 1 | default | K2: boundary CTAs take no router / pooler job; CTAs without a router job skip its weights; router weight loads before the x wait; skewed og LDS pitch |
| `SGLANG_AMD_MONO_MUSE_PEER_GAP`, `_DEV_GAP` | 8, 16 | default | sleep between re-polls of a peer / device-scope flag |
| `SGLANG_AMD_MONO_K3_SENT` | 3 | default | sentinel-word fin partials and unpooled rows |
| `SGLANG_AMD_MONO_K3_UNPW_BAR`, `_K3_PLAIN`, `_K3_BAL`, `_K3_FREP` | 1 | default | unpooler weights after a CTA barrier; plain loads of earlier launches' data; K-split rounds at 3-16 rows; fin buffer copies |
| `SGLANG_AMD_MONO_K3_XFIRST` | 1 | default | the ug's x loads go out ahead of the ug ring prologue |
| `SGLANG_AMD_MONO_MUSE_K2_RLOCAL`, `_MUSE_K3_BUDDY`, `_BND_DRES`, `_K3_FINQ`, `_K3_FINV`, `_K3_FSYM`, `_K3_UROT`, `_K3_MIDFIRST`, `_K3_FIN_GAP`, `_K3_BND_GAP`, `_K3_FFL_GAP`, `_K3_FCHUNK`, `_K3_UP3`, `_MUSE_LOOP_VERIFY` | 0 | off | opt-in alternative forms kept for A/B work (`MUSE_LOOP_VERIFY`: the persistent layer loop in DFLASH verify) |
| `SGLANG_AMD_MONO_K3_NOMATH`, `_K3_PROBE_TILES`, `_K3_PUBX`, `_K3_PUBXP` | off (4, 1, 1) | default | timing probes; `K3_NOMATH` and `K3_PROBE_TILES` below 4 give wrong results |
| `SGLANG_AMD_MONO_K3_UP3_GUARD`, `_K3_UGROT`, `_K3_WPAD`, `_K3_SPAD` | 0 | off | diagnostics (a bounds-checked `K3_UP3`, rotated ug item ranges) and bench-only weight / scale stride padding |
| `SGLANG_AMD_MONO_CKPT_SHARDS`, `_CKPT_PATH` | unset | unset | checkpoint guard: with `CKPT_SHARDS=<n>` startup refuses unless the index names exactly n shard files and every one exists and is listed (retried on transient read errors) |
| `SGLANG_AMD_MONO_MUSE_TRACE`, `_MUSE_PICKS`, `_MUSE_LAYERS` | unset | unset | stage stamps, routing log, layer subset: diagnostics only, never for serving |
| `SGLANG_AMD_MONO_CHECK`, `_CHECK_*` | off | off | check mode and its float64 comparisons (eager, graphs off) |

The SGLang knobs and their served values are in `env/c1_c8.env` and `env/c32.env`, and in the SGLang branch's
`amd/mi455x/tp4-serving/README.md`. The branch also carries opt-in SGLang knobs that were not served:

- `SGLANG_STREAM_EAGER_HEAD_TOKENS=N`: a streamed request is flushed every step until N of its tokens are sent (the
  first visible content after a held-back channel header); output tokens unchanged.
- `SGLANG_PF_EXTEND_FLY_STOCK=1`: the image's prefix-free FlyDSL extend (slower than the Triton extend on most
  shapes).
- `SGLANG_MUSE_FP8_JOINT_GFX1250`: changes numerics.
- `SGLANG_MUSE_SHARDED_PROJ_EXACT=1`: the bitwise sharded pooler, for tests.
- `SGLANG_MUSE_OPLOG`, `SGLANG_PF_KV_DUMP`: debug.

`SGLANG_MUSE_PREP_TRIM` is gone from the SGLang branch.

## Known limits

- TP4 serves 8 and 16 verify rows only. Above 2 running requests every decode step takes the stock path, so the
  c=32 gain is small.
- The numbers come from 900-928 s windows on one node, not from the official 3600 s run.
- Against InferenceX's MI355X TP8 results: c=1 trails on interactivity (632.4 vs 684.9 tok/s/user, 0.92x) and leads
  on throughput per chip (6,727 vs 3,845, 1.75x); c=8 against MI355X c=7: 652.9 vs 724.6 (0.90x) and 11,958 vs
  6,507 (1.84x); c=32 (the earlier code, mvp scenario) leads on interactivity (276.4 vs 209.2).
- c=32 was not re-measured on this code; its row and `env/c32.env` are those of the earlier c=32 run.
- The code is pinned to the 12-15 image's SGLang (`afeee9ccff`). The SGLang branch is a set of files over that
  commit, not a rebase onto newer SGLang.
- `SGLANG_MUSE_DRAFT_FULL_EMBED` costs vocab x hidden BF16 per GPU (about 3.1 GiB) of KV pool. Only c=1 / c=8 set it.
- `SGLANG_AMD_MONO_PEER_MEM=fabric` needs FABRIC handles from the HIP runtime and driver; set `ipc` where they are
  missing (every rank refuses together at startup otherwise).
- Many of the opt-in knobs above are development switches kept for A/B work. Remove them before proposing this
  upstream.
