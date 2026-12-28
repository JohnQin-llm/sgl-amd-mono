# TEP8 c=1 configuration of 2026-12-27: Muse Spark Open 816B on 2 x 4 MI455X

`../c1_best_1226` plus five switches (`arm.env`) and block verification of the draft tokens:

| switch | what | numerics |
|---|---|---|
| `SGLANG_AMD_MONO_MUSE_FP8R=1` | pooler + unpooler as W8A16 (E4M3, a scale a row), replicated on every rank | error and routing flips at or below a per-channel FP8 form's on 384 judge cells |
| `SGLANG_AMD_MONO_MUSE_DL0T=1` | the draft kernel's layer-0 front from a per-token table | bitwise |
| `SGLANG_AMD_MONO_MUSE_FP8QKV=1` | K1's qkv_proj as W8A16 | at or below a per-channel FP8 form on 384 cells |
| `SGLANG_AMD_MONO_ATTN_LV` bit 35 | full-layer attention on the FP8 cache bytes, Q as two E4M3 terms | attention-output relative RMS 2.3e-3 on 192 full-layer cells |
| `SGLANG_MUSE_VFOLD=15` (SGLang) | glue folds around the step | bitwise |
| `--speculative-use-block-verification` | block verification on the sparse verify's top-k support | sampled verify only |

## Result [M]

AgentX c=1 (`semianalysis_cc_traces_weka_062126`), simulated acceptance 4.18 (the block verifier's golden AL at 8 draft
tokens): P90 1,005.9 tok/s/user over a short AgentX window; the estimate for the official 3,600 s window is about 965
(946-1046). 3,545 tok/s/chip, cycle 4.171 ms, TTFT P90 0.46 s, 0 errors. GSM8K-200 0.955 (real acceptance). Measured on
`lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215` with the paired SGLang changes, FlyDSL 0.5.0. The 2026-12-27
image's manual c=1 commands run its FlyDSL 0.5.5; the validated configuration is 0.5.0.

## Run (both nodes unless noted)

```bash
R=<this checkout>/scripts/muse_tp8/repro/c1_best_1227
pip install -q --no-deps --target /w/pylib flydsl==0.5.0
export NODE_RANK=<0|1> DIST_INIT=<node-0 IP>:30080 NCCL_SOCKET_IFNAME=<front-end NIC> FLYDSL_PYLIB=/w/pylib SIM=1
bash $R/launch_node.sh > /w/server_n$NODE_RANK.log 2>&1 &

# node 0, once /health answers: the short-request warm-up twice, then the official 3,600 s AgentX window
bash $R/../c1_best_1226/warmup.sh && bash $R/../c1_best_1226/warmup.sh
AIPERF=<AgentX harness aiperf> OUT=/w/agentx_c1 bash $R/bench_agentx.sh

# GSM8K-200 (node 0): restart both nodes with SIM=0, then
GSM8K_DATA=<GSM8K test.jsonl> bash $R/../run/gsm8k200.sh
```

`DRY_RUN=1 bash $R/launch_node.sh` prints the resolved environment and server command without starting anything.
