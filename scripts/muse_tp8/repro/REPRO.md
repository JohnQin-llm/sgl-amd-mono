# md3: the NEXT candidate for Muse Spark Open 816B TEP8 c=1 (not yet measured end to end)

This commit carries the md3 serving tree exactly as staged for Train-3, plus everything needed to start, check and
measure it. Status on 2026-12-24: **NEXT**. md3 is bitwise and faster on np8 layer benches [M]. It has no served
end-to-end number yet. Train-3 runs it on the second 2 x 4 MI455X pair, in this order: control (the T-H1s tree) ->
md3-only -> xfab probe -> md3 + xfab. The served recipe stays T-H1s (branch yyq/tep8-th1s-served) until md3 wins a
served run.

## What md3 is

- md3 is MONO-A's layer word on sgl-amd-mono yyq/mono-a 46c4ed3 (rel1 6a64099 + 27 TP8L commits + 16 MONO-A commits).
- What it changes:
  - the I-cache prefetch really enabled (PFEN: MODE.SCALAR_PREFETCH_EN at entry, IPF_KB 16,8);
  - one-wave ss polls (SS1W);
  - two poll rounds in flight (PIPE2 7);
  - K1 heads streamed (K1_HPFN / HSPLIT 4 / HGAP 2 / HPIPE);
  - the K3 bnd join / fin-late / no-release changes;
  - per-site poll gaps.
- 15 switches change against the served base word. All are knob-gated: with the knobs off the objects equal the served
  base, 13/13 [M CPU].
- The word lives in the tree's own `scripts/muse_spark_tp4/env/mono_tep8.env` (77c524bde43a, 59 SGLANG_AMD_MONO_ lines =
  `repro/results/md3_word59.txt`, 84f725eda2fa). `launch_tep8.sh` sources it after every session env, so no other env file
  can override it.
- The tree also carries the fixed xfab files of sgl-amd-mono yyq/drh-xfab-ag 54476c8: eager calls take the compiled fast
  path. xfab stays off unless `SGLANG_AMD_MONO_XFAB=1`.

## Evidence so far [M], np8 (2 x 4 MI455X), all bitwise against the base

| bench | context | base | md3 | delta (us/layer) | noise / A-A |
|---|---|---|---|---|---|
| lr8 ABBA, sliding, 16 layers, chain + graph lrcmp SAME | 32768 | 69.53 / 69.47 | 67.83 / 67.79 | **-1.69** | A-A 0.06 |
| mb8 cyc8 kit, 24 layers, served mix (18 sliding + 6 full) | 120720 | 73.59 | 69.88 | **-3.71** | 0.35 |
| mb8 cyc8 kit, sliding only | 120720 | 68.40 | 67.14 | -1.26 | 0.20 |
| mb8 cyc8 kit, full only | 120720 | 76.88 | 76.81 | -0.07 (noise) | 0.23 |

Expected served effect [E]:
- Sliding-only basis: about -58 us a cycle, P90 about +8 tok/s/user.
- If the mix-only part also holds in serving: about -220 us a cycle, P90 about +30.
- Train-3's keep bar is a cycle median <= control - 0.060 ms, with REF / SREF / GSM8K-200 equal to the control.

## Pairing

- **SGLang.** Pairs with sglang-amd commit `9a968fc5a0d22df8110dc461e79288d13316b6db` (local branch
  `yyq/tep8-th1s-served`), whose 54 `python/sglang` files are exactly `repro/sglang_overlay/`. This is the same SGLang
  as T-H1s.
- **Image.** `lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215`.
- **Parent.** This commit sits on the mi455x/tp4-mono commit that adds `tools/tep8/` (infra snapshot);
  `run/verify_snapshot.sh` ignores that dir. Not pushed: md3 goes on mi455x/tp4-mono only after Train-3 keeps it.

## What this commit contains

| path | what |
|---|---|
| (everything outside `scripts/muse_tp8/repro/`) | The staged md3 serving tree `monoa_md3srv2_46c4ed3`: 46c4ed3 + `env/mono_tep8.env` = the md3 word + the 5 xfab files of 54476c8 (`xfab.py` 8e2a4fa19079, `xfab_kernels.py` 40e4409dc790, `xfab_layout.py` 645cef059ad8, `test/kernels/xfab_cpuc.py`, `test/kernels/xfab_probe.py` d7d42198124f) + `sgl_amd_mono-0.1.0.dev0.dist-info` + `TREE_ID`. `launch_tep8.sh` (c637ae533765) and `env/sglang.env` (802fce18352e) are unchanged from the served tree. |
| `repro/sglang_overlay/` + `sglang_overlay.files.md5` | The same 54-file SGLang overlay as T-H1s (Train-3 serves md3 on the T-H1s SGLang). |
| `repro/env/` | As T-H1s. The md3-only step uses `bstack_th1_noh1.env` (no XFAB lines); the md3 + xfab step uses `bstack_th1.env`. |
| `repro/run/` | As T-H1s: `apply_overlay.sh`, `launch_node.sh`, `cache_digest.sh`, `bench_c1.sh`, `gsm8k200.sh`, `verify_snapshot.sh`. |
| `repro/tools/` | `sbench.py` (bench); the Train-3 arm gate `md3gate.py` (d042df758b5d) with its pin `md3_word59.txt`; `objinfo.py` (3ac8aedc17b0: lists each cached code object's symbol, VGPR, spill, scratch); `cpuc_tg_srv.py` (CPU pre-build of the 9 served layer keys; scrubbed copy of 3acddaca8cd5). |
| `repro/measured/` | The session and helper scripts as in the T-H1s snapshot (scrubbed copies). The Train-3 chain itself is still being written; it is not here. |
| `repro/results/` | `served_md3_NOTE.txt`: the kit's note, with the CPU-gate results (scrubbed). Also the served tree's md5 list, `md3_word59.txt` and `neutralised_lines.txt`. |

## Provenance and verification

- This snapshot equals the staged tarball `monoa_md3srv2_46c4ed3.tgz` (md5 ea9034086831eb186a0fcaf392905b78, 567 files)
  **except**:
  - the added `scripts/muse_tp8/repro/` dir;
  - 8 comment / docstring lines where a host label was replaced (no code change). They are listed in
    `results/neutralised_lines.txt`: `sgl_amd_mono/common/xfab.py:61,66`, `sgl_amd_mono/muse_spark/ckpt_guard.py:10`,
    `sgl_amd_mono/muse_spark/gfx1250/stages/ffn.py:180,191,322,354,357`.
- Its parent is the fork's `mi455x/tp4-mono` 812cfcd. The exact staged tree with its full history is on the local,
  unpushed provenance branch `yyq/tep8-md3-served-hist` (3f706751655e817e6147eb10137d8ce2c6d46256, parent 46c4ed3).
- To verify:

```bash
git archive <this-sha> | tar -x -C /tmp/md3 && bash /tmp/md3/scripts/muse_tp8/repro/run/verify_snapshot.sh /tmp/md3
```

## Reproduce

Everything runs on 2 nodes with 4 MI455X each, in the image `lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215`
(sha256:335bbec778cb; SGLang afeee9ccff, aiter 58b43527), with FlyDSL 0.5.0 (the cp312 wheel installed with
`pip install --target <dir>`, passed as FLYDSL_PYLIB). Use a cache dir of its own (`repro.conf`:
srv8md3_B_monoa_md3srv2_46c4ed3), never the T-H1s cache.

```bash
# 0. on BOTH nodes: this commit, the checkpoints, a fresh container
git clone <fork-url> sgl-amd-mono && cd sgl-amd-mono && git checkout <this-sha>
docker run -d --name tep8 --init --ulimit core=0 --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined --security-opt label=disable \
  --shm-size 64g -v <816B checkpoint>:/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4:ro \
  -v <DFlash2 checkpoint>:/models/Muse-Spark-Open-DFlash2:ro -v $PWD:/mono -v <local disk>:/k \
  lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 sleep infinity
docker exec -it tep8 bash

# 1. on BOTH nodes: the SGLang overlay (54 files, md5-checked)
bash /mono/scripts/muse_tp8/repro/run/apply_overlay.sh

# 2. md3 word check before the start: all 59 pinned lines must be present (FDR_C1=2 from the SGLang env is the only extra)
export NCCL_SOCKET_IFNAME=<front-end NIC> DIST_INIT=<node-0 front-end IP>:30080 FLYDSL_PYLIB=/k/pylib CACHE_ROOT=/k/cache
DRY_RUN=1 NODE_RANK=0 bash /mono/scripts/muse_tp8/repro/run/launch_node.sh | grep '^SGLANG_AMD_MONO_' | sort > /k/word_n0.txt
grep -v -x -F -f /k/word_n0.txt /mono/scripts/muse_tp8/repro/results/md3_word59.txt && echo "WORD FAIL" || echo "WORD OK"

# 3. start both nodes (md3-only: the default SGLENV env/bstack_th1_noh1.env)
NODE_RANK=0 bash /mono/scripts/muse_tp8/repro/run/launch_node.sh > /k/server_n0.log 2>&1 &      # node 0
NODE_RANK=1 bash /mono/scripts/muse_tp8/repro/run/launch_node.sh > /k/server_n1.log 2>&1 &      # node 1

# 4. one FlyDSL cache on both nodes: after the first (compiling) start, stop both, copy node 0's cache dir over node 1's,
#    and check that both print the same digest. Then do the timed start.
bash /mono/scripts/muse_tp8/repro/run/cache_digest.sh /k/cache/srv8md3_B_monoa_md3srv2_46c4ed3

# 5. arm proof after the start
grep -c 'monokernel first launch: waited' /k/server_n0.log                                        # 4 a node (46c4ed3 only)
PYTHONPATH=/k/pylib python3 /mono/scripts/muse_tp8/repro/tools/objinfo.py /k/cache/srv8md3_B_monoa_md3srv2_46c4ed3 \
  | grep muse_spark_layer_ | grep -v -e _ipf16_8_ -e _pe1_ | head      # empty = every layer object carries md3's key bits
grep 'via P2P/CUMEMMNNVL' /k/server_n0.log | grep -c '3\[3\] -> 4\[0\]'; grep -c 'via NET' /k/server_n0.log   # want > 0 / 0

# 6. bench (node 0) and GSM8K-200 (restart both nodes with SIM=0, then on node 0)
SERVER_LOG=/k/server_n0.log OUT=/k/sbench_md3 bash /mono/scripts/muse_tp8/repro/run/bench_c1.sh
GSM8K_DATA=<GSM8K test.jsonl> bash /mono/scripts/muse_tp8/repro/run/gsm8k200.sh

# md3 + xfab (Train-3's last step): SGLENV=/mono/scripts/muse_tp8/repro/env/bstack_th1.env on both nodes, after the
# xfab probe test/kernels/xfab_probe.py passes on 8 ranks
```

`tools/md3gate.py --mode md3 --step <step log dir> --control <control step log dir> --expect-cache <canon cache md5 list>`
is Train-3's fail-closed gate. It expects the session's per-step log layout (see its docstring).

## Known pitfalls

- All of T-H1s's pitfalls apply: TCP instead of the fabric, NCCL_MIN_NCHANNELS=112 from the image, the pinned KV pool
  (`--max-total-tokens 14647408`), one cache on both nodes, GSM8K / REF only with SIM=0, the EP8 MoE tile table, and
  the 5 s deadlines.

- Never pair this tree with the old mono env files that set K1_HGAP 0, ATTN_LV 4676415325247 or FOLD_*. This tree's
  `env/mono_tep8.env` is the md3 word, and `launch_tep8.sh` sources it last.
- The L0 / L61 kind-less layer object (0a6690d92021) has no np8 run. Only Train-3's REF / SREF against the control
  checks it.
- Bitwise claim: REF / SREF / GSM8K-200 must equal the control's at the same phase order. Any deadline or give-up line
  means revert.
