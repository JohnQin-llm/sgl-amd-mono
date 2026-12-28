# SPDX-License-Identifier: Apache-2.0
"""The shapes the Muse Spark gfx1250 kernels are built for: one rank at TP ``TP`` / EP ``TP``."""

import os

from sgl_amd_mono.muse_spark import TP  # noqa: E402  the TP size (attention TP, expert EP): 8, or 4 (4 MI455X, SPX)

assert TP in (4, 8), TP
HIDDEN = 8192
HEAD_DIM = 64
LOCAL_Q_HEADS = 128 // TP  # 16 at TP8, 32 at TP4
LOCAL_KV_HEADS = 16 // TP  # 2 at TP8, 4 at TP4
Q_K = LOCAL_Q_HEADS * HEAD_DIM  # the q, o_gate and attention-output widths: 1024 at TP8, 2048 at TP4
KV_K = LOCAL_KV_HEADS * HEAD_DIM  # 128 at TP8, 256 at TP4
# the fused projection's rows: q | k | v | gate (QKVOGateParallelLinear's order)
Q_OFF = 0
K_OFF = Q_K
V_OFF = K_OFF + KV_K
G_OFF = V_OFF + KV_K  # 1280 at TP8, 2560 at TP4
HEAD_ROWS = G_OFF  # the rows the head tasks finish: q | k | v
QKVG_ROWS = G_OFF + Q_K  # q | k | v | o_gate rows of the fused projection: 2304 at TP8, 4608 at TP4
EXPERTS = 256
LOCAL_EXPERTS = EXPERTS // TP  # whole experts a rank (EP = TP): 32 at EP8, 64 at EP4
TOP_K = 8
MOE_HIDDEN = 4096  # the pooled width between the pooler and the unpooler
INTER = 4096  # an expert's intermediate width (whole: EP keeps expert TP at 1)
MXFP4_GROUP = 32
WINDOW = 2047  # a sliding layer attends to sliding_window - 1 keys
PAGE = 16
RMS_EPS = 1e-5
POST_EPS = 1e-8
ROUTE_EPS = 1e-15
ROUTER_MULT = 0.17677669529663687
ROUTE_SCALE = 1.0
QK_SCALE = 5.4730064863875  # applied to q after its per-head norm
SOFTMAX_SCALE = HEAD_DIM**-0.5
LOG2E = 1.4426950408889634
GATE_TEMPERATURE = 0.3
LAYERS = 62
LAYER_SLOTS = 128  # mailbox tags: step * LAYER_SLOTS + layer + 1
MAX_TOKENS = 64  # C8 x 8 draft tokens
# SGLANG_AMD_MONO_MUSE_FP8R=1: the pooler and the unpooler as W8A16 (E4M3 codes, an fp32 scale a row), replicated on
# every rank: K2 streams the whole pooler on every CTA with every expert's router logits local (runner.K2_RLOCAL 32),
# and K3 unpools whole rows on every CTA (ffn.UNP_FULL). The codes decode to bf16 exactly; each output row is scaled
# once, after its whole K sum, before the bf16 rounding.
FP8R = os.environ.get("SGLANG_AMD_MONO_MUSE_FP8R", "0") == "1"
# SGLANG_AMD_MONO_MUSE_FP8QKV=1: K1's q | k | v | o_gate projection as W8A16 in the same form, in contiguous blocks
# (fp8_quant.pack_fp8_qkv_gfx1250).
FP8QKV = os.environ.get("SGLANG_AMD_MONO_MUSE_FP8QKV", "0") == "1"
assert not FP8QKV or TP == 8, "SGLANG_AMD_MONO_MUSE_FP8QKV: TP 8 (one WMMA step a wave)"
K1W = 2 if FP8QKV else 0  # K1's weight form in the kernel keys: 0 the model's bf16 rows, 2 E4M3 blocks
# The widths the monokernels serve: rows = rows a request (1 for plain decode, the draft tokens for a
# speculative verify) x running requests. Default: every plain decode step of one to sixteen requests, a row a
# request and a kernel set a batch size. SGLang captures a decode graph a width and drops its own sizes below the
# widest, so a batch size without a width runs the next width's kernels with padded rows, and a padded row costs
# about what a real one does (the replay leaves its token id as it was: it routes to experts of its own).
# SGLANG_AMD_MONO_MUSE_WIDTHS picks them (fewer widths: a shorter first start). The draft's kernels take 16 rows
# at most (``draft.DRAFT_WIDTHS``).
WIDTHS = tuple(
    int(x)
    for x in os.environ.get(
        "SGLANG_AMD_MONO_MUSE_WIDTHS", "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"
    ).split(",")
)
assert all(w in (*range(1, 17), 32, 64) for w in WIDTHS) and WIDTHS, WIDTHS
assert not FP8R or TP == 8, "SGLANG_AMD_MONO_MUSE_FP8R: TP 8 (TP 4's replicated unpool is K3_UP3's ring form)"
