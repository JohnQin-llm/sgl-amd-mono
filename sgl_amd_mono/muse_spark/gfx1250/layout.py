# SPDX-License-Identifier: Apache-2.0
"""Where the Muse Spark launches put their tasks and data, per step width.

Plain Python, evaluated at build time: which CTA runs each stage's tasks, the
scratch regions and the LDS sizes. Kept free of FlyDSL.
"""

import os

from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, pair_layout

# SGLANG_AMD_MONO_K1_XDAF (merged launches; default 0): the FFN boundary hands the next layer's K1 its x as tagged
# pairs (``k1_xmb``: pair i = x's bf16x2 word i, [token][HIDDEN / 2]), which K1's ring GEMV polls straight into its
# WMMA operands: no release, x flag or x load between the boundary's norm and K1's WMMAs (``ffn.stage_bnd``,
# ``pre_attn.stage_gemv_ring``). attn_out is still written (the four-launch form and the checks read it). 1: a
# lane waits on one pair spec first, then polls the rest; 2: every spec polled from the start (``pre_attn.x_poll``).
K1_XDAF = int(os.environ.get("SGLANG_AMD_MONO_K1_XDAF", "0"))
assert K1_XDAF in (0, 1, 2), K1_XDAF
# SGLANG_AMD_MONO_K1_XREP (with K1_XDAF; default 1): copies of the x pairs; K1 CTA b polls copy (b / K_PARTS) %
# K1_XREP (fewer device-scope readers a line: they serialize at the memory side)
K1_XREP = int(os.environ.get("SGLANG_AMD_MONO_K1_XREP", "1"))
assert K1_XREP in (1, 2, 4), K1_XREP
# SGLANG_AMD_MONO_MUSE_NEXTL_XS (NEXTL BND-XS, with K1_XDAF; default 0): the boundary hands x to the next layer's K1 as
# plain bf16x2 words in a sentinel region (``k1_xsn_s``: [parity][die][token][HIDDEN / 2] words, SENT = all ones; half
# a tagged pair's bytes) and writes one copy for each die; K1 CTA b polls its own die's copy ((b + c) & 7) >> 2, its
# first round at device scope. Parity = the x's layer & 1. Launch L re-arms parity L & 1 (the x K1(L) read in launch
# L - 1) at its K3 entry, off the x path (``layer.build_layer``); the host arms the region once (``arm_sent_regions``).
K1_XSN = os.environ.get("SGLANG_AMD_MONO_MUSE_NEXTL_XS", "0") == "1"
assert not K1_XSN or K1_XDAF, "NEXTL_XS: the K1_XDAF hand-off form only"
# SGLANG_AMD_MONO_MUSE_NEXTL_XSP (NEXTL row 1, with NEXTL_XS; default 0): K1's sentinel x poll keeps two rounds in
# flight (``Mailbox.poll_sent_words_pipe_x``): a round goes out about every half round trip, so a CTA sees the last
# token's x about half a poll period sooner. The same words, the same SENT test: bitwise.
K1_XSP = os.environ.get("SGLANG_AMD_MONO_MUSE_NEXTL_XSP", "0") == "1"
assert not K1_XSP or K1_XSN, "NEXTL_XSP: with NEXTL_XS=1"
# SGLANG_AMD_MONO_MUSE_BX (BX, merged launches with a next K1; default 0; in LayerBuild's key and symbol as bx): the layer
# boundary as one hand-off. No bnd task in K3 and no x hop: the next K1's GEMV CTAs read the unpooled rows (``unp``,
# tagged pairs: K3_SENT bit 2 off) for their own WMMA B columns and build x themselves; the bnd CTAs (``k1_late``'s
# first span, no GEMV tiles) are the "storers": wave w of storer s runs stage_bnd's thread work for token w % S on
# columns 512 p .. 512 p + 512, p = s 16 / S + w / S (stage_bnd's wave p), and puts its two wave sums (the post norm's,
# the pre-attention norm's) as tagged pairs into ``k1_bxs`` ([2][MAX_TOKENS][16]: slot, token, stage_bnd wave). Every
# K1 CTA sums a token's 16 wave sums in wave order (``block_sum``'s order) into the same rstd bits. Storers store the
# stream, attn_out and the aux row. Bitwise to the bnd form (``pre_attn.bx_x`` / ``bx_store``). Not with NEXTL_XS.
# 2: the GEMV CTAs wait for the first sums first (one polling wave a CTA, device scope) and then read their unpooled rows
# once (every storer has seen them land), instead of every wave of ~240 CTAs re-polling the peer-written rows.
# 3: as 2, the rows' read round with plain (cacheable) loads, only the stale pairs re-read at the peer region's scope:
# ~30 CTAs a K part read the same lines once, from the cache where the region is cached.
# 4: the storers (one reader a row line, as the bnd: the peer buffer is uncached, so ~30 readers a line serialize at
# memory) copy the rows they read, as they arrive, into ``k1_bxu`` (K1 scratch, cached: [MAX_TOKENS][HIDDEN / 2] pairs,
# K1's tag); the GEMV CTAs poll their columns there at device scope (the x hop's form, from the rows' landing on).
BX = int(os.environ.get("SGLANG_AMD_MONO_MUSE_BX", "0"))
assert BX in (0, 1, 2, 3, 4), BX
assert not BX or not K1_XSN, "BX replaces the bnd -> K1 x hand-off: not with NEXTL_XS"
BX_WAVES = 16  # stage_bnd's waves over a token's row (HIDDEN / 512): a token's wave sums in ``k1_bxs``
# SGLANG_AMD_MONO_MUSE_K1PR (merged launches' next K1, the ring form; default 0: off; in LayerBuild's key and symbol as
# pr): a paced K1 ring. A GEMV CTA keeps at most this many KB of its ring's async copies in flight (K1PR / (WAVES x a
# tile's wave bytes) tiles a wave, at least one), issuing a tile once its oldest landed, instead of every tile at K1
# entry (~160 KB a CTA, ~41 MB GPU-wide, landing during R8 / the boundary's hand-offs). The K3 unpool CTAs (they reach
# K1 right after their R8 pushes, with the least lead) issue unpaced. The same copies into the same slots: bitwise.
K1PR = int(os.environ.get("SGLANG_AMD_MONO_MUSE_K1PR", "0"))
assert K1PR >= 0, K1PR
# SGLANG_AMD_MONO_MUSE_BND2=1 (default 0; read at import, not in a key: a cache dir an arm): a merged launch's bnd
# task once a die at 8 rows (NEXTL_XS's sentinel x, K1_XDAF 2, the unpooled rows as tagged pairs: K3_SENT bit 2 off, CRFIX_DOMH).
# Token t's usual CTA (bnd0 + t) and CTA bnd0 + 8 + ((t + 4) & 7), whose XCD is 4 away (the other die under the plain dispatch),
# each poll the token's unpooled rows (the R8 landing, read by both) and run the same norms; each stores only its own die's copy
# of the sentinel x (``k1_xsn_s``), so no x store crosses the dies. The usual CTA alone stores attn_out / res / aux. The second
# CTAs take no K1 GEMV tiles (``layer.k1_late``: CRFIX_DOMH's class-2 K parts lose them as class 1 loses the boundary's). The
# same per-token math and stores: bitwise.
BND2 = os.environ.get("SGLANG_AMD_MONO_MUSE_BND2", "0") == "1"
assert not (BND2 and BX), "BND2 keeps the bnd task: not with BX"
assert not BND2 or (K1_XSN and K1_XDAF == 2), "BND2: the sentinel x (NEXTL_XS) with K1_XDAF 2"

TRACE_SLOTS = 96  # stage stamps a CTA (``device.stamp``, 32) and its waves' (``device.wstamp``), an int64 pair each
TRACE_LAYERS = 64  # stamp slots a layer: a trace region holds every layer's last launch
from sgl_amd_mono.muse_spark.gfx1250.config import (
    HEAD_DIM,
    HIDDEN,
    LOCAL_KV_HEADS,
    LOCAL_Q_HEADS,
    MAX_TOKENS,
    MOE_HIDDEN,
    MXFP4_GROUP,
    Q_K,
    QKVG_ROWS,
)

K1_XMB_PAIRS = MAX_TOKENS * HIDDEN // 2  # a copy of the K1_XDAF x pairs
# (XINS, 12-25) SGLANG_AMD_MONO_MUSE_K2_XINS=1 (with K2_XND; default 0; in K1Build's / K1TBuild's / LayerBuild's
# key and symbols): K2's xn task also stores the MX FP8 expert input (its code words, then its E8M0 scale words) as plain
# words in a sentinel region (``k1_xins_s``: [parity][die][token][XINS_W] words, SENT = all ones: four NaN codes / NaN
# scales, which a finite input never makes), and K3's PFX staging polls those words (every thread a few 16 B units) and
# writes them into its LDS columns: no xin flag, no copy round after it. Parity = the layer & 1; each die's xn copy
# (K2_XND) writes its die's rows and K3 reads its own die's. The K1 of layer l (a standalone K1, the L0 table front, or
# the merged launch l - 1's next K1) re-arms parity l & 1 from its k / v head and gate task CTAs before their tasks
# (``layer.k1_xins_task_rearm``, as ATTNX_OGS): after layer l - 2's K3 read it, before layer l's xn writes it (the launch
# boundary, or under NEXTL F-d the k1_done flags). The host arms the region once (``arm_sent_regions`` on the K1
# scratch). The same words reach the same LDS places: bitwise.
K2_XINS = os.environ.get("SGLANG_AMD_MONO_MUSE_K2_XINS", "0") == "1"
assert not K2_XINS or os.environ.get("SGLANG_AMD_MONO_MUSE_K2_XND", "0") == "1", "K2_XINS: with K2_XND (a copy a die)"
XINS_W = MOE_HIDDEN // 4 + MOE_HIDDEN // MXFP4_GROUP // 4  # a token's MX FP8 words: its codes, then its scales (1056)
XINS_WORDS = 2 * MAX_TOKENS * XINS_W  # (K2_XINS) one parity: both dies' copies
# SGLANG_AMD_MONO_MUSE_ATTNX_OGS (ATTNX; with ATTNX_RTE; default 0; in LayerBuild's / K1Build's key and the symbols as
# axo): the rte attention hands its og rows to K2's o tasks as plain bf16x2 words in a sentinel region (``k1_ogs_s``:
# [parity][token][Q_K / 2] words, SENT = all ones; half a tagged pair's bytes; no hint flags). Parity = the og's layer
# & 1. The K1 of layer l (a standalone K1, or the merged launch l - 1's next K1) re-arms parity l & 1 from its head /
# gate task CTAs before their tasks (``layer.k1_ogs_task_rearm``): after layer l - 2's K2 read it, before layer l's
# attention writes it (the launch boundary, or under NEXTL F-d the k1_done flags). The host arms the region once
# (``arm_sent_regions`` on the K1 scratch). Same words: bitwise to ATTNX_RTE.
ATTNX_OGS = os.environ.get("SGLANG_AMD_MONO_MUSE_ATTNX_OGS", "0") == "1"
OGS_WORDS = MAX_TOKENS * Q_K // 2  # (ATTNX_OGS) one parity's og words
# SGLANG_AMD_MONO_MUSE_CRFIX_PSN (CRFIX 12-25; default 0): a merged launch's K1 hands its K parts' fp32 partials to the
# head / gate tasks as plain words in a sentinel region (``k1_psn_s``: [parity][part][token][QKVG_ROWS] words, SENT = all
# ones; half a tagged pair's bytes), parity = K1's layer & 1. The tasks poll them (two rounds in flight), sum in slot
# order as today, and clear what they read back to SENT after their outputs and k1_done (s_wait_storecnt 0 before exit).
# The host arms the region once (``arm_sent_regions``). The standalone K1 and the L0 table front keep the tagged pairs.
K1_PSN = os.environ.get("SGLANG_AMD_MONO_MUSE_CRFIX_PSN", "0") == "1"
# SGLANG_AMD_MONO_MUSE_NEXTL_QP bit 1 (NEXTL QP; with NEXTL_FD; layer.NEXTL_QP is the same knob): the q head tasks also
# store their q rows as tagged pairs (``k1_qp``: [token][Q_K / 2] words, one pair a word, the K1's tag), which an F-d
# consumer's attention polls instead of the q head tasks' k1_done flags + a separate Q load
K1_QP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_NEXTL_QP", "0")) & 1 == 1
# SGLANG_AMD_MONO_MUSE_NEXTL_QP bit 4 (NEXTL KVP; with NEXTL_FD): the k / v head tasks also store the step's new tokens'
# fp8 K / V words (stage_head's fp8_pack4 words, as the cache holds them) as tagged pairs (``k1_kvp``, the K1's tag):
# head-major [kv head][K, V][token][HEAD_DIM / 4 words], one pair a word (a token's 16 pairs = one 128 B line). An F-d
# consumer's attention takes the new keys' rows from them instead of waiting for the k / v flags (the cache append and
# the flags stay, for the later reads). ``kvp_word`` is the index both sides use.
K1_KVP = int(os.environ.get("SGLANG_AMD_MONO_MUSE_NEXTL_QP", "0")) & 4 == 4
KVP_WORDS = LOCAL_KV_HEADS * 2 * MAX_TOKENS * (HEAD_DIM // 4)  # 4096 at TP8: 32 KB of pairs


def kvp_word(kvh, is_v, tk, d0):
    """(NEXTL KVP) the k1_kvp word of kv head ``kvh``'s K (``is_v`` 0) or V (1) dims d0 .. d0 + 3 (fp8) of token ``tk``."""
    return ((kvh * 2 + is_v) * MAX_TOKENS + tk) * (HEAD_DIM // 4) + d0 // 4


K1_XSN_WORDS = MAX_TOKENS * HIDDEN // 2  # (NEXTL_XS) one (parity, die) copy of the x words

# ---------------------------------------------------------------- K1 (pre_attn)
ROWS = 16  # projection rows a WMMA tile: the WMMA's M
TILE = 16  # tokens a WMMA B operand holds: a token tile
K_STEP = 32  # the bf16 WMMA's K
ROW_TILES = QKVG_ROWS // ROWS  # 144


def _k1_split():
    """(K parts, row tiles a task): the fewest K parts whose (part, row tile) units
    split evenly over the resident CTAs, a task's tiles within one row group, and each
    wave's K range a whole number of WMMA steps."""
    for kp in (1, 2, 4, 8, 16):
        units = ROW_TILES * kp
        if units % BLOCKS or ROW_TILES % (units // BLOCKS):
            continue
        if (HIDDEN // kp) % (WAVES * K_STEP):
            continue
        return kp, units // BLOCKS
    raise ValueError(f"no K1 split of {ROW_TILES} row tiles over {BLOCKS} CTAs")


K_PARTS, G_TILES = _k1_split()  # a task: G_TILES row tiles x one K part, one a CTA
G_ROWS = G_TILES * ROWS
PARTS = K_PARTS  # partial slots a (token, row)
PSN_WORDS = PARTS * MAX_TOKENS * QKVG_ROWS  # (CRFIX_PSN) one parity's partial words
K_PART = HIDDEN // K_PARTS
K_PER_WAVE = K_PART // WAVES  # each wave's contiguous K range of a part
K_STEPS = K_PER_WAVE // K_STEP  # WMMAs a wave a (row tile, token tile)
STEP_BATCH = K_STEPS  # one batch: a task's weights all in flight
GEMV_GROUPS = ROW_TILES // G_TILES
GEMV_TASKS = GEMV_GROUPS * K_PARTS  # exactly one a CTA
SECOND_TASKS = GEMV_TASKS - BLOCKS  # 0
HEAD_TASKS = LOCAL_Q_HEADS + 2 * LOCAL_KV_HEADS  # 20: a CTA a q, k or v head
GATE_TASKS = Q_K // HEAD_DIM  # 16: the gate rows' part sums, 64 rows a task
HT0 = 0  # the first head task's CTA (0..S-1 have 0 GEMV tiles, S..35 have 3 GEMV tiles)
GT0 = HT0 + HEAD_TASKS  # the first gate task's CTA
QT0 = GT0 + GATE_TASKS  # the first CTA with a second GEMV task (none: SECOND_TASKS 0)
ELEMS = 4  # a head task lane's dims: 16 lanes x 4 = HEAD_DIM, two RoPE pairs
TOKEN_LANES = 16
TOKENS_PER_PASS = THREADS // TOKEN_LANES  # 32 tokens a head / gate pass
ACC = 8  # fp32 accumulator elements a lane of a WMMA tile
RED_FLOATS = WAVES * WAVE * ACC  # one (row tile, token tile)'s accumulators in LDS
assert GEMV_GROUPS * G_ROWS == QKVG_ROWS and GEMV_TASKS == BLOCKS
assert HT0 >= 0 and QT0 <= BLOCKS
assert MAX_TOKENS % TILE == 0


def token_tiles(s: int) -> int:
    """The token tiles of a step of ``s`` rows (a GEMV accumulator each)."""
    return -(-s // TILE)


def token_passes(s: int) -> int:
    """The head / gate task passes of a step: TOKENS_PER_PASS tokens a pass."""
    return -(-s // TOKENS_PER_PASS)


def k1_scratch_layout() -> dict:
    """K1's scratch regions, name -> (byte offset, bytes), sized for MAX_TOKENS:
    the K parts' fp32 partials (a pair a (part, token, row)), in a merged
    launch a flag a token for its x, and in a persistent multi-layer loop a flag
    per head / gate CTA for K1 -> Attention hand-off."""
    return pair_layout(
        [
            ("k1_part", PARTS * MAX_TOKENS * QKVG_ROWS),
            ("k1_xflag", MAX_TOKENS * 8),
            ("k1_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS),
            ("k1_done", (HEAD_TASKS + GATE_TASKS) * 8),
        ]
        + ([("k1_xmb", K1_XREP * K1_XMB_PAIRS)] if K1_XDAF else [])
        + ([("k1_xsn_s", 4 * K1_XSN_WORDS // 2)] if K1_XSN else [])  # (NEXTL_XS) 2 parities x 2 dies of words, in pairs
        + ([("k1_ogs_s", 2 * OGS_WORDS // 2)] if ATTNX_OGS else [])  # (ATTNX_OGS) 2 parities of og words, in pairs
        + ([("k1_xins_s", 2 * XINS_WORDS // 2)] if K2_XINS else [])  # (K2_XINS) 2 parities x 2 dies, in pairs
        + ([("k1_psn_s", 2 * PSN_WORDS // 2)] if K1_PSN else [])  # (CRFIX_PSN) 2 parities of partial words, in pairs
        + ([("k1_qp", MAX_TOKENS * Q_K // 2)] if K1_QP else [])  # (NEXTL QP) the q rows as pairs, one a word
        + ([("k1_kvp", KVP_WORDS)] if K1_KVP else [])  # (NEXTL KVP) the new tokens' fp8 K / V words as pairs
        + ([("k1_bxs", 2 * MAX_TOKENS * BX_WAVES)] if BX else [])  # (BX) the two norms' wave sums, tagged pairs
        + ([("k1_bxu", MAX_TOKENS * HIDDEN // 2)] if BX == 4 else []),  # (BX=4) the storers' copy of the rows, pairs
        align=256,
    )


def scratch_bytes(layout: dict) -> int:
    return max(off + nbytes for off, nbytes in layout.values())


def k1_lds_floats(s: int) -> int:
    """K1's LDS floats at width ``s``: a reduction set a (row tile, token tile)."""
    return G_TILES * token_tiles(s) * RED_FLOATS


def k1_lds_bytes(s: int) -> int:
    return 4 * k1_lds_floats(s)


# ---------------------------------------------------------------- K-attn (attention)
GQA = 8  # query heads a KV head on a rank
ATTN_KEYS_PER_WAVE = (
    32  # keys a wave a chunk: two 16-key tiles, one 32-key PV WMMA step
)
ATTN_KEY_SPLITS = WAVES  # the waves share a task's keys
ATTN_CHUNK = ATTN_KEY_SPLITS * ATTN_KEYS_PER_WAVE  # keys a chunk of the task loop
ATTN_CHUNK_PAGES = ATTN_CHUNK // 16  # page ids a chunk
ATTN_KEY_TILES = ATTN_KEYS_PER_WAVE // 16  # 2
ATTN_V_STEPS = ATTN_KEYS_PER_WAVE // 32  # 32-key PV steps a wave: 1
ATTN_MAX_PARTS = 128  # partitions a request at most (the kernel sizes ``part`` to fit)
ATTN_RING_DEPTH = (
    2  # chunks of K / V a wave keeps in flight (async LDS copies, 4 KB a chunk)
)
ATTN_IDS = 2048  # page ids a task stages in LDS at once
ATTN_IDS_CHUNKS = (
    ATTN_IDS // ATTN_CHUNK_PAGES
)  # chunks whose page ids a task stages at once
ATTN_MERGE_GROUPS = (
    8  # level-1 merge jobs a (request, KV head, row tile) when it has more partitions
)
ATTN_Q_PITCH = HEAD_DIM + 8  # LDS pitch (bf16 elements): 16 B aligned rows
ATTN_V_PITCH = 40  # keys: a 32-key V^T sub-block's row
ATTN_PART_ROW = (
    4 + HEAD_DIM
)  # fp32 words a partial row: (m, l, pad, pad, O[64]), O 16 B aligned
ATTN_P_PITCH = ATTN_KEYS_PER_WAVE + 8  # bf16 elements, 16 B aligned
assert GQA * LOCAL_KV_HEADS == LOCAL_Q_HEADS


def attn_rows(q_len: int) -> int:
    """Rows a (request, KV head): the request's q_len rows x GQA heads."""
    return q_len * GQA


ATTN_PLAN_WORDS = 2 * (
    1 + MAX_TOKENS
)  # both layer kinds' plans (attention.PLAN_WORDS each)
# (K-attn lv bit 22, PRE) a CTA's staged prologue block: its waves' page-id registers (2 words a lane, 1024), then
# the task header (attention.PRE_HDR words); 1088 keeps each block 256 B aligned
ATTN_PRE_WORDS = 1088


def kattn_scratch_layout(tokens: int, q_len: int) -> dict:
    """K-attn's scratch (a "pair" is 8 bytes): the tasks' partial rows ((request, head,
    partition, row) x ATTN_PART_ROW fp32 words) and a flag a task, (request, head,
    first row tile, partition): the tasks of one partition's row tiles finish apart,
    so each has its own flag; the level-2 records
    ((request, head, row tile, group, row16) x ATTN_PART_ROW words) and a flag each."""
    R = tokens // q_len
    rows = attn_rows(q_len)
    tiles = (rows + 15) // 16
    part_words = R * LOCAL_KV_HEADS * ATTN_MAX_PARTS * rows * ATTN_PART_ROW
    l2_words = R * LOCAL_KV_HEADS * tiles * ATTN_MERGE_GROUPS * 16 * ATTN_PART_ROW
    return pair_layout(
        [
            ("attn_part", part_words // 2),
            ("attn_pflag", R * LOCAL_KV_HEADS * tiles * ATTN_MAX_PARTS),
            ("attn_l2", l2_words // 2),
            ("attn_l2flag", R * LOCAL_KV_HEADS * tiles * ATTN_MERGE_GROUPS),
            ("attn_trace", TRACE_LAYERS * BLOCKS * TRACE_SLOTS),
            # the step's attention plan (``attention.PLAN_WORDS`` int32 words a layer kind; last: the regions
            # before it keep their offsets)
            ("attn_plan", ATTN_PLAN_WORDS // 2),
            # (lv bit 22, PRE) every CTA's staged prologue block (``attention.run_kattn``); (lv bit 29, PI) the plan
            # launch's blocks of both layer kinds (``attention.run_attn_plan_pi``: kind 0 full, kind 1 sliding);
            # last: the regions before it keep their offsets
            ("attn_pre", 2 * BLOCKS * ATTN_PRE_WORDS // 2),
        ],
        align=256,
    )


def kattn_lds_bytes(nt: int) -> int:
    """The LDS of a task of ``nt`` row tiles: Q, then the larger of the chunk loop's
    K / V ring and page ids, and the key-split tree (they alias)."""
    qs = nt * 16 * ATTN_Q_PITCH * 2
    ring = (
        WAVES * ATTN_RING_DEPTH * (2 * ATTN_KEY_TILES * 16 * HEAD_DIM + 64)
    )  # (K, V) x 2 pages x 16 keys x 64 fp8 a chunk, the V skew
    ids = ATTN_IDS * 4
    comb = WAVES * nt * 16 * ATTN_PART_ROW * 4
    return qs + max(ring + ids, comb)
