"""The DFlash2 draft's D-attn launch on one gfx1250 GPU against the draft layer's
attention in torch: a block of 8 rows a request, 8 query heads a KV head of 128
dims (8 / tp KV heads a rank: TP 8 and TP 4), every block row sees the prefix's last ``window`` keys (the fp8
page-16 cache [slot, KV heads, 128]) and all 8 block keys (an encoder-only layer; their bf16 rows beside q, as
SGLang's extend K / V), page ids through
``req_to_token`` (per-token slots, pages contiguous); and that it compiles for the
served widths."""

import struct

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    ),
    reason="needs a gfx1250 GPU",
)

PAGES = 4096  # cache pages of the test's K / V planes (65k keys)
MAX_CTX = 8192  # req_to_token's row (tokens)
LAYER = 2


def _epoch(device, deadline_s=20.0):
    from sgl_amd_mono.common import guard

    e = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
    ticks = guard.deadline_ticks(deadline_s)
    lo = ticks & 0xFFFFFFFF
    e[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    e[guard.GUARD_DEADLINE + 1] = ticks >> 32
    return e


def _reference(
    qkv, k_cache, v_cache, req_to_token, req_pool, prefix_lens, ql, window, scale
):
    """Per request and head, in float64: softmax attention of each block row over the
    prefix's last ``window`` keys (from the fp8 cache) and the block's own keys (the
    bf16 k, v rows beside q, as SGLang's extend K / V; the cache's block slots unread)."""
    from sgl_amd_mono.muse_spark.gfx1250.draft_attn import GQA, HEAD_DIM

    rows = qkv.shape[0]
    kvh = k_cache.shape[1]
    QK = GQA * kvh * HEAD_DIM
    R = rows // ql
    out = torch.zeros(rows, QK, device=qkv.device, dtype=torch.float64)
    for r in range(R):
        ctx = int(prefix_lens[r])
        slots = req_to_token[int(req_pool[r]), :ctx].long()
        kidx = torch.arange(ctx, device=qkv.device)
        ok = (ctx - kidx) <= window if window else torch.ones(ctx, dtype=torch.bool, device=qkv.device)  # fmt: skip
        ok = torch.cat([ok, torch.ones(ql, dtype=torch.bool, device=qkv.device)])
        blk = qkv[r * ql : (r + 1) * ql].double()
        for h in range(kvh):
            K = torch.cat([k_cache[slots, h].double(), blk[:, QK + h * HEAD_DIM : QK + (h + 1) * HEAD_DIM]])  # fmt: skip
            V = torch.cat([v_cache[slots, h].double(), blk[:, QK + (kvh + h) * HEAD_DIM : QK + (kvh + h + 1) * HEAD_DIM]])  # fmt: skip
            for qpos in range(ql):
                t = r * ql + qpos
                qh = qkv[t, :QK].double().reshape(kvh, GQA, HEAD_DIM)[h]  # [8, 128]
                s = scale * (qh @ K.T)
                s = torch.where(ok[None, :], s, torch.full_like(s, float("-inf")))
                p = torch.softmax(s, dim=-1)
                out[t, h * GQA * HEAD_DIM : (h + 1) * GQA * HEAD_DIM] = (p @ V).reshape(
                    -1
                )
    return out


@pytest.mark.parametrize(
    "R,window,part,lens",
    [
        (1, 0, 256, [300]),
        (2, 2048, 256, [3000, 2200]),
        (4, 0, 1024, [5000, 17, 700, 2049]),
        (8, 2048, 0, None),  # the kernel sizes the partition
        (8, 2048, 0, [6000, 300, 8, 7000, 4096, 2048, 2047, 9]),
        (2, 2048, 0, [8000, 6000]),
        # short prefixes: the block's own keys carry most of the weight
        (1, 0, 0, [0]),
        (2, 0, 0, [1, 5]),
        (4, 2048, 0, [17, 60, 33, 2]),
        (8, 0, 0, [3, 64, 15, 16, 1, 40, 9, 24]),
    ],
)
@pytest.mark.parametrize("tp", [8, 4])
def test_dattn_matches_the_block_attention(R, window, part, lens, tp):
    o, ref = _dattn_case(R, window, part, lens, tp)
    got = o.double()
    assert not got.isnan().any(), "NaN in the attention output"
    err = (got - ref).abs()
    tol = ref.abs() * (1 / 32) + 2e-2
    bad = (err > tol).float().mean().item()
    assert bad == 0.0, f"{bad:.2%} of the outputs off (max err {err.max().item():.4f})"
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=-1).min().item()
    assert cos > 0.999, f"least row cosine {cos}"
    # vs the float64 attention: the prefix's P in bf16 (the PV WMMA) and the bf16 output;
    # the block's own K / V from the fp8 cache would be ~2e-2 at short prefixes
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 4e-3, f"relative L2 error {rel:.2e} vs the float64 attention"


@pytest.mark.parametrize(
    "R,window,part,lens",
    [(4, 0, 1024, [5000, 17, 700, 2049]), (8, 2048, 0, [6000, 300, 8, 7000, 4096, 2048, 2047, 9])],
)  # fmt: skip
@pytest.mark.parametrize("tp", [8, 4])
def test_dattn_ignores_the_cache_past_the_prefix(R, window, part, lens, tp):
    """The cache's slots past each request's prefix (the block's own, which D-pre may
    still be storing when a chunk's pages go out, and the last page's tail) hold NaN
    bytes: the output is the same bits as over the finite bytes there."""
    o, _ = _dattn_case(R, window, part, lens, tp, ref=False)
    o_nan, _ = _dattn_case(R, window, part, lens, tp, ref=False, poison=True)
    assert torch.equal(o.view(torch.int16), o_nan.view(torch.int16))


def _dattn_case(R, window, part, lens, tp, ref=True, poison=False):
    """(The launch's o, the float64 reference or None) of a case; ``poison``: the
    cache's slots that are no request's prefix hold fp8 NaN bytes (0x7F)."""
    from sgl_amd_mono.muse_spark.gfx1250 import draft_attn as D
    from sgl_amd_mono.muse_spark.gfx1250.layout import scratch_bytes

    KVH = D.local_kv_heads(tp)
    QK = D.GQA * KVH * D.HEAD_DIM
    ql = 8
    part = -(-part // D.CHUNK) * D.CHUNK  # (the kernel's partitions are whole chunks)
    torch.manual_seed(11 * R + window)
    dev = torch.device("cuda")
    bf = torch.bfloat16
    S = ql * R
    if lens is None:
        lens = [int(x) for x in torch.randint(0, 2600, (R,))]  # prefix lengths
    prefix = torch.tensor(lens, dtype=torch.int32, device=dev)
    # q, then the block's own k, v (D-pre's bf16 rows)
    qkv = torch.cat(
        [
            torch.randn(S, QK, device=dev) * 0.4,
            torch.randn(S, KVH * D.HEAD_DIM, device=dev) * 1.5,
            torch.randn(S, KVH * D.HEAD_DIM, device=dev),
        ],
        dim=1,
    ).to(bf)
    k_cache = (torch.randn(PAGES * 16, KVH, D.HEAD_DIM, device=dev) * 1.5).to(
        torch.float8_e4m3fn
    )
    v_cache = torch.randn(PAGES * 16, KVH, D.HEAD_DIM, device=dev).to(
        torch.float8_e4m3fn
    )
    # per-token slots: distinct pages a request, the rows at shuffled pool indices
    perm = torch.randperm(PAGES - 1, device=dev) + 1
    req_to_token = torch.zeros(R + 3, MAX_CTX, dtype=torch.int32, device=dev)
    req_pool = torch.randperm(R + 3, device=dev)[:R].to(torch.int64)
    at = 0
    for r in range(R):
        keys = lens[r] + ql
        n = (keys + 15) // 16
        assert at + n <= PAGES - 1, "the test's pages do not cover these lengths"
        pages = perm[at : at + n]
        slots = (pages[:, None] * 16 + torch.arange(16, device=dev)[None, :]).reshape(
            -1
        )[:keys]
        req_to_token[int(req_pool[r]), :keys] = slots.to(torch.int32)
        at += n
    if poison:
        keep = torch.zeros(PAGES * 16, dtype=torch.bool, device=dev)
        for r in range(R):
            keep[req_to_token[int(req_pool[r]), : lens[r]].long()] = True
        k_cache.view(torch.uint8)[~keep] = 0x7F
        v_cache.view(torch.uint8)[~keep] = 0x7F
    scale = D.HEAD_DIM**-0.5
    o = torch.full((S, QK), float("nan"), device=dev, dtype=bf)
    scratch = torch.zeros(
        scratch_bytes(D.dattn_scratch_layout(S, ql, tp)), dtype=torch.uint8, device=dev
    )
    epoch = _epoch(dev)
    launch = D.build_dattn(D.DAttnBuild(tokens=S, q_len=ql, tp=tp))
    scale_bits = struct.unpack("i", struct.pack("f", scale))[0]
    for step in range(2):
        launch(
            qkv.data_ptr(), o.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
            req_to_token.data_ptr(), MAX_CTX, req_to_token.numel() * 4, req_pool.data_ptr(), 1,
            prefix.data_ptr(), 0, ql, window, part, scale_bits, scratch.data_ptr(), epoch.data_ptr(), LAYER,
            stream=torch.cuda.current_stream(),
        )  # fmt: skip
        epoch[0] += 1
    torch.cuda.synchronize()
    if not ref:
        return o, None
    return o, _reference(
        qkv, k_cache, v_cache, req_to_token, req_pool, prefix, ql, window, scale
    )


@pytest.mark.parametrize("tp", [8, 4])
@pytest.mark.parametrize("rows", [8, 16, 32, 64])
def test_widths_compile(rows, tp):
    from sgl_amd_mono.muse_spark.gfx1250 import draft_attn as D
    from sgl_amd_mono.muse_spark.gfx1250.runner import compile_only

    compile_only(D.build_dattn(D.DAttnBuild(tokens=rows, q_len=8, tp=tp)))
