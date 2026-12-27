"""The DFlash2 draft's D-draft launch (its five layers, each D-pre -> D-attn -> D-post ->
D-MLP in one launch, then the final norm) on one gfx1250 GPU (a TP group of one, at
the shapes of a rank of TP 8 and TP 4) against the same chain in torch with the
kernels' rounding points: bf16 at h, hc, qkv, the normed / rotated q and k, P, o,
the rank partials, attn_out, g, u, a and out; fp8 K / V in the cache; the GEMVs'
fp32 sums as exact as fp64 makes them. And a captured launch replayed on new inputs
against the eager launch."""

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

PAGES = 2048  # cache pages of a layer's K / V planes
MAX_CTX = 4096  # req_to_token's row (tokens)
MAX_POS = 8192
EPS = 1e-5


def _epoch(device, deadline_s=30.0):
    from sgl_amd_mono.common import guard

    e = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
    ticks = guard.deadline_ticks(deadline_s)
    lo = ticks & 0xFFFFFFFF
    e[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    e[guard.GUARD_DEADLINE + 1] = ticks >> 32
    return e


GEMV_DT = [torch.float64]


def _gemv(x, w):
    """bf16 x [S, K] @ bf16 w [N, K]^T, the fp32 sums as exact as fp64 (``GEMV_DT``)."""
    return (x.to(GEMV_DT[0]) @ w.to(GEMV_DT[0]).T).float()


def _conv32(x, delta, base, D):
    rows = x.shape[0]
    xb = x.reshape(rows, D.GROUPS, D.GROUP)
    c = base.float().reshape(1, D.TAPS, D.GROUPS, D.GROUP) + delta.reshape(
        rows, D.TAPS, D.GROUPS, 1
    )
    pos = torch.arange(rows, device=x.device) % D.BLOCK
    prev = torch.cat([torch.zeros_like(xb[:1]), xb[:-1]], 0) * (pos >= 1).view(-1, 1, 1)
    return (c[:, 0] * xb + c[:, 1] * prev).reshape(rows, D.H)


def _nf(xf):
    """(``DFR`` N) a row's 1 / rms (the kernel's norm factor, from the rows' fp32 values) as a [rows, 1] column."""
    return torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)


def _rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(
        torch.bfloat16
    )


def _pre(res2, w, slots, positions, cos_sin, D, tp):
    """D-pre from what its norm reads (the fp32 sum x + res, or x itself in the first
    layer): (coef fp32 [S, 2, TAPS, GROUPS], q bf16 [S, Q_K], k bf16 [S, KVH, 128], v
    bf16 [S, KVH, 128])."""
    from sgl_amd_mono.muse_spark.gfx1250 import draft_attn_half as DH

    bf = torch.bfloat16
    S = res2.shape[0]
    QH, KVH = DH.q_heads(tp), DH.kv_heads(tp)
    h = _rms(res2, w["w_in"])
    coef = _gemv(h, w["w_kpa"]).reshape(S, 2, D.TAPS, D.GROUPS)
    hc = _conv32(h.float(), coef[:, 0], w["base_a"][0], D).to(bf)
    heads = _gemv(hc, w["w_qkv"]).to(bf).float().reshape(S, QH + 2 * KVH, 128)
    inv = torch.rsqrt(heads.pow(2).mean(-1, keepdim=True) + EPS)
    wn = torch.stack([w["q_norm"]] * QH + [w["k_norm"]] * KVH).float()
    n = (heads[:, : QH + KVH] * inv[:, : QH + KVH] * wn[None]).to(bf).float()
    cs = cos_sin[positions.long()].float()
    cos, sin = cs[:, None, :64], cs[:, None, 64:]
    x1, x2 = n[..., :64], n[..., 64:]
    rot = torch.cat([(x1 * cos - x2 * sin).to(bf), (x2 * cos + x1 * sin).to(bf)], -1)
    return (
        coef,
        rot[:, :QH].reshape(S, QH * 128),
        rot[:, QH:],
        heads[:, QH + KVH :].to(bf),
    )


def _fp8(t):
    return t.float().clamp(-448, 448).to(torch.float8_e4m3fn)


def _attn(qkv, kc, vc, ctx, r2t, rp, scale):
    """Every block row over the whole prefix (the fp8 cache, P bf16) and the block's own
    keys (the bf16 k, v rows beside q in ``qkv``, as SGLang's extend K / V; P fp32), o bf16."""
    S = qkv.shape[0]
    KVH = kc.shape[1]
    QK = KVH * 8 * 128
    o = torch.zeros(S, QK, device=qkv.device)
    for r in range(S // 8):
        n = int(ctx[r])
        sl = r2t[int(rp[r]), :n].long()
        blk = qkv[r * 8 : r * 8 + 8].float()
        for h in range(KVH):
            K = torch.cat([kc[sl, h].float(), blk[:, QK + h * 128 : QK + (h + 1) * 128]])  # fmt: skip
            V = torch.cat([vc[sl, h].float(), blk[:, QK + (KVH + h) * 128 : QK + (KVH + h + 1) * 128]])  # fmt: skip
            for t in range(r * 8, r * 8 + 8):
                qh = qkv[t, :QK].float().reshape(KVH, 8, 128)[h]
                p = torch.softmax(scale * (qh @ K.T), -1)
                p = torch.cat([p[:, :n].to(torch.bfloat16).float(), p[:, n:]], -1)
                o[t, h * 1024 : (h + 1) * 1024] = (p @ V).reshape(-1)
    return o.to(torch.bfloat16)



def _cp_coef(scratch, region, S, D):
    """(``FDR_CP``) a projection's coefficients [S, COEF_ROWS]: no reduce writes them, so they are its K parts'
    partials (scratch ``region`` (offset, bytes): [K part][token][row] pairs) summed in part order from part 0,
    as the kernel's readers sum them (``draft_mlp.cp_sum``)."""
    from sgl_amd_mono.muse_spark.gfx1250.config import MAX_TOKENS

    off, nbytes = region
    pairs = scratch[off : off + nbytes].view(torch.int32).reshape(-1, 2)
    parts = pairs[: D.K_PARTS * MAX_TOKENS * D.COEF_ROWS, 0].contiguous().view(torch.float32)
    parts = parts.reshape(D.K_PARTS, MAX_TOKENS, D.COEF_ROWS)[:, :S]
    v = parts[0].clone()
    for kp in range(1, D.K_PARTS):
        v = v + parts[kp]
    return v

def _post(o, coef, w, D):
    d = _gemv(o, w["w_o"]).to(torch.bfloat16).float()
    return _conv32(d, coef[:, 1], w["base_a"][1], D).to(torch.bfloat16)


def _mlp(res2, attn_out, w, D, tp, kernel_coef=None):
    """D-MLP: (out, res_out, coef [S, COEF_ROWS]); ``kernel_coef`` (fp32 [S, COEF_ROWS]):
    the coefficients the convolutions take instead of torch's (the launch's own)."""
    bf = torch.bfloat16
    S = res2.shape[0]
    I = D.inter(tp)
    # the norm reads the fp32 sum, res' its rounding
    s3 = res2.float() + attn_out.float()
    res3 = s3.to(bf)
    h = _rms(s3, w["w_post"])
    coef_ref = _gemv(h, w["w_kp"])
    coef = (coef_ref if kernel_coef is None else kernel_coef).float()
    coef = coef.reshape(S, 2, D.TAPS, D.GROUPS)
    hc = _conv32(h.float(), coef[:, 0], w["base"][0], D).to(bf)
    gu = _gemv(hc, w["w_gu"])
    g, u = gu[:, :I].to(bf).float(), gu[:, I:].to(bf).float()
    a = (torch.nn.functional.silu(g).to(bf).float() * u).to(bf)
    dd = _gemv(a, w["w_down"]).to(bf).float()
    return _conv32(dd, coef[:, 1], w["base"][1], D).to(bf), res3, coef_ref


def _layer(
    x, res, first, w, kc, vc, ctx, r2t, rp, slots, positions, cos_sin, scale, tp
):
    """One draft layer in torch: (out, res_out); writes the block's K / V into kc / vc."""
    from sgl_amd_mono.muse_spark.gfx1250 import draft_mlp as D

    s2 = x.float() if first else res.float() + x.float()
    res2 = s2.to(torch.bfloat16)
    coef, q, k, v = _pre(s2, w, slots, positions, cos_sin, D, tp)
    kc[slots.long()] = _fp8(k)
    vc[slots.long()] = _fp8(v)
    qkv = torch.cat([q, k.reshape(q.shape[0], -1), v.reshape(q.shape[0], -1)], 1)
    o = _attn(qkv, kc, vc, ctx, r2t, rp, scale)
    return _mlp(res2, _post(o, coef, w, D), w, D, tp)[:2]


def _metrics(got, ref, rtol, atol):
    got, ref = got.float(), ref.float()
    bad = ((got - ref).abs() > rtol * ref.abs() + atol).float().mean().item()
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=-1).min().item()
    return bad, cos


def _close(got, ref, rtol, atol, what, bad_max, cos_min):
    bad, cos = _metrics(got, ref, rtol, atol)
    assert bad < bad_max and cos >= cos_min, (
        f"{what}: {bad:.3%} off, least row cosine {cos:.5f}"
    )


class _Draft:
    """One rank's D-draft launch (a TP group of one, the shapes a rank's of TP ``tp``):
    random weights, caches, a request's prefix a block, its buffers."""

    def __init__(self, rows, tp, seed):
        from sgl_amd_mono.common import guard
        from sgl_amd_mono.common.peer import PeerBuffer
        from sgl_amd_mono.muse_spark.gfx1250 import draft_attn as DA
        from sgl_amd_mono.muse_spark.gfx1250 import draft_attn_half as DH
        from sgl_amd_mono.muse_spark.gfx1250 import draft_layer as DL
        from sgl_amd_mono.muse_spark.gfx1250 import draft_mlp as D
        from sgl_amd_mono.muse_spark.gfx1250.layout import scratch_bytes

        dev = self.dev = torch.device("cuda")
        torch.manual_seed(seed)
        bf = torch.bfloat16
        S, R, L = rows, rows // 8, DL.LAYERS
        self.S, self.tp = S, tp
        QK, KVH, I = DH.q_k(tp), DH.kv_heads(tp), D.inter(tp)

        def rnd(*shape, s=1.0, mean=0.0):
            return (torch.randn(*shape, device=dev) * s + mean).to(bf)

        self.ws = []
        for _ in range(L):
            self.ws.append({
                "w_in": rnd(D.H, s=0.1, mean=1.0), "w_kpa": rnd(D.COEF_ROWS, D.H, s=0.01),
                "base_a": rnd(2, D.TAPS, D.H, s=0.05, mean=1.0), "w_qkv": rnd(DH.qkv_rows(tp), D.H, s=0.02),
                "q_norm": rnd(128, s=0.1, mean=1.0), "k_norm": rnd(128, s=0.1, mean=1.0),
                "w_o": rnd(D.H, QK, s=0.03), "w_post": rnd(D.H, s=0.1, mean=1.0),
                "w_kp": rnd(D.COEF_ROWS, D.H, s=0.01), "base": rnd(2, D.TAPS, D.H, s=0.05, mean=1.0),
                "w_gu": rnd(2 * I, D.H, s=0.02), "w_down": rnd(D.H, I, s=0.02),
            })  # fmt: skip
        self.w_final = rnd(D.H, s=0.1, mean=1.0)
        self.wtab = torch.tensor([self.ws[i][nm].data_ptr() for i in range(L) for nm in DL.WEIGHTS], dtype=torch.int64, device=dev)  # fmt: skip
        ang = (
            torch.arange(MAX_POS, device=dev)[:, None]
            * (10000.0 ** (-torch.arange(64, device=dev) / 64))[None, :]
        )
        self.cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], 1).contiguous()
        # the prefix keys of each layer's cache (random fp8), the block's slots after them
        self.ctx = [int(x) for x in torch.randint(100, 1500, (R,))]
        perm = torch.randperm(PAGES - 1, device=dev) + 1
        self.r2t = torch.zeros(R + 2, MAX_CTX, dtype=torch.int32, device=dev)
        self.rp = torch.randperm(R + 2, device=dev)[:R].to(torch.int64)
        slots, positions = [], []
        at = 0
        for r in range(R):
            keys = self.ctx[r] + 8
            n = (keys + 15) // 16
            sl = (
                perm[at : at + n][:, None] * 16 + torch.arange(16, device=dev)[None, :]
            ).reshape(-1)[:keys]
            self.r2t[int(self.rp[r]), :keys] = sl.to(torch.int32)
            slots.append(sl[self.ctx[r] :])
            positions.append(torch.arange(self.ctx[r], keys, device=dev))
            at += n
        self.slots = torch.cat(slots).to(torch.int32)
        self.positions = torch.cat(positions).to(torch.int32)
        self.kvs = [
            (torch.randn(PAGES * 16, KVH, 128, device=dev) * 1.5).to(
                torch.float8_e4m3fn
            )
            for _ in range(2 * L)
        ]
        self.x = rnd(S, D.H)
        self.scale = 128**-0.5
        self.lens = torch.tensor(self.ctx, dtype=torch.int32, device=dev)
        nan = float("nan")
        self.res_pre = torch.full((S, D.H), nan, device=dev, dtype=bf)
        # q, then the block's k, v (D-pre's bf16 rows, D-attn's own keys)
        self.q = torch.full((S, DH.qkv_rows(tp)), nan, device=dev, dtype=bf)
        self.coef = torch.full((S, D.COEF_ROWS), nan, device=dev)
        self.o = torch.full((S, QK), nan, device=dev, dtype=bf)
        self.attn_out = torch.full((S, D.H), nan, device=dev, dtype=bf)
        self.res_out = torch.full((S, D.H), nan, device=dev, dtype=bf)
        self.out = torch.full((S, D.H), nan, device=dev, dtype=bf)

        def zeros(nbytes):
            return torch.zeros(nbytes, dtype=torch.uint8, device=dev)

        self.s_pre = zeros(scratch_bytes(DH.dp_scratch_layout(tp)))
        self.s_attn = zeros(scratch_bytes(DA.dattn_scratch_layout(S, 8, tp)))
        self.s_post = zeros(scratch_bytes(DH.do_scratch_layout()))
        self.s_mlp = zeros(scratch_bytes(D.dm_scratch_layout(tp)))
        self.flags = zeros(scratch_bytes(DL.dl_flags_layout(tp)))
        self.p_post = PeerBuffer(DH.do_sym_bytes(1) + guard.FLAG_BYTES, None, 0, 1, dev)
        self.p_mlp = PeerBuffer(D.dm_sym_bytes(1) + guard.FLAG_BYTES, None, 0, 1, dev)
        self.p_post.bytes.zero_()
        self.p_mlp.bytes.zero_()
        self.epoch = _epoch(dev)
        self.launch = DL.build_ddraft(DL.DDraftBuild(tokens=S, npes=1, tp=tp))

    def run(self, final: bool):
        sb = struct.unpack("i", struct.pack("f", self.scale))[0]
        self.launch(
            self.wtab.data_ptr(), *[t.data_ptr() for t in self.kvs], self.x.data_ptr(), self.cos_sin.data_ptr(),
            self.positions.data_ptr(), 0, self.slots.data_ptr(), 0, self.res_pre.data_ptr(), self.q.data_ptr(),
            self.coef.data_ptr(), self.s_pre.data_ptr(), self.o.data_ptr(), self.r2t.data_ptr(), MAX_CTX,
            self.r2t.numel() * 4, self.rp.data_ptr(), 1, self.lens.data_ptr(), 0, sb, self.s_attn.data_ptr(),
            self.attn_out.data_ptr(), self.s_post.data_ptr(), self.p_post.local, self.p_post.addresses.data_ptr(),
            self.res_out.data_ptr(), self.out.data_ptr(), self.s_mlp.data_ptr(), self.p_mlp.local,
            self.p_mlp.addresses.data_ptr(), self.flags.data_ptr(), 0, self.epoch.data_ptr(),
            self.w_final.data_ptr() if final else 0, stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def check_waits(self):
        from sgl_amd_mono.common import guard

        assert (self.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1] == 0).all(), (
            "a wait failed"
        )

    def close(self):
        self.p_post.close()
        self.p_mlp.close()


@pytest.mark.parametrize("tp", [8, 4])
@pytest.mark.parametrize("rows", [8, 16])
def test_ddraft_matches_the_draft_layers(rows, tp):
    from sgl_amd_mono.muse_spark.gfx1250 import draft_attn_half as DH
    from sgl_amd_mono.muse_spark.gfx1250 import draft_layer as DL
    from sgl_amd_mono.muse_spark.gfx1250 import draft_mlp as D

    d = _Draft(rows, tp, 700 + rows)
    S, L, bf = rows, DL.LAYERS, torch.bfloat16
    try:
        kvs_ref = [t.clone() for t in d.kvs]
        # the reference chain (the drift check of the five layers)
        xr, rr = d.x, d.x
        for i in range(L):
            xr, rr = _layer(xr, rr, i == 0, d.ws[i], kvs_ref[2 * i], kvs_ref[2 * i + 1], d.ctx, d.r2t, d.rp, d.slots, d.positions, d.cos_sin, d.scale, tp)  # fmt: skip
        d.run(final=False)
        torch.cuda.synchronize()
        d.check_waits()
        assert int(d.epoch[0]) == 0, "the launch without the final norm moved the epoch"
        out, res_out = d.out.clone(), d.res_out.clone()
        assert not out.isnan().any() and not res_out.isnan().any(), "NaN in the outputs"
        # the last layer, stage by stage from the launch's own inputs to each stage
        w4, kc, vc = d.ws[L - 1], d.kvs[2 * L - 2], d.kvs[2 * L - 1]
        # (the launch's norm read the fp32 sum of the previous layer's out and res_out, which
        # it does not keep: its rounding res_pre stands in, ~3e-3 rms off in the coefficients,
        # so their atol is 2% of their rms; test_dpre_matches_the_attention_input_path
        # checks D-pre's add path exactly)
        coef_ref, q_ref, k_ref, v_ref = _pre(d.res_pre, w4, d.slots, d.positions, d.cos_sin, D, tp)  # fmt: skip
        c_atol = 2e-2 * coef_ref.float().pow(2).mean().sqrt().item()
        # (``FDR_CP``: D-pre's coefficients are its scratch's K-part partials, no ``coef`` tensor is written)
        pre_coef = _cp_coef(d.s_pre, DH.dp_scratch_layout(tp)["dp_cpart"], S, D) if getattr(D, "FDR_CP", False) else d.coef  # fmt: skip
        dfr_n = getattr(D, "dfr_n_on", lambda *_: False)(S, tp)
        if dfr_n:  # (``DFR`` N: the partials are of u = bf16(sum w), the readers scale the sum by the token's 1 / rms)
            pre_coef = pre_coef * _nf(d.res_pre.float())
        _close(pre_coef, coef_ref.reshape(S, -1), 1 / 64, c_atol, "D-pre coef", bad_max=0.001, cos_min=0.99999)  # fmt: skip
        QK = q_ref.shape[1]
        _close(d.q[:, :QK], q_ref, 1 / 32, 1e-2, "D-pre q", bad_max=0.002, cos_min=0.9999)  # fmt: skip
        # the block's k / v rows (bf16): from the stand-in like the coefficients (atol 2% of
        # their rms; the raw v rows are not normed), and the cache's fp8 their rounding exactly
        kvb = d.q[:, QK:].reshape(S, 2, -1)
        sl = d.slots.long()
        for j, (nm, ref, cache) in enumerate((("k", k_ref, kc), ("v", v_ref, vc))):
            ref = ref.reshape(S, -1)
            atol = 2e-2 * ref.float().pow(2).mean().sqrt().item()
            _close(kvb[:, j], ref, 1 / 32, atol, f"D-pre {nm} (bf16)", bad_max=0.002, cos_min=0.9999)  # fmt: skip
            want = _fp8(kvb[:, j]).view(torch.uint8)
            assert torch.equal(cache[sl].reshape(S, -1).view(torch.uint8), want), (
                f"the cache's fp8 {nm} is not the bf16 rows' rounding"
            )
        _close(kc[sl].reshape(S, -1), _fp8(k_ref).reshape(S, -1), 1 / 8, 5e-2, "D-pre k (fp8)", bad_max=0.002, cos_min=0.999)  # fmt: skip
        _close(vc[sl].reshape(S, -1), _fp8(v_ref).reshape(S, -1), 1 / 8, 5e-2, "D-pre v (fp8)", bad_max=0.002, cos_min=0.999)  # fmt: skip
        # (in the launch the attention's o rows go to ``o`` behind their flags, or to the o
        # box: tagged bf16 pairs)
        if getattr(DL, "O_FLAGS", False):
            o = d.o
        else:
            ob_off, ob_bytes = DL.dl_flags_layout(tp)["dl_obox"]
            o = d.flags[ob_off : ob_off + ob_bytes].view(torch.int32).reshape(-1, 2)[:, 0].contiguous()  # fmt: skip
            o = o.view(bf)[: S * QK].reshape(S, QK)
        _close(o, _attn(d.q, kc, vc, d.ctx, d.r2t, d.rp, d.scale), 1 / 32, 2e-2, "D-attn o", bad_max=0.001, cos_min=0.9999)  # fmt: skip
        _close(d.attn_out, _post(o, pre_coef.reshape(S, 2, D.TAPS, D.GROUPS), w4, D), 1 / 32, 2e-2, "D-post attn_out", bad_max=0.002, cos_min=0.9999)  # fmt: skip
        # D-MLP's coefficients (its scratch's ``dm_coef``), then out from them: an fp32 ulp
        # of a coefficient decides which way an hc at a bf16 tie rounds, and each flipped hc
        # moves whole gate / up rows (TP 4's 7168-term down sums carry more of them)
        from sgl_amd_mono.muse_spark.gfx1250.config import MAX_TOKENS

        cf_off, cf_bytes = D.dm_scratch_layout(tp)["dm_coef"]
        mlp_coef = d.s_mlp[cf_off : cf_off + cf_bytes].view(torch.int32).reshape(-1, 2)
        mlp_coef = (
            mlp_coef[: MAX_TOKENS * D.COEF_ROWS, 0].contiguous().view(torch.float32)
        )
        mlp_coef = mlp_coef.reshape(MAX_TOKENS, D.COEF_ROWS)[:S]
        if getattr(D, "FDR_CP", False):  # (no reduce writes ``dm_coef``: its K-part partials)
            mlp_coef = _cp_coef(d.s_mlp, D.dm_scratch_layout(tp)["dm_cpart"], S, D)
            if dfr_n:  # (``DFR`` N, as D-pre's: the norm's fp32 sum res' + attn_out)
                mlp_coef = mlp_coef * _nf(d.res_pre.float() + d.attn_out.float())
        out_ref, res_ref, mlp_coef_ref = _mlp(
            d.res_pre, d.attn_out, w4, D, tp, mlp_coef
        )
        assert torch.equal(res_out, res_ref), (
            "D-MLP res_out is not bf16(res' + attn_out)"
        )
        # the coefficients vs an fp64 chain from the same inputs (printed for every arm: ``DFR`` N's judge compares the
        # kernel's error of an N run with the kernel's of a stock run; "emul" = torch's bf16 h with exact sums)
        s64 = d.res_pre.double() + d.attn_out.double()
        h64 = s64 * torch.rsqrt(s64.pow(2).mean(-1, keepdim=True) + EPS) * w4["w_post"].double()
        ref64 = h64 @ w4["w_kp"].double().t()
        n64 = ref64.pow(2).mean().sqrt()
        e_k = ((mlp_coef.double() - ref64).pow(2).mean().sqrt() / n64).item()
        e_b = ((mlp_coef_ref.double() - ref64).pow(2).mean().sqrt() / n64).item()
        print(f"NUMERICS D-MLP coef rel_rms vs fp64: kernel {e_k:.4e} emul {e_b:.4e} (DFR N {int(dfr_n)})", flush=True)
        if dfr_n:
            # (``DFR`` N, draft numerics #1: the bit-faithful bound holds the stock rounding point) a sanity bound
            # here (2x the exact-sum emulation's error); the judge is offline, kernel N vs kernel stock, 1.25x
            assert e_k <= 2.0 * e_b + 1e-9, f"D-MLP coef (DFR N): rel rms vs fp64 {e_k:.3e} > 2 x emul {e_b:.3e}"
            _close(mlp_coef, mlp_coef_ref, 1 / 64, 2e-2 * mlp_coef_ref.float().pow(2).mean().sqrt().item(), "D-MLP coef (DFR N)", bad_max=0.001, cos_min=0.99999)  # fmt: skip
        else:
            _close(mlp_coef, mlp_coef_ref, 1 / 64, 1e-3, "D-MLP coef", bad_max=0.001, cos_min=0.99999)  # fmt: skip
        _close(out, out_ref, 1 / 32, 2e-2, "D-MLP out", bad_max=0.002, cos_min=0.9999)
        # the five layers end to end: this random-weight chain amplifies each layer's bf16
        # rounding flips (the torch chain with fp32 GEMV sums drifts from the fp64 one by as
        # much), so only a loose bound
        _close(out, xr, 1 / 8, 1e-1, "the draft's out after five layers", bad_max=0.25, cos_min=0.998)  # fmt: skip
        # the same step again with the final norm: the same layers bit for bit (the block's
        # K / V rewritten with the same values), out normed in place, the epoch moved on
        kv_before = [t.clone() for t in d.kvs]
        # (the host moves the epoch on after a launch without the final norm)
        d.epoch[0] += 1
        d.run(final=True)
        torch.cuda.synchronize()
        d.check_waits()
        assert int(d.epoch[0]) == 2, "the final norm did not move the epoch on"
        assert torch.equal(d.res_out, res_out), (
            "the launch is not deterministic (res_out)"
        )
        assert all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(d.kvs, kv_before)
        )
        final_ref = _rms(res_out.float() + out.float(), d.w_final)
        _close(d.out, final_ref, 1 / 64, 1e-2, "the final norm", bad_max=0.001, cos_min=0.99999)  # fmt: skip
    finally:
        d.close()


@pytest.mark.parametrize("tp", [8, 4])
@pytest.mark.parametrize("rows", [8, 16])
def test_ddraft_graph_replay_matches_eager(rows, tp):
    """A captured D-draft (the final norm on: it moves the epoch on itself) replayed on
    new inputs gives the eager launch's bits on those inputs (no state captured)."""
    d = _Draft(rows, tp, 900 + rows + tp)
    try:
        d.run(final=True)  # the build's first call compiles (not inside the capture)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                d.run(final=True)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        for trial in range(3):
            d.x.copy_(torch.randn_like(d.x, dtype=torch.float32).to(d.x.dtype))
            kv0 = [t.clone() for t in d.kvs]
            ep0 = int(d.epoch[0])
            g.replay()
            torch.cuda.synchronize()
            d.check_waits()
            assert int(d.epoch[0]) == ep0 + 1, "the replay did not move the epoch on"
            got = (d.out.clone(), d.res_out.clone(), [t.clone() for t in d.kvs])
            for t, t0 in zip(d.kvs, kv0):
                t.copy_(t0)
            d.run(final=True)
            torch.cuda.synchronize()
            d.check_waits()
            assert torch.equal(d.out, got[0]) and torch.equal(d.res_out, got[1]), (
                f"trial {trial}: replay != eager"
            )
            assert all(
                torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                for a, b in zip(d.kvs, got[2])
            )
    finally:
        d.close()


@pytest.mark.parametrize("tp", [8, 4])
@pytest.mark.parametrize("rows", [8, 16])
def test_widths_compile(rows, tp):
    from sgl_amd_mono.muse_spark.gfx1250 import draft_layer as DL
    from sgl_amd_mono.muse_spark.gfx1250.runner import compile_only

    compile_only(DL.build_ddraft(DL.DDraftBuild(tokens=rows, npes=tp, tp=tp)))
