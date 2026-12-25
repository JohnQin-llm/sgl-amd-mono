# SPDX-License-Identifier: Apache-2.0
"""The fp64 judge of an attention arm that is not bit for bit the reference chain (rts, a KV split, ...): the arm's
normed, gated attention rows (og, the o projection's operand) against an fp64 reference of the same inputs, and the
same for the reference arm; the arm passes when its error is no larger than the reference arm's.

The reference: per request, row and q head, softmax(SOFTMAX_SCALE * q . k) over the keys the page table maps (causal;
a sliding layer: the ``window`` keys up to the row), K / V the fp8 cache values exact, every step in fp64, no
rounding; then og = o * rsqrt(mean(o^2) + RMS_EPS) * sigmoid(g) per head (``_rms_norm_gate_fwd_kernel``'s math).

Used by ``test_muse_spark_tpn_layer_gfx1250.py ... judge`` (each layer of the merged chain: the q / g rows the
attention read, the layer's caches) and usable by any harness that has q, g, the caches and the table."""

import torch


def og_ref64(q, g, k_cache, v_cache, table, lens, ql, window):
    """fp64 og rows [rows, Q_K] for ``q`` / ``g`` [rows, Q_K] (rows = len(lens) * ql; request r's rows r * ql ..
    r * ql + ql - 1 are its last ql keys), ``k_cache`` / ``v_cache`` [slots, KV heads, HEAD_DIM] fp8, ``table``
    [requests, blocks] 16-key pages, ``window`` 0 (full) or the sliding window (keys a row: row - key < window)."""
    from sgl_amd_mono.muse_spark.gfx1250.config import HEAD_DIM, RMS_EPS, SOFTMAX_SCALE

    rows, qk = q.shape
    heads = qk // HEAD_DIM
    kvh = k_cache.shape[1]
    grp = heads // kvh
    dev = q.device
    f64 = torch.float64
    kv_of = torch.arange(heads, device=dev) // grp  # q head j reads KV head j // grp
    out = torch.empty(rows, heads, HEAD_DIM, dtype=f64, device=dev)
    for r, keys in enumerate(int(n) for n in lens):
        ctx = keys - ql
        lo = max(ctx - (window - 1), 0) if window else 0
        slots = (table[r, : (keys + 15) // 16].long()[:, None] * 16 + torch.arange(16, device=dev)[None, :])
        slots = slots.reshape(-1)[lo:keys]
        K = k_cache[slots].to(f64)[:, kv_of]  # [n, heads, HEAD_DIM]
        V = v_cache[slots].to(f64)[:, kv_of]
        qr = q[r * ql : (r + 1) * ql].to(f64).reshape(ql, heads, HEAD_DIM)
        s = torch.einsum("thd,nhd->thn", qr, K) * SOFTMAX_SCALE
        row = ctx + torch.arange(ql, device=dev)[:, None]  # [ql, 1]
        key = lo + torch.arange(keys - lo, device=dev)[None, :]  # [1, n]
        ok = key <= row
        if window:
            ok &= (row - key) < window
        s = s.masked_fill(~ok[:, None, :], float("-inf"))
        p = torch.softmax(s, dim=-1)
        out[r * ql : (r + 1) * ql] = torch.einsum("thn,nhd->thd", p, V)
    o = out
    rstd = torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    og = o * rstd * torch.sigmoid(g.to(f64).reshape(rows, heads, HEAD_DIM))
    return og.reshape(rows, qk)


def og_vr_emul(q, g, k_cache, v_cache, table, lens, ql, window, two_round=True, unit=64, page=32):
    """VR's served sliding form (TRT-LLM musespark_open sm_107 megakernel attnHalf.cuh, read 12-25) emulated in fp32
    on the same inputs: absolute ``unit``-key blocks from the window's first block, each two ``page``-key pages; a
    page's scores against its own max, P = exp2(s - m_page) rounded to bf16 for PV (fp32 sums), l = sum p (fp32);
    a unit's pages rescaled by exp2(m_page - m_unit); the units merged by w = exp2(m_unit - M) where l > 0 (M the
    row's max over units), att = bf16(num / den); then the norm-gate: ``two_round`` (VR's) bf16(bf16(att rsqrt(var
    + eps)) bf16(sigmoid(g))), else md3's one rounding bf16(att rsqrt(var + eps) sigmoid(g)). The fp32 summation
    order is torch's, not VR's lane tree, and exp2 is torch's, not ex2.approx: both sit far below the bf16 roundings."""
    from sgl_amd_mono.muse_spark.gfx1250.config import HEAD_DIM, RMS_EPS, SOFTMAX_SCALE

    import math

    rows, qk = q.shape
    heads = qk // HEAD_DIM
    kvh = k_cache.shape[1]
    grp = heads // kvh
    dev = q.device
    f32, bf = torch.float32, torch.bfloat16
    kv_of = torch.arange(heads, device=dev) // grp
    out = torch.empty(rows, heads, HEAD_DIM, dtype=f32, device=dev)
    for r, keys in enumerate(int(n) for n in lens):
        ctx = keys - ql
        lo = max(ctx - (window - 1), 0) if window else 0
        base = (lo // unit) * unit
        nk = keys - base
        nb = (nk + unit - 1) // unit
        npad = nb * unit
        slots = (table[r, : (keys + 15) // 16].long()[:, None] * 16 + torch.arange(16, device=dev)[None, :])
        slots = slots.reshape(-1)[base:keys]
        K = k_cache[slots].to(f32)[:, kv_of]  # [nk, heads, D], fp8 values exact
        V = v_cache[slots].to(f32)[:, kv_of]
        Vp = torch.zeros(npad, heads, HEAD_DIM, dtype=f32, device=dev)
        Vp[:nk] = V
        qr = q[r * ql : (r + 1) * ql].to(f32).reshape(ql, heads, HEAD_DIM)
        s = torch.einsum("thd,nhd->thn", qr, K) * float(SOFTMAX_SCALE / math.log(2.0))  # log2 domain
        row = ctx + torch.arange(ql, device=dev)[:, None]
        key = base + torch.arange(nk, device=dev)[None, :]
        ok = key <= row
        if window:
            ok &= (row - key) < window
        s = s.masked_fill(~ok[:, None, :], -1.0e30)
        sp = torch.full((ql, heads, npad), -1.0e30, dtype=f32, device=dev)
        sp[..., :nk] = s
        npg = npad // page
        sp = sp.reshape(ql, heads, npg, page)
        mx = sp.amax(-1)  # [ql, heads, pages]
        mg = torch.where(mx > -1.0e29, mx, torch.zeros_like(mx))
        p = torch.exp2(sp - mg[..., None])
        lp = p.sum(-1)
        pb = p.to(bf).to(f32)
        Op = torch.einsum("thgk,gkhd->thgd", pb, Vp.reshape(npg, page, heads, HEAD_DIM))
        mx2 = mx.reshape(ql, heads, nb, unit // page)
        mu = mx2.amax(-1)
        a = torch.exp2(mx2 - mu[..., None])
        Ou = (Op.reshape(ql, heads, nb, unit // page, HEAD_DIM) * a[..., None]).sum(-2)
        lu = (lp.reshape(ql, heads, nb, unit // page) * a).sum(-1)
        M = torch.where(lu > 0, mu, torch.full_like(mu, -1.0e30)).amax(-1)
        w = torch.where(lu > 0, torch.exp2(mu - M[..., None]), torch.zeros_like(mu))
        num = (Ou * w[..., None]).sum(-2)
        den = (lu * w).sum(-1)
        out[r * ql : (r + 1) * ql] = (num / den[..., None]).to(bf).to(f32)
    att = out
    rstd = torch.rsqrt(att.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    sig = torch.sigmoid(g.to(f32).reshape(rows, heads, HEAD_DIM))
    if two_round:
        og = (att * rstd).to(bf).to(f32) * sig.to(bf).to(f32)
    else:
        og = att * rstd * sig
    return og.to(bf).reshape(rows, qk)


def og_err(got, ref):
    """``got`` (bf16 og rows) against ``ref`` (fp64): max / mean error in bf16 ulps of the reference, relative rms
    error, max abs error, the share equal to the correctly rounded reference; NaN / inf -> finite False."""
    g = got.to(torch.float64)
    finite = bool(torch.isfinite(g).all())
    err = (g - ref).abs()
    _, e = torch.frexp(ref)
    ulp = torch.ldexp(torch.ones_like(ref), (e - 8).clamp(min=-133))  # bf16: 8 significand bits
    u = err / ulp
    return {
        "finite": finite,
        "max_ulp": round(float(u.max()), 3),
        "mean_ulp": round(float(u.mean()), 4),
        "rel_rms": float((err.pow(2).mean() / ref.pow(2).mean()).sqrt()),
        "max_abs": float(err.max()),
        "exact": round(float((got == ref.to(got.dtype)).double().mean()), 4),
    }


def og_err_sum(cells):
    """The worst / mean over ``og_err`` cells (seeds, layers, ranks)."""
    n = len(cells)
    return {
        "n": n,
        "finite": all(c["finite"] for c in cells),
        "max_ulp": max(c["max_ulp"] for c in cells),
        "mean_ulp": round(sum(c["mean_ulp"] for c in cells) / n, 4),
        "rel_rms": sum(c["rel_rms"] for c in cells) / n,
        "rel_rms_max": max(c["rel_rms"] for c in cells),
        "max_abs": max(c["max_abs"] for c in cells),
        "exact": round(sum(c["exact"] for c in cells) / n, 4),
        "route_mism": sum(c.get("route_mism", 0) for c in cells),
        "route_flips_tie": sum(c.get("route_flips_tie", 0) for c in cells),
        "route_margin_max": max((c["route_margin_max"] for c in cells if c.get("route_margin_max") is not None), default=None),
        "route_mism_selfref": sum(c.get("route_mism_selfref", 0) for c in cells),
    }


TIE_TOL = 1e-3  # a routing flip counts as a near-tie when the reference's biased-score margin is below this (K2 test's)


def route_ref(og, stream, w):
    """The routing K2's math gives for the og rows ``og`` (bf16 [rows, Q_K]): the o projection rounded once (one rank's
    shard: npes 1), the weightless post norm, the stream update, the pre-FFN norm's fp32 output through the router,
    sigmoid + bias, top-k by the biased scores (a tie to the lower id) -- test_muse_spark_k2_gfx1250._reference from
    its og on. ``stream`` fp32 [rows, HIDDEN] (the residual before the layer); ``w``: w_o, alpha, beta, pre_w, router,
    bias. Returns (ids [rows, TOP_K] int64, biased [rows, EXPERTS] fp32)."""
    from sgl_amd_mono.muse_spark.gfx1250.config import POST_EPS, RMS_EPS, ROUTER_MULT, TOP_K

    def rms_bf(x, eps):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16)

    ao = (og.float() @ w["w_o"].float().T).to(torch.bfloat16)
    nb = rms_bf(ao, POST_EPS).float()
    new = w["alpha"] * stream + w["beta"] * nb
    x32 = new * torch.rsqrt(new.pow(2).mean(-1, keepdim=True) + RMS_EPS) * w["pre_w"].float()
    biased = torch.sigmoid((x32 @ w["router"]) * ROUTER_MULT) + w["bias"]
    ids = torch.argsort(biased, dim=-1, descending=True, stable=True)[:, :TOP_K]
    return ids, biased


def route_cmp(ids, ref_ids, biased):
    """``ids`` (an arm's picks) against ``ref_ids`` (the reference's) per token as sets: (mismatched picks, the flips'
    reference margins biased[missing] - biased[extra] (each flip pairs an extra pick with a missing one, both sorted by
    the reference's score))."""
    n, margins = 0, []
    for t in range(ids.shape[0]):
        got, ref = set(ids[t].tolist()), set(ref_ids[t].tolist())
        extra, miss = sorted(got - ref), sorted(ref - got)
        n += len(extra)
        if extra:
            ex = sorted(extra, key=lambda e: -float(biased[t, e]))
            ms = sorted(miss, key=lambda e: float(biased[t, e]))
            margins += [float(biased[t, m] - biased[t, e]) for e, m in zip(ex, ms)]
    return n, margins
