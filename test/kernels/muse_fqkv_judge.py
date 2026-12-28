# SPDX-License-Identifier: Apache-2.0
"""(``judgeq``) K1's q / k / v / gate rows against fp64, for an arm whose projection is not the bf16 one
(SGLANG_AMD_MONO_MUSE_FP8QKV's W8A16 form), with the per-channel FP8 ``fp8_per_channel`` form of ``qkv_proj`` simulated on
the same cells (``muse_fp8r_pc``: E4M3 weights a row, E4M3 activations a token): FP8QKV's error and routing flips are
to be no worse than that form's (FP8R's bar extended to qkv).

Every form is a projection z of the K1's own input x, then K1's head arithmetic (``heads``):
  - the reference: z = x W^T in fp64 and fp64 head arithmetic, no rounding;
  - ``pc``: z = q_tok(x) q_rows(W)^T rounded to bf16, then the fused kernel's roundings (K1's own: the per-head norm
    rounded, q's scale rounded, bf16 cos / sin and each RoPE product rounded);
  - ``bf``: z = x W^T rounded to bf16, the same roundings (what the bf16 weights' K1 computes, up to its split-K order);
  - the arm: the kernel's outputs.
The routing cells take each form's q / g and its new K / V (written into a copy of the caches as the kernel writes
them, fp8 E4M3) through fp64 attention (``og_ref64``) and K2's routing math (``route_ref``): K1's share of a flip."""
import torch

from muse_fp64_judge import TIE_TOL, og_ref64, route_cmp, route_ref
from muse_fp8r_pc import q_rows, q_tok

NAMES = ("q", "k", "v", "g")


def heads(z, cos_sin, positions, rope: bool, rounded: bool):
    """(q, k, v, g) rows from projection rows ``z`` [rows, QKVG_ROWS]: q and k the per-head RMS norm (no weight), q
    times QK_SCALE, then interleaved RoPE on dims (2 i, 2 i + 1) with cos / sin of dim i at the row's position (``rope``).
    ``rounded``: K1's roundings (``pre_attn.head_math``) and bf16 outputs; else fp64 throughout."""
    from sgl_amd_mono.muse_spark.gfx1250.config import (
        G_OFF,
        HEAD_DIM,
        K_OFF,
        LOCAL_KV_HEADS,
        LOCAL_Q_HEADS,
        QK_SCALE,
        RMS_EPS,
        V_OFF,
    )

    D = torch.float64
    rnd = (lambda t: t.to(torch.bfloat16).to(D)) if rounded else (lambda t: t)
    y = rnd(z.to(D))
    rows = y.shape[0]
    d = torch.arange(HEAD_DIM, device=y.device)

    def norm(t):
        return rnd(t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + RMS_EPS))

    def rotate(t):
        if not rope:
            return t
        cs = cos_sin[positions].to(D)  # [rows, HEAD_DIM]: cos of dims 0 .. 31, then their sin
        cos, sin = rnd(cs[:, None, d // 2]), rnd(cs[:, None, HEAD_DIM // 2 + d // 2])
        other = t.reshape(rows, t.shape[1], HEAD_DIM // 2, 2).flip(-1).reshape(t.shape)
        return rnd(rnd(t * cos) + rnd(torch.where(d % 2 == 0, -other, other) * sin))

    q = rotate(rnd(norm(y[:, :K_OFF].reshape(rows, LOCAL_Q_HEADS, HEAD_DIM)) * QK_SCALE))
    k = rotate(norm(y[:, K_OFF:V_OFF].reshape(rows, LOCAL_KV_HEADS, HEAD_DIM)))
    v = y[:, V_OFF:G_OFF]
    return q.reshape(rows, -1), k.reshape(rows, -1), v, y[:, G_OFF:]


def rel_l2(got, ref):
    g, r = got.to(torch.float64), ref.to(torch.float64)
    return float((g - r).norm() / r.norm())


def _routes(q, g, k, v, Lw, C, li, window, res, wts):
    """The picks of ``route_ref`` on fp64 attention of q / g over layer ``li``'s caches with this form's new K / V at the
    step's slots (fp8 E4M3, as K1 writes them)."""
    from sgl_amd_mono.muse_spark.gfx1250.config import HEAD_DIM, LOCAL_KV_HEADS

    S = q.shape[0]

    def fp8(t):
        return t.to(torch.float32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(S, LOCAL_KV_HEADS, HEAD_DIM)

    kc, vc = Lw.k_cache.clone(), Lw.v_cache.clone()
    at = C.swa_map[C.slots[:S]] if window else C.slots[:S]
    kc[at], vc[at] = fp8(k), fp8(v)
    og = og_ref64(q, g, kc, vc, C.table, C.lens, C.ql, window)
    return route_ref(og.to(torch.bfloat16), res, wts)


def qkv_cells(x, kern, Lw, C, li, rope: bool, window: int, res, w_arm=None):
    """One (seed, layer) cell: ``x`` the K1's input rows (bf16 [S, HIDDEN]), ``kern`` its (q, k, v, g) outputs, ``Lw``
    the layer (bf16 ``w_qkvg``, caches holding the kernel's new K / V), ``res`` the stream before the layer.
    ``w_arm`` (FP8QKV): the arm's dequantized weights, for ``*_q`` (the GEMV's implementation error alone)."""
    D = torch.float64
    W = Lw.w_qkvg
    ref = heads(x.to(D) @ W.to(D).T, C.cos_sin, C.positions, rope, False)
    pc = heads((q_tok(x) @ q_rows(W).T).to(torch.bfloat16), C.cos_sin, C.positions, rope, True)
    bfr = heads((x.to(D) @ W.to(D).T).to(torch.bfloat16), C.cos_sin, C.positions, rope, True)
    e = {}
    for i, n in enumerate(NAMES):
        e[n] = rel_l2(kern[i], ref[i])
        e[f"pc_{n}"] = rel_l2(pc[i], ref[i])
        e[f"bf_{n}"] = rel_l2(bfr[i], ref[i])
    if w_arm is not None:
        refq = heads(x.to(D) @ w_arm.to(D).T, C.cos_sin, C.positions, rope, False)
        for i, n in enumerate(NAMES):
            e[f"{n}_q"] = rel_l2(kern[i], refq[i])
    e["finite"] = all(bool(torch.isfinite(t.float()).all()) for t in kern)
    wts = {"w_o": Lw.w_o, "alpha": Lw.alpha, "beta": Lw.beta, "pre_w": Lw.pre_w, "router": Lw.router, "bias": Lw.bias}
    rid, rb = _routes(ref[0], ref[3], ref[1], ref[2], Lw, C, li, window, res, wts)
    for tag, f in (("", kern), ("pc_", pc), ("bf_", bfr)):
        ids, _ = _routes(f[0], f[3], f[1], f[2], Lw, C, li, window, res, wts)
        nm, mg = route_cmp(ids, rid, rb)
        e[f"{tag}route_mism"] = nm
        e[f"{tag}route_flips_tie"] = sum(m < TIE_TOL for m in mg)
    return e


def summarize(cells, names):
    n = len(cells)
    out = {"n": n, "finite": all(c["finite"] for c in cells)}
    for k in names:
        out[f"{k}_mean"] = sum(c[k] for c in cells) / n
        out[f"{k}_max"] = max(c[k] for c in cells)
    for t in ("", "pc_", "bf_"):
        out[f"{t}route_mism"] = sum(c[f"{t}route_mism"] for c in cells)
        out[f"{t}route_flips_tie"] = sum(c[f"{t}route_flips_tie"] for c in cells)
    return out
