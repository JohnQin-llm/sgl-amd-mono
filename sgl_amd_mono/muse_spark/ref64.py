# SPDX-License-Identifier: Apache-2.0
"""Float64 references for the Muse Spark monokernel stages, and a judge that grades a kernel's output and the stock
op's output against the same reference: a kernel passes when it is no farther from float64 than stock is (the two
are never compared with each other alone: a difference from stock says nothing about which side is off).

From a kernel test (no server, no checkpoint; CPU or GPU tensors, any dtype in):

    from sgl_amd_mono.muse_spark import ref64

    ex = ref64.CheckpointExperts(w13, s13, w2, s2)          # MXFP4 in the checkpoint layout (or BF16Experts)
    ref = ref64.moe64(xin, ids, scores, ex, local_start, pen_w_eff, eps)
    ref64.judge("K3 out", got=k3_out, ref=ref, stock=aiter_out)   # one line; returns a Verdict (.ok)

    r = ref64.k2_64(o, g, stream, w_o, alpha, beta, pre_w, w_router, bias, w_pool, xn_w)  # og=True: o is og
    ref64.judge("K2 xin", got=k2_xin, ref=r.xin, stock=sglang_xin)
    print(ref64.picks(k2_ids, r))                            # top-8 sets vs the reference's, with its margins

    ref = ref64.attn64(q, k_cache, v_cache, page_table, kv_lens, q_len, scale)
    ref64.judge("K-attn o", got=o, ref=ref, stock=aiter_o, rows=q.shape[0], heads=True)

SGLang's aiter gfx1250 expert layout (``experts.gfx1250_a8w4``) unshuffles through ``aiter_experts`` (the same
``.expert(e)`` interface as CheckpointExperts; needs aiter). ``python -m sgl_amd_mono.muse_spark.ref64`` runs a CPU self-test.

Conventions (``gfx1250.config``; every one a keyword to override): RMS_EPS 1e-5 (head / pre-FFN / pre-expert norms),
POST_EPS 1e-8 (the attention residual's norm), ROUTER_MULT, ROUTE_EPS, ROUTE_SCALE, TOP_K 8."""

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

D = torch.float64
_E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _cfg():
    from sgl_amd_mono.muse_spark.gfx1250 import config as C

    return C


# ------------------------------------------------------------------------------------------------ graders
def stats(got: torch.Tensor, ref: torch.Tensor, mask: Optional[torch.Tensor] = None, heads: int = 0) -> dict:
    """relL2 = |got - ref| / |ref| over the (masked) rows, the least row cosine (``heads`` > 0: per head of that width),
    the largest absolute error, and whether got has any non-finite value."""
    g, r = got.to(D), ref.to(D)
    if mask is not None:
        g, r = g[mask], r[mask]
    g2, r2 = g.reshape(g.shape[0], -1), r.reshape(r.shape[0], -1)
    if heads:
        g2, r2 = g2.reshape(-1, heads), r2.reshape(-1, heads)
    d = g2 - r2
    return {
        "rel": (d.norm() / r2.norm().clamp_min(1e-300)).item(),
        "cos": torch.nn.functional.cosine_similarity(g2, r2, dim=-1).min().item() if g2.numel() else float("nan"),
        "maxabs": d.abs().max().item() if d.numel() else 0.0,
        "finite": bool(torch.isfinite(g2).all()),
    }


@dataclass
class Verdict:
    name: str
    got: dict
    stock: Optional[dict]
    ok: bool
    why: str

    def __str__(self):
        s = f"{self.name}: kernel relL2 {self.got['rel']:.3e} cos {self.got['cos']:.6f} maxabs {self.got['maxabs']:.3e}"
        if self.stock is not None:
            s += f" | stock relL2 {self.stock['rel']:.3e} cos {self.stock['cos']:.6f} maxabs {self.stock['maxabs']:.3e}"
        return s + f" -> {'PASS' if self.ok else 'FAIL'} ({self.why})"


def judge(name: str, got, ref, stock=None, mask=None, max_ratio: float = 1.5, floor: float = 0.0, heads: int = 0,
          log: Optional[Callable] = print) -> Verdict:
    """Grade ``got`` (and ``stock``, the op it replaces, on the same inputs) against the float64 ``ref``. PASS: got is
    finite and its relL2 <= max_ratio x max(stock's relL2, floor) (no stock: relL2 <= floor). ``floor``: the error the
    output's own rounding alone gives (e.g. 2.9e-3 for bf16 rows), so an exact stock does not fail an exact kernel."""
    g = stats(got, ref, mask, heads)
    s = stats(stock, ref, mask, heads) if stock is not None else None
    if not g["finite"]:
        v = Verdict(name, g, s, False, "non-finite output")
    elif s is not None:
        bound = max_ratio * max(s["rel"], floor)
        v = Verdict(name, g, s, g["rel"] <= bound, f"kernel / stock relL2 {g['rel'] / max(s['rel'], 1e-300):.2f}, "
                    f"bound {bound:.3e}")
    else:
        v = Verdict(name, g, None, g["rel"] <= floor, f"floor {floor:.3e}")
    if log is not None:
        log(str(v))
    return v


def bf16_floor(ref: torch.Tensor) -> float:
    """relL2 of rounding ``ref`` itself to bf16: the least error a bf16 output can have (a ``judge`` floor)."""
    r = ref.to(D)
    return ((r.to(torch.bfloat16).to(D) - r).norm() / r.norm().clamp_min(1e-300)).item()


# ------------------------------------------------------------------------------------------------ MoE
def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """MXFP4 in the checkpoint layout ([..., K / 2] u8, the low nibble the even k; [..., K / 32] E8M0 scales)
    -> float64 [..., K]."""
    lut = torch.tensor(_E2M1, dtype=D, device=packed.device)
    p = packed.view(torch.uint8)
    vals = torch.stack([lut[(p & 0xF).long()], lut[(p >> 4).long()]], dim=-1)
    vals = vals.reshape(*p.shape[:-1], p.shape[-1] * 2)
    return vals * torch.exp2(scale.view(torch.uint8).to(D) - 127.0).repeat_interleave(32, dim=-1)


class CheckpointExperts:
    """A rank's MXFP4 experts in the checkpoint layout: w13 [E, 2 INTER, K / 2] u8 (gate rows, then up rows),
    s13 [E, 2 INTER, K / 32] E8M0, w2 [E, H, INTER / 2], s2 [E, H, INTER / 32]. ``expert(e)``: float64 (W13, W2)."""

    def __init__(self, w13, s13, w2, s2):
        self.w13, self.s13, self.w2, self.s2 = w13, s13, w2, s2
        self.e = w13.shape[0]
        self._cache: dict = {}

    def expert(self, e: int):
        if e not in self._cache:
            self._cache = {e: (dequant_mxfp4(self.w13[e], self.s13[e]), dequant_mxfp4(self.w2[e], self.s2[e]))}
        return self._cache[e]


def aiter_experts(w13, w2, s13, s2, num_local_experts: int):
    """SGLang's aiter gfx1250 A8W4 expert tensors (``experts.gfx1250_a8w4[:4]``: w13, w2, s13, s2) -> an object with
    ``.expert(e)`` like CheckpointExperts (unshuffled back to the checkpoint layout; ``.verified``: re-shuffling two
    experts reproduced the bytes). Needs aiter."""
    from types import SimpleNamespace

    from sgl_amd_mono.muse_spark.moe_ref import Experts

    return Experts(SimpleNamespace(gfx1250_a8w4=(w13, w2, s13, s2), num_local_experts=num_local_experts))


class BF16Experts:
    """Dense experts (the bf16-expert layers 0 and 61): w13 [E, 2 INTER, K], w2 [E, H, INTER] (gate rows first)."""

    def __init__(self, w13, w2):
        self.w13, self.w2, self.e = w13, w2, w13.shape[0]

    def expert(self, e: int):
        return self.w13[e].to(D), self.w2[e].to(D)


def moe64(x, ids, scores, experts, local_start: int, pen_w_eff, eps: float) -> torch.Tensor:
    """This rank's MoE partial, float64 [rows, H]: for each pick (row t, slot s) on the rank's experts e =
    ids - local_start, y = (silu(gate) * up)(x W13_e^T) W2_e^T, v = y * pen_w_eff, out[t] += scores[t, s] v /
    sqrt(mean(v^2) + eps). Summed over the EP ranks (an all-reduce of the partials), this is the unpooler's input.
    ``pen_w_eff``: the post-expert norm's effective weight (SGLang: weight + gain_center, in the weight dtype)."""
    x = x.to(D)
    local = ids.long() - int(local_start)
    out = None
    pw = pen_w_eff.to(D)
    for e in sorted(set(local[(local >= 0) & (local < experts.e)].tolist())):
        t, s = torch.nonzero(local == e, as_tuple=True)
        w13, w2 = experts.expert(e)
        if out is None:
            out = torch.zeros(x.shape[0], w2.shape[0], dtype=D, device=x.device)
        gu = x[t] @ w13.T
        i = gu.shape[1] // 2
        v = ((torch.nn.functional.silu(gu[:, :i]) * gu[:, i:]) @ w2.T) * pw
        out.index_add_(0, t, scores[t, s].to(D)[:, None] * v / torch.sqrt(v.pow(2).mean(-1, keepdim=True) + eps))
    if out is None:
        out = torch.zeros(x.shape[0], pen_w_eff.shape[0], dtype=D, device=x.device)
    return out


# ------------------------------------------------------------------------------------------------ K2
def norm_gate(o: torch.Tensor, g: torch.Tensor, head_dim: int = 64, eps: Optional[float] = None) -> torch.Tensor:
    """og = rms_head(o) * sigmoid(g), float64 [rows, heads * head_dim] (the o projection's operand; no weight). The
    merged launch (``device.OG_ONCE``) rounds o to bf16 first: pass ``o.bfloat16()`` to model it."""
    eps = _cfg().RMS_EPS if eps is None else eps
    rows = o.shape[0]
    oo = o.to(D).reshape(rows, -1, head_dim)
    oo = oo * torch.rsqrt(oo.pow(2).mean(-1, keepdim=True) + eps)
    return (oo * torch.sigmoid(g.to(D).reshape(rows, -1, head_dim))).reshape(rows, -1)


@dataclass
class K2Ref:
    attn: torch.Tensor  # the o projection, all-reduced [rows, HIDDEN]
    stream: torch.Tensor  # the residual stream after the attention boundary [rows, HIDDEN]
    x: torch.Tensor  # the FFN input (router / pooler operand) [rows, HIDDEN]
    ids: torch.Tensor  # top-k experts [rows, k]
    margin: torch.Tensor  # the k-th selection value minus the (k+1)-th [rows]
    scores: torch.Tensor  # [rows, k], matching ids
    xin: torch.Tensor  # the expert input (pooled, pre-expert normed) [rows, MOE_HIDDEN]
    extra: dict = field(default_factory=dict)


def k2_64(o, g, stream, w_o, alpha, beta, pre_w, w_router, bias, w_pool, xn_w, *, og: bool = False,
          all_reduce: Optional[Callable] = None, head_dim: int = 64, top_k: Optional[int] = None,
          rms_eps: Optional[float] = None, post_eps: Optional[float] = None, router_mult: Optional[float] = None,
          route_eps: Optional[float] = None, route_scale: Optional[float] = None) -> K2Ref:
    """K2's chain in float64, from this rank's attention output o (og=True: o is already og) and gate g [rows, Q_K],
    the stream entering the layer (fp32 [rows, HIDDEN]) and the layer's weights (w_o [HIDDEN, Q_K] this rank's
    columns; w_pool the whole pooler [MOE_HIDDEN, HIDDEN]): attn = sum over ranks og W_o^T (``all_reduce``, None:
    one rank holds every head); stream' = alpha stream + beta attn / rms(attn) (POST_EPS); x = stream' / rms
    pre_w; sig = sigmoid(ROUTER_MULT x W_router); ids = top-k of sig + bias; scores = sig[ids] / (sum + ROUTE_EPS)
    ROUTE_SCALE; xin = pooled / rms(pooled) xn_w with pooled = x W_pool^T."""
    C = _cfg()
    rms_eps = C.RMS_EPS if rms_eps is None else rms_eps
    post_eps = C.POST_EPS if post_eps is None else post_eps
    router_mult = C.ROUTER_MULT if router_mult is None else router_mult
    route_eps = C.ROUTE_EPS if route_eps is None else route_eps
    route_scale = C.ROUTE_SCALE if route_scale is None else route_scale
    top_k = C.TOP_K if top_k is None else top_k
    rows = o.shape[0]
    a = o.to(D).reshape(rows, -1) if og else norm_gate(o, g, head_dim, rms_eps)
    attn = a @ w_o.to(D).T
    if all_reduce is not None:
        attn = all_reduce(attn)
    nb = attn * torch.rsqrt(attn.pow(2).mean(-1, keepdim=True) + post_eps)
    st = alpha.to(D) * stream.to(D) + beta.to(D) * nb
    x = st * torch.rsqrt(st.pow(2).mean(-1, keepdim=True) + rms_eps) * pre_w.to(D)
    wr = w_router.to(D)
    wr = wr if wr.shape[0] == x.shape[1] else wr.T  # (the views hold it [HIDDEN, EXPERTS]; nn.Linear [EXPERTS, HIDDEN])
    sig = torch.sigmoid((x @ wr) * router_mult)
    top = torch.topk(sig + bias.to(D), top_k + 1, dim=-1)
    ids = top.indices[:, :top_k]
    margin = (top.values[:, top_k - 1] - top.values[:, top_k]).abs()
    sp = torch.gather(sig, 1, ids)
    scores = sp / (sp.sum(-1, keepdim=True) + route_eps) * route_scale
    pooled = x @ w_pool.to(D).T
    xin = pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + rms_eps) * xn_w.to(D)
    return K2Ref(attn, st, x, ids, margin, scores, xin)


def picks(ids, ref: K2Ref, scores=None, mask=None) -> str:
    """Rows whose top-k set equals the reference's; where not, the reference's k-th / (k+1)-th margin (a tie the
    reference itself barely decides is not a kernel error); with ``scores``, their relL2 over the agreeing rows
    (each matched to the reference's by expert)."""
    rows = ids.shape[0]
    mask = torch.ones(rows, dtype=torch.bool, device=ids.device) if mask is None else mask
    srt, order = torch.sort(ids.long(), -1)
    rs, rorder = torch.sort(ref.ids.to(ids.device), -1)
    eq = (srt == rs).all(-1) & mask
    ms = ref.margin.to(ids.device)[mask & ~eq]
    out = f"picks = ref {int(eq.sum())}/{int(mask.sum())} rows"
    out += f" (ref margin where not: max {ms.max().item():.2e})" if ms.numel() else ""
    if scores is not None and bool(eq.any()):
        a = torch.gather(scores.to(D), 1, order)[eq]
        b = torch.gather(ref.scores.to(ids.device), 1, rorder)[eq]
        out += f", scores relL2 {((a - b).norm() / b.norm().clamp_min(1e-300)).item():.2e}"
    return out


# ------------------------------------------------------------------------------------------------ attention
def gather_kv(k_cache, v_cache, slots, kv5d: bool = False):
    """[n, kv heads, head_dim] K / V rows at ``slots`` (NHD caches [slots, heads, dim]; kv5d: SGLang's
    vectorized_5d with 64-key pages, K [page][head][dim / 8][key][8], V [page][head][key / 8][dim][8])."""
    if not kv5d:
        return k_cache[slots], v_cache[slots]
    page, kp = slots // 64, slots % 64
    kk = k_cache[page, :, :, kp, :]
    return kk.reshape(kk.shape[0], kk.shape[1], -1), v_cache[page, :, kp // 8, :, kp % 8]


def attn64(q, k_cache, v_cache, page_table, kv_lens, q_len: int, scale: float, *, window_left: int = 0,
           page: int = 16, kv5d: bool = False, head_dim: int = 64, k_scale: float = 1.0, v_scale: float = 1.0,
           p_bf16: bool = False) -> torch.Tensor:
    """Exact softmax attention, float64 [rows, Q heads * head_dim], over a paged cache. Request r owns rows
    r q_len .. r q_len + q_len - 1 of q [rows, Q heads * head_dim] and kv_lens[r] keys (its new q_len rows' keys
    included: a verify step's seq_lens + q_len), at slots page_table[r, j // page] page + j % page. Row qp sees key
    positions <= kv_lens[r] - q_len + qp, and with ``window_left`` > 0 only those >= that position - window_left.
    GQA: Q heads / kv heads query heads a kv head, in order. ``p_bf16``: P rounded to bf16 before P V (models a
    kernel that does; the reference proper keeps it)."""
    rows = q.shape[0]
    qq = q.to(D).reshape(rows, -1, head_dim)
    out = torch.zeros_like(qq)
    for r in range(rows // q_len):
        keys = int(kv_lens[r])
        pages = page_table[r, : (keys + page - 1) // page].long()
        slots = (pages[:, None] * page + torch.arange(page, device=pages.device)[None, :]).reshape(-1)[:keys]
        K, V = (t.to(D) for t in gather_kv(k_cache, v_cache, slots, kv5d))
        K, V = K * k_scale, V * v_scale
        gqa = qq.shape[1] // K.shape[1]
        pos = torch.arange(keys, device=K.device)
        for qp in range(q_len):
            t = r * q_len + qp
            me = keys - q_len + qp
            ok = pos <= me
            if window_left > 0:
                ok = ok & (pos >= me - window_left)
            for h in range(K.shape[1]):
                qh = qq[t, h * gqa : (h + 1) * gqa]
                s = scale * (qh @ K[:, h].T)
                s = torch.where(ok[None, :], s, torch.full_like(s, -math.inf))
                p = torch.softmax(s, dim=-1)
                if p_bf16:
                    p = p.to(torch.bfloat16).to(D)
                out[t, h * gqa : (h + 1) * gqa] = p @ V[:, h]
    return out.reshape(rows, -1)


# ------------------------------------------------------------------------------------------------ DFlash2 draft
def mm64(x: torch.Tensor, w: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """x [S, K] W [N, K]^T in float64, W converted ``chunk`` rows at a time (no whole float64 copy of W)."""
    x = x.to(D)
    out = torch.empty(x.shape[0], w.shape[0], dtype=D, device=x.device)
    for n0 in range(0, w.shape[0], chunk):
        out[:, n0 : n0 + chunk] = x @ w[n0 : n0 + chunk].to(D).T
    return out


def rms64(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim, float64: x / sqrt(mean(x^2) + eps) w."""
    x = x.to(D)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.to(D)


def conv64(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block: int) -> torch.Tensor:
    """``DFlashGroupedConv``'s convolution, float64: x [S, H] (S = requests x ``block`` rows), delta [S, taps, groups]
    (the kernel projection's side), base [taps, H]; out[t] = sum_j (base[j] + delta[t, j, group]) x[t - j], the taps
    past the start of t's block zero."""
    S, H = x.shape
    taps, groups = delta.shape[-2], delta.shape[-1]
    xb = x.to(D).reshape(S, groups, H // groups)
    c = base.to(D).reshape(1, taps, groups, H // groups) + delta.to(D).reshape(S, taps, groups, 1)
    pos = torch.arange(S, device=x.device) % block
    out = c[:, 0] * xb
    for j in range(1, taps):
        sh = torch.zeros_like(xb)
        sh[j:] = xb[:-j]
        out = out + c[:, j] * sh * (pos >= j).to(D).view(-1, 1, 1)
    return out.reshape(S, H)


def _coef(h: torch.Tensor, w_kp: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """The kernel projection: [S, 2 (input / output side), taps, groups], float64."""
    taps = base.shape[1]
    return mm64(h, w_kp).reshape(h.shape[0], 2, taps, -1)


def _rope64(x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, neox: bool = True) -> torch.Tensor:
    """RoPE on x [S, heads, head_dim] from SGLang's cos_sin_cache [positions, rot] (cos | sin halves): the first rot
    dims rotate, as (x1, x2) halves (NeoX) or as interleaved pairs (GPT-J), the rest pass."""
    cs = cos_sin[positions.long()].to(D)
    rot = cs.shape[-1]
    half = rot // 2
    cos, sin = cs[:, None, :half], cs[:, None, half:]
    if neox:
        x1, x2 = x[..., :half], x[..., half:rot]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., rot:]], -1)
    x1, x2 = x[..., 0:rot:2], x[..., 1:rot:2]
    y = torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).flatten(-2)
    return torch.cat([y, x[..., rot:]], -1)


def draft_attn64(h_in, r_in, first: bool, w: dict, positions, k_cache, v_cache, table, req_pool_indices, seq_lens, *,
                 block: int, scale: float, eps: float, qk_eps: float, head_dim: int = 128, neox: bool = True,
                 all_reduce: Optional[Callable] = None):
    """A DFlash2 draft layer's attention half (``DFlashDecoderLayer``: input norm with the fused residual add, the
    attention convolution's input side, qkv, per-head q / k norms, NeoX RoPE, block attention, o projection summed
    over the ranks, the convolution's output side) in float64, from the half's inputs: (attn_out, residual) [S, H].

    ``w``: this rank's views (``draft._attn_views``: w_in, w_kpa, base_a, w_qkv rows [q heads | k heads | v heads],
    q_norm, k_norm, cos_sin, w_o [H, q heads x head_dim]). Request r (rows r block .. r block + block - 1) attends,
    without a causal mask, to its seq_lens[r] cached keys (slots table[req_pool_indices[r], :seq_lens[r]], read from
    the caches [slots, kv heads, head_dim] as stored) and its own ``block`` rows' keys, taken exact (float64, not
    from the cache). GQA: q heads / kv heads query heads a kv head, in order."""
    S = h_in.shape[0]
    res = h_in.to(D) if first else h_in.to(D) + r_in.to(D)
    h = rms64(res, w["w_in"], eps)
    coef = _coef(h, w["w_kpa"], w["base_a"])
    hc = conv64(h, coef[:, 0], w["base_a"][0], block)
    heads = mm64(hc, w["w_qkv"]).reshape(S, -1, head_dim)
    qh = w["w_o"].shape[1] // head_dim
    kvh = (heads.shape[1] - qh) // 2
    q = _rope64(rms64(heads[:, :qh], w["q_norm"], qk_eps), w["cos_sin"], positions, neox)
    k = _rope64(rms64(heads[:, qh : qh + kvh], w["k_norm"], qk_eps), w["cos_sin"], positions, neox)
    v = heads[:, qh + kvh :]
    gqa = qh // kvh
    o = torch.zeros(S, qh, head_dim, dtype=D, device=q.device)
    for r in range(S // block):
        n = int(seq_lens[r])
        slots = table[int(req_pool_indices[r]), :n].long()
        rows = slice(r * block, (r + 1) * block)
        K = torch.cat([k_cache[slots].to(D), k[rows]], 0)  # [n + block, kvh, head_dim]
        V = torch.cat([v_cache[slots].to(D), v[rows]], 0)
        for g in range(kvh):
            qq = q[rows, g * gqa : (g + 1) * gqa].reshape(-1, head_dim)  # [block x gqa, head_dim]
            p = torch.softmax(scale * (qq @ K[:, g].T), -1)
            o[rows, g * gqa : (g + 1) * gqa] = (p @ V[:, g]).reshape(block, gqa, head_dim)
    part = mm64(o.reshape(S, -1), w["w_o"])
    if all_reduce is not None:
        part = all_reduce(part)
    return conv64(part, coef[:, 1], w["base_a"][1], block), res


def draft_mlp64(attn_out, residual, w: dict, *, block: int, eps: float, all_reduce: Optional[Callable] = None):
    """A DFlash2 draft layer's MLP half (the post norm with the fused residual add, the MLP convolution's input side,
    gate / up, SiLU, down summed over the ranks, the convolution's output side) in float64: (out, residual) [S, H].
    ``w``: this rank's views (``draft._mlp_views``: w_post, w_kp, base, w_gu [gate rows | up rows] this rank's,
    w_down [H, this rank's intermediate])."""
    res = residual.to(D) + attn_out.to(D)
    h = rms64(res, w["w_post"], eps)
    coef = _coef(h, w["w_kp"], w["base"])
    hc = conv64(h, coef[:, 0], w["base"][0], block)
    gu = mm64(hc, w["w_gu"])
    i = gu.shape[1] // 2
    part = mm64(torch.nn.functional.silu(gu[:, :i]) * gu[:, i:], w["w_down"])
    if all_reduce is not None:
        part = all_reduce(part)
    return conv64(part, coef[:, 1], w["base"][1], block), res


# ------------------------------------------------------------------------------------------------ self-test
def _selftest() -> None:
    torch.manual_seed(0)
    lines = []

    def log(s):
        lines.append(s)
        print(s)

    # MoE: checkpoint experts vs an explicit per-pick loop; bf16 rounding of the result is at the bf16 floor
    E, I, K, H, rows = 4, 64, 64, 32, 5
    w13 = torch.randint(0, 256, (E, 2 * I, K // 2), dtype=torch.uint8)
    s13 = torch.randint(118, 128, (E, 2 * I, K // 32), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s2 = torch.randint(118, 128, (E, H, I // 32), dtype=torch.uint8)
    x = torch.randn(rows, K)
    ids = torch.randint(0, E + 2, (rows, 2), dtype=torch.int32)
    sc = torch.rand(rows, 2)
    pen = torch.rand(H) + 0.5
    ref = moe64(x, ids, sc, CheckpointExperts(w13, s13, w2, s2), 0, pen, 1e-6)
    want = torch.zeros(rows, H, dtype=D)
    for t in range(rows):
        for s in range(2):
            e = int(ids[t, s])
            if e >= E:
                continue
            a = dequant_mxfp4(w13[e], s13[e])
            b = dequant_mxfp4(w2[e], s2[e])
            gu = x[t].to(D) @ a.T
            v = (torch.nn.functional.silu(gu[:I]) * gu[I:]) @ b.T * pen.to(D)
            want[t] += sc[t, s].to(D) * v / torch.sqrt(v.pow(2).mean() + 1e-6)
    assert torch.allclose(ref, want, rtol=1e-12, atol=1e-12)
    fl = bf16_floor(ref)
    v = judge("selftest moe bf16(ref)", ref.bfloat16(), ref, floor=fl * 1.0001, log=log)
    assert v.ok
    # attention: paged (shuffled pages, fp32 cache) vs dense causal softmax; verify rows; a window
    kvh, gqa, hd, q_len, keys, pg = 2, 3, 16, 4, 37, 8
    n_pages = (keys + pg - 1) // pg
    perm = torch.randperm(n_pages + 3)[:n_pages]
    kc = torch.randn((n_pages + 3) * pg, kvh, hd)
    vc = torch.randn((n_pages + 3) * pg, kvh, hd)
    q = torch.randn(q_len, kvh * gqa * hd)
    got = attn64(q, kc, vc, perm[None, :], torch.tensor([keys]), q_len, 0.25, page=pg, head_dim=hd)
    slots = (perm[:, None] * pg + torch.arange(pg)[None, :]).reshape(-1)[:keys]
    K, V = kc[slots].to(D), vc[slots].to(D)
    dense = torch.zeros(q_len, kvh * gqa, hd, dtype=D)
    for qp in range(q_len):
        n = keys - q_len + qp + 1
        for hq in range(kvh * gqa):
            h = hq // gqa
            p = torch.softmax(0.25 * (q[qp].to(D).reshape(-1, hd)[hq] @ K[:n, h].T), -1)
            dense[qp, hq] = p @ V[:n, h]
    assert torch.allclose(got, dense.reshape(q_len, -1), rtol=1e-12, atol=1e-12)
    gw = attn64(q, kc, vc, perm[None, :], torch.tensor([keys]), q_len, 0.25, page=pg, head_dim=hd, window_left=5)
    assert not torch.allclose(gw, got)
    # K2: shapes, top-k / margins, og path equals the explicit norm-gate
    Hd, Qk, MH, NE = 64, 4 * 16, 32, 10
    o, g = torch.randn(3, Qk), torch.randn(3, Qk)
    w = dict(w_o=torch.randn(Hd, Qk) / 8, alpha=torch.rand(Hd), beta=torch.rand(Hd), pre_w=torch.rand(Hd) + 0.5,
             w_router=torch.randn(Hd, NE), bias=torch.randn(NE) / 10, w_pool=torch.randn(MH, Hd) / 8,
             xn_w=torch.rand(MH) + 0.5)
    s_in = torch.randn(3, Hd)
    r1 = k2_64(o, g, s_in, **w, head_dim=16, top_k=3)
    r2 = k2_64(norm_gate(o, g, 16), g, s_in, **w, og=True, head_dim=16, top_k=3)
    assert r1.ids.shape == (3, 3) and r1.xin.shape == (3, MH) and (r1.margin >= 0).all()
    assert torch.equal(r1.ids, r2.ids) and torch.allclose(r1.xin, r2.xin, rtol=1e-12, atol=1e-12)
    r3 = k2_64(o, g, s_in, **{**w, "w_router": w["w_router"].T.contiguous()}, head_dim=16, top_k=3)
    assert torch.equal(r1.ids, r3.ids)
    log(picks(r1.ids.int(), r1, r1.scores))
    # judge: a kernel 2x farther than stock fails at max_ratio 1.5; NaN fails
    ref = torch.randn(4, 8, dtype=D)
    st = ref + 1e-3 * torch.randn_like(ref)
    assert judge("selftest close", ref + 1e-3 * torch.randn_like(ref), ref, stock=st, log=log).ok
    assert not judge("selftest 3x", ref + 3e-3 * torch.randn_like(ref), ref, stock=st, log=log).ok
    bad = ref.clone()
    bad[0, 0] = float("nan")
    assert not judge("selftest nan", bad, ref, stock=st, log=log).ok
    _selftest_draft()
    print("ref64 selftest: OK")


def _selftest_draft() -> None:
    """The draft references against SGLang's convolution formula (``_grouped_conv``) and a dense attention whose
    cache holds the block's own float64 K / V."""
    F = torch.nn.functional
    blk, nreq, H, taps, gs, hd, qh, kvh = 4, 2, 32, 2, 8, 8, 4, 2
    S, G = blk * nreq, H // gs
    x, delta, base = torch.randn(S, H, dtype=D), torch.randn(S, taps, G, dtype=D), torch.randn(taps, H, dtype=D)
    blocks = x.unflatten(-1, (G, gs))
    c = base.view(1, taps, G, gs) + delta.unsqueeze(-1)
    want = c[:, 0] * blocks
    pos = torch.arange(S) % blk
    for t in range(1, taps):
        sh = torch.where((pos >= t).view(-1, 1, 1), F.pad(blocks[:-t], (0, 0, 0, 0, t, 0)), 0)
        want = want + c[:, t] * sh
    assert torch.allclose(conv64(x, delta, base, blk), want.flatten(-2), rtol=1e-12, atol=1e-12)
    # attention half: block keys exact; the cache holds the prefix (and garbage at the block's slots)
    w = dict(w_in=torch.rand(H) + 0.5, w_kpa=torch.randn(2 * taps * G, H) / 8, base_a=torch.randn(2, taps, H),
             w_qkv=torch.randn((qh + 2 * kvh) * hd, H) / 8, q_norm=torch.rand(hd) + 0.5, k_norm=torch.rand(hd) + 0.5,
             cos_sin=torch.randn(64, hd), w_o=torch.randn(H, qh * hd) / 8)
    ctx = [5, 9]
    table = torch.arange(64).reshape(2, 32)
    kc, vc = torch.randn(64, kvh, hd, dtype=D), torch.randn(64, kvh, hd, dtype=D)
    h_in, r_in = torch.randn(S, H), torch.randn(S, H)
    positions = torch.cat([torch.arange(n, n + blk) for n in ctx])
    out, res = draft_attn64(h_in, r_in, False, w, positions, kc, vc, table, torch.tensor([0, 1]), torch.tensor(ctx),
                            block=blk, scale=0.3, eps=1e-6, qk_eps=1e-6, head_dim=hd)
    # dense: recompute q / k / v by hand, put the block's K / V in the cache, attend over slots [:ctx + blk]
    hh = rms64(res, w["w_in"], 1e-6)
    cf = (hh @ w["w_kpa"].to(D).T).reshape(S, 2, taps, G)
    heads = (conv64(hh, cf[:, 0], w["base_a"][0], blk) @ w["w_qkv"].to(D).T).reshape(S, -1, hd)
    cs = w["cos_sin"].to(D)[positions]
    cz = torch.complex(cs[:, None, : hd // 2], cs[:, None, hd // 2 :])

    def rope(t):
        z = torch.complex(t[..., : hd // 2], t[..., hd // 2 :]) * cz
        return torch.cat([z.real, z.imag], -1)

    q = rope(rms64(heads[:, :qh], w["q_norm"], 1e-6))
    k = rope(rms64(heads[:, qh : qh + kvh], w["k_norm"], 1e-6))
    kc2, vc2 = kc.clone(), vc.clone()
    o = torch.zeros(S, qh, hd, dtype=D)
    for r in range(nreq):
        sl = table[r, ctx[r] : ctx[r] + blk]
        kc2[sl], vc2[sl] = k[r * blk : (r + 1) * blk], heads[r * blk : (r + 1) * blk, qh + kvh :]
        keys = table[r, : ctx[r] + blk]
        for t in range(r * blk, (r + 1) * blk):
            for hq in range(qh):
                p = torch.softmax(0.3 * (q[t, hq] @ kc2[keys, hq // (qh // kvh)].T), -1)
                o[t, hq] = p @ vc2[keys, hq // (qh // kvh)]
    dense = conv64(o.reshape(S, -1) @ w["w_o"].to(D).T, cf[:, 1], w["base_a"][1], blk)
    assert torch.allclose(out, dense, rtol=1e-10, atol=1e-10), (out - dense).abs().max()
    t = torch.randn(S, 3, hd, dtype=D)
    zj = torch.view_as_complex(t.reshape(S, 3, hd // 2, 2).contiguous()) * cz
    assert torch.allclose(_rope64(t, w["cos_sin"], positions, neox=False), torch.view_as_real(zj).flatten(-2))
    # MLP half: chunked GEMMs equal the plain ones; a two-rank split of gate / up / down rows sums to the whole
    I = 24
    wm = dict(w_post=torch.rand(H) + 0.5, w_kp=torch.randn(2 * taps * G, H) / 8, base=torch.randn(2, taps, H),
              w_gu=torch.randn(2 * I, H) / 8, w_down=torch.randn(H, I) / 8)
    whole, res2 = draft_mlp64(out, res, wm, block=blk, eps=1e-6)
    half = I // 2
    parts = []
    for r in range(2):
        rows = torch.cat([torch.arange(r * half, (r + 1) * half), I + torch.arange(r * half, (r + 1) * half)])
        parts.append(dict(wm, w_gu=wm["w_gu"][rows], w_down=wm["w_down"][:, r * half : (r + 1) * half]))
    split, _ = draft_mlp64(out, res, parts[0], block=blk, eps=1e-6,
                           all_reduce=lambda t: t + _mlp_part(out, res, parts[1], blk))
    assert torch.allclose(whole, split, rtol=1e-10, atol=1e-10) and torch.equal(res2, res + out)


def _mlp_part(attn_out, residual, w, blk):
    """(self-test) one rank's down-projection partial of ``draft_mlp64``."""
    res = residual.to(D) + attn_out.to(D)
    h = rms64(res, w["w_post"], 1e-6)
    coef = _coef(h, w["w_kp"], w["base"])
    gu = mm64(conv64(h, coef[:, 0], w["base"][0], blk), w["w_gu"])
    i = gu.shape[1] // 2
    return mm64(torch.nn.functional.silu(gu[:, :i]) * gu[:, i:], w["w_down"])


if __name__ == "__main__":
    _selftest()
