# SPDX-License-Identifier: Apache-2.0
"""(``judgem``) The per-channel FP8 form (``fp8_per_channel``) of Muse Spark's pooler and unpooler, simulated on the judge's own
cells, so that SGLANG_AMD_MONO_MUSE_FP8R's numerics can be held to it: FP8R's error and routing flips are to be no worse
than this form's on the same cells.

The form (per-channel FP8 dense projections, ``fp8_per_channel``, on AITER's per-token a8w8 GEMM):
  - weights E4M3 per output row, scale = the row's largest magnitude / 448 (``fp8_quant.quantize_fp8_rows``);
  - activations E4M3 per token, scale = the token's largest magnitude / 448, in fp32; the pooler's from the pre-FFN
    norm's fp32 row, the unpooler's from the experts' bf16 output;
  - fp32 accumulation (here fp64), bf16 output;
  - the router stays fp32 (``router_dtype = torch.float32``) on the norm's bf16 row.
The expert input is the bf16 pre-expert norm of the bf16 pooled row (xn_w, RMS_EPS), and the boundary is the harness's
(alpha2 stream' + beta2 nb with nb = pi / rms(pi), pi = unpooled pfw, POST_EPS)."""
import torch

E4M3_MAX = 448.0


def q_tok(a: torch.Tensor) -> torch.Tensor:
    """fp64 values of ``a`` [rows, K] quantized per row (token) to E4M3 with an fp32 scale amax / 448."""
    a32 = a.float()
    s = a32.abs().amax(-1, keepdim=True) / E4M3_MAX
    s = torch.where(s > 0, s, torch.ones_like(s))
    return ((a32 / s).to(torch.float8_e4m3fn).float() * s).double()


def q_rows(w: torch.Tensor) -> torch.Tensor:
    """fp64 values of ``w`` [N, K] quantized per row to E4M3 (fp8_quant's scales)."""
    from sgl_amd_mono.muse_spark.fp8_quant import dequantize_fp8_rows, quantize_fp8_rows

    return dequantize_fp8_rows(*quantize_fp8_rows(w)).double()


def pc_cells(r, Lw, fbuf_k, pooled_r, unp_l, out_l, sig, ids_k, scores_k):
    """The PC form's cells for one (seed, layer): ([(name, got, ref)], (route_mism, margins)).
    r: ``ref64.k2_64``'s result (the layer's own inputs, fp64); Lw: the harness layer (bf16 / fp32 weights); fbuf_k:
    the kernel's own MoE result (bf16 [rows, MOE_HIDDEN]); pooled_r / unp_l / out_l: the judge's fp64 references of the
    pooled row, the local unpooled rows (fp64(fbuf_k) W_unpool^T) and the local boundary; sig: the fp64 reference's
    sigmoid scores [rows, EXPERTS]; ids_k / scores_k: the kernel's picks and scores.
    Besides the PC cells, the router's continuous error (flips are rare events): scores_own = the kernel's scores vs
    fp64's of the same picks, pc_scores = the PC router's vs fp64's of its picks."""
    from muse_fp64_judge import route_cmp
    from sgl_amd_mono.muse_spark.gfx1250.config import POST_EPS, RMS_EPS, ROUTE_EPS, ROUTE_SCALE, ROUTER_MULT, TOP_K

    def norm_scores(sp):
        return sp / (sp.sum(-1, keepdim=True) + ROUTE_EPS) * ROUTE_SCALE

    sig_biased = sig + Lw.bias.to(sig.dtype)

    D = torch.float64
    bf = torch.bfloat16
    pooled_v = (q_tok(r.x) @ q_rows(Lw.w_pool).T).to(bf)
    pv = pooled_v.to(D)
    xin_v = (pv * torch.rsqrt(pv.pow(2).mean(-1, keepdim=True) + RMS_EPS) * Lw.xn_w.to(D)).to(bf)
    unp_v = (q_tok(fbuf_k) @ q_rows(Lw.w_unpool).T).to(bf)
    pi = unp_v.to(D) * Lw.pfw.to(D)
    out_v = Lw.alpha2.to(D) * r.stream + Lw.beta2.to(D) * pi * torch.rsqrt(pi.pow(2).mean(-1, keepdim=True) + POST_EPS)
    # the router: fp32 weights on the bf16 norm row, fp32 logits (an exact fp32 GEMM's value: fp64, rounded once)
    wr = Lw.router.to(D)
    wr = wr if wr.shape[0] == r.x.shape[1] else wr.T
    logits = (r.x.to(bf).to(D) @ wr).float()
    sig_v = torch.sigmoid(logits * ROUTER_MULT)
    ids_v = torch.topk(sig_v + Lw.bias.float(), TOP_K, dim=-1).indices
    route = route_cmp(ids_v, r.ids, sig_biased)
    ik = ids_k.long()
    sc_own = norm_scores(torch.gather(sig, 1, ik))
    sc_v = norm_scores(torch.gather(sig_v, 1, ids_v).double())
    sc_vr = norm_scores(torch.gather(sig, 1, ids_v))
    cells = [("pc_pooled", pooled_v, pooled_r), ("pc_xin", xin_v, r.xin), ("pc_unp_loc", unp_v, unp_l),
             ("pc_out_loc", out_v, out_l), ("scores_own", scores_k, sc_own), ("pc_scores", sc_v, sc_vr)]  # fmt: skip
    return cells, route


PC_NAMES = ("pc_pooled", "pc_xin", "pc_unp_loc", "pc_out_loc", "scores_own", "pc_scores")
