# SPDX-License-Identifier: Apache-2.0
"""Check mode, gfx1250, the layers in ``SGLANG_AMD_MONO_CHECK_MOE_REF`` (comma list): the MoE block's
reduced output (the experts, the per-expert post norm and the score-weighted sum, summed over the EP
ranks; the unpooler's input) from SGLang's experts (aiter A8W4) and from K3 (``k3_fbuf``), each against
a float64 reference on dequantized weights (the MXFP4 experts unshuffled from aiter's gfx1250 layout,
the input unquantized, no bf16 rounding in the finalize).

Two input sets: K2's (``runner.xin / ids / scores``, which K3 read; SGLang's experts are run on them too,
so the two paths see the same input) and SGLang's own (its route's, captured from its layer on the same
step). Each is logged as rel-L2, the least row cosine and the largest absolute error against the reference
on the live rows."""

import inspect
import logging
import os

import torch

logger = logging.getLogger(__name__)

LAYERS = {int(x) for x in os.environ.get("SGLANG_AMD_MONO_CHECK_MOE_REF", "").split(",") if x.strip()}
STEPS = int(os.environ.get("SGLANG_AMD_MONO_CHECK_MOE_REF_STEPS", "8"))  # checked steps (each its layers)
# K2's routed input against float64 (``K2Ref``): the layers in SGLANG_AMD_MONO_CHECK_K2_REF, the same steps budget
K2_LAYERS = {int(x) for x in os.environ.get("SGLANG_AMD_MONO_CHECK_K2_REF", "").split(",") if x.strip()}
# SGLANG_AMD_MONO_CHECK_K2_DUMP=<dir>: K2Ref also saves, per rank and checked (layer, step), its inputs (og, the stream
# entering the layer, the live rows) and the kernel's ids / scores / xin, plus the layer's views (w_o; rank 0 also
# w_pool / w_router / the norms) in its first file of each layer: CPU tensors for the kernels agent's offline float64 study
# (tp4mono/kwork/fold64.py). ~0.3 MB a (layer, step, rank); the weights ~34 MB a rank a layer (+75 MB on rank 0).
K2_DUMP = os.environ.get("SGLANG_AMD_MONO_CHECK_K2_DUMP", "")
# SGLANG_AMD_MONO_CHECK_K2_BANDS="lo-hi,lo-hi": K2Ref checks (and dumps) only the steps whose longest context (max
# position + 1, ``set_ctx`` from spec.py) falls in a band, STEPS steps per band (the server's warm-up requests and other
# prompts skip); the dump files carry the band (``_b<k>``). The fixed weights go once per layer; the router and
# expert_bias go per band and again whenever they changed since the last save: SGLang's online expert placement
# (``rocm_muse_spark/expert_placement``, served on by default) renumbers both in place after its prefill / verify counts,
# so a once-per-layer copy is wrong for every later step. Every file carries ``bias`` (1 KB) and ``w_router_from``,
# the rank-0 file whose ``w_router`` is the router of this step. Unset: every step.
K2_BANDS = [
    tuple(int(v) for v in b.split("-")) for b in os.environ.get("SGLANG_AMD_MONO_CHECK_K2_BANDS", "").split(",") if b.strip()
]
_CTX = [0]  # the current step's longest context (check mode, K2_BANDS set)


def set_ctx(ctx: int):
    _CTX[0] = ctx


def _band() -> int:
    """The current step's band index (0 without bands), -1 outside every band."""
    if not K2_BANDS:
        return 0
    return next((k for k, (lo, hi) in enumerate(K2_BANDS) if lo <= _CTX[0] <= hi), -1)
FLAG_RATIO = 1.5  # K3's rel-L2 over SGLang's on the same input above this: flagged in the log

_PERMS: dict = {}  # (name, shape) -> the shuffle's source indices (the same for every layer)

from sgl_amd_mono.muse_spark.ref64 import dequant_mxfp4, moe64  # noqa: E402  (the float64 MoE and MXFP4)


def _gather_perm(fn, shape, device) -> torch.Tensor:
    """``fn`` (a byte shuffle of a [1, *shape] u8 tensor) as source indices: out[j] = 1 + the source
    element of shuffled element j, 0 where the shuffle pads (four index bytes, one shuffle each)."""
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(1, n + 1, dtype=torch.int64, device=device)
    perm = None
    for b in range(4):
        digit = ((idx >> (8 * b)) & 0xFF).to(torch.uint8).view(1, *shape).contiguous()
        sh = fn(digit).view(torch.uint8).reshape(-1).to(torch.int64) << (8 * b)
        perm = sh if perm is None else perm | sh
    return perm


class Experts:
    """A rank's MXFP4 experts unshuffled from SGLang's ``experts.gfx1250_a8w4`` (aiter's GU-interleaved,
    16 x 16 byte-tile shuffled weights and n32k4 scales) back to the checkpoint layout, one expert at a time."""

    def __init__(self, experts):
        from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

        w13, w2, s13, s2 = experts.gfx1250_a8w4[:4]
        from sgl_amd_mono.muse_spark.gfx1250.config import MOE_HIDDEN

        self.e = experts.num_local_experts
        self.k = MOE_HIDDEN
        self.w13, self.w2 = w13.view(torch.uint8), w2.view(torch.uint8)
        self.s13, self.s2 = s13.view(torch.uint8), s2.view(torch.uint8)
        dev = self.w13.device
        r13 = self.w13.numel() // self.e // (self.k // 2)  # 2 INTER
        r2 = self.w2.numel() // self.e // (r13 // 4)  # MOE_HIDDEN rows of INTER / 2 bytes
        self.shapes = {
            "w13": (r13, self.k // 2),
            "w2": (r2, r13 // 4),
            "s13": (r13, self.k // 32),
            "s2": (r2, r13 // 2 // 32),
        }
        gu = dict(is_guinterleave=True, gate_up=True)
        self.fns = {
            "w13": lambda t: moe_shuffle_weight(t, **gu),
            "w2": lambda t: moe_shuffle_weight(t),
            "s13": lambda t: moe_shuffle_scale(t, experts_cnt=1, **gu),
            "s2": lambda t: moe_shuffle_scale(t, experts_cnt=1),
        }
        for k in self.shapes:
            if (k, self.shapes[k]) not in _PERMS:
                _PERMS[(k, self.shapes[k])] = _gather_perm(self.fns[k], self.shapes[k], dev)
        self.perms = {k: _PERMS[(k, self.shapes[k])] for k in self.shapes}
        self.cache: dict = {}
        self.verified = self._verify()

    def _raw(self, name, e):
        t = getattr(self, name)
        per = t.numel() // self.e
        flat = t.reshape(-1)[e * per : (e + 1) * per]
        perm = self.perms[name]
        assert perm.numel() == per, (name, perm.numel(), per)
        shape = self.shapes[name]
        out = torch.zeros(shape[0] * shape[1], dtype=torch.uint8, device=t.device)
        keep = (perm > 0) & (perm <= out.numel())  # 0 (or a constant fill): the shuffle's padding
        out[perm[keep] - 1] = flat[keep]
        return out.view(shape)

    def _verify(self) -> bool:
        """Re-shuffle two unshuffled experts (and every expert's scales) and compare the bytes with SGLang's."""
        from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

        gu = dict(is_guinterleave=True, gate_up=True)
        es = [0, self.e - 1]
        ok = True
        for name, fn in (
            ("w13", lambda t: moe_shuffle_weight(t, **gu)),
            ("w2", lambda t: moe_shuffle_weight(t)),
            ("s13", lambda t: moe_shuffle_scale(t, experts_cnt=len(es), **gu)),
            ("s2", lambda t: moe_shuffle_scale(t, experts_cnt=len(es))),
        ):
            orig = torch.stack([self._raw(name, e) for e in es]).contiguous()
            again = fn(orig).view(torch.uint8).reshape(-1)
            t = getattr(self, name)
            per = t.numel() // self.e
            want = torch.cat([t.reshape(-1)[e * per : (e + 1) * per] for e in es])
            same = again.numel() == want.numel() and bool(torch.equal(again, want))
            ok = ok and same
            if not same:
                logger.info("monokernel moe-ref: unshuffle of %s does not round-trip", name)
        return ok

    def expert(self, e):
        """(W13 [2 INTER, K], W2 [MOE_HIDDEN, INTER]) float64 of local expert ``e``."""
        if e not in self.cache:
            self.cache = {}  # one expert at a time (float64: ~0.4 GB)
            self.cache[e] = (
                dequant_mxfp4(self._raw("w13", e), self._raw("s13", e)),
                dequant_mxfp4(self._raw("w2", e), self._raw("s2", e)),
            )
        return self.cache[e]


def reference(ex: Experts, x, ids, scores, local_start, pen_w_eff, eps) -> torch.Tensor:
    """This rank's partial [rows, MOE_HIDDEN] float64 (``ref64.moe64`` on the unshuffled experts)."""
    return moe64(x, ids, scores, ex, local_start, pen_w_eff, eps)


class Capture:
    """SGLang's ``run_experts`` on layer ``mlp`` while its reference layer runs: the inputs and the partial."""

    def __init__(self, mlp):
        self.mlp, self.calls = mlp, []
        self.x = None  # the FFN input SGLang's router reads (``route``'s first argument)
        self.route_out = None

    def __enter__(self):
        route = self.mlp.route

        def routed(hidden_states, *a, **kw):
            self.x = hidden_states.clone()
            out = route(hidden_states, *a, **kw)
            # (topk_scores, topk_ids, expert_input, quantized)
            self.route_out = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in out)
            return out

        self.mlp.route = routed
        orig = self.mlp.run_experts
        sig = inspect.signature(orig)

        def wrapped(*a, **kw):
            out = orig(*a, **kw)
            b = sig.bind(*a, **kw)
            b.apply_defaults()
            self.calls.append(
                (
                    {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b.arguments.items()},
                    out.clone() if isinstance(out, torch.Tensor) else None,
                )
            )
            return out

        self.mlp.run_experts = wrapped
        return self

    def __exit__(self, *exc):
        del self.mlp.run_experts  # the class's methods again
        del self.mlp.route
        return False


def _stats(got, ref, live):
    got, ref = got[live].double(), ref[live].double()
    d = got - ref
    rel = (d.norm() / ref.norm().clamp_min(1e-300)).item()
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=-1).min().item()
    return rel, cos, d.abs().max().item()


def _fmt(name, st):
    return f"{name} relL2 {st[0]:.3e} cos {st[1]:.6f} maxabs {st[2]:.3e}"


class MoeRef:
    """The per-step comparison of the listed layers (rank 0 logs; every rank runs the all-reduces)."""

    def __init__(self, runner, group):
        self.runner, self.group = runner, group
        self.experts: dict = {}
        self.steps = 0
        self.flags = 0

    def wants(self, i: int) -> bool:
        return i in LAYERS and self.steps < STEPS

    def compare(self, i, mlp, cap: Capture, rows, live, k3_fbuf):
        import torch.distributed as dist

        r = self.runner
        if i not in self.experts:
            self.experts[i] = Experts(mlp.experts)
        ex = self.experts[i]
        has_s = bool(
            cap.calls and cap.calls[-1][0].get("expert_input") is not None and cap.calls[-1][1] is not None
        )
        # every rank takes the same branch (the all-reduces below)
        agree = torch.tensor([int(ex.verified), int(has_s)], dtype=torch.int32, device=r.xin.device)
        dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=self.group)
        if not int(agree[0]):
            if r.rank == 0:
                logger.info("monokernel moe-ref layer %d: skipped (an unshuffle does not round-trip)", i)
            return
        has_s = bool(int(agree[1]))
        norm = mlp.post_expert_norm
        w = norm.weight
        gain = float(norm.gain_center) if getattr(norm, "zero_centered_gamma", False) else 0.0
        pen = (w.float() + gain).to(w.dtype).double()  # SGLang's effective weight, in the weight's dtype
        eps = float(norm.eps)
        start = int(mlp.local_expert_start)
        xk, idk, sck = r.xin[:rows].clone(), r.ids[:rows].clone(), r.scores[:rows].clone()
        k3 = k3_fbuf.clone()
        stock_s = ref_s = None
        pre_q = None
        if has_s:
            args, out = cap.calls[-1]
            xs, ids_s, scs = args["expert_input"], args["topk_ids"], args["topk_scores"]
            pre_q = args.get("quantized") is not None
            stock_s, ref_s = out.reshape(rows, -1).double(), reference(ex, xs, ids_s, scs, start, pen, eps)
            ids_dtype, sc_dtype = ids_s.dtype, scs.dtype
        else:
            ids_dtype, sc_dtype = torch.int32, torch.float32
        stock_k = (
            mlp.run_experts(xk, sck.to(sc_dtype), idk.to(ids_dtype), target_verify=True, use_a4w4=True)
            .reshape(rows, -1)
            .double()
        )
        ref_k = reference(ex, xk, idk, sck, start, pen, eps)
        parts = [stock_k, ref_k] + ([stock_s, ref_s] if stock_s is not None else [])
        allp = torch.stack(parts)
        dist.all_reduce(allp, group=self.group)
        stock_k = allp[0].to(torch.bfloat16)  # SGLang's reduce returns bf16
        ref_k = allp[1]
        a = _stats(stock_k, ref_k, live)
        b = _stats(k3, ref_k, live)
        c = _stats(k3, stock_k, live)
        ratio = b[0] / max(a[0], 1e-300)
        msg = (
            f"monokernel moe-ref layer {i}, {int(live.sum())} rows, K2's input: {_fmt('SGLang', a)}; {_fmt('K3', b)}; "
            f"K3/SGLang relL2 {ratio:.2f}; K3 vs SGLang cos {c[1]:.6f}"
        )
        if stock_s is not None:
            s_st = _stats(allp[2].to(torch.bfloat16), allp[3], live)
            same_ids = (
                torch.sort(idk[live].long(), -1).values == torch.sort(ids_s[live].long(), -1).values
            ).all(-1)
            xr = ((xk[live].float() - xs[live].float()).abs().amax() / xs[live].float().abs().amax()).item()
            msg += (
                f" | SGLang's own input: {_fmt('SGLang', s_st)}; inputs K2 vs SGLang: picks equal "
                f"{int(same_ids.sum())}/{int(live.sum())} rows, x rel {xr:.2e}, scores maxdiff "
                f"{(sck[live].float() - scs[live].float()).abs().max().item():.2e}; SGLang's call pre-quantized: {pre_q}"
            )
        if ratio > FLAG_RATIO:
            self.flags += 1
            msg += f" FLAG (K3 > {FLAG_RATIO}x SGLang)"
        if r.rank == 0:
            logger.info(msg)
        ex.cache = {}  # the float64 expert (~0.4 GB) not kept between layers

    def end_step(self, any_layer: bool):
        if any_layer:
            self.steps += 1


class K2Ref:
    """Check mode, the layers in ``SGLANG_AMD_MONO_CHECK_K2_REF``: K2's routed input against float64 math on
    the same inputs (the attention output o and gate g, the stream entering the layer), and SGLang's own route
    against the same reference. The chain (``stages/post_attn``; SGLang's attention o norm-gate, residual gate
    and ``MuseSpark1xMoE.route``): og = sigmoid(g) rms_head(o); attn = sum over ranks og W_o^T; stream = alpha
    stream + beta attn / rms(attn); x = stream / rms(stream) pre_w (the FFN input; K2's router reads it in fp32,
    SGLang's in bf16); logits = x W_router; sig = sigmoid(ROUTER_MULT logits); top-8 of sig + bias; scores =
    sig / (sum + eps) ROUTE_SCALE; xin = pooled / rms(pooled) xn_w, pooled = x W_pool^T. Logged per layer: x
    (K2's from its stream after the boundary; SGLang's captured FFN input), the picks against the reference's
    (rows equal, and the reference's 8th / 9th margin where a path differs), the scores and the expert input."""

    def __init__(self, runner, group):
        self.runner, self.group = runner, group
        self.steps = 0
        self.band_steps = [0] * max(1, len(K2_BANDS))  # checked steps per band (K2_BANDS)
        self.w_saved: set = set()  # the layers whose fixed weights a dump file carries
        self.router_saved: dict = {}  # layer -> (band, device copy of the router saved, its file): K2_DUMP

    def wants(self, i: int) -> bool:
        b = _band()
        return i in K2_LAYERS and b >= 0 and self.band_steps[b] < STEPS

    def compare(self, i, cap: Capture, rows, live, stream_in, stream_k2, g_in, o_is_og=False):
        """``stream_k2``: the stream right after K2 (the separate K2 launch), None in the merged launch (whose K3
        updates the stream again: x not logged); ``g_in``: the layer's gate rows as K1 left them (the merged launch's
        next K1 overwrites ``runner.g``)."""
        import torch.distributed as dist

        from sgl_amd_mono.muse_spark.gfx1250 import config as C

        r = self.runner
        L = r.views[i]
        ok = L.w_router is not None and tuple(L.w_pool.shape) == (C.MOE_HIDDEN, C.HIDDEN) and cap.x is not None
        has_s = cap.route_out is not None and isinstance(cap.route_out[2], torch.Tensor)
        agree = torch.tensor([int(ok), int(has_s)], dtype=torch.int32, device=r.xin.device)
        dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=self.group)
        if not int(agree[0]):
            if r.rank == 0:
                logger.info("monokernel k2-ref layer %d: skipped (no router weight / full pooler / FFN input)", i)
            return
        d = torch.float64
        from sgl_amd_mono.muse_spark.ref64 import k2_64

        def all_reduce(t):
            dist.all_reduce(t, group=self.group)
            return t

        # (o_is_og: the merged launch left og in ``runner.o``, the attention merge's norm-gate under
        # ``device.OG_ONCE``: the chain starts from K2's own operand)
        if K2_DUMP:
            os.makedirs(K2_DUMP, exist_ok=True)
            b = _band()
            step = self.band_steps[b]
            blob = {
                "layer": i, "step": step, "band": b, "ctx": _CTX[0], "rank": r.rank, "rows": rows, "o_is_og": o_is_og,
                "tag": os.environ.get("SGLANG_AMD_MONO_CHECK_K2_DUMP_TAG", ""), "live": live.cpu(),
                "o": r.o[:rows].cpu(), "g": g_in[:rows].cpu(), "stream_in": stream_in[:rows].cpu(),
                "ids": r.ids[:rows].cpu(), "scores": r.scores[:rows].cpu(), "xin": r.xin[:rows].cpu(),
            }  # fmt: skip
            name = f"k2_l{i}_b{b}_s{step}_r{r.rank}.pt"
            if i not in self.w_saved:
                self.w_saved.add(i)
                blob.update(w_o=L.w_o.cpu(), alpha=L.alpha.cpu(), beta=L.beta.cpu(), pre_w=L.pre_w.cpu(),
                            xn_w=L.xn_w.cpu())  # fmt: skip
                if r.rank == 0:
                    blob.update(w_pool=L.w_pool.cpu())
            # the router and bias in force this step (placement renumbers them in place): bias in every file, the
            # router (rank 0) per band and whenever it changed since its last save
            blob["bias"] = L.bias.cpu()
            last = self.router_saved.get(i)
            if last is None or last[0] != b or not torch.equal(last[1], L.w_router):
                last = (b, L.w_router.clone(), f"k2_l{i}_b{b}_s{step}_r0.pt")
                self.router_saved[i] = last
                if r.rank == 0:
                    blob["w_router"] = L.w_router.cpu()
            blob["w_router_from"] = last[2]
            torch.save(blob, os.path.join(K2_DUMP, name))
        ref = k2_64(r.o[:rows], g_in[:rows], stream_in, L.w_o, L.alpha, L.beta, L.pre_w, L.w_router, L.bias,
                    L.w_pool, L.xn_w, og=o_is_og, all_reduce=all_reduce, head_dim=C.HEAD_DIM)
        x, ids_ref, margin, sc_ref, xin_ref = ref.x, ref.ids, ref.margin, ref.scores, ref.xin
        pre = L.pre_w.to(d)

        x_k2 = None
        if stream_k2 is not None:
            sk = stream_k2.to(d)
            x_k2 = (sk * torch.rsqrt(sk.pow(2).mean(-1, keepdim=True) + C.RMS_EPS) * pre).to(torch.bfloat16)

        def picks(ids, sc):
            """Rows whose pick set equals the reference's; the reference margins where not; the scores' rel-L2 over
            the rows that agree (each path's scores matched to the reference's by expert)."""
            ids = ids[:rows].long()
            srt, order = torch.sort(ids, -1)
            rs, rorder = torch.sort(ids_ref, -1)
            eq = (srt == rs).all(-1) & live
            ms = margin[live & ~eq]
            sc_s = torch.gather(sc[:rows].to(d), 1, order)[eq]
            sc_r = torch.gather(sc_ref, 1, rorder)[eq]
            srel = ((sc_s - sc_r).norm() / sc_r.norm().clamp_min(1e-300)).item() if bool(eq.any()) else float("nan")
            m = f"{float(ms.max()):.2e}" if ms.numel() else "-"
            return int(eq.sum()), m, srel

        nl = int(live.sum())
        k_eq, k_m, k_srel = picks(r.ids, r.scores)
        msg = (
            f"monokernel k2-ref layer {i}, {nl} rows{' (og from the merged launch)' if o_is_og else ''}: x {_fmt('K2', _stats(x_k2, x, live)) if x_k2 is not None else 'K2 - (merged launch)'}; xin {_fmt('K2', _stats(r.xin[:rows], xin_ref, live))}; "
            f"picks K2 = ref {k_eq}/{nl} (ref margin where not {k_m}), scores relL2 {k_srel:.2e}; ref margin min {float(margin[live].min()):.2e}"
        )
        if bool(int(agree[1])):
            s_sc, s_ids, s_xin = cap.route_out[:3]
            s_eq, s_m, s_srel = picks(s_ids, s_sc)
            msg += (
                f" | SGLang: x {_fmt('SGLang', _stats(cap.x[:rows], x, live))}; xin {_fmt('SGLang', _stats(s_xin[:rows], xin_ref, live))}; "
                f"picks SGLang = ref {s_eq}/{nl} (ref margin where not {s_m}), scores relL2 {s_srel:.2e}"
            )
        if r.rank == 0:
            logger.info(msg)

    def end_step(self, any_layer: bool):
        if any_layer:
            self.steps += 1
            b = _band()
            if b >= 0:
                self.band_steps[b] += 1
