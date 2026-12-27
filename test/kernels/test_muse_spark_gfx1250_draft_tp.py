# SPDX-License-Identifier: Apache-2.0
"""The DFlash2 draft's launches on four gfx1250 GPUs (a TP 4 group, one process a GPU,
a gloo group for the peer buffers): D-draft (the five layers and the final norm) and
D-FC (the sharded context projection).

Every rank draws the whole draft (the same generator) and keeps its shard as SGLang
does: q / k / v heads and the gate / up rows a rank's slice, the o and down columns a
rank's slice, the kernel projections, norms and convolution bases replicated, the
KV caches a rank's heads.

- ``check``: every rank's outputs are the same bits; each rank's own stages of the last
  layer (q, k, v, o, the activations) against torch from the launch's own inputs;
  rank 0 the group's stages (attn_out, out: the ranks' bf16 partials summed in fp32 in
  rank order) from every rank's o and activations, the five layers against the
  group's chain in torch, then the launch with the final norm; D-FC against the
  projection.
- ``replay``: D-FC and D-draft captured, replayed on new inputs on every rank, against
  the eager launches.
- ``stress``: ``n`` chained cycles (D-FC then D-draft, graphs of 100 cycles), the
  deadline on: no wait fails, the epochs move on by ``n``.
- ``bench``: us a launch, back to back (the ranks pace each other).

- ``trace``: ``n`` launches of a trace build, every rank's stage timeline of the last.

``python test/kernels/test_muse_spark_gfx1250_draft_tp.py check|replay|stress|bench|trace [rows] [n]``
(the pytest cases need four gfx1250 GPUs)."""

import os
import struct
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# the TP group, one process a GPU: 4 here; a launcher's group over nodes sets MUSE_DRAFT_NP (8: two nodes)
NP = int(os.environ.get("MUSE_DRAFT_NP", "4"))
TP = NP
H = 8192
INTER = 28672
DEADLINE_S = 10.0


def _gpus():
    return (
        torch.cuda.is_available()
        and torch.version.hip
        and torch.cuda.device_count() >= NP
        and "gfx125" in torch.cuda.get_device_properties(0).gcnArchName
    )


class _Group:
    """One rank's D-draft and D-FC of the TP group: the whole draft drawn, its shard kept."""

    def __init__(self, rank, rows, seed, keep_whole, trace=False, prefix=0):
        import test_muse_spark_gfx1250_ddraft as T1
        import torch.distributed as dist

        from sgl_amd_mono.common import guard
        from sgl_amd_mono.common.peer import PeerBuffer
        from sgl_amd_mono.muse_spark.gfx1250 import draft_attn as DA
        from sgl_amd_mono.muse_spark.gfx1250 import draft_attn_half as DH
        from sgl_amd_mono.muse_spark.gfx1250 import draft_fc as DFC
        from sgl_amd_mono.muse_spark.gfx1250 import draft_layer as DL
        from sgl_amd_mono.muse_spark.gfx1250 import draft_mlp as D
        from sgl_amd_mono.muse_spark.gfx1250.layout import scratch_bytes

        self.T1, self.D, self.DH, self.DA, self.DL, self.DFC = T1, D, DH, DA, DL, DFC
        dev = self.dev = torch.device("cuda", torch.cuda.current_device())  # the rank's GPU (its worker set it)
        self.rank, self.S = rank, rows
        g = torch.Generator(device=dev)
        g.manual_seed(seed)
        self.g = g
        bf = torch.bfloat16
        S, R, L = rows, rows // 8, DL.LAYERS
        QK, KVH, I = DH.q_k(TP), DH.kv_heads(TP), D.inter(TP)
        self.QK, self.KVH, self.I = QK, KVH, I

        def rnd(*shape, s=1.0, mean=0.0):
            return (torch.randn(*shape, device=dev, generator=g) * s + mean).to(bf)

        # the whole draft (layer by layer), then this rank's shard of it
        self.whole, self.shards = [], [[] for _ in range(NP)]
        for _ in range(L):
            w = {
                "w_in": rnd(H, s=0.1, mean=1.0), "w_kpa": rnd(D.COEF_ROWS, H, s=0.01),
                "base_a": rnd(2, D.TAPS, H, s=0.05, mean=1.0), "wq": rnd(64 * 128, H, s=0.02),
                "wk": rnd(8 * 128, H, s=0.02), "wv": rnd(8 * 128, H, s=0.02),
                "q_norm": rnd(128, s=0.1, mean=1.0), "k_norm": rnd(128, s=0.1, mean=1.0),
                "w_o": rnd(H, 64 * 128, s=0.015), "w_post": rnd(H, s=0.1, mean=1.0),
                "w_kp": rnd(D.COEF_ROWS, H, s=0.01), "base": rnd(2, D.TAPS, H, s=0.05, mean=1.0),
                "w_g": rnd(INTER, H, s=0.02), "w_u": rnd(INTER, H, s=0.02), "w_down": rnd(H, INTER, s=0.01),
            }  # fmt: skip
            for r in range(NP):
                if r == rank or keep_whole:
                    self.shards[r].append(self._shard(w, r))
            if keep_whole:
                self.whole.append(w)
        self.ws = self.shards[rank]
        self.w_final = rnd(H, s=0.1, mean=1.0)
        self.wtab = torch.tensor([self.ws[i][nm].data_ptr() for i in range(L) for nm in DL.WEIGHTS], dtype=torch.int64, device=dev)  # fmt: skip
        ang = (
            torch.arange(T1.MAX_POS, device=dev)[:, None]
            * (10000.0 ** (-torch.arange(64, device=dev) / 64))[None, :]
        )
        self.cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], 1).contiguous()
        self.ctx = [
            int(x) for x in torch.randint(100, 1500, (R,), device=dev, generator=g)
        ]
        if prefix:  # every request at one prefix (a serving point: the 2048-key compact draft cache)
            self.ctx = [prefix] * R
        perm = torch.randperm(T1.PAGES - 1, device=dev, generator=g) + 1
        self.r2t = torch.zeros(R + 2, T1.MAX_CTX, dtype=torch.int32, device=dev)
        self.rp = torch.randperm(R + 2, device=dev, generator=g)[:R].to(torch.int64)
        slots, positions, at = [], [], 0
        for r in range(R):
            keys = self.ctx[r] + 8
            n = (keys + 15) // 16
            sl = (perm[at : at + n][:, None] * 16 + torch.arange(16, device=dev)[None, :]).reshape(-1)[:keys]  # fmt: skip
            self.r2t[int(self.rp[r]), :keys] = sl.to(torch.int32)
            slots.append(sl[self.ctx[r] :])
            positions.append(torch.arange(self.ctx[r], keys, device=dev))
            at += n
        self.slots = torch.cat(slots).to(torch.int32)
        self.positions = torch.cat(positions).to(torch.int32)
        # the caches of all 8 KV heads; a rank's are its 2 heads' (contiguous)
        self.kv_whole = [
            (torch.randn(T1.PAGES * 16, 8, 128, device=dev, generator=g) * 1.5).to(
                torch.float8_e4m3fn
            )  # fmt: skip
            for _ in range(2 * L)
        ]
        self.kvs = [self.kv_slice(t, rank) for t in self.kv_whole]
        if not keep_whole:
            self.kv_whole = None
        self.x = rnd(S, H)
        self.scale = 128**-0.5
        self.lens = torch.tensor(self.ctx, dtype=torch.int32, device=dev)
        nan = float("nan")
        self.res_pre = torch.full((S, H), nan, device=dev, dtype=bf)
        # q, then the block's k, v (D-pre's bf16 rows, D-attn's own keys)
        self.q = torch.full((S, DH.qkv_rows(TP)), nan, device=dev, dtype=bf)
        self.coef = torch.full((S, D.COEF_ROWS), nan, device=dev)
        self.o = torch.full((S, QK), nan, device=dev, dtype=bf)
        self.attn_out = torch.full((S, H), nan, device=dev, dtype=bf)
        self.res_out = torch.full((S, H), nan, device=dev, dtype=bf)
        self.out = torch.full((S, H), nan, device=dev, dtype=bf)

        def zeros(nbytes):
            return torch.zeros(nbytes, dtype=torch.uint8, device=dev)

        self.s_pre = zeros(scratch_bytes(DH.dp_scratch_layout(TP)))
        self.s_attn = zeros(scratch_bytes(DA.dattn_scratch_layout(S, 8, TP)))
        self.s_post = zeros(scratch_bytes(DH.do_scratch_layout()))
        self.s_mlp = zeros(scratch_bytes(D.dm_scratch_layout(TP)))
        self.flags = zeros(scratch_bytes(DL.dl_flags_layout(TP)))
        grp = dist.group.WORLD
        self.p_post = PeerBuffer(
            DH.do_sym_bytes(NP) + guard.FLAG_BYTES, grp, rank, NP, dev
        )
        self.p_mlp = PeerBuffer(
            D.dm_sym_bytes(NP) + guard.FLAG_BYTES, grp, rank, NP, dev
        )
        self.p_post.bytes.zero_()
        self.p_mlp.bytes.zero_()
        self.epoch = T1._epoch(dev, DEADLINE_S)
        self.launch = DL.build_ddraft(
            DL.DDraftBuild(tokens=S, npes=NP, tp=TP, trace=trace)
        )
        self._cs = {}
        # D-FC: the whole fc weight drawn, the rank's rows kept (a view: SGLang's narrow)
        fb = DFC.fc_bucket(S)
        self.fc_w = rnd(H, DFC.K, s=0.02) if keep_whole else None
        fc_shard = rnd(H, DFC.K, s=0.02) if not keep_whole else self.fc_w
        self.fc_ws = fc_shard[rank * (H // NP) : (rank + 1) * (H // NP)]
        if not keep_whole:
            self.fc_keep = fc_shard  # the view's storage
        self.fc_wn = rnd(H, s=0.1, mean=1.0)
        self.fc_x = (torch.randn(S, DFC.K, device=dev, generator=g) * 0.1).to(bf)
        self.fc_out = torch.full((S, H), nan, device=dev, dtype=bf)
        self.fc_scratch = zeros(scratch_bytes(DFC.dfc_scratch_layout(NP)))
        self.fc_peers = PeerBuffer(
            DFC.dfc_sym_bytes() + guard.FLAG_BYTES, grp, rank, NP, dev
        )
        self.fc_peers.bytes.zero_()
        self.fc_epoch = T1._epoch(dev, DEADLINE_S)
        self.fc_launch = DFC.build_dfc(DFC.DFCBuild(tokens=fb, npes=NP))
        torch.cuda.synchronize()
        dist.barrier()

    def _shard(self, w, r):
        """Rank ``r``'s weights of a layer, as SGLang's TP 4 linears hold them."""
        I, q, kv = INTER // NP, 64 * 128 // NP, 8 * 128 // NP
        s = {k: w[k] for k in ("w_in", "w_kpa", "base_a", "q_norm", "k_norm", "w_post", "w_kp", "base")}  # fmt: skip
        s["w_qkv"] = torch.cat([w["wq"][r * q : (r + 1) * q], w["wk"][r * kv : (r + 1) * kv], w["wv"][r * kv : (r + 1) * kv]])  # fmt: skip
        s["w_o"] = w["w_o"][:, r * q : (r + 1) * q].contiguous()
        s["w_gu"] = torch.cat([w["w_g"][r * I : (r + 1) * I], w["w_u"][r * I : (r + 1) * I]])  # fmt: skip
        s["w_down"] = w["w_down"][:, r * I : (r + 1) * I].contiguous()
        return s

    @staticmethod
    def kv_slice(t, r):
        kvh = 8 // NP
        return t[:, r * kvh : (r + 1) * kvh].contiguous()

    def _call(self, which, launch, *args):
        """The launch through its compiled function (``flyc.compile`` on the first call,
        which also launches; then positional calls: no trace a call, as the runner)."""
        import flydsl.compiler as flyc

        args = (*args, torch.cuda.current_stream())
        cs = self._cs.get(which)
        if cs is None:
            self._cs[which] = flyc.compile(launch, *args)
        else:
            cs(*args)

    def run(self, final: bool):
        sb = struct.unpack("i", struct.pack("f", self.scale))[0]
        self._call(
            "draft",
            self.launch,
            self.wtab.data_ptr(), *[t.data_ptr() for t in self.kvs], self.x.data_ptr(), self.cos_sin.data_ptr(),
            self.positions.data_ptr(), 0, self.slots.data_ptr(), 0, self.res_pre.data_ptr(), self.q.data_ptr(),
            self.coef.data_ptr(), self.s_pre.data_ptr(), self.o.data_ptr(), self.r2t.data_ptr(), self.T1.MAX_CTX,
            self.r2t.numel() * 4, self.rp.data_ptr(), 1, self.lens.data_ptr(), 0, sb, self.s_attn.data_ptr(),
            self.attn_out.data_ptr(), self.s_post.data_ptr(), self.p_post.local, self.p_post.addresses.data_ptr(),
            self.res_out.data_ptr(), self.out.data_ptr(), self.s_mlp.data_ptr(), self.p_mlp.local,
            self.p_mlp.addresses.data_ptr(), self.flags.data_ptr(), self.rank, self.epoch.data_ptr(),
            self.w_final.data_ptr() if final else 0,
        )  # fmt: skip

    def run_fc(self, rows=None):
        self._call(
            "fc", self.fc_launch,
            self.fc_x.data_ptr(), self.fc_ws.data_ptr(), self.fc_wn.data_ptr(), self.fc_out.data_ptr(),
            self.fc_scratch.data_ptr(), self.fc_peers.local, self.fc_peers.addresses.data_ptr(),
            self.S if rows is None else rows, self.rank, self.fc_epoch.data_ptr(),
        )  # fmt: skip

    def errs(self):
        from sgl_amd_mono.common import guard

        return [
            int(v) for v in self.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1]
        ] + [int(v) for v in self.fc_epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1]]

    def _s1_coef(self, scratch, s_off, peer, p_off):
        """(``S1SHARD`` shard) a projection's coefficients [S, COEF_ROWS]: side 0 from the launch's scratch
        region at byte ``s_off``, side 1 (every rank's pushed shares) from its peer buffer's region at ``p_off``."""
        from sgl_amd_mono.muse_spark.gfx1250.config import MAX_TOKENS

        D, n = self.D, MAX_TOKENS * self.D.COEF_ROWS

        def words(buf, off):
            pairs = buf[off : off + 8 * n].view(torch.int32).reshape(-1, 2)
            return pairs[:, 0].contiguous().view(torch.float32).reshape(MAX_TOKENS, D.COEF_ROWS)[: self.S]

        s0, s1 = words(scratch, s_off), words(peer, p_off)
        return torch.cat([s0[:, : D.S1_ROW0], s1[:, D.S1_ROW0 :]], 1)

    def _cp_coef(self, scratch, region):
        """(``FDR_CP``) a projection's coefficients [S, COEF_ROWS] from its K parts' partials (scratch ``region``
        (offset, bytes): [K part][token][row] pairs), summed in part order from part 0 as the kernel's readers sum
        them (no reduce writes the ``coef`` regions)."""
        from sgl_amd_mono.muse_spark.gfx1250.config import MAX_TOKENS

        D = self.D
        off, nbytes = region
        pairs = scratch[off : off + nbytes].view(torch.int32).reshape(-1, 2)
        parts = pairs[: D.K_PARTS * MAX_TOKENS * D.COEF_ROWS, 0].contiguous().view(torch.float32)
        parts = parts.reshape(D.K_PARTS, MAX_TOKENS, D.COEF_ROWS)[:, : self.S]
        v = parts[0].clone()
        for kp in range(1, D.K_PARTS):
            v = v + parts[kp]
        return v

    def pre_coef(self):
        """D-pre's coefficients of the last layer (a group that shards them: in D-post's
        peer buffer's ``dpc``; ``S1SHARD``: side 0 in D-pre's scratch, side 1 in ``dpc``;
        else the plain ``coef`` tensor)."""
        from sgl_amd_mono.muse_spark.gfx1250.config import MAX_TOKENS

        if getattr(self.D, "s1_mode", lambda n: 0)(NP) == 1:
            return self._s1_coef(self.s_pre, self.DH.dp_scratch_layout(TP)["dp_coef"][0], self.p_post.bytes, self.DH.do_sym_layout(NP)["dpc"][0])  # fmt: skip
        if getattr(self.D, "FDR_CP", False) and NP < self.D.COEF_SHARD_NPES:
            return self._cp_coef(self.s_pre, self.DH.dp_scratch_layout(TP)["dp_cpart"])
        if NP < getattr(self.D, "COEF_SHARD_NPES", 2):
            return self.coef
        off, nbytes = self.DH.do_sym_layout(NP)["dpc"]
        pairs = self.p_post.bytes[off : off + nbytes].view(torch.int32).reshape(-1, 2)
        vals = (
            pairs[: MAX_TOKENS * self.D.COEF_ROWS, 0].contiguous().view(torch.float32)
        )
        return vals.reshape(MAX_TOKENS, self.D.COEF_ROWS)[: self.S]

    def timeline(self):
        """Per layer, the end of each stage on the slowest CTA (us from the launch's
        first stamp) of the last launch of a trace build."""
        from sgl_amd_mono.common.plan import BLOCKS
        from sgl_amd_mono.muse_spark.gfx1250.device import TRACE_LAYERS, TRACE_SLOTS

        def stamps(buf, layout, region):
            off, _ = layout[region]
            t = buf[off:].view(torch.int64)[: TRACE_LAYERS * BLOCKS * TRACE_SLOTS]
            return t.reshape(TRACE_LAYERS, BLOCKS, TRACE_SLOTS).cpu()

        sts = {
            "pre": (stamps(self.s_pre, self.DH.dp_scratch_layout(TP), "dp_trace"), {14: "flags", 12: "ss out", 13: "ss in", 1: "norm", 2: "coef", 3: "coef red", 20: "cp in", 4: "conv0", 5: "qkv", 6: "heads"}),
            "attn": (stamps(self.s_attn, self.DA.dattn_scratch_layout(self.S, 8, TP), "attn_trace"), {0: "start", 8: "ids in", 6: "flags in", 3: "loop", 17: "ids", 15: "pages in", 16: "p", 4: "chunk 1", 5: "chunks", 18: "tree", 19: "parts out", 1: "tasks", 11: "own", 7: "merge flags", 12: "recs in", 13: "lanes", 14: "own in", 9: "merge fold", 10: "merge stored", 2: "merge"}),
            "post": (stamps(self.s_post, self.DH.do_scratch_layout(), "do_trace"), {0: "start", 4: "o flags", 3: "o in", 1: "o gemv", 15: "pushed", 16: "polled", 10: "summed", 2: "post"}),
            "mlp": (stamps(self.s_mlp, self.D.dm_scratch_layout(TP), "dm_trace"), {0: "start", 14: "flags", 12: "ss out", 13: "ss in", 1: "norm", 2: "coef", 3: "coef red", 20: "cp in", 21: "hc out", 4: "conv0", 5: "gu", 6: "act", 9: "act in", 7: "down", 11: "down red", 15: "pushed", 16: "polled", 10: "summed", 8: "end"}),
        }  # fmt: skip
        first = sts["pre"][0][0, :, 0]
        t0 = first[first > 0].min().item()
        lines = []
        for layer in range(self.DL.LAYERS):
            # the slowest CTA's stamp of every stage; layer 1 also the median CTA's
            for how in ("max", "med") if layer == 1 else ("max",):
                parts = []
                for nm, (st, idxs) in sts.items():
                    for i, lab in idxs.items():
                        v = st[layer, :, i]
                        v = v[v > 0].double()
                        if v.numel():
                            at = v.max() if how == "max" else v.median()
                            parts.append(f"{nm}.{lab} {(at.item() - t0) / 100.0:.1f}")
                lines.append(
                    f"L{layer}{'' if how == 'max' else ' median'}: " + ", ".join(parts)
                )
        # the gate / up GEMV's per-wave stamps (``wstamp``) of the WTRACE CTAs, us from
        # the CTA's coefficient reduce (its head issued right after): min / median / max
        from sgl_amd_mono.muse_spark.gfx1250.device import WTRACE0, WTRACE_BIDS
        from sgl_amd_mono.common.plan import WAVES

        st = sts["mlp"][0]
        for layer in (1, 3):
            for b in WTRACE_BIDS:
                ref = st[layer, b, 3].item()
                if ref <= 0:
                    continue
                parts = []
                for pt, lab in enumerate(("u0 in", "u ring in", "u last in", "done")):
                    v = st[layer, b, WTRACE0 + pt * WAVES : WTRACE0 + (pt + 1) * WAVES]
                    v = v[v > 0].double()
                    if v.numel():
                        q = [(x - ref) / 100.0 for x in (v.min().item(), v.median().item(), v.max().item())]  # fmt: skip
                        parts.append(f"{lab} {q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}")
                for i, lab in ((4, "conv0"), (5, "gu")):
                    parts.append(f"{lab} {(st[layer, b, i].item() - ref) / 100.0:.1f}")
                lines.append(f"L{layer} gu waves cta {b}: " + ", ".join(parts))
        return lines

    def mlp_coef(self):
        """D-MLP's coefficients of the last layer (a group that shards them: in its peer
        buffer's ``dmc``; ``S1SHARD``: side 0 in its scratch, side 1 in ``dmc``; else its
        scratch's ``dm_coef``)."""
        from sgl_amd_mono.muse_spark.gfx1250.config import MAX_TOKENS

        D = self.D
        if getattr(D, "s1_mode", lambda n: 0)(NP) == 1:
            return self._s1_coef(self.s_mlp, D.dm_scratch_layout(TP)["dm_coef"][0], self.p_mlp.bytes, D.dm_sym_layout(NP)["dmc"][0])  # fmt: skip
        if getattr(D, "FDR_CP", False) and NP < D.COEF_SHARD_NPES:
            return self._cp_coef(self.s_mlp, D.dm_scratch_layout(TP)["dm_cpart"])
        if NP < getattr(D, "COEF_SHARD_NPES", 2):
            off, nbytes = D.dm_scratch_layout(TP)["dm_coef"]
            buf = self.s_mlp
        else:
            off, nbytes = D.dm_sym_layout(NP)["dmc"]
            buf = self.p_mlp.bytes
        pairs = buf[off : off + nbytes].view(torch.int32).reshape(-1, 2)
        vals = pairs[: MAX_TOKENS * D.COEF_ROWS, 0].contiguous().view(torch.float32)
        return vals.reshape(MAX_TOKENS, D.COEF_ROWS)[: self.S]

    def act(self):
        """D-MLP's activations a [S, I] bf16 (this rank's) of the last layer."""
        off, nbytes = self.D.dm_scratch_layout(TP)["dm_act"]
        words = self.s_mlp[off : off + nbytes].view(torch.int32).reshape(-1, 2)[:, 0]
        return words.contiguous().view(torch.bfloat16)[: self.S * self.I].reshape(self.S, self.I)  # fmt: skip

    def obox(self):
        ob_off, ob_bytes = self.DL.dl_flags_layout(TP)["dl_obox"]
        o = (
            self.flags[ob_off : ob_off + ob_bytes]
            .view(torch.int32)
            .reshape(-1, 2)[:, 0]
        )
        return o.contiguous().view(torch.bfloat16)[: self.S * self.QK].reshape(self.S, self.QK)  # fmt: skip

    def close(self):
        self.p_post.close()
        self.p_mlp.close()
        self.fc_peers.close()


def _metrics(got, ref, rtol, atol):
    got, ref = got.float(), ref.float()
    bad = ((got - ref).abs() > rtol * ref.abs() + atol).float().mean().item()
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=-1).min().item()
    return bad, cos


def _gather(t):
    """Every rank's ``t`` (same shape) on every rank, in rank order (CPU, gloo)."""
    import torch.distributed as dist

    c = t.detach().contiguous()
    raw = c.view(torch.uint8).cpu()  # bytes: gloo need not know the dtype
    out = [torch.empty_like(raw) for _ in range(NP)]
    dist.all_gather(out, raw)
    return [o.view(c.dtype).reshape(c.shape) for o in out]


def _group_post(o_r, shards, coef, D, T1, layer):
    """attn_out from the ranks' o: their bf16 partials summed in fp32 in rank order."""
    d = None
    for r in range(NP):
        p = T1._gemv(o_r[r], shards[r][layer]["w_o"]).to(torch.bfloat16).float()
        d = p if d is None else d + p
    return T1._conv32(d, coef[:, 1], shards[0][layer]["base_a"][1], D).to(
        torch.bfloat16
    )


def _group_tail(a_r, shards, coef, D, T1, layer):
    """D-MLP's out from the ranks' activations (bf16 partials, fp32 in rank order)."""
    d = None
    for r in range(NP):
        p = T1._gemv(a_r[r], shards[r][layer]["w_down"]).to(torch.bfloat16).float()
        d = p if d is None else d + p
    return T1._conv32(d, coef[:, 1], shards[0][layer]["base"][1], D).to(torch.bfloat16)


def _group_layer(x, res, first, shards, kvs, f, layer):
    """One layer of the TP group in torch with the kernels' rounding points (rank 0 holds
    every rank's shard and caches): (out, res_out)."""
    T1, D, bf = f.T1, f.D, torch.bfloat16
    # (the norms read the fp32 sums)
    s2 = x.float() if first else res.float() + x.float()
    res2 = s2.to(bf)
    o_r = []
    for r in range(NP):
        coef, q, k, v = T1._pre(s2, shards[r][layer], f.slots, f.positions, f.cos_sin, D, TP)  # fmt: skip
        kc, vc = kvs[r][2 * layer], kvs[r][2 * layer + 1]
        kc[f.slots.long()] = T1._fp8(k)
        vc[f.slots.long()] = T1._fp8(v)
        qkv = torch.cat([q, k.reshape(q.shape[0], -1), v.reshape(q.shape[0], -1)], 1)
        o_r.append(T1._attn(qkv, kc, vc, f.ctx, f.r2t, f.rp, f.scale))
    attn_out = _group_post(o_r, shards, coef, D, T1, layer)
    s3 = res2.float() + attn_out.float()
    res3 = s3.to(bf)
    h = T1._rms(s3, shards[0][layer]["w_post"])
    cm = T1._gemv(h, shards[0][layer]["w_kp"]).reshape(-1, 2, D.TAPS, D.GROUPS)
    hc = T1._conv32(h.float(), cm[:, 0], shards[0][layer]["base"][0], D).to(bf)
    a_r = []
    for r in range(NP):
        gu = T1._gemv(hc, shards[r][layer]["w_gu"])
        g, u = gu[:, : f.I].to(bf).float(), gu[:, f.I :].to(bf).float()
        a_r.append((torch.nn.functional.silu(g).to(bf).float() * u).to(bf))
    return _group_tail(a_r, shards, cm, D, T1, layer), res3


def _check(rank, rows):
    import torch.distributed as dist

    f = _Group(rank, rows, 1000 + rows, keep_whole=(rank == 0))
    T1, D, bf, S, L = f.T1, f.D, torch.bfloat16, rows, f.DL.LAYERS
    res = {"rank": rank, "checks": []}

    def chk(what, got, ref, rtol, atol, bad_max, cos_min):
        bad, cos = _metrics(got, ref, rtol, atol)
        # the error against the fp64-summed reference: relative rms (a build's numerics)
        g, r = got.double(), ref.double()
        rel = ((g - r).norm() / r.norm().clamp_min(1e-300)).item()
        res["checks"].append((what, bad, cos, bad < bad_max and cos >= cos_min, rel))

    try:
        kv0 = [t.clone() for t in f.kvs]
        f.run(final=False)
        torch.cuda.synchronize()
        res["errs"] = f.errs()
        assert int(f.epoch[0]) == 0
        out, res_out = f.out.clone(), f.res_out.clone()
        # every rank the same bits: the outputs, D-pre's and D-MLP's coefficients
        same = {}
        for nm, t in (("out", out), ("res_out", res_out), ("attn_out", f.attn_out), ("coef", f.pre_coef()), ("mlp coef", f.mlp_coef())):  # fmt: skip
            ts = _gather(t)
            same[nm] = all(torch.equal(ts[0].view(torch.uint8), x.view(torch.uint8)) for x in ts)  # fmt: skip
        res["same"] = same
        # this rank's stages of the last layer, from the launch's own inputs
        w4 = f.ws[L - 1]
        # (res_pre stands in for the fp32 sum D-pre's norm read: the coefficients' atol is 2%
        # of their rms, as in test_ddraft_matches_the_draft_layers)
        coef_ref, q_ref, k_ref, v_ref = T1._pre(f.res_pre, w4, f.slots, f.positions, f.cos_sin, D, TP)  # fmt: skip
        c_atol = 2e-2 * coef_ref.float().pow(2).mean().sqrt().item()
        chk(
            "D-pre coef",
            f.pre_coef(),
            coef_ref.reshape(S, -1),
            1 / 64,
            c_atol,
            0.001,
            0.99999,
        )
        QK = q_ref.shape[1]
        chk("D-pre q", f.q[:, :QK], q_ref, 1 / 32, 1e-2, 0.002, 0.9999)
        # the block's k / v rows (bf16), from the stand-in: atol 2% of their rms
        kvb = f.q[:, QK:].reshape(S, 2, -1)
        for j, (nm, ref) in enumerate((("k", k_ref), ("v", v_ref))):
            ref = ref.reshape(S, -1)
            atol = 2e-2 * ref.float().pow(2).mean().sqrt().item()
            chk(f"D-pre {nm} (bf16)", kvb[:, j], ref, 1 / 32, atol, 0.002, 0.9999)
        kc, vc = f.kvs[2 * L - 2], f.kvs[2 * L - 1]
        sl = f.slots.long()
        chk("D-pre k (fp8)", kc[sl].reshape(S, -1), T1._fp8(k_ref).reshape(S, -1), 1 / 8, 5e-2, 0.002, 0.999)  # fmt: skip
        chk("D-pre v (fp8)", vc[sl].reshape(S, -1), T1._fp8(v_ref).reshape(S, -1), 1 / 8, 5e-2, 0.002, 0.999)  # fmt: skip
        o = f.o if getattr(f.DL, "O_FLAGS", False) else f.obox()
        chk("D-attn o", o, T1._attn(f.q, kc, vc, f.ctx, f.r2t, f.rp, f.scale), 1 / 32, 2e-2, 0.001, 0.9999)  # fmt: skip
        mc = f.mlp_coef()
        h = T1._rms(f.res_pre.float() + f.attn_out.float(), w4["w_post"])
        chk("D-MLP coef", mc, T1._gemv(h, w4["w_kp"]), 1 / 64, 1e-3, 0.001, 0.99999)
        hc = T1._conv32(h.float(), mc.reshape(S, 2, D.TAPS, D.GROUPS)[:, 0], w4["base"][0], D).to(bf)  # fmt: skip
        gu = T1._gemv(hc, w4["w_gu"])
        g, u = gu[:, : f.I].to(bf).float(), gu[:, f.I :].to(bf).float()
        chk("D-MLP a", f.act(), (torch.nn.functional.silu(g).to(bf).float() * u).to(bf), 1 / 32, 2e-2, 0.002, 0.9999)  # fmt: skip
        # the group's stages (rank 0): attn_out from every rank's o, out from every rank's a
        o_r = [t.to(f.dev) for t in _gather(o)]
        a_r = [t.to(f.dev) for t in _gather(f.act())]
        if rank == 0:
            cpre = f.pre_coef().reshape(S, 2, D.TAPS, D.GROUPS)
            chk("D-post attn_out", f.attn_out, _group_post(o_r, f.shards, cpre, D, T1, L - 1), 1 / 32, 2e-2, 0.002, 0.9999)  # fmt: skip
            chk("D-MLP out", out, _group_tail(a_r, f.shards, mc.reshape(S, 2, D.TAPS, D.GROUPS), D, T1, L - 1), 1 / 32, 2e-2, 0.002, 0.9999)  # fmt: skip
            # the five layers end to end (each layer's bf16 flips compound: a loose bound)
            kvs = [[f.kv_slice(t, r).clone() for t in f.kv_whole] for r in range(NP)]
            xr, rr = f.x, f.x
            for i in range(L):
                xr, rr = _group_layer(xr, rr, i == 0, f.shards, kvs, f, i)
            chk("out after five layers", out, xr, 1 / 8, 1e-1, 0.25, 0.998)
        # the launch again with the final norm: the same bits, out normed, the epoch on
        kv_before = [t.clone() for t in f.kvs]
        f.epoch[0] += 1
        torch.cuda.synchronize()
        dist.barrier()
        f.run(final=True)
        torch.cuda.synchronize()
        res["errs"] += f.errs()
        res["final_epoch"] = int(f.epoch[0])
        res["deterministic"] = torch.equal(f.res_out, res_out) and all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(f.kvs, kv_before)
        )  # fmt: skip
        chk("the final norm", f.out, T1._rms(res_out.float() + out.float(), f.w_final), 1 / 64, 1e-2, 0.001, 0.99999)  # fmt: skip
        ts = _gather(f.out)
        res["same"]["final out"] = all(torch.equal(ts[0].view(torch.uint8), x.view(torch.uint8)) for x in ts)  # fmt: skip
        del kv0
        # D-FC
        for step, n in enumerate([rows, rows - 3, 1]):
            x = (torch.randn(n, f.DFC.K, device=f.dev, generator=f.g) * 0.1).to(bf)
            f.fc_x[:n].copy_(x)
            f.fc_out.fill_(float("nan"))
            f.run_fc(n)
            torch.cuda.synchronize()
            res["errs"] += f.errs()
            res.setdefault("fc_epochs", []).append(int(f.fc_epoch[0]))
            ts = _gather(f.fc_out[:n])
            res["same"][f"fc out {n}"] = all(torch.equal(ts[0].view(torch.uint8), t.view(torch.uint8)) for t in ts)  # fmt: skip
            if rank == 0:
                part = (x.double() @ f.fc_w.double().T).float().to(bf).float()
                rstd = torch.rsqrt(part.pow(2).mean(-1, keepdim=True) + f.DFC.EPS)
                chk(f"D-FC out ({n} rows)", f.fc_out[:n], (part * rstd * f.fc_wn.float()).to(bf), 1 / 64, 1e-2, 0.001, 0.99999)  # fmt: skip
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        f.close()
    return res


def _capture(f, fn):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=f.dev)
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    return g


def _replay(rank, rows):
    import torch.distributed as dist

    f = _Group(rank, rows, 2000 + rows, keep_whole=False)
    res = {"rank": rank, "checks": [], "errs": []}
    try:

        def cycle():
            f.run_fc()
            f.run(final=True)

        cycle()  # compiles (outside the capture)
        torch.cuda.synchronize()
        dist.barrier()
        g = _capture(f, cycle)
        dist.barrier()
        seed = torch.Generator(device=f.dev)
        ok = []
        for trial in range(3):
            seed.manual_seed(77 + trial)  # the same new inputs on every rank
            f.x.copy_(
                torch.randn(f.x.shape, device=f.dev, generator=seed).to(f.x.dtype)
            )
            f.fc_x.copy_((torch.randn(f.fc_x.shape, device=f.dev, generator=seed) * 0.1).to(f.fc_x.dtype))  # fmt: skip
            e0, fe0 = int(f.epoch[0]), int(f.fc_epoch[0])
            torch.cuda.synchronize()
            dist.barrier()
            g.replay()
            torch.cuda.synchronize()
            got = (f.out.clone(), f.res_out.clone(), f.fc_out.clone())
            moved = int(f.epoch[0]) == e0 + 1 and int(f.fc_epoch[0]) == fe0 + 1
            dist.barrier()
            cycle()
            torch.cuda.synchronize()
            res["errs"] += f.errs()
            ok.append(
                moved
                and torch.equal(f.out, got[0])
                and torch.equal(f.res_out, got[1])
                and torch.equal(f.fc_out, got[2])  # fmt: skip
            )
        res["replay"] = ok
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        f.close()
    return res


def _stress(rank, rows, n):
    import torch.distributed as dist

    # MUSE_SKEW_MS > 0: a cycle a replay, every rank after its own random delay (0 .. that many ms) from an idle GPU, as the
    # first decode steps of a served request start on two nodes. MUSE_STRESS_PREFIX: every request's keys.
    skew = float(os.environ.get("MUSE_SKEW_MS", "0"))
    f = _Group(rank, rows, 3000 + rows, keep_whole=False, prefix=int(os.environ.get("MUSE_STRESS_PREFIX", "0")))
    res = {"rank": rank, "checks": [], "errs": []}
    inner = 1 if skew else 100
    delay = __import__("random").Random(77 + rank)
    try:

        def cycles():
            for _ in range(inner):
                f.run_fc()
                f.run(final=True)

        f.run_fc()
        f.run(final=True)
        torch.cuda.synchronize()
        dist.barrier()
        g = _capture(f, cycles)
        e0, fe0 = int(f.epoch[0]), int(f.fc_epoch[0])
        dist.barrier()
        t0 = time.time()
        reps = n // inner
        for i in range(reps):
            if skew:
                torch.cuda.synchronize()
                time.sleep(delay.random() * skew / 1000)
            g.replay()
            if (i + 1) % 100 == 0:
                torch.cuda.synchronize()
                errs = f.errs()
                if any(errs):
                    res["errs"] = errs
                    break
                if rank == 0 and (i + 1) % 200 == 0:
                    print(f"stress: {(i + 1) * inner} cycles, {time.time() - t0:.1f} s", flush=True)  # fmt: skip
        torch.cuda.synchronize()
        res["errs"] += f.errs()
        res["moved"] = (int(f.epoch[0]) - e0, int(f.fc_epoch[0]) - fe0)
        res["cycles"] = reps * inner
        res["seconds"] = time.time() - t0
        res["finite"] = bool(torch.isfinite(f.out.float()).all() and torch.isfinite(f.fc_out.float()).all())  # fmt: skip
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        f.close()
    return res


def _bench(rank, rows, n, prefix=0):
    import torch.distributed as dist

    f = _Group(rank, rows, 4000 + rows, keep_whole=False, prefix=prefix)
    res = {"rank": rank, "checks": [], "errs": []}
    try:
        f.run_fc()
        f.run(final=True)
        torch.cuda.synchronize()
        dist.barrier()
        times = {}
        for nm, fn in (("D-draft", lambda: f.run(final=True)), ("D-FC", f.run_fc), ("cycle", lambda: (f.run_fc(), f.run(final=True)))):  # fmt: skip

            def many(fn=fn):
                for _ in range(n):
                    fn()

            g = _capture(f, many)
            dist.barrier()
            g.replay()  # warm
            torch.cuda.synchronize()
            ts, lead = [], []
            for _ in range(5):
                dist.barrier()
                a0, a, b = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                # a lead-in replay, then the timed one: the ranks' start skew after the
                # barrier ends in the lead-in (timed too: "<name> lead-in")
                a0.record()
                g.replay()
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b) * 1000 / n)
                lead.append(a0.elapsed_time(a) * 1000 / n)
            times[nm] = sorted(ts)[2]
            times[f"{nm} lead-in"] = sorted(lead)[2]
            del g
        res["us"] = times
        res["errs"] += f.errs()
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        f.close()
    return res


def _trace(rank, rows, n, prefix=0):
    """``n`` launches of a trace build; the last one's stage timeline. Every launch
    starts after a barrier of the ranks (back to back, a rank's launch would start
    as its host gets there: a skew its first TP sum absorbs in the timeline)."""
    import torch.distributed as dist

    f = _Group(rank, rows, 5000 + rows, keep_whole=False, trace=True, prefix=prefix)
    res = {"rank": rank, "checks": [], "errs": []}
    try:
        for _ in range(n):
            torch.cuda.synchronize()
            dist.barrier()
            f.run(final=True)
        torch.cuda.synchronize()
        res["errs"] += f.errs()
        res["timeline"] = f.timeline()
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        f.close()
    return res


def _worker(rank, which, rows, n, port, q, prefix=0):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=NP)
    try:
        fn = {
            "check": _check,
            "replay": _replay,
            "stress": _stress,
            "bench": _bench,
            "trace": _trace,
        }[which]
        if which in ("check", "replay"):
            q.put(fn(rank, rows))
        elif which in ("bench", "trace"):
            q.put(fn(rank, rows, n, prefix))
        else:
            q.put(fn(rank, rows, n))
    except Exception as ex:  # report, do not hang the others' queue reads
        import traceback

        q.put({"rank": rank, "error": f"{ex}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


def run(which, rows, n=0, prefix=0):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29500 + (os.getpid() % 2000)
    procs = [ctx.Process(target=_worker, args=(r, which, rows, n, port, q, prefix)) for r in range(NP)]  # fmt: skip
    for p in procs:
        p.start()
    import queue

    res, t0 = [], time.time()
    while len(res) < NP and time.time() - t0 < 1500:
        try:
            res.append(q.get(timeout=5))
        except queue.Empty:
            # a rank that died (a fail-stop's fault ends its process) reports nothing
            dead = [r for r, p in enumerate(procs) if p.exitcode not in (None, 0)]
            if dead and len(res) + len(dead) >= NP:
                break
    got = {d["rank"] for d in res}
    for r, p in enumerate(procs):
        if r not in got:
            res.append({"rank": r, "error": f"no result: pid {p.pid}, exit code {p.exitcode} (alive {p.is_alive()})"})  # fmt: skip
    for p in procs:
        p.join(timeout=120)
    return sorted(res, key=lambda d: d["rank"])


def _assert_ok(res):
    for d in res:
        assert "error" not in d, d.get("error")
        assert all(e == 0 for e in d.get("errs", [])), f"rank {d['rank']}: a wait failed {d['errs']}"  # fmt: skip
        for what, bad, cos, ok, *_ in d["checks"]:
            assert ok, f"rank {d['rank']} {what}: {bad:.3%} off, least row cosine {cos:.6f}"  # fmt: skip
        assert all(d.get("same", {}).values()), f"rank {d['rank']}: ranks differ {d['same']}"  # fmt: skip
        assert d.get("deterministic", True), f"rank {d['rank']}: not deterministic"
        assert d.get("final_epoch", 2) == 2, d
        assert d.get("fc_epochs", [1, 2, 3]) == [1, 2, 3], d
        assert all(d.get("replay", [True])), f"rank {d['rank']}: replay != eager {d['replay']}"  # fmt: skip
        if "moved" in d:
            assert d["moved"] == (d["cycles"], d["cycles"]) and d["finite"], d


four = pytest.mark.skipif(not _gpus(), reason="needs four gfx1250 GPUs")


@four
@pytest.mark.parametrize("rows", [8, 16])
def test_draft_tp4_matches_the_group(rows):
    _assert_ok(run("check", rows))


@four
@pytest.mark.parametrize("rows", [8, 16])
def test_draft_tp4_graph_replay_matches_eager(rows):
    _assert_ok(run("replay", rows))


def _report(res):
    for d in res:
        if "error" in d:
            print(f"rank {d['rank']}: ERROR\n{d['error']}")
            continue
        print(f"rank {d['rank']}: errs {d.get('errs')}")
        for what, bad, cos, ok, *rel in d["checks"]:
            tail = f", rel rms err {rel[0]:.4e}" if rel else ""
            print(f"  {'ok ' if ok else 'BAD'} {what}: {bad:.4%} off, least row cosine {cos:.6f}{tail}")  # fmt: skip
        for k in ("same", "deterministic", "final_epoch", "fc_epochs", "replay", "moved", "cycles", "seconds", "finite", "us"):  # fmt: skip
            if k in d:
                print(f"  {k}: {d[k]}")
        for line in d.get("timeline", []):
            print(f"  {line}")


if __name__ == "__main__":
    which = sys.argv[1]
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
    # bench / trace: every request's prefix
    prefix = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    res = run(which, rows, n, prefix)
    _report(res)
    _assert_ok(res)
    print("PASS")
