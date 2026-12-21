# SPDX-License-Identifier: Apache-2.0
"""The DFlash2 draft's D-FC launch (``gfx1250/draft_fc.py``) on one gfx1250 GPU (a TP
group of one: the whole fc weight is the rank's shard) against the projection in
torch: the bf16 part (fp32 sums as exact as fp64, rounded once), the gathered
row's RMS norm. Consecutive calls of any row count move the epoch on and alternate
the peer slot; a graph replay on new rows matches the eager launch."""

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


def _epoch(dev, deadline_s: float = 30.0) -> torch.Tensor:
    from sgl_amd_mono.common import guard

    ep = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=dev)
    ticks = guard.deadline_ticks(deadline_s)
    lo = ticks & 0xFFFFFFFF
    ep[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    ep[guard.GUARD_DEADLINE + 1] = ticks >> 32
    return ep


def _reference(x, w, wn, eps):
    """(part bf16 [rows, N], out bf16 [rows, N])."""
    part = (x.double() @ w.double().T).float().to(torch.bfloat16)
    p = part.float()
    rstd = torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + eps)
    return part, (p * rstd * wn.float()).to(torch.bfloat16)


def _close(got, ref, rtol, atol, what, bad_max, cos_min):
    got, ref = got.float(), ref.float()
    bad = ((got - ref).abs() > rtol * ref.abs() + atol).float().mean().item()
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=-1).min().item()
    assert bad < bad_max and cos >= cos_min, (
        f"{what}: {bad:.3%} off, least row cosine {cos:.6f}"
    )


class _Fc:
    def __init__(self, bucket, seed):
        from sgl_amd_mono.common import guard
        from sgl_amd_mono.muse_spark.gfx1250 import draft_fc as DFC
        from sgl_amd_mono.muse_spark.gfx1250.layout import scratch_bytes

        dev = torch.device("cuda")
        torch.manual_seed(seed)
        self.DFC = DFC
        self.launch = DFC.build_dfc(DFC.DFCBuild(tokens=bucket, npes=1))
        self.scratch = torch.zeros(scratch_bytes(DFC.dfc_scratch_layout(1)), dtype=torch.uint8, device=dev)  # fmt: skip
        self.sym = torch.zeros(DFC.dfc_sym_bytes() + guard.FLAG_BYTES, dtype=torch.uint8, device=dev)  # fmt: skip
        self.peers = torch.tensor([self.sym.data_ptr()], dtype=torch.int64, device=dev)
        self.epoch = _epoch(dev)
        self.w = (torch.randn(DFC.H, DFC.K, device=dev) * 0.02).to(torch.bfloat16)
        self.wn = (torch.randn(DFC.H, device=dev) * 0.1 + 1.0).to(torch.bfloat16)

    def run(self, x, out):
        self.launch(
            x.data_ptr(), self.w.data_ptr(), self.wn.data_ptr(), out.data_ptr(), self.scratch.data_ptr(),
            self.sym.data_ptr(), self.peers.data_ptr(), x.shape[0], 0, self.epoch.data_ptr(),
            stream=torch.cuda.current_stream(),
        )  # fmt: skip

    def gathered(self, ep, rows):
        """The gathered bf16 rows in this rank's peer slot ``ep & 1``."""
        off, _ = self.DFC.dfc_sym_layout()["dfc_out"]
        pairs = self.sym[off:].view(torch.int32)[: 4 * self.DFC.SLOT_PAIRS].reshape(-1, 2)  # fmt: skip
        words = pairs[(ep & 1) * self.DFC.SLOT_PAIRS :][: self.DFC.SLOT_PAIRS, 0]
        return words.contiguous().view(torch.bfloat16).reshape(-1, self.DFC.H)[:rows]

    def check_waits(self):
        from sgl_amd_mono.common import guard

        assert (self.epoch[guard.ERR_DEADLINE : guard.ERR_FAULT + 1] == 0).all(), (
            "a wait failed"
        )


@pytest.mark.parametrize("bucket,rows_list", [(8, [1, 5, 8]), (16, [9, 16, 12])])
def test_dfc_matches_the_projection(bucket, rows_list):
    f = _Fc(bucket, 10 + bucket)
    dev = f.w.device
    for step, rows in enumerate(rows_list):
        x = (torch.randn(rows, f.DFC.K, device=dev) * 0.1).to(torch.bfloat16)
        out = torch.full(
            (rows, f.DFC.H), float("nan"), dtype=torch.bfloat16, device=dev
        )
        f.run(x, out)
        torch.cuda.synchronize()
        f.check_waits()
        assert int(f.epoch[0]) == step + 1, "the launch did not move the epoch on"
        part_ref, out_ref = _reference(x, f.w, f.wn, f.DFC.EPS)
        # the part: fp32 sums in another order than fp64's (~1e-6 apart at these scales),
        # rounded to bf16 once: an element at a bf16 tie may round the other way (a bf16
        # ulp, 2^-7 of it at most)
        part = f.gathered(step, rows)
        err = (part.float() - part_ref.float()).abs()
        far = err > 2**-7 * part_ref.float().abs() + 1e-5
        assert not far.any(), (
            f"rows {rows}: {int(far.sum())} part elements off, the worst by {err.max().item():.2e} "
            f"(at {part_ref.float().flatten()[err.argmax()].item():.3e})"
        )
        assert (part != part_ref).float().mean().item() < 0.001, (
            f"rows {rows}: too many part ties flipped"
        )
        assert not out.isnan().any(), f"rows {rows}: NaN in out"
        _close(out, out_ref, 1 / 64, 1e-2, f"rows {rows}: out", bad_max=0.001, cos_min=0.99999)  # fmt: skip


@pytest.mark.parametrize("bucket", [8, 16])
def test_dfc_graph_replay_matches_eager(bucket):
    """The captured launch on new rows: the same out bits as the eager launch, the
    epoch moved on by every replay."""
    f = _Fc(bucket, 20 + bucket)
    dev = f.w.device
    rows = bucket - 3
    x = (torch.randn(rows, f.DFC.K, device=dev) * 0.1).to(torch.bfloat16)
    out = torch.empty(rows, f.DFC.H, dtype=torch.bfloat16, device=dev)
    f.run(x, out)  # warm up (compiles) outside the capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            f.run(x, out)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    eager_out = torch.empty_like(out)
    for trial in range(3):
        x.copy_((torch.randn(rows, f.DFC.K, device=dev) * 0.1).to(torch.bfloat16))
        e0 = int(f.epoch[0])
        g.replay()
        torch.cuda.synchronize()
        f.check_waits()
        assert int(f.epoch[0]) == e0 + 1, "the replay did not move the epoch on"
        replay_out = out.clone()
        f.run(x, eager_out)
        torch.cuda.synchronize()
        f.check_waits()
        assert torch.equal(replay_out, eager_out), (
            f"trial {trial}: the replay differs from eager"
        )
        _close(replay_out, _reference(x, f.w, f.wn, f.DFC.EPS)[1], 1 / 64, 1e-2, "replay out", bad_max=0.001, cos_min=0.99999)  # fmt: skip


@pytest.mark.parametrize("npes", [4, 8])
@pytest.mark.parametrize("bucket", [8, 16])
def test_widths_compile(bucket, npes):
    from sgl_amd_mono.muse_spark.gfx1250 import draft_fc as DFC
    from sgl_amd_mono.muse_spark.gfx1250.runner import compile_only

    compile_only(DFC.build_dfc(DFC.DFCBuild(tokens=bucket, npes=npes)))
