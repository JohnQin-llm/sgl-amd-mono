# SPDX-License-Identifier: Apache-2.0
"""The prologue's lookup of the normalized embedding table (``spec._embed_norm`` with ``ids``: the token rows read
in the stream / attention-input launch) against the lookup it replaces (``F.embedding`` of the same table, then the
launch on the looked-up rows), bit for bit: the fp32 stream and layer 0's bf16 attention input, eagerly and from a
CUDA graph replayed on new token ids. The table has -0.0 entries and the ids repeat and cover its ends; ids outside
the table read zero rows.

``python test/kernels/test_muse_spark_embed_table.py``
"""

import pytest
import torch

VOCAB, HIDDEN = 8192, 4096


class MuseSpark1xRMSNorm:  # (``_embed_norm`` takes this class name as F.rms_norm with weight)
    def __init__(self, weight, eps):
        self.weight, self.eps = weight, eps

    def _get_effective_weight(self):
        return self.weight


def _case(rows, seed=3):
    from sgl_amd_mono.muse_spark.spec import _embed_norm

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    table = torch.randn(VOCAB, HIDDEN, device=dev, generator=g).to(torch.bfloat16)
    table[:, ::97] = -0.0
    norm = MuseSpark1xRMSNorm((1.0 + 0.1 * torch.randn(HIDDEN, device=dev, generator=g)).to(torch.bfloat16), 1e-5)
    ids = torch.randint(0, VOCAB, (rows,), device=dev, generator=g)
    ids[0], ids[-1], ids[1] = 0, VOCAB - 1, ids[2]

    def ref():
        return _embed_norm(torch.nn.functional.embedding(ids, table), norm, torch.float32)

    def got():
        return _embed_norm(None, norm, torch.float32, ids=ids, table=table)

    out = {}
    (rs, ra), (gs, ga) = ref(), got()
    out["eager_stream"] = torch.equal(rs.view(torch.int32), gs.view(torch.int32))
    out["eager_attn_in"] = torch.equal(ra.view(torch.int16), ga.view(torch.int16))
    # graph: captured once, replayed on new ids (written in place), against eager on those ids
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        got()  # (warm-up: the Triton build)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s):
            cs, ca = got()
    torch.cuda.synchronize()
    ids.copy_(torch.randint(0, VOCAB, (rows,), device=dev, generator=g))
    gr.replay()
    torch.cuda.synchronize()
    rs, ra = ref()
    out["graph_stream"] = torch.equal(rs.view(torch.int32), cs.view(torch.int32))
    out["graph_attn_in"] = torch.equal(ra.view(torch.int16), ca.view(torch.int16))
    out["graph_saw_new_ids"] = not torch.equal(cs.view(torch.int32), gs.view(torch.int32))
    del gr
    # ids outside [0, VOCAB) read zero rows, as SGLang's vocab-parallel lookup returns them (no out-of-bounds read)
    ids[1], ids[-1] = VOCAB + 5, -1
    zrows = torch.nn.functional.embedding(ids.clamp(0, VOCAB - 1), table)
    zrows[1].zero_()
    zrows[-1].zero_()
    (rs, ra), (gs, ga) = _embed_norm(zrows, norm, torch.float32), got()
    out["outside_vocab_stream"] = torch.equal(rs.view(torch.int32), gs.view(torch.int32))
    out["outside_vocab_attn_in"] = torch.equal(ra.view(torch.int16), ga.view(torch.int16))
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rows", [8, 16, 64])
def test_table_lookup_in_the_launch_is_the_lookup(rows):
    out = _case(rows)
    assert all(out.values()), out


if __name__ == "__main__":
    ok = True
    for rows in (8, 16, 64):
        out = _case(rows)
        ok &= all(out.values())
        print(f"rows {rows}: {out}")
    print("PASS" if ok else "FAIL")
