# SPDX-License-Identifier: Apache-2.0
"""The fold front's single-die map (SGLANG_AMD_MONO_MUSE_FOLD_FRONT_DIES=1, ``post_attn.front_of``) on CPU: under the
plain dispatch, for every rotation c and every width it is built for, each (token, part) lands on exactly one block,
every front block is on die 0, a token's parts share one XCD, and no front block is a stream-term CTA (FOLD_PSE)."""

import pytest

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.muse_spark.gfx1250 import die as D
from sgl_amd_mono.muse_spark.gfx1250.stages import post_attn as P


@pytest.mark.parametrize("pse, pse0", [(True, 96), (True, 64), (False, 0)])
def test_front_single_die_map(monkeypatch, pse, pse0):
    monkeypatch.setattr(P, "FOLD_FRONT", True)
    monkeypatch.setattr(P, "FRONT_DIES", 1)
    monkeypatch.setattr(P, "FOLD_PSE", pse)
    monkeypatch.setattr(P, "PSE0", pse0)
    widths = [S for S in range(1, P.FOLD_MAX + 1) if P.front_single(S)]
    assert widths == list(range(1, P.FOLD_MAX + 1)), widths  # (A_PARTS 4 past 8 rows: 16 groups suffice)
    for S in widths:
        A = P.a_parts(S)
        for c in range(D.XCDS):
            got, xcd = {}, {}
            for b in range(BLOCKS):
                front, t, q = P.front_of(D.die_of(b, c), D.rank_up(b, c), S)
                if not front:
                    continue
                assert D.die_of(b, c) == 0 and (t, q) not in got, (S, c, b, t, q)
                assert not (pse and pse0 <= b < pse0 + BLOCKS // 2), (S, c, b)  # not a stream-term CTA
                got[(t, q)] = b
                assert xcd.setdefault(t, D.xcd_of(b, c)) == D.xcd_of(b, c), (S, c, t)  # a token's parts: one XCD
            assert set(got) == {(t, q) for t in range(S) for q in range(A)}, (S, c)


@pytest.mark.parametrize("pse, pse0", [(True, 96), (False, 0)])
def test_front_single_die_map_rotated(monkeypatch, pse, pse0):
    """Under the constant role rotation r (MUSE_ROT "0".."7": role = (b + c + r) & (BLOCKS - 1), the served
    merged layer) the map reads the role (``front_die_pos``): on the hardware every front block is on die 0, a
    token's parts share one XCD, and no front role is a stream-term role, for every c and r."""
    from sgl_amd_mono.muse_spark.gfx1250 import device as V

    monkeypatch.setattr(P, "FOLD_FRONT", True)
    monkeypatch.setattr(P, "FRONT_DIES", 1)
    monkeypatch.setattr(P, "FOLD_PSE", pse)
    monkeypatch.setattr(P, "PSE0", pse0)
    monkeypatch.setattr(V, "_ROLE", [0])  # (inside role_enter: the stage contexts read the rotated role)
    for r in range(D.XCDS):
        monkeypatch.setattr(V, "ROT", str(r))
        for S in (1, 2, 5, 8, 9, 16):
            assert P.front_single(S), S
            for c in range(D.XCDS):
                got, xcd = {}, {}
                for b in range(BLOCKS):
                    role = (b + c + r) & (BLOCKS - 1)
                    front, t, q = P.front_of(*P.front_die_pos(role), S)
                    if not front:
                        continue
                    assert D.die_of(b, c) == 0 and (t, q) not in got, (r, S, c, b, t, q)
                    assert not (pse and pse0 <= role < pse0 + BLOCKS // 2), (r, S, c, role)
                    got[(t, q)] = b
                    assert xcd.setdefault(t, D.xcd_of(b, c)) == D.xcd_of(b, c), (r, S, c, t)
                assert set(got) == {(t, q) for t in range(S) for q in range(P.a_parts(S))}, (r, S, c)


def test_front_dies_default_is_the_fd_map(monkeypatch):
    monkeypatch.setattr(P, "FOLD_FRONT", True)
    monkeypatch.setattr(P, "FRONT_DIES", 2)  # (the knob's default: FD's block map, the ISA unchanged)
    assert not any(P.front_single(S) for S in range(1, P.FOLD_MAX + 1))


def test_maskw_layout():
    """SGLANG_AMD_MONO_MUSE_K2_MASKW (KS2's mask-first plan): off, ``k2_idx`` is today's picks + scores; on, a copy
    holds them + 2 MAX_TOKENS mask pairs (9216 B at 64 tokens) and there are two copies, copy 0 at today's offset."""
    import os
    import subprocess
    import sys

    code = (
        "from sgl_amd_mono.muse_spark.gfx1250.stages import post_attn as P\n"
        "from sgl_amd_mono.common.plan import PAIR_BYTES\n"
        "o, n = P.k2_scratch_layout()['k2_idx']\n"
        "print(P.MASKW, P.MASKW0, P.IDX_PAIRS, P.IDX_COPIES, P.IDX_COPY_BYTES, PAIR_BYTES, o, n)\n"
    )
    out = {}
    for on in ("0", "1"):
        env = dict(os.environ, SGLANG_AMD_MONO_MUSE_K2_MASKW=on)
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        out[on] = r.stdout.split()
    mt, tk = P.MAX_TOKENS, P.TOP_K
    assert out["0"][:6] == ["False", str(2 * mt * tk), str(2 * mt * tk), "1", str(2 * mt * tk * 8), "8"], out["0"]
    assert out["1"][:6] == ["True", str(2 * mt * tk), str(2 * mt * tk + 2 * mt), "2", str((2 * mt * tk + 2 * mt) * 8), "8"], out
    assert int(out["1"][4]) == 9216 or mt != 64
    assert out["1"][6] == out["0"][6], out  # copy 0 at today's offset
    assert int(out["0"][7]) == 2 * mt * tk * 8 and int(out["1"][7]) == 2 * int(out["1"][4]), out


def test_ogreg_lds():
    """SGLANG_AMD_MONO_MUSE_K2_OGREG (B1w-p's VGPR B operands): the fold's ``xs`` leaves LDS (a 4-float placeholder),
    the ring keeps the LDS form's tile count, so the fold's LDS drops by exactly the og rows' bytes at every width."""
    import os
    import subprocess
    import sys

    code = (
        "from sgl_amd_mono.muse_spark.gfx1250.stages import post_attn as P\n"
        "print(P.OGREG, *[f'{s}:{P.fold_xs_floats(s)}:{P.fold_ring(s)}:{P.k2_lds_bytes(s, True)}' for s in range(2, 17)])\n"
    )
    out = {}
    for on in ("0", "1"):
        env = dict(os.environ, SGLANG_AMD_MONO_MUSE_K2_OGREG=on)
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        out[on] = r.stdout.split()
    assert out["0"][0] == "False" and out["1"][0] == "True", out
    for off, on in zip(out["0"][1:], out["1"][1:]):
        s, xs0, ring0, lds0 = (int(x) for x in off.split(":"))
        s1, xs1, ring1, lds1 = (int(x) for x in on.split(":"))
        assert s1 == s and xs0 == P.fold_xs_floats(s, lds_form=True) and xs1 == 4 and ring1 == ring0, (off, on)
        assert lds0 - lds1 == 4 * (xs0 - 4) and lds0 <= P.FOLD_LDS_MAX, (off, on)
