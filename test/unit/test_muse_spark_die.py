# SPDX-License-Identifier: Apache-2.0
"""The Muse Spark gfx1250 die map on CPU (``gfx1250/die.py``): under the plain dispatch every rotation c gives
each die BLOCKS / 2 blocks with ranks 0 .. BLOCKS / 2 - 1 from either end, and ``block_up`` / ``block_down``
invert the ranks."""

import pytest

from sgl_amd_mono.common.plan import BLOCKS

# The module builds FlyDSL helpers with AITER's buffer ops (device.py): the CPU runner has no AITER, the unit tests
# in the SGLang ROCm image run this.
pytest.importorskip("aiter")
from sgl_amd_mono.muse_spark.gfx1250 import die as D  # noqa: E402


@pytest.mark.parametrize("c", range(D.XCDS))
def test_ranks_cover_each_die(c):
    for rank in (D.rank_up, D.rank_down):
        seen = {0: set(), 1: set()}
        for b in range(BLOCKS):
            d, k = D.die_of(b, c), rank(b, c)
            assert D.xcd_of(b, c) // D.DIE_XCDS == d and 0 <= k < D.DIE_BLOCKS
            seen[d].add(k)
        assert all(s == set(range(D.DIE_BLOCKS)) for s in seen.values())


@pytest.mark.parametrize("c", range(D.XCDS))
def test_block_inverts_rank(c):
    for b in range(BLOCKS):
        d = D.die_of(b, c)
        assert D.block_up(d, D.rank_up(b, c), c) == b
        assert D.block_down(d, D.rank_down(b, c), c) == b


@pytest.mark.parametrize("c", range(D.XCDS))
def test_aligned_groups_split_evenly(c):
    for g in range(0, BLOCKS, D.XCDS):
        assert sum(D.die_of(b, c) for b in range(g, g + D.XCDS)) == D.DIE_XCDS


def test_die_rank_matches_the_drm_form():
    # (K2_DRM) the merge's die copies: rank counted down from the last block, 4 ((BLOCKS - 1 - b) // 8) + ((b + c) & 3)
    for c in range(D.XCDS):
        for b in range(BLOCKS):
            assert D.rank_down(b, c) == 4 * ((BLOCKS - 1 - b) // 8) + ((b + c) & 3)
            assert D.die_of(b, c) == ((b + c) & 7) >> 2
