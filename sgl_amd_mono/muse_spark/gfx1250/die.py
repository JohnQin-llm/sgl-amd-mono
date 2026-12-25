# SPDX-License-Identifier: Apache-2.0
"""Which base die a block runs on, for die-local hand-offs (gfx1250, MI455X).

The 8 XCDs sit on 2 base dies, XCDs 0-3 on die 0 and 4-7 on die 1, and the L2 is on the dies: a hand-off whose
producers run on the consumer's die stays on that die. Under the plain dispatch (no role rotation, no clusters) a
launch's blocks go round-robin over the XCDs from the launch's rotation c (``hw_rotation``, from HW_ID2): block b
runs on XCD (b + c) & 7. So every aligned group of 8 blocks holds 4 blocks of each die, and a die's blocks are
numbered 0 .. BLOCKS / 2 - 1 (the block's rank on its die) from either end of the launch.

c is known only on the device. A stage that places work by die maps (die, rank) to its jobs, or finds the block
of a given (die, rank) with ``block_up`` / ``block_down``. The helpers read the hardware block id, not
``role_bid``: under a role rotation (MUSE_ROT) the role and the die part ways.

The pure functions (``xcd_of`` .. ``block_down``) take Python ints and FlyDSL Int32 values alike (the unit test
runs them on ints); ``cta_die`` / ``die_rank`` / ``die_pos`` apply them to this block. Their c may also be a function
that reads it (``hw_rotation``), called where the formula first needs c. Every value is wave-uniform.
"""

import flydsl.expr as fx

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.muse_spark.gfx1250.device import hw_rotation

XCDS = 8  # XCDs a GPU
DIES = 2  # base dies a GPU
DIE_XCDS = XCDS // DIES  # XCDs a die: die d holds XCDs d DIE_XCDS .. (d + 1) DIE_XCDS - 1
DIE_BLOCKS = BLOCKS // DIES  # blocks a die (a launch of BLOCKS blocks)
assert BLOCKS % XCDS == 0, BLOCKS


def _c(c):
    return c() if callable(c) else c


def xcd_of(b, c):
    """Block b's XCD under the plain dispatch with rotation c."""
    return (b + _c(c)) & (XCDS - 1)


def die_of(b, c):
    """Block b's die (0 / 1)."""
    return xcd_of(b, c) >> 2


def rank_up(b, c):
    """Block b's rank on its die, counted up from block 0."""
    return (b >> 3) * DIE_XCDS + ((b + _c(c)) & (DIE_XCDS - 1))


def rank_down(b, c):
    """Block b's rank on its die, counted down from the launch's last block."""
    return (((BLOCKS - 1) - b) >> 3) * DIE_XCDS + ((b + _c(c)) & (DIE_XCDS - 1))


def block_up(d, k, c):
    """The block of rank k (``rank_up``) on die d."""
    return (k >> 2) * XCDS + ((d * DIE_XCDS + (k & (DIE_XCDS - 1)) - _c(c)) & (XCDS - 1))


def block_down(d, k, c):
    """The block of rank k (``rank_down``) on die d."""
    return (BLOCKS - XCDS) - (k >> 2) * XCDS + ((d * DIE_XCDS + (k & (DIE_XCDS - 1)) - _c(c)) & (XCDS - 1))


def cta_die():
    """This block's die."""
    return die_of(fx.block_idx.x, hw_rotation)


def die_rank():
    """This block's rank on its die, counted down from the launch's last block (``rank_down``)."""
    return rank_down(fx.block_idx.x, hw_rotation)


def og_copy(nrep: int):
    """(``device.K2_OGR``) this block's copy of nrep (a power of 2 <= 2 XCDS) under the plain dispatch: XCD group
    x / (XCDS / nrep), so a copy's readers share an L2 (die, XCD pair, XCD); past XCDS, a copy for each of the XCD's
    nrep / XCDS block classes (b / XCDS)."""
    b, c = fx.block_idx.x, hw_rotation()
    x = xcd_of(b, c)
    if nrep <= XCDS:
        return x // (XCDS // nrep)
    return x * (nrep // XCDS) + (b // XCDS) % (nrep // XCDS)


def die_pos(down=False):
    """(die, rank) of this block from one HW_ID2 read; the rank counted up (``rank_up``) or down."""
    b, c = fx.block_idx.x, hw_rotation()
    return die_of(b, c), (rank_down(b, c) if down else rank_up(b, c))
