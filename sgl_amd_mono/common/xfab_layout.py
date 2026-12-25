# SPDX-License-Identifier: Apache-2.0
"""The fabric collectives' geometry (``xfab.py``, ``xfab_kernels.py``), importable without FlyDSL.

Each rank's peer buffer (byte offsets, the same on every rank)::

    flags   the guard's peer error flags (guard.FLAG_BYTES)
    os      one-shot all-reduce inbox   [CTA G_OS][copy 2][src W][SLOT_W words]       sentinel words
    ag      all-gather inbox            [CTA G_AG][copy 2][src W][SLOT_W words]       tagged pairs
    ts      two-shot all-reduce / reduce-scatter inbox
                                        [CTA G_TS][copy 2][phase RS, AG][src W][SLOT_W words]  sentinel words
    bg      big all-gather inbox        [CTA G_TS][copy 2][src W][SLOT_W words]       plain words
    bf      big all-gather flags        [CTA G_TS][copy 2][src W] int32               tags

A slot is a CTA's 256 threads x 16 B (an all-gather thread's 8 B as two tagged pairs). The control
buffer (local int32): the guard block, then a counter a CTA for each algorithm.
"""

TPB = 256  # threads a CTA
SLOT_W = TPB * 4  # int32 words of a (CTA, copy, src) slot
G_OS = 128  # one-shot CTAs: 128 x 4 KB = ONESHOT_LIMIT
G_AG = 128  # all-gather CTAs: 128 x 2 KB a rank = AG_LIMIT
G_TS = 256  # two-shot CTAs (one a compute unit)
W_MAX = 8  # ranks (the guard's flag words)

GUARD_WORDS = 8  # guard.GUARD_WORDS (checked at build)
FLAG_BYTES = 256  # guard.FLAG_BYTES (checked at build)
CTR_OS = GUARD_WORDS
CTR_AG = CTR_OS + G_OS
CTR_TS = CTR_AG + G_AG
CTR_BG = CTR_TS + G_TS
CTL_WORDS = CTR_BG + G_TS

ONESHOT_LIMIT = G_OS * TPB * 16  # bytes: the largest one-shot all-reduce
AG_LIMIT = G_AG * TPB * 8  # bytes a rank: the largest tagged (one-hop) all-gather
AR_LIMIT = 1 << 30  # bytes: word offsets stay int32 (also a big all-gather's output)
_ALIGN = 1 << 16


def _up(n: int, a: int = _ALIGN) -> int:
    return -(-n // a) * a


def layout(W: int) -> dict:
    """Byte offsets and sizes of the regions in a rank's peer buffer for ``W`` ranks."""
    assert 2 <= W <= W_MAX, W
    slot = SLOT_W * 4
    os_b = G_OS * 2 * W * slot
    ag_b = G_AG * 2 * W * slot
    ts_b = G_TS * 2 * 2 * W * slot
    bg_b = G_TS * 2 * W * slot
    bf_b = G_TS * 2 * W * 4
    flags = 0
    os_ = _up(FLAG_BYTES)
    ag = os_ + _up(os_b)
    ts = ag + _up(ag_b)
    bg = ts + _up(ts_b)
    bf = bg + _up(bg_b)
    return {
        "flags": flags,
        "os": os_,
        "os_bytes": os_b,
        "ag": ag,
        "ag_bytes": ag_b,
        "ts": ts,
        "ts_bytes": ts_b,
        "bg": bg,
        "bg_bytes": bg_b,
        "bf": bf,
        "bf_bytes": bf_b,
        "bytes": bf + _up(bf_b),
    }


def oneshot_grid(nbytes: int) -> int:
    return -(-(nbytes // 16) // TPB)


def twoshot_grid(nbytes: int, W: int) -> int:
    return min(G_TS, -(-(nbytes // 16) // (W * TPB)))


def gather_grid(nbytes_rank: int) -> int:
    return -(-(nbytes_rank // 8) // TPB)


def blocked_grid(nbytes_rank: int) -> int:
    """Reduce-scatter (its output bytes) and big all-gather (a rank's bytes): chunks of 256 x 16 B."""
    return min(G_TS, -(-(nbytes_rank // 16) // TPB))
