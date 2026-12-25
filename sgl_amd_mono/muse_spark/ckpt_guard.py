# SPDX-License-Identifier: Apache-2.0
"""Checkpoint completeness guard (SGLANG_AMD_MONO_CKPT_SHARDS=<n>, unset = off).

SGLang's loader globs ``*.safetensors`` in the model dir and loads what it finds. On a
directory whose listing can fail (an NFS readdir returning EIO), a short listing turns
into a partial load without an error. With the variable set, ``check_shards`` refuses
unless the index names exactly ``n`` shard files, every one of them exists by name, and
a listing of the dir finds exactly those. The spec runs it before the TP workers start
and again on every rank after its weights loaded, and raises: never a silent partial
load. A transient listing or read error (EIO about 1 in 20 on the node-e NFS mount) must
not refuse a good checkpoint, so the check is repeated (``ATTEMPTS``, ``RETRY_S``
apart) and refuses only when every attempt finds a problem.
"""

from __future__ import annotations

import glob
import json
import os
import time

CKPT_SHARDS_ENV = "SGLANG_AMD_MONO_CKPT_SHARDS"
# (SGLANG_AMD_MONO_CKPT_PATH: the model dir where the caller has none)
INDEX = "model.safetensors.index.json"
ATTEMPTS = 5
RETRY_S = 2.0


def expected_shards() -> int | None:
    v = os.environ.get(CKPT_SHARDS_ENV, "").strip()
    return int(v) if v else None


def shard_problems(path: str, expect: int) -> list[str]:
    """What is wrong with ``path``'s shard set (empty: complete)."""
    try:
        with open(os.path.join(path, INDEX)) as f:
            want = sorted(set(json.load(f)["weight_map"].values()))
    except (OSError, ValueError, KeyError) as e:
        return [f"{path}/{INDEX} unreadable: {e!r}"]
    out = []
    if len(want) != expect:
        out.append(f"the index names {len(want)} shards, {CKPT_SHARDS_ENV}={expect}")
    missing = [n for n in want if not os.path.isfile(os.path.join(path, n))]
    if missing:
        out.append(f"{len(missing)} indexed shards missing by name: {missing[:4]}")
    listed = sorted(os.path.basename(p) for p in glob.glob(os.path.join(path, "*.safetensors")))
    if listed != want:
        out.append(
            f"a listing finds {len(listed)} shard files, the index {len(want)} "
            f"(only listed: {sorted(set(listed) - set(want))[:4]}, not listed: {sorted(set(want) - set(listed))[:4]})"
        )
    return out


def check_shards(path: str | None, where: str) -> None:
    """Raise unless ``path`` holds the complete shard set (no-op when the guard is off)."""
    expect = expected_shards()
    if expect is None:
        return
    path = path or os.environ.get("SGLANG_AMD_MONO_CKPT_PATH")
    if not path:
        raise RuntimeError(f"checkpoint guard ({where}): no model path")
    for attempt in range(1, ATTEMPTS + 1):
        problems = shard_problems(path, expect)
        if not problems:
            return
        if attempt < ATTEMPTS:
            time.sleep(RETRY_S)
    raise RuntimeError(f"checkpoint guard ({where}, {path}, {ATTEMPTS} attempts): " + "; ".join(problems))
