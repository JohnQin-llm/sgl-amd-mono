# SPDX-License-Identifier: Apache-2.0
"""``ckpt_guard.check_shards`` on CPU: off when unset; refuses a missing, an unlisted
or an extra shard and a wrong count; passes the complete set (also through symlinks)."""

import json
import os

import pytest

from sgl_amd_mono.muse_spark import ckpt_guard as G


def _ckpt(tmp_path, n=3, skip=()):
    names = [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]
    (tmp_path / G.INDEX).write_text(json.dumps({"weight_map": {f"w{i}": names[i % n] for i in range(2 * n)}}))
    for i, nm in enumerate(names):
        if i not in skip:
            (tmp_path / nm).write_bytes(b"x")
    return names


def test_off_when_unset(tmp_path, monkeypatch):
    monkeypatch.delenv(G.CKPT_SHARDS_ENV, raising=False)
    G.check_shards(str(tmp_path / "nothing"), "t")


def test_complete_set_passes_also_through_links(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    names = _ckpt(src)
    links = tmp_path / "links"
    links.mkdir()
    for nm in names + [G.INDEX]:
        (links / nm).symlink_to(src / nm)
    monkeypatch.setenv(G.CKPT_SHARDS_ENV, "3")
    G.check_shards(str(src), "t")
    G.check_shards(str(links), "t")


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(G.time, "sleep", lambda s: None)


@pytest.mark.parametrize("case", ["missing", "count", "extra", "noindex"])
def test_refuses(tmp_path, monkeypatch, case):
    monkeypatch.setenv(G.CKPT_SHARDS_ENV, "4" if case == "count" else "3")
    _ckpt(tmp_path, skip=(1,) if case == "missing" else ())
    if case == "extra":
        (tmp_path / "model-stray.safetensors").write_bytes(b"x")
    if case == "noindex":
        (tmp_path / G.INDEX).unlink()
    with pytest.raises(RuntimeError, match="checkpoint guard"):
        G.check_shards(str(tmp_path), "t")


def _flaky(monkeypatch, fails, what):
    """Make the first ``fails`` listings (glob) or index reads (open) raise EIO."""
    left = [fails]
    real = G.glob.glob if what == "glob" else open

    def f(*a, **k):
        if left[0] > 0 and (what == "glob" or str(a[0]).endswith(G.INDEX)):
            left[0] -= 1
            if what == "glob":
                return []  # a failed readdir lists nothing
            raise OSError(5, "Input/output error")
        return real(*a, **k)

    if what == "glob":
        monkeypatch.setattr(G.glob, "glob", f)
    else:
        monkeypatch.setattr("builtins.open", f)
    return left


@pytest.mark.parametrize("what", ["glob", "open"])
def test_a_transient_error_is_retried(tmp_path, monkeypatch, what):
    monkeypatch.setenv(G.CKPT_SHARDS_ENV, "3")
    _ckpt(tmp_path)
    left = _flaky(monkeypatch, G.ATTEMPTS - 1, what)
    G.check_shards(str(tmp_path), "t")
    assert left[0] == 0


@pytest.mark.parametrize("what", ["glob", "open"])
def test_a_persistent_error_refuses_after_every_attempt(tmp_path, monkeypatch, what):
    monkeypatch.setenv(G.CKPT_SHARDS_ENV, "3")
    _ckpt(tmp_path)
    _flaky(monkeypatch, G.ATTEMPTS, what)
    with pytest.raises(RuntimeError, match=f"{G.ATTEMPTS} attempts"):
        G.check_shards(str(tmp_path), "t")


def test_the_path_falls_back_to_the_env(tmp_path, monkeypatch):
    monkeypatch.setenv(G.CKPT_SHARDS_ENV, "3")
    _ckpt(tmp_path)
    monkeypatch.setenv("SGLANG_AMD_MONO_CKPT_PATH", os.fspath(tmp_path))
    G.check_shards(None, "t")
    monkeypatch.delenv("SGLANG_AMD_MONO_CKPT_PATH")
    with pytest.raises(RuntimeError, match="no model path"):
        G.check_shards(None, "t")
