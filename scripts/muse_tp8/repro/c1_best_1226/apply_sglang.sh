#!/usr/bin/env bash
# Copy this config's SGLang files over the image's SGLang and check every file's md5 (sglang_files.md5: 64 files under
# python/sglang, the files of sglang-amd mi455x/tp4-serving that differ from the image's SGLang afeee9ccff).
# Run inside a FRESH container of the image (lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215), on both nodes,
# before the first server start.
#   bash apply_sglang.sh <sglang-amd checkout at the paired commit> [SGLANG_ROOT]   (default /sgl-workspace/sglang)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=${1:?the sglang-amd checkout (branch mi455x/tp4-serving at the paired commit)}
DST=${2:-/sgl-workspace/sglang}
[ -d "$DST/python/sglang" ] || { echo "no $DST/python/sglang" >&2; exit 2; }
(cd "$SRC" && md5sum -c --quiet "$HERE/sglang_files.md5") || { echo "SOURCE FAIL: $SRC is not the paired commit" >&2; exit 3; }
(cd "$SRC" && awk '{print $2}' "$HERE/sglang_files.md5" | tar -cf - -T -) | tar -C "$DST" --no-same-owner -xf -
(cd "$DST" && md5sum -c --quiet "$HERE/sglang_files.md5") || { echo "OVERLAY FAIL: md5 mismatch" >&2; exit 3; }
echo "OVERLAY OK: $(wc -l < "$HERE/sglang_files.md5") files over $DST/python/sglang == sglang_files.md5"
