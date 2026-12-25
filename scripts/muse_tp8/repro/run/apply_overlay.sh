#!/usr/bin/env bash
# Copy the served SGLang overlay (54 files under python/sglang) over the image's SGLang and verify every file's md5.
# Run inside a FRESH container of the 12-15 image, on both nodes, before the first server start.
#   bash apply_overlay.sh [SGLANG_ROOT]      (default /sgl-workspace/sglang: the image's checkout)
set -euo pipefail
REPRO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DST=${1:-/sgl-workspace/sglang}
[ -d "$DST/python/sglang" ] || { echo "no $DST/python/sglang" >&2; exit 2; }
cp -a "$REPRO/sglang_overlay/python/sglang/." "$DST/python/sglang/"
(cd "$DST" && md5sum -c --quiet "$REPRO/sglang_overlay.files.md5") || { echo "OVERLAY FAIL: md5 mismatch" >&2; exit 3; }
echo "OVERLAY OK: $(wc -l < "$REPRO/sglang_overlay.files.md5") files over $DST/python/sglang == sglang_overlay.files.md5"
