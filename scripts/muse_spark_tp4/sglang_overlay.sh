#!/bin/bash
# sglang_overlay.sh SGLANG_SRC [IMAGE_SGLANG]: `docker run` arguments that mount, read-only, every file the
# mi455x/tp4-serving SGLang branch adds or changes (vs the image's SGLang commit) over the image's SGLang tree.
#   SGLANG_SRC     a checkout of the mi455x/tp4-serving branch
#   IMAGE_SGLANG   the image's SGLang checkout (default /sgl-workspace/sglang)
#   SGLANG_BASE    the image's SGLang commit (default afeee9ccff, lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215)
set -eu
SRC=$(cd "${1:?usage: sglang_overlay.sh <mi455x/tp4-serving checkout> [image sglang dir]}" && pwd)
DST=${2:-/sgl-workspace/sglang}
BASE=${SGLANG_BASE:-afeee9ccff47862cb225b7388affe8c798d470ba}
git -C "$SRC" cat-file -e "$BASE^{commit}" || { echo "base $BASE not in $SRC (fetch it first)" >&2; exit 1; }
git -C "$SRC" diff --name-only --diff-filter=AM "$BASE" HEAD -- python/sglang |
  while read -r f; do printf -- '-v %s:%s:ro ' "$SRC/$f" "$DST/$f"; done
echo
