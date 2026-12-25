#!/usr/bin/env bash
# Digest of a FlyDSL runtime cache dir (the measured session's form): md5 of the sorted per-file md5 list, *.lock excluded.
# Both nodes must print the same digest before a timed start (one cache, built once, copied to both).
#   bash cache_digest.sh <cache dir>
set -euo pipefail
D=${1:?cache dir}
[ -d "$D" ] || { echo "empty (no dir)"; exit 0; }
n=$(find "$D" -type f ! -name '*.lock' | wc -l)
d=$(cd "$D" && find . -type f ! -name '*.lock' -print0 | LC_ALL=C sort -z | xargs -0 -r md5sum | md5sum | cut -c1-16)
echo "digest $d ($n files)"
