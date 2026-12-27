#!/usr/bin/env bash
# Check a checkout of this branch against the served mono tree (served_tree.files.md5: every file of the measured tree).
# PASS when every served file is present and equal, except the files listed in neutralised_lines.txt (comment text
# only), and the only extra files are this directory and scripts/muse_tp8/repro/C1_SB.md (an earlier config's README).
#   bash verify_tree.sh [checkout]      (default: this checkout)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${1:-$(cd "$HERE/../../../.." && pwd)}
cd "$ROOT"
NEUT=$(grep -v '^#' "$HERE/neutralised_lines.txt" | cut -d: -f1 | sort -u)
bad=0; same=0; neut=0
while read -r m p; do
  if [ ! -f "$p" ]; then echo "MISSING $p"; bad=1; continue; fi
  if [ "$(md5sum < "$p" | cut -d' ' -f1)" = "$m" ]; then same=$((same + 1))
  elif grep -qxF "$p" <<< "$NEUT"; then neut=$((neut + 1))
  else echo "DIFFERS $p"; bad=1; fi
done < "$HERE/served_tree.files.md5"
extra=$(comm -13 <(awk '{print $2}' "$HERE/served_tree.files.md5" | LC_ALL=C sort) \
  <(git ls-files 2> /dev/null | LC_ALL=C sort || find . -type f ! -path './.git/*' | sed 's|^\./||' | LC_ALL=C sort) |
  grep -vE '^(scripts/muse_tp8/repro/c1_best_1226/|scripts/muse_tp8/repro/C1_SB\.md$)' || true)
[ -z "$extra" ] || { echo "EXTRA $(echo "$extra" | tr '\n' ' ')"; bad=1; }
echo "served files: $same equal, $neut neutralised (comment text), $(wc -l < "$HERE/served_tree.files.md5") total"
[ $bad = 0 ] && echo "TREE PASS" || { echo "TREE FAIL"; exit 1; }
