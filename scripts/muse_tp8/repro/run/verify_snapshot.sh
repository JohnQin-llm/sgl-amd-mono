#!/usr/bin/env bash
# Verify this commit's tree against the served tarball's file list (results/served_tree.files.md5, made by untarring the
# served tarball: one "md5  path" line per file).
#   bash verify_snapshot.sh [TREE_ROOT]     (default: this commit's root; e.g. a `git archive <sha> | tar -x` dir)
# Expected: the file sets are equal outside scripts/muse_tp8/repro/ (and tools/tep8/, the infra snapshot added on top), and the md5s are equal except (pushed snapshot only) the
# files of the comment-only neutralised lines listed in results/neutralised_lines.txt (the -hist provenance branch: none).
set -u
REPRO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${1:-$(cd "$REPRO/../../.." && pwd)}
L=$REPRO/results/served_tree.files.md5
cd "$ROOT" || exit 2
extra=$(comm -13 <(cut -c35- "$L" | LC_ALL=C sort) <(find . -type f ! -path './scripts/muse_tp8/repro/*' ! -path './tools/tep8/*' ! -path './.git/*' ! -path './.git' | sed 's|^\./||' | LC_ALL=C sort))
missing=$(comm -23 <(cut -c35- "$L" | LC_ALL=C sort) <(find . -type f ! -path './.git/*' ! -path './.git' | sed 's|^\./||' | LC_ALL=C sort))
diffs=$(md5sum -c "$L" 2>/dev/null | grep -v ': OK$' | sed 's/: FAILED.*//' | LC_ALL=C sort)
want=$(cut -d: -f1 "$REPRO/results/neutralised_lines.txt" | LC_ALL=C sort -u)
echo "served files: $(wc -l < "$L"); missing here: $(echo -n "$missing" | grep -c .); extra outside the repro dir: $(echo -n "$extra" | grep -c .)"
echo "md5 differences: ${diffs:-none}" | tr '\n' ' '; echo
if [ -z "$missing" ] && [ -z "$extra" ] && [ -z "$diffs" ]; then
  echo "VERIFY PASS: == served tarball exactly, outside scripts/muse_tp8/repro/"
elif [ -z "$missing" ] && [ -z "$extra" ] && [ "$diffs" = "$want" ]; then
  echo "VERIFY PASS: == served tarball except scripts/muse_tp8/repro/ and the comment-only lines in results/neutralised_lines.txt"
else
  echo "VERIFY FAIL"; [ -n "$missing" ] && echo "missing: $missing"; [ -n "$extra" ] && echo "extra: $extra"; exit 1
fi
