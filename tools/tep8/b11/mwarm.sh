#!/bin/bash
# mwarm.sh <model dir> <list "size relpath"> <out prefix> (TP8S 16:1xZ): md5 every listed file by EXACT name (no ls/glob of the
# model dir), 16 readers, nice/ionice, up to 3 tries a file on read errors; doubles as a page-cache warm on node-a1 (NFS source).
set -u; M=$1; L=$2; O=$3
cut -d" " -f2- "$L" > $O.names
one() { local f=$1 t; for t in 1 2 3; do r=$(md5sum "$M/$f" 2>&1) && { echo "${r%% *}  $f"; return 0; }; echo "RETRY $t $f: $r" >&2; sleep 5; done; echo "FAILED $f" >&2; return 1; }
export -f one; export M
s=$(date +%s); tr '\n' '\0' < $O.names | nice -n 19 ionice -c3 xargs -0 -P 16 -I{} bash -c 'one "$@"' _ {} > $O.md5 2> $O.err
echo "MWARM $(hostname -s) files $(wc -l < $O.md5)/$(wc -l < $O.names) failed $(grep -c ^FAILED $O.err) retries $(grep -c ^RETRY $O.err) secs $(( $(date +%s) - s ))" | tee $O.done
