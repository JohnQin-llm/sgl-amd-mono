#!/bin/bash
# mres.sh <model dir> <list "size relpath"> (TP8S 16:2xZ; main 16:2xZ: INFO ONLY, never waits, never fails the step):
# page-cache residency of the model before a server start (node-a1 reads the 816B from NFS by exact name). fincore
# (util-linux) over the listed files by exact name if present; else prints "no fincore". Always exits 0.
M=$1; L=$2; H=$(cat /etc/hostname 2> /dev/null || hostname)
command -v fincore > /dev/null 2>&1 || { echo "MRES INFO $H $M: no fincore in this image (residency not measured)"; exit 0; }
tot=$(awk '{s+=$1} END {print s}' "$L")
res=$(cut -d" " -f2- "$L" | tr '\n' '\0' | (cd "$M" && timeout 60 xargs -0 fincore --bytes --noheadings --output RES 2> /dev/null) | awk '{s+=$1} END {print s+0}')
echo "MRES INFO $H $M resident $(awk -v r=$res -v t=$tot 'BEGIN {printf "%.1f%% (%.0f of %.0f GB)", 100*r/t, r/1e9, t/1e9}')"
exit 0
