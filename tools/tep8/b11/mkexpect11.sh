#!/bin/bash
# mkexpect11.sh: b11_expect = the XN1_CACHE_EXPECT file for every 11/12 hold: sha256 of every immutable bundle file as it
# will sit on the node (~/tp4mono/tp8s/b11/...): h3 mono tree + work kit, canon cgwrap, TP8K s4/s4t1 kits, our tp8s kit,
# lane kits (FDR FK3 FK12 tp8x TP8L), every tree. Caches are NOT listed (compiled on the node; RUN_ONLY + CACHE CHANGED guard).
set -u
D=$(cd "$(dirname "$0")" && pwd); B=$D/bundle/x
( cd "$B" && find tp8s/h3/mono tp8s/h3/work forge/work forge/tp8k/s4 forge/tp8k/s4t1 forge/tp8s forge/FDR forge/FK3 forge/FK12 \
    forge/tp8x forge/TP8L forge/trees forge/kit forge/s5trees -type f ! -name '.*.new' ! -path '*/__pycache__/*' ! -path '*/cache/*' -print0 | LC_ALL=C sort -z |
  xargs -0 sha256sum | awk '{p=$2; sub(/^forge\//,"kf/",p); sub(/^tp8s\//,"",p); print "~/tp4mono/tp8s/b11/" p " " $1}' ) > "$D/.b11_expect.new" &&
  mv "$D/.b11_expect.new" "$D/b11_expect" && echo "b11_expect $(wc -l < "$D/b11_expect") files"
