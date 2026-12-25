#!/bin/bash
# expchk11.sh [hosts]: read-only full b11_expect check on node-b0 / node-b1 (main 03:3xZ after the 03:28 [C] presub miss):
# every file the local b11_expect lists must sit on the node with that sha256, and the node's b11_expect == local. rc 7 on a miss.
set -u
D=$(cd "$(dirname "$0")" && pwd)
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
LM=$(md5sum < "$D/b11_expect" | cut -c1-32); rc=0
for h in ${1:-node-b0 node-b1}; do
  o=$(timeout 300 ssh $SSHO "${SSH_USER}@node-$h" 'm=$(md5sum < ~/tp4mono/tp8s/b11/b11_expect | cut -c1-32); n=$(sed "s#^~/#$HOME/#" ~/tp4mono/tp8s/b11/b11_expect | awk "{print \$2\"  \"\$1}" | sha256sum -c --quiet 2>&1 | grep -c -E "FAILED|No such"); echo "$m $n"' 2>/dev/null)
  set -- $o
  if [ "${1:-}" = "$LM" ] && [ "${2:-x}" = 0 ]; then echo "EXPCHK OK $h: b11_expect == local ($(wc -l < "$D/b11_expect") files, all match)"
  else echo "EXPCHK FAIL $h: node expect md5 ${1:-?} (local $LM), bad files ${2:-?}"; rc=7; fi
done
exit $rc
