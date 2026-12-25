#!/bin/bash
# rs_tp8l.sh: TP8L rowsplit re-run (CPU only, outside timed holds) on the tr8 row-split dumps of hold tp8s_b11_1224_043351
# with BOTH node dirs in one call: n1's *_r[0-9].pt (layer files only, ~1 MB each; not the _cyc files) are streamed
# node-b1 -> node-b0 (~/tp4mono/tp8s/rs/tp8s_b11_1224_043351/n1) through this host; n0 is read in place (read-only bind);
# rowsplit.py 779777ffbd07 (TP8L kit_tr) runs in a no-device, --network none 12-15 container (torch only).
set -u
D=$(cd "$(dirname "$0")" && pwd)
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
HID=tp8s_b11_1224_043351; SRC=tp4mono/tp8s/b11/h3/out/tp8l_tr/$HID; DST=tp4mono/tp8s/rs/$HID
RS=${WS}/tp4mono/campaign/lanes/TP8L/kit_tr/rowsplit.py
[ "$(md5sum < $RS | cut -c1-12)" = 779777ffbd07 ] || { echo "RS STOP: rowsplit.py md5 $(md5sum < $RS | cut -c1-12) != 779777ffbd07"; exit 3; }
timeout 60 ssh $SSHO $H11 "mkdir -p $DST/n1" && timeout 60 scp $SSHO -q $RS $H11:$DST/rowsplit.py || { echo "RS STOP: stage"; exit 3; }
timeout 600 ssh $SSHO $H12 "cd $SRC/n1 && tar -cf - --no-recursion \$(ls | grep -E '_r[0-9]\.pt$')" | timeout 600 ssh $SSHO $H11 "tar -xf - -C $DST/n1" ||
  { echo "RS STOP: n1 transfer"; exit 3; }
echo "RS n1 files on node-b0: $(timeout 30 ssh $SSHO $H11 "ls $DST/n1 | wc -l")"
timeout 900 ssh $SSHO $H11 "timeout 840 nice -n 10 docker run --rm --name yyq_rs_\$(date +%H%M%S) --network none --ulimit core=0 \
  -v ~/$SRC/n0:/rs/n0:ro -v ~/$DST:/rs/x -w /tmp lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 \
  bash -c 'for a in \"/rs/n0\" \"/rs/x/n1\" \"/rs/n0 /rs/x/n1\"; do echo \"=== RS CALL rowsplit.py \$a\"; python3 -P /rs/x/rowsplit.py \$a; echo \"=== RS rc \$?\"; done'" > "$D/rs_tp8l.out" 2>&1
echo "RS rc=$? out $D/rs_tp8l.out ($(wc -l < "$D/rs_tp8l.out") lines)"
