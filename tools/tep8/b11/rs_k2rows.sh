#!/bin/bash
# rs_k2rows.sh: CPU only (no device, --network none, nice 10), run between holds, never during a timed job on node-b0.
# On the M0 np8 traced dumps of hold tp8s_b11_1224_043351 (tree 813a2f6):
#   FFD k2rows.py 02325e1e0e2c: n0+n1, then n0, then n1 (FFD 06:0xZ ask: K2ROW lines to FFD + TP8L)
#   TP8L rowsplit.py 3dd44e554aa6 (row9b split by owner + TP8X XRANK lines): n0, n1, n0+n1 (output to TP8L + TP8X)
# n1's layer dumps (*_r[0-9].pt, not _cyc) are streamed node-b1 -> node-b0 through this host into ~/tp4mono/tp8s/rs/<hold>/n1;
# n0 is bound read-only in place. Binds via --mount (refuses a missing source; checked first anyway).
set -u
D=$(cd "$(dirname "$0")" && pwd)
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H11=${NODE_B0_SSH}; H12=${NODE_B1_SSH}
HID=tp8s_b11_1224_043351; SRC=tp4mono/tp8s/b11/h3/out/tp8l_tr/$HID; DST=tp4mono/tp8s/rs/$HID
L=${WS}/tp4mono/campaign/lanes
KR=$L/FFD/kit/k2rows/k2rows.py; RS=$L/TP8L/kit_tr/rowsplit.py
OUT=$D/rs_k2rows.out
[ "$(md5sum < $KR | cut -c1-12)" = 02325e1e0e2c ] || { echo "RK STOP: k2rows.py md5 $(md5sum < $KR | cut -c1-12) != 02325e1e0e2c"; exit 3; }
RSM=$(md5sum < $RS | cut -c1-12); [ "$RSM" = 3dd44e554aa6 ] || { echo "RK STOP: rowsplit.py md5 $RSM != 3dd44e554aa6 (TP8L 06:1xZ)"; exit 3; }
# never next to a timed job on node-b0: refuse while any of our xlock containers runs a step there
busy=$(timeout 30 ssh $SSHO $H11 "docker ps --format '{{.Names}}' | grep -E '^yyq_xl_' | while read c; do docker top \$c -eo args 2>/dev/null | tail -n +2 | grep -vE 'sleep infinity|docker-init' | head -1 | sed \"s|^|\$c: |\"; done")
[ -z "$busy" ] || { echo "RK STOP: a step is running in our container on node-b0: $busy"; exit 3; }
timeout 60 ssh $SSHO $H11 "test -d ~/$SRC/n0 && mkdir -p ~/$DST/n1" || { echo "RK STOP: n0 dir missing or mkdir failed"; exit 3; }
timeout 60 scp $SSHO -q $KR $H11:$DST/k2rows.py && timeout 60 scp $SSHO -q $RS $H11:$DST/rowsplit.py || { echo "RK STOP: stage"; exit 3; }
n1=$(timeout 30 ssh $SSHO $H11 "ls ~/$DST/n1 | grep -cE '_r[0-9]\.pt$'")
if [ "${n1:-0}" -lt 1 ]; then
  timeout 600 ssh $SSHO $H12 "cd $SRC/n1 && tar -cf - --no-recursion \$(ls | grep -E '_r[0-9]\.pt$')" | timeout 600 ssh $SSHO $H11 "tar -xf - -C $DST/n1" ||
    { echo "RK STOP: n1 transfer"; exit 3; }
fi
echo "RK n0 files $(timeout 30 ssh $SSHO $H11 "ls ~/$SRC/n0 | grep -cE '_r[0-9]\.pt$'"), n1 files on node-b0 $(timeout 30 ssh $SSHO $H11 "ls ~/$DST/n1 | grep -cE '_r[0-9]\.pt$'"); k2rows 02325e1e0e2c, rowsplit $RSM"
timeout 900 ssh $SSHO $H11 "timeout 840 nice -n 10 docker run --rm --name yyq_rk_\$(date +%H%M%S) --network none --ulimit core=0 \
  --mount type=bind,src=\$HOME/$SRC/n0,dst=/rs/n0,readonly --mount type=bind,src=\$HOME/$DST,dst=/rs/x -w /tmp \
  lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215 bash -c '
  for a in \"/rs/n0 /rs/x/n1\" \"/rs/n0\" \"/rs/x/n1\"; do echo \"=== K2 CALL k2rows.py \$a\"; python3 -P /rs/x/k2rows.py \$a; echo \"=== K2 rc \$?\"; done
  for a in \"/rs/n0\" \"/rs/x/n1\" \"/rs/n0 /rs/x/n1\"; do echo \"=== RS CALL rowsplit.py \$a\"; python3 -P /rs/x/rowsplit.py \$a; echo \"=== RS rc \$?\"; done'" > "$OUT" 2>&1
echo "RK rc=$? out $OUT ($(wc -l < "$OUT") lines)"
