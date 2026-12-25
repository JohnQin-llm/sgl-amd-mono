#!/bin/bash
# mkmanifest.sh <hold id> <local hold log>: RUN_MANIFEST_<hold>.md (temp+mv) in kit/b11/ and next to the hold logs on
# node-b0 (~/tp4mono/xn1/run_<hold>/). Rows: base, train1. Local bundle files are the parity-checked node copies.
# One ssh to node-b0 for the executed launch CMD + cache digest of the hold's node-0 step log (read-only).
set -u
HID=$1; HLOG=$2
D=$(cd "$(dirname "$0")" && pwd); B=$D/bundle/x/forge; W=$B/work/s5
TID=tep8_bef2a79c6035_mn1; T=$B/s5trees/$TID; KIT=$B/kit/ce02l
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
H=${NODE_B0_SSH}
m5() { md5sum "$1" | cut -c1-12; }
NODE=$(timeout 40 ssh $SSHO $H "f=\$(ls ~/tp4mono/xn1/run_$HID/step*_\$(hostname -s).log 2>/dev/null | head -1); grep -E 'start: python3 -m sglang.launch_server|cache digest|prefill graph:|image: sglang|flydsl:' \$f 2>/dev/null | sed 's/^[^]]*\] //'" 2>/dev/null)
CMD=$(grep -m1 'start: python3' <<< "$NODE" | sed 's/^.*start: //')
DIG=$(grep 'cache digest' <<< "$NODE" | tail -1)
IMGL=$(grep -m1 'image: sglang' <<< "$NODE")
FLY=$(grep -m1 'flydsl:' <<< "$NODE")
PFG=$(grep -m1 'prefill graph:' <<< "$NODE")
PAR=$(grep -E 'PARITY' "$HLOG" | tail -1)
KITD=$(cd "$KIT" && find . -type f ! -path '*__pycache__*' | sort | xargs md5sum | md5sum | cut -c1-12)
knobs() { grep -E '^[A-Z_0-9]+=' "$1" | sed 's/ *#.*//' | sort; }
OUT=$D/RUN_MANIFEST_$HID.md; TMP=$D/.RUN_MANIFEST_$HID.md.new
{
echo "# RUN_MANIFEST $HID (TEP8 = TP8/EP8 over node-b0 + node-b1, 4 GPUs each; c=1)"
echo
echo "Written $(date -u +%FT%TZ) by TP8S mkmanifest.sh. Label: **ce02 upstream stack** (upstream SGLang ce02f5d0b6 + kit overlay ce02l; NOT the user's TP4 served branch yyq/train-T3hm-serve / afeee9cc). Workarounds: HOIST=0 (hoist kernel lacks TEP8 branch-split), prefill-graph off (BCG list/tensor at TEP8)."
echo
echo "| field | base | train1 |"
echo "|---|---|---|"
echo "| image | rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221 (ca0185b57f5a) | same |"
echo "| sglang | image commit ce02f5d0b6 + overlay kit ce02l (45 files over /sgl-workspace/sglang/python/sglang; dir digest $KITD, list below) | same |"
echo "| aiter / torch / FlyDSL | ${IMGL#*image: } ; ${FLY:-flydsl: 0.5.0 /k/pylib/flydsl} | same |"
echo "| plugin tree | /k/s5trees/$TID = sgl-amd-mono bef2a79c6035 + 1 patch: commit cd1dff6 on local branch yyq/tep8-s5mn1 (muse_spark/spec.py md5 $(m5 $T/sgl_amd_mono/muse_spark/spec.py): SPEC accepts Feature.MULTI_NODE_TP on gfx1250; same change as TP8K 9f2357be04ff); tree copy == commit (diff -rq clean except .rev/TREE_ID) | same |"
echo "| tep8_s5.env | $(m5 $W/tep8_s5.env) | same |"
echo "| startup env | tep8_s5_startup.env $(m5 $W/tep8_s5_startup.env) | same |"
echo "| mono env | tep8_s5_mono_base.env $(m5 $W/tep8_s5_mono_base.env) | tep8_s5_mono_t1.env $(m5 $W/tep8_s5_mono_t1.env) |"
echo "| train1 SGLang env | none | tep8_s5_t1_sgl_lmh.env $(m5 $W/tep8_s5_t1_sgl_lmh.env) |"
echo "| session script | tep8_s5_session.sh $(m5 $W/tep8_s5_session.sh) | same |"
echo "| FlyDSL cache | /k/cache/srv8base_$TID | /k/cache/srv8train1_$TID (seeded from srv8base when empty) |"
echo "| cache digest at ready | ${DIG:-pending (printed at SERVER UP)} | train1 hold |"
echo "| prefill graph | ${PFG:-pending} | same |"
echo "| parity (both nodes) | $PAR + full b11_expect sha256 check (expchk11) before the hold | per train1 hold |"
echo
echo "## Knobs that differ between arms"
echo '```'
diff <(knobs $W/tep8_s5_mono_base.env) <(knobs $W/tep8_s5_mono_t1.env) | grep -E '^[<>]' | sed 's/^</base  /; s/^>/train1/'
knobs $W/tep8_s5_t1_sgl_lmh.env | sed 's/^/train1 (sgl env) /'
echo '```'
echo
echo "## Launch CMD as executed (node 0; node 1 differs only in --node-rank 1)"
echo '```'
echo "${CMD:-pending}"
echo '```'
echo
echo "## Overlay kit ce02l files (md5)"
echo '```'
(cd "$KIT" && find . -type f ! -path '*__pycache__*' | sort | xargs md5sum | awk '{print substr($1,1,12), $2}')
echo '```'
} > "$TMP" && mv "$TMP" "$OUT"
timeout 40 ssh $SSHO $H "cat > ~/tp4mono/xn1/run_$HID/.RUN_MANIFEST_$HID.md.new && mv ~/tp4mono/xn1/run_$HID/.RUN_MANIFEST_$HID.md.new ~/tp4mono/xn1/run_$HID/RUN_MANIFEST_$HID.md" < "$OUT" && echo "node copy: node-b0:~/tp4mono/xn1/run_$HID/RUN_MANIFEST_$HID.md"
echo "$OUT"
