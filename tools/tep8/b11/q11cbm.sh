#!/bin/bash
# q11cbm.sh <host node-b0|node-b1> (HARN 12-24: q58cbm.sh for the pairB pair; build window 02:30-14:05Z) <name> <cache|-> <keys under /k> <key> [ENV=V ...]   (TP8S3 12-24 20:0xZ, pairA queue builds)
# s2_cbm.sh's form for ONE generic kc.sh build: a --rm no-GPU nice-19 container (cpuc.sh -> yyq_tp8s_<name>_<hs>, image
# 335bbec778cb, canon recipe via /k/tp8s/kc.sh), output ~/tp4mono/tp8s/wcl/<name>_<hs>/<name>_<hs>.out (last line RC=).
# <name> must start with q_ (queue builds; never clashes with s2_cbm batches). <cache> = the h3/cache dir the key writes:
# FRESH rule (a cache dir that exists = FRESH_REFUSED, nothing started); "-" for a relation key (diff:A:B, compiles nothing).
# Called by xq.py (pair pairA) only between holds: the queue runner is serial, so a build never overlaps a timed step.
set -u
h=$1 n=$2 c=$3 kf=$4 key=$5; shift 5; ev="$*"
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
case $h in node-b0|node-b1) ;; *) echo "refusing: q11cbm is for node-b0/12 only"; exit 5;; esac
case $n in q_*) ;; *) echo "refusing: build name $n must start with q_"; exit 5;; esac
echo "$n$c$kf$key" | grep -qE '^[A-Za-z0-9_./:,=+-]+$' || { echo "refusing: odd characters in name/cache/keys/key"; exit 5; }
[ -z "$ev" ] || echo "$ev" | grep -qE '^([A-Z][A-Z0-9_]*=[A-Za-z0-9_./:,+-]* ?)+$' || { echo "refusing: env words must be KEY=VALUE"; exit 5; }
case $kf in /k/*) ;; *) echo "refusing: keys must be a /k path"; exit 5;; esac
m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); [ $m -ge 150 ] && [ $m -lt 845 ] || { echo "refusing: outside the 11/12 build window (02:30-14:05Z)"; exit 6; }
R='cd ~/tp4mono/tp8s/b11 || exit 3
[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = 335bbec778cb ] || { echo "IMAGE MISSING/ID MISMATCH on $(hostname)"; exit 3; }
export IMG='"$IMG"' KF=$HOME/tp4mono/tp8s/b11/kf
hs=$(hostname -s | sed "s/.*-//")
c='"$c"'; if [ "$c" != - ] && [ -e h3/cache/$c ]; then echo "FRESH_REFUSED $hs $c exists ($(ls h3/cache/$c | wc -l) entries)"; mkdir -p ~/tp4mono/tp8s/wcl/'"$n"'_$hs; echo "FRESH_REFUSED $hs $c" > ~/tp4mono/tp8s/wcl/'"$n"'_$hs/'"$n"'_$hs.out; exit 0; fi
[ -f "$KF/'"${kf#/k/}"'" ] || { echo "KEYS MISSING '"$kf"' on $hs (push first)"; exit 3; }
rm -f ~/tp4mono/tp8s/wcl/'"$n"'_$hs/'"$n"'_$hs.out 2>/dev/null
H3=$PWD/h3 nohup bash cpuc.sh '"$n"'_$hs env KC_TO=900 '"$ev"' bash /k/tp8s/kc.sh '"$kf"' '"$key"' > /dev/null 2>&1 &
sleep 3; echo "Q58CBM started '"$n"'_$hs: $(docker ps --filter name=yyq_tp8s_'"$n"'_ --format "{{.Names}}" | tr "\n" " ")"'
for i in 1 2 3 4 5; do timeout 60 ssh $SSHO "${SSH_USER}@node-$h" "$R" && exit 0; sleep 5; done; exit 1
