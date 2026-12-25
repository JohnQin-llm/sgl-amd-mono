#!/bin/bash
# cb12.sh <host> [batch...] (TP8S 08:5xZ, Q3 helper; cb11.sh's remote form, cb11 itself untouched): CPU-only kc batches for the
# Q3 multi-lane hold that chain11's CPU gap may not have covered. One --rm no-GPU container a batch (cpuc.sh), detached; never
# during a timed job on that host. Output ~/tp4mono/tp8s/wcl/<batch>_<host>/<batch>_<host>.out (last line RC=).
#   fdrcp  FDR np8 CP arm fdr_n8_c1p_d8_cp (fdr8_keys.sh, tree a2e583312bd4) + diff-expected vs fdr_n8_c1p_d8 (CP must change the
#          draft objects); first prints whether the phase's other caches (fdr_n8_base, fdr_n8_c1p_d8) are on this host; plus
#          fdroff_<host> = wchk gate (ISA md5 lines, read-only) of this host's existing fdr_n8_c1p_d8 for FDR's md5 rule (08:5xZ);
#          fdrbase_<host> = the same for fdr_n8_base (FDR 09:1xZ: base rows-8 ddraft md5 must be equal on 11 and 12)
set -u
h=$1; shift; B=${*:-fdrcp}
IMG=rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
R='cd ~/tp4mono/tp8s/b11 || exit 3
[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = ca0185b57f5a ] || { echo "IMAGE MISSING/ID MISMATCH on $(hostname)"; exit 3; }
export IMG='"$IMG"' KF=$HOME/tp4mono/tp8s/b11/kf
hs=$(hostname -s | sed "s/.*-//")
for b in '"$B"'; do
  case $b in
    fdrcp) for c in fdr_n8_base fdr_n8_c1p_d8; do [ -d h3/cache/$c ] && echo "CACHEPRESENT $hs $c $(ls h3/cache/$c | wc -l)" || echo "CACHEMISSING $hs $c"; done
      H3=$PWD/h3 nohup bash cpuc.sh fdrcp_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/FDR/fdr8_keys.sh fdr_n8_c1p_d8_cp diff:fdr_n8_c1p_d8:fdr_n8_c1p_d8_cp > /dev/null 2>&1 &
      H3=$PWD/h3 nohup bash cpuc.sh fdroff_$hs env PYTHONPATH=/k/pylib python3 /k/tp8k/s4v2/wchk.py gate offref /w/t8/cache/fdr_n8_c1p_d8 > /dev/null 2>&1 &
      H3=$PWD/h3 nohup bash cpuc.sh fdrbase_$hs env PYTHONPATH=/k/pylib python3 /k/tp8k/s4v2/wchk.py gate baseref /w/t8/cache/fdr_n8_base > /dev/null 2>&1 & ;;
    *) echo "unknown batch $b"; exit 5 ;;
  esac
done
sleep 3; docker ps --filter name=yyq_tp8s_ --format "{{.Names}} {{.Status}}"'
for i in 1 2 3 4 5; do timeout 60 ssh $SSHO "${SSH_USER}@node-$h" "$R" && exit 0; sleep 5; done; exit 1
