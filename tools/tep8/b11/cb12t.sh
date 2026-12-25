#!/bin/bash
# cb12t.sh <host> [batch...] (TP8S 10:08Z, Q9 FDR TR kit; cb12.sh's remote form): CPU-only kc batch for the FDR np8 TR addendum.
# One --rm no-GPU container a batch (cpuc.sh), detached, under a SHARED node build lock (~/tp4mono/tp8s/.build.lock, flock -s;
# a timed job takes it exclusive, so no hold starts while a build holds it); never during a timed job on that host.
# Output ~/tp4mono/tp8s/wcl/<batch>_<host>/<batch>_<host>.out (last line RC=).
#   fdrtr  kc.sh arm fdr_n8_c1p_d8_cp_tr (fdr8_keys 0938dfd9f61a: c1p_d8_cp + FDR_TRACE=1 FDR_ROWS=8, CP tree a2e583312bd4; rows 8,
#          the t1 symbol; node-c canon s8 t1 ae96ed02bc28, cache 2/07354ce9f12059a5); first prints whether fdr_n8_c1p_d8_cp is on
#          this host; plus cpref_<host> = wchk gate (ISA md5 lines, read-only) of this host's fdr_n8_c1p_d8_cp for FDR's md5 rule
#          (a t1 md5 off canon is acceptable only if c1p_d8_cp's s8 also moved on that host)
set -u
h=$1; shift; B=${*:-fdrtr}
IMG=rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261221
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
R='cd ~/tp4mono/tp8s/b11 || exit 3
[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = ca0185b57f5a ] || { echo "IMAGE MISSING/ID MISMATCH on $(hostname)"; exit 3; }
export IMG='"$IMG"' KF=$HOME/tp4mono/tp8s/b11/kf
hs=$(hostname -s | sed "s/.*-//"); LK=$HOME/tp4mono/tp8s/.build.lock
if command -v flock > /dev/null; then FL="flock -s $LK"; echo "BUILDLOCK shared $LK"; else FL=""; echo "BUILDLOCK none (no flock on $hs)"; fi
for b in '"$B"'; do
  case $b in
    fdrtr) c=fdr_n8_c1p_d8_cp; [ -d h3/cache/$c ] && echo "CACHEPRESENT $hs $c $(ls h3/cache/$c | wc -l)" || echo "CACHEMISSING $hs $c"
      grep -q "KEY_fdr_n8_c1p_d8_cp_tr=" kf/FDR/fdr8_keys.sh && echo "KEYS $hs $(md5sum < kf/FDR/fdr8_keys.sh | cut -c1-12) tr arm present" || { echo "KEYS $hs no tr arm in kf/FDR/fdr8_keys.sh"; exit 4; }
      H3=$PWD/h3 nohup $FL bash cpuc.sh fdrtr_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/FDR/fdr8_keys.sh fdr_n8_c1p_d8_cp_tr > /dev/null 2>&1 &
      H3=$PWD/h3 nohup $FL bash cpuc.sh cpref_$hs env PYTHONPATH=/k/pylib python3 /k/tp8k/s4v2/wchk.py gate cpref /w/t8/cache/fdr_n8_c1p_d8_cp > /dev/null 2>&1 & ;;
    *) echo "unknown batch $b"; exit 5 ;;
  esac
done
sleep 3; docker ps --filter name=yyq_tp8s_ --format "{{.Names}} {{.Status}}"'
for i in 1 2 3 4 5; do timeout 60 ssh $SSHO "${SSH_USER}@node-$h" "$R" && exit 0; sleep 5; done; exit 1
