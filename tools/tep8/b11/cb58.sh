#!/bin/bash
# cb58.sh = cb11.sh for node-a0/08 (TP8S 15:1xZ, main decision (c): EVERY build in lmsysorg 12-15 335bbec778cb; 12-21 is absent there)
#   + batches hc48 (TP8L hc48_keys 9b3a8a95a068), k2rt / k2rt2 (FFD k2rt8_keys 8d30880adaaf), fdrcp (from cb12). Window 14:30-02:30Z.
# cb11.sh <host> [batch...]: TP8S CPU-only compile batch on node-b0/12 in the served image (rocm/sgl-dev 12-21, main/user 02:0xZ
# "把镜像升级一下"), FlyDSL 0.5.0 from /k/pylib, canon recipe; one --rm no-GPU container a batch (cpuc.sh: HIP_VISIBLE_DEVICES=-1,
# --network none, nice 19), all batches of a host in parallel, detached (nohup) so a dropped ssh session cannot stop them.
# Never during a timed job on that host. Output ~/tp4mono/tp8s/wcl/<batch>_<host>/<batch>_<host>.out (last line RC=).
#   s4v2  S4 v2 warmc single-node (6 caches + KNOBOFF + XNODE lists) into b11/h3/cache -> ONECACHE digest_all (== 9086fbea?)
#   t1v3  Train-1 keys v3 (frozen 2f7c6c3fd478, switches 0, tree bef2a79) warmc into b11/t1/cache (W = b11/t1: mono = bef2a79,
#         work = h3/work + keys v3) -> digest_all (TP8K: must be 9086fbea)
#   tr8   TP8L traced arm (fresh 12-21 build; the 12-15 node-a0 build kept as h3/cache_ref1215_tp8l_tr8s, digest a3a9d2cb63344b37)
#   fk3a / fk3b  FK3 np8 R2 + KT arms (fk3np8_keys.sh: r8sm b8sm b8smk / traced trr8m trb8m trb8mk; buddy via FK3/np8 precompile copy)
#   c8l / c8f  TP8K cyc8 np8 kit (B image 12-15, B tree copy /k/trees/TP8K/tep8_rel1_6a64099): cyc8_l_b6a64099 / fdr_n8_{base,c1p}_s5
#   c8l   (v4 08:2xZ) split per TP8K2: kc c8split_keys.sh c8l_a (l0,l61) c8l_b (layers), KC_TO=600 each; c8lr = ONE resume of c8l_b
#   r1a / r1b / r1t / r1pf  TP8X R1 L4 (r1l4_keys.sh = keys v3 + r1_keys v9 + r1_tr_keys v3; G0 ref copy of t1 tep8t1_t8s), then r1pf.sh
#   fk3c  FK3 J1 gb8sm / trgb8m (j1_keys 27e9ad17d747); fk3d  FK3 J1' gb8sm2 (j1_keys 74a42771bb2d, 09:3xZ); sp / spf / sppf  TP8X FANOUT=split (spl4_keys.sh; sppf = K2 NO-OP gate)
#   hc8   TP8L HC (Q9 #1, main 10:36Z): hc8_keys.sh 70a27e22f55f, tree trees/TP8L/tep8r3lv_e134caf04a90 (git archive e134caf): hc8off hc8 trhc8off trhc8
#   f1q9  TP8X F1 foldx_s (Q9 #2): f1q9_keys.sh 45f0b1e71413 (r1l4_keys + f1_keys 6596c5c5ef33), tree trees/TP8X/tep8f1r1_50c8f97: f1b0s a8f1xs
#   gap   TP8X per-node dispatch-gap npes-1 cache tp8x_gap1_n1s (gapw_keys.sh: keys v3 + gap_keys v1, tree = bundle rel1 copy)
#   fdr   FDR np8 caches fdr_n8_{base,c1p,d8,c1p_d8} (FDR's fdr8_keys.sh = the run keys) + relation checks (same/diff)
set -u
h=$1; shift; B=${*:-s4v2 t1v3 tr8 fdr}
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
R='cd ~/tp4mono/tp8s/b11 || exit 3
[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = 335bbec778cb ] || { echo "IMAGE MISSING/ID MISMATCH on $(hostname)"; exit 3; }
export IMG='"$IMG"' KF=$HOME/tp4mono/tp8s/b11/kf
[ -d t1/mono ] || { mkdir -p t1/cache t1/logs && cp -a kf/trees/TP8K/tep8_bef2a79c6035 t1/mono && cp -a h3/work t1/work && cp kf/tp8k/s4t1/keys_tep8.sh t1/work/keys_tep8.sh; }
[ -d h3/cache/tp8l_tr8s ] && [ ! -e h3/cache_ref1215_tp8l_tr8s ] && mv h3/cache/tp8l_tr8s h3/cache_ref1215_tp8l_tr8s
hs=$(hostname -s | sed "s/.*-//")
for b in '"$B"'; do
  case $b in
    s4v2) H3=$PWD/h3 nohup bash cpuc.sh s4v2_$hs env XLOCK_NNODES=1 bash /k/tp8k/s4/tep8_warmc.sh > /dev/null 2>&1 & ;;
    t1v3) H3=$PWD/t1 nohup bash cpuc.sh t1v3_$hs env XLOCK_NNODES=1 TEP8_S4=/k/tp8k/s4t1 bash /k/tp8k/s4t1/tep8_warmc.sh > /dev/null 2>&1 & ;;
    tr8)  H3=$PWD/h3 nohup bash cpuc.sh tr8_$hs bash /k/tp8s/kc.sh /k/tp8s/trx_keys.sh tr8 > /dev/null 2>&1 & ;;
    fdr)  H3=$PWD/h3 nohup bash cpuc.sh fdr_$hs bash /k/tp8s/kc.sh /k/FDR/fdr8_keys.sh fdr_n8_base fdr_n8_c1p fdr_n8_d8 fdr_n8_c1p_d8 diff:fdr_n8_base:fdr_n8_d8 diff:fdr_n8_base:fdr_n8_c1p diff:fdr_n8_c1p:fdr_n8_c1p_d8 > /dev/null 2>&1 & ;;
    fk3a) H3=$PWD/h3 nohup bash cpuc.sh fk3a_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/FK3/np8/fk3np8_keys.sh r8sm b8sm b8smk > /dev/null 2>&1 & ;;
    fk3b) H3=$PWD/h3 nohup bash cpuc.sh fk3b_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/FK3/np8/fk3np8_keys.sh trr8m trb8m trb8mk > /dev/null 2>&1 & ;;
    c8l|c8lr|c8f) IB=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
      [ "$(docker images --no-trunc -q $IB | head -1 | cut -c8-19)" = 335bbec778cb ] || { echo "B IMAGE MISSING/ID MISMATCH on $(hostname)"; exit 3; }
      if [ $b = c8l ]; then IMG=$IB H3=$PWD/h3 nohup bash cpuc.sh c8l_$hs env KC_TO=600 S5_TREE=/k/trees/TP8K/tep8_rel1_6a64099 bash /k/tp8s/kc.sh /k/tp8s/c8split_keys.sh c8l_a c8l_b > /dev/null 2>&1 &
      elif [ $b = c8lr ]; then IMG=$IB H3=$PWD/h3 nohup bash cpuc.sh c8lr_$hs env KC_TO=600 S5_TREE=/k/trees/TP8K/tep8_rel1_6a64099 bash /k/tp8s/kc.sh /k/tp8s/c8split_keys.sh c8l_b > /dev/null 2>&1 &
      else IMG=$IB H3=$PWD/h3 nohup bash cpuc.sh c8f_$hs env KC_TO=900 S5_TREE=/k/trees/TP8K/tep8_rel1_6a64099 bash /k/tp8s/kc.sh /k/tp8k/cyc8/fdr_s5_addendum.sh fdr_n8_base fdr_n8_c1p diff:fdr_n8_base:fdr_n8_c1p > /dev/null 2>&1 &
      fi ;;
    r1a)  { [ -e h3/cache/tp8x_g0ref_t8s ] || cp -a t1/cache/tep8t1_t8s h3/cache/tp8x_g0ref_t8s; } && H3=$PWD/h3 nohup bash cpuc.sh r1a_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/tp8s/r1l4_keys.sh r1b0s same:g0ref:r1b0s a8x2s > /dev/null 2>&1 & ;;
    r1b)  H3=$PWD/h3 nohup bash cpuc.sh r1b_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/tp8s/r1l4_keys.sh a8r1s a8s1s > /dev/null 2>&1 & ;;
    r1t)  H3=$PWD/h3 nohup bash cpuc.sh r1t_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/tp8s/r1l4_keys.sh trb trg same:tr8:trg > /dev/null 2>&1 & ;;
    r1pf) H3=$PWD/h3 nohup bash cpuc.sh r1pf_$hs bash /k/TP8X/r1/r1pf.sh > /dev/null 2>&1 & ;;
    hc48) H3=$PWD/h3 nohup bash cpuc.sh hc48_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/TP8L/np8/hc48_keys.sh hc48off hc48 trhc48off trhc48 diff:hc48off:hc48 > /dev/null 2>&1 & ;;
    k2rt) H3=$PWD/h3 nohup bash cpuc.sh k2rt_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/FFD/np8/k2rt8_keys.sh k2x2b k2x2rt trk2x2b trk2x2rt diff:k2x2b:k2x2rt > /dev/null 2>&1 & ;;
    k2rt2) H3=$PWD/h3 nohup bash cpuc.sh k2rt2_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/FFD/np8/k2rt8_keys.sh k2rt8off k2rt8 trk2rt8off trk2rt8 diff:k2rt8off:k2rt8 > /dev/null 2>&1 & ;;
    fdrcp) H3=$PWD/h3 nohup bash cpuc.sh fdrcp_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/FDR/fdr8_keys.sh fdr_n8_c1p_d8_cp fdr_n8_c1p_d8_cp_tr diff:fdr_n8_c1p_d8:fdr_n8_c1p_d8_cp > /dev/null 2>&1 & ;;
    r7f1) H3=$PWD/h3 nohup bash cpuc.sh r7f1_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/tp8s/r7f1w_keys.sh f1l08 f1l0b8 f1l618 f1l61b8 diff:f1l08:f1l0b8 diff:f1l618:f1l61b8 > /dev/null 2>&1 & ;;
    r7)   H3=$PWD/h3 nohup bash cpuc.sh r7_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/FK3/np8/l4b_keys.sh l08 l0b8 l618 l61b8 diff:l08:l0b8 diff:l618:l61b8 > /dev/null 2>&1 & ;;
    f1rt) H3=$PWD/h3 nohup bash cpuc.sh f1rt_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/TP8X/r1/f1rt8_keys.sh a8f1xs f1rtoff f1rt same:a8f1xs:f1rtoff diff:f1rtoff:f1rt > /dev/null 2>&1 & ;;
    hc8)  H3=$PWD/h3 nohup bash cpuc.sh hc8_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/TP8L/np8/hc8_keys.sh hc8off hc8 trhc8off trhc8 diff:hc8off:hc8 > /dev/null 2>&1 & ;;
    f1q9) { [ -e h3/cache/tp8x_g0ref_t8s ] || cp -a t1/cache/tep8t1_t8s h3/cache/tp8x_g0ref_t8s; } && H3=$PWD/h3 nohup bash cpuc.sh f1q9_$hs env KC_TO=900 bash /k/tp8s/kc.sh /k/TP8X/r1/f1q9_keys.sh f1b0s a8f1xs same:g0ref:f1b0s diff:f1b0s:a8f1xs > /dev/null 2>&1 & ;;
    fk3c) H3=$PWD/h3 nohup bash cpuc.sh fk3c_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/FK3/np8/fk3np8_keys.sh gb8sm trgb8m > /dev/null 2>&1 & ;;
    fk3d) H3=$PWD/h3 nohup bash cpuc.sh fk3d_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/FK3/np8/fk3np8_keys.sh gb8sm2 > /dev/null 2>&1 & ;;
    sp)   H3=$PWD/h3 nohup bash cpuc.sh sp_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/tp8s/spl4_keys.sh a8sps trsp > /dev/null 2>&1 & ;;
    spf)  H3=$PWD/h3 nohup bash cpuc.sh spf_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/tp8s/spl4_keys.sh a8spf > /dev/null 2>&1 & ;;
    sppf) H3=$PWD/h3 nohup bash cpuc.sh sppf_$hs bash /k/TP8X/r1/sppf.sh > /dev/null 2>&1 & ;;
    gap)  H3=$PWD/h3 nohup bash cpuc.sh gap_$hs env KC_TO=600 bash /k/tp8s/kc.sh /k/tp8s/gapw_keys.sh g1n1 > /dev/null 2>&1 & ;;
    *) echo "unknown batch $b"; exit 5 ;;
  esac
done
sleep 3; docker ps --filter name=yyq_tp8s_ --format "{{.Names}} {{.Status}}"'
m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); [ $m -ge 870 ] || [ $m -lt 150 ] || { echo "refusing: outside the 05/08 window"; exit 6; }
case $h in node-a0|node-a1) ;; *) echo "refusing: cb58 is for node-a0/08 only"; exit 5;; esac
for i in 1 2 3 4 5; do timeout 60 ssh $SSHO "${SSH_USER}@node-$h" "$R" && exit 0; sleep 5; done; exit 1
