#!/bin/bash
# s2_cbm.sh <host node-a0|node-a1> <batch>... (TP8S2 12-24; v2 18:5xZ multi-lane): lane cyc8 / lr8 / draft CPU builds on 05/08,
# the cb58.sh form (lmsysorg 12-15 335bbec778cb, cpuc.sh: --rm no-GPU container yyq_tp8s_<batch>_<hs>, nohup, canon recipe
# via kc.sh). ONE kc.sh a cache, so an arm that spills / asserts cannot stop the others. Fresh caches: a batch whose cache dir
# already exists on the node is REFUSED (FRESH_REFUSED line, nothing started for it). Never during a timed job on that host.
# Output ~/tp4mono/tp8s/wcl/<batch>_<hs>/<batch>_<hs>.out (last line RC=). Relation batches (*rel*) compile nothing.
#   MONO-B R1 (kit/c8):   mb<arm> (m0 j f os jf2 jfo) -> monob_c8_<arm> | mbfdr -> monob_c8_fdr | mbtr<x> -> monob_tw_<x>
#                         mbrel:<arms>
#   MONO-B Step 2 (kit/c8s2, tree ffa7866): mb2_<arm> (m0 g b2 st) -> monob_c82_<arm> | mb2fdr -> monob_c82_fdr | mb2rel:<arms>
#   MONO-B S5 HOB (lr8, /k/tp8s2/hobw_keys.sh): hob_<arm> (m5 bud hob hobF) -> monob_s5_<arm> | hobrel
#   MONO-A v3 (multi-tree cyc8, /k/MONO-A/c8): ma_<arm> (base s1a s2 c4 c2) -> monoa_c8_<arm> | mafdr_<tag> (fb fs1a fs2 fs3)
#                         -> monoa_c8_fdr_<tag> | marel:<arms> | matw_<x> (base s2: /k/MONO-A/tw_keys.sh 05d7ce0f71fd -> monoa_tw_<x>)
#   MONO-C cyc8 (/k/MONOC/c8, its runner + keys, tree /k/s5trees/monoc_4657ba072e20): mc_<arm> (base x2 x2pft r2 r2s s9)
#                         -> monoc_l_<arm> | mc_d -> monoc_d | mcrel:<arms>
#   MONO-C Step 0b (lr8, /k/MONOC/lr8_0b/monoc_0b_keys.sh): mc0b_<arm> (mc0b_off mc0b mc0bb) -> monoc_lr8_{off,0b,0bb} | mc0brel
#   DRH np8 draft (rev 3, /k/DRH/drh8_keys.sh 58a0d9a448cf, tree drh_7eb58ae06567): drh_<arm> (bar2_r3 bar2_r3_tr) -> drh_n8_c1p_d8_cp_<arm> | drhrel
set -u
h=$1; shift; B="$*"
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215
SSHO="-o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none"
R='cd ~/tp4mono/tp8s/b11 || exit 3
[ "$(docker images --no-trunc -q '"$IMG"' | head -1 | cut -c8-19)" = 335bbec778cb ] || { echo "IMAGE MISSING/ID MISMATCH on $(hostname)"; exit 3; }
export IMG='"$IMG"' KF=$HOME/tp4mono/tp8s/b11/kf
hs=$(hostname -s | sed "s/.*-//")
CE="KC_TO=900 CYC8_HOME=/k/MONO-B/cyc8 CYC8_ENVD=/k/MONO-B/c8/envd"
CE2="KC_TO=900 CYC8_HOME=/k/MONO-B/cyc8 CYC8_ENVD=/k/MONO-B/c8s2/envd"
CA="KC_TO=900 CYC8_HOME=/k/MONO-A/cyc8 CYC8_ENVD=/k/MONO-A/c8/envd"
CC="KC_TO=900 CYC8_HOME=/k/MONOC/cyc8 CYC8_ENVD=/k/MONOC/c8"
fresh() { [ -e h3/cache/$1 ] && { echo "FRESH_REFUSED $hs $1 exists ($(ls h3/cache/$1 | wc -l) entries)"; return 1; }; return 0; }
go() { local n=$1; shift; H3=$PWD/h3 nohup bash cpuc.sh ${n}_$hs "$@" > /dev/null 2>&1 & }
for b in '"$B"'; do
  case $b in
    mbm0|mbj|mbf|mbos|mbjf2|mbjfo) a=${b#mb}; fresh monob_c8_$a && go $b env $CE bash /k/tp8s/kc.sh /k/MONO-B/c8/cyc8_keys.sh c8$a ;;
    mbfdr) fresh monob_c8_fdr && go $b env $CE bash /k/tp8s/kc.sh /k/MONO-B/c8/cyc8_keys.sh fdr_n8_base ;;
    mbtrm0|mbtrj|mbtrf|mbtros|mbtrjf2|mbtrjfo) x=${b#mbtr}; fresh monob_tw_$x && go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/MONO-B/c8/tw_keys.sh tr$x ;;
    mbrel:*) rel=""; for a in $(echo ${b#mbrel:} | tr , " "); do rel="$rel diff:c8m0:c8$a"; done; go mbrel env $CE bash /k/tp8s/kc.sh /k/MONO-B/c8/cyc8_keys.sh $rel ;;
    mb2_m0|mb2_g|mb2_b2|mb2_st) a=${b#mb2_}; fresh monob_c82_$a && go $b env $CE2 bash /k/tp8s/kc.sh /k/MONO-B/c8s2/cyc8_keys.sh c8$a ;;
    mb2fdr) fresh monob_c82_fdr && go $b env $CE2 bash /k/tp8s/kc.sh /k/MONO-B/c8s2/cyc8_keys.sh fdr_n8_base ;;
    mb2rel:*) rel=""; for a in $(echo ${b#mb2rel:} | tr , " "); do rel="$rel diff:c8m0:c8$a"; done; go mb2rel env $CE2 bash /k/tp8s/kc.sh /k/MONO-B/c8s2/cyc8_keys.sh $rel ;;
    mbm1_m6|mbm1_m1|mbm1_trm6|mbm1_trm1|mbm1_m1F) a=${b#mbm1_}; fresh monob_m1b_$a && go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/MONO-B/m1/m1_keys.sh $a ;;
    mbm1rel) go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/MONO-B/m1/m1_keys.sh diff:m6:m1 ;;
    hob_m5|hob_bud|hob_hob|hob_hobF) a=${b#hob_}; fresh monob_s5_$a && go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/tp8s2/hobw_keys.sh $a ;;
    hobrel) go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/tp8s2/hobw_keys.sh diff:m5:hob diff:m5:bud ;;
    ma_base|ma_s1a|ma_s2|ma_c4|ma_c2|ma_m1) a=${b#ma_}; fresh monoa_c8_$a && go $b env $CA bash /k/tp8s/kc.sh /k/MONO-A/c8/cyc8_keys.sh c8$a ;;
    mafdr_fb|mafdr_fs1a|mafdr_fs2|mafdr_fs3|mafdr_fm1) a=${b#mafdr_}; fresh monoa_c8_fdr_$a && go $b env $CA bash /k/tp8s/kc.sh /k/MONO-A/c8/cyc8_keys.sh fdr_$a ;;
    matw_base|matw_s2|matw_m1) a=${b#matw_}; fresh monoa_tw_$a && go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/MONO-A/tw_keys.sh tw_$a ;;
    marel:*) rel=""; for a in $(echo ${b#marel:} | tr , " "); do rel="$rel diff:c8base:c8$a"; done; go marel env $CA bash /k/tp8s/kc.sh /k/MONO-A/c8/cyc8_keys.sh $rel ;;
    mc_base|mc_x2|mc_x2pft|mc_r2|mc_r2s|mc_s9|mc_d) a=${b#mc_}; c=monoc_l_$a; [ $a = d ] && c=monoc_d; fresh $c && go $b env $CC bash /k/tp8s/kc.sh /k/MONOC/c8/cyc8_keys.sh $c ;;
    mctw_trm0|mctw_trx2pft|mctw_trr2s) x=${b#mctw_}; c=monoc_tw_${x#tr}; fresh $c && go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/MONOC/c8/tw_keys.sh $x ;;
    mcrel:*) rel=""; for a in $(echo ${b#mcrel:} | tr , " "); do rel="$rel diff:monoc_l_base:monoc_l_$a"; done; go mcrel env $CC bash /k/tp8s/kc.sh /k/MONOC/c8/cyc8_keys.sh $rel ;;
    mc0b_mc0b_off|mc0b_mc0b|mc0b_mc0bb) a=${b#mc0b_}; c=monoc_lr8_off; [ $a = mc0b ] && c=monoc_lr8_0b; [ $a = mc0bb ] && c=monoc_lr8_0bb
      fresh $c && go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/MONOC/lr8_0b/monoc_0b_keys.sh $a ;;
    mc0brel) go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/MONOC/lr8_0b/monoc_0b_keys.sh diff:mc0b_off:mc0b ;;
    drh_bar2_r3|drh_bar2_r3_tr) a=${b#drh_}; fresh drh_n8_c1p_d8_cp_$a && go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/DRH/drh8_keys.sh fdr_n8_c1p_d8_cp_$a ;;  # (rev 3 58a0d9a448cf: CACHE drh_n8_<arm>)
    drhrel) go $b env KC_TO=900 bash /k/tp8s/kc.sh /k/DRH/drh8_keys.sh diff:fdr_n8_c1p_d8_cp:fdr_n8_c1p_d8_cp_bar2_r3 ;;  # (main 18:43Z: base vs the full stack only)
    *) echo "unknown batch $b"; exit 5 ;;
  esac
done
sleep 3; docker ps --filter name=yyq_tp8s_ --format "{{.Names}}" | sort | tr "\n" " "; echo'
m=$(( 10#$(date -u +%H) * 60 + 10#$(date -u +%M) )); [ $m -ge 870 ] || [ $m -lt 125 ] || { echo "refusing: outside the 05/08 build window (14:30-02:05Z)"; exit 6; }
case $h in node-a0|node-a1) ;; *) echo "refusing: s2_cbm is for node-a0/08 only"; exit 5;; esac
for i in 1 2 3 4 5; do timeout 60 ssh $SSHO "${SSH_USER}@node-$h" "$R" && exit 0; sleep 5; done; exit 1
