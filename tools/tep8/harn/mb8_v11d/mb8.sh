#!/bin/bash
# mb8.sh <label> <kit spec>... (HARN 12-24 v1): np8 mono-layer A/B microbench. ONE xlock 2x4 step, both nodes (lr8.sh's
# form: XLOCK_NODE / XLOCK_RANK_BASE / XLOCK_LOCAL_N / XLOCK_WORLD / MASTER_ADDR / MASTER_PORT), inside the H3 container
# (/w/t8 = h3, /k = the forge root). Every arm of every kit is loaded into ONE process a rank (mb8.py; 8 processes, one a
# GPU, as cyc8 / lr8), its env and modules in a namespace of its own; the arms are measured in turn (A B .. B A x rounds),
# never two at once.
#   kit spec = <tag>=<kit dir>:<cyc8 home>:<arms.env md5 12>:<arm>[,<arm>...]   (the kit's FIRST listed arm is its base)
#   (v1.1) or <tag>=lr8:<keys file>:<tree: mono | VAR>:<arm>[,<arm>...]: lr8.sh's arms (keys_tep8.sh then the keys file;
#     KEY_ / CACHE_ / TREE_<arm>; the key's MUSE_KIND, CTX_<kind>, CHAIN_LAYERS) as the harness bench chain; buddy arms via
#     EX_<arm> = FK3's tpnbud_ex.py (its tpnbud.py patch in the arm's namespace); other EX_, ROT_ and trace arms are refused
#     a cyc8 np8 kit as c8step2.sh / run_cyc8_np8.sh read it: arms.env (ARMS, ENV_<arm>, ENV_COMMON, TREE_ENV, MD5_<file>,
#     B_TREE / TREE_<arm>, TREE_REV / TREE_REV_<arm>, HKNOBS / HKNOBS_<arm>, LCACHE / LCACHE_<arm>, RECIPE, RUNENV,
#     DEADLINE_S, MODS_MD5), env files from <kit dir>/envd (or C8S_ENVD_<tag>, or <kit dir> when it has no envd/), the
#     tree's own (TREE_ENV) from <tree>/scripts/muse_spark_tp4/env. The layers cache LCACHE_<arm> is used as built by
#     kc.sh cyc8_keys.sh (cyc8.py --precompile --segs l0,layers,l61): mb8 imports the pinned cyc8_layers.py of <cyc8 home>
#     (MODS_MD5's md5, refused otherwise), so the c8 caches hit (run-only; nothing compiles).
# Knobs (env of the step, all optional): MB8_N (24: chain layers; even), MB8_REPS (100 timed replays a graph a visit),
# MB8_ROUNDS (2: A..Z Z..A a round), MB8_LEAD (3), MB8_CTX (120720), MB8_WALL_S (1500), MB8_GRAPHS (mix,sl,fu),
# MB8_MIN_FREE_GB (60: an arm is set up only with this much device memory free on every rank), MB8_TWIN (1: each kit's base
# loaded again as a last arm "<base>~2": the placement term of the noise), MB8_DIGEST_NS ("8,12,16": digest-only eager
# passes at those chain lengths: where an arm first differs from its base), MB8_CLONE (lr8 mode, 1: bench-form experts).
# Fail-closed: KEYS_REFUSED (kit md5, env md5, tree .rev, cyc8_layers md5, DEADLINE_S != 5, missing cache, an arm whose
# process-level env differs from the first arm's); CACHE CHANGED (a cache digest moved during the run) fails the step.
# Results: rank 0's MB8 lines (node 0), $W/out/mb8/<xlock id>.<label>/result.json; rank logs there in logs/.
set -u
H=$(cd "$(dirname "$0")" && pwd)
W=/w/t8
LB=${1:?label}; shift
[ $# -ge 1 ] || { echo "KEYS_REFUSED: no kit spec"; exit 3; }
NR=${XLOCK_NODE:?not an xlock step}; RB=${XLOCK_RANK_BASE:?}; LN=${XLOCK_LOCAL_N:?}; WD=${XLOCK_WORLD:?}
MA=${MASTER_ADDR:?}; MP=${MASTER_PORT:?}; XID=${XLOCK_ID:-manual}
[ "$WD" = 8 ] && [ "$LN" = 4 ] || { echo "KEYS_REFUSED: mb8 needs a 2x4 step (world $WD, local $LN)"; exit 3; }
[ -d /k/pylib/flydsl ] && [ ! -L /k ] || { echo "KEYS_REFUSED: /k must be the direct forge bind"; exit 3; }
CDIG=$W/work/cache_digest.sh
[ -f "$CDIG" ] || { echo "KEYS_REFUSED: $CDIG missing"; exit 3; }
O=$W/out/mb8/$XID.$LB
mkdir -p "$O/env" "$O/logs" || { echo "KEYS_REFUSED: cannot create $O"; exit 3; }
say() { echo "MB8SH n$NR $(date -u +%T) $*"; }
say "label $LB host $(hostname -s) gpu ${HIP_VISIBLE_DEVICES:-?} out $O mb8.py $(md5sum < "$H/mb8.py" | cut -c1-12) kits $*"

# ---- per arm: the env cyc8's run_cyc8_np8.sh would give cyc8.py, dumped as JSON (no GPU) ----
ARMSF=$O/arms.tsv.tmp; : > "$ARMSF"
for spec in "$@"; do
  tag=${spec%%=*}; rest=${spec#*=}
  IFS=: read -r KD CH KM SEL <<< "$rest"
  case $tag in ""|*[!A-Za-z0-9_-]*) echo "KEYS_REFUSED: kit tag '$tag' (letters, digits, _ -)"; exit 3;; esac
  [ -n "$KD" ] && [ -n "$CH" ] && [ -n "$KM" ] && [ -n "$SEL" ] || { echo "KEYS_REFUSED: kit spec '$spec' (<tag>=<kit dir>:<cyc8 home>:<md5>:<arms>)"; exit 3; }
  if [ "$KD" = lr8 ]; then  # (v1.1) <tag>=lr8:<keys file>:<tree: mono | VAR>:<arms>: lr8.sh's arms (keys_tep8.sh, then the keys)
    KF=$CH TRS=$KM
    [ -f "$KF" ] || { echo "KEYS_REFUSED: $tag keys $KF missing"; exit 3; }
    for arm in ${SEL//,/ }; do
      f=$O/env/$tag.$arm.json
      (
        for v in $(compgen -e | grep -E '^(SGLANG_AMD_MONO_|MUSE_|FLYDSL_|TPN_|AG_|LLVM_GFX1250_|COMPILE_|KT_|VK_|CG_|CYC8_|MB8_)'); do unset "$v"; done
        unset PYTHONPATH
        . $W/work/keys_tep8.sh || { echo "KEYS_REFUSED keys_tep8"; exit 3; }
        . "$KF" || { echo "KEYS_REFUSED $KF"; exit 3; }
        if [ "$TRS" = mono ]; then TR=$W/mono; else TR=${!TRS:-}; fi
        kv=KEY_$arm cv=CACHE_$arm tv=TREE_$arm ev=EX_$arm rv=ROT_$arm
        [ -n "${!kv:-}" ] && [ -n "${!cv:-}" ] || { echo "KEYS_REFUSED: $tag no KEY_/CACHE_ for $arm"; exit 3; }
        BD=
        if [ -n "${!ev:-}" ]; then  # (only FK3's buddy rank script: its tpnbud.py patch is applied in the arm's namespace)
          [ "$(basename "${!ev}")" = tpnbud_ex.py ] && [ -f "$(dirname "${!ev}")/tpnbud.py" ] || { echo "KEYS_REFUSED: $tag $arm EX_$arm=${!ev}: only tpnbud_ex.py rank scripts (v1.1)"; exit 3; }
          case " ${!kv} " in *" MUSE_K3BUD=1 "*) ;; *) echo "KEYS_REFUSED: $tag $arm: tpnbud_ex.py without MUSE_K3BUD=1"; exit 3;; esac
          BD=$(dirname "${!ev}")
        fi
        case " ${!kv} " in *" MUSE_K3BUD=1 "*) [ -n "$BD" ] || { echo "KEYS_REFUSED: $tag $arm has MUSE_K3BUD=1 but no EX_$arm rank script"; exit 3; };; esac
        [ "${!rv:-0}" = 0 ] || { echo "KEYS_REFUSED: $tag $arm has ROT_$arm: not an mb8 arm (v1.1)"; exit 3; }
        case " ${!kv} " in *" MUSE_TRACE=1 "*) echo "KEYS_REFUSED: $tag $arm: trace keys are not mb8 arms"; exit 3;; esac
        tr=${!tv:-$TR}
        [ -f "$tr/test/kernels/test_muse_spark_tpn_layer_gfx1250.py" ] || { echo "KEYS_REFUSED: $tag no layer harness in $tr"; exit 3; }
        k=$(printf '%s\n' ${!kv} | sed -n 's/^MUSE_KIND=//p' | tail -1); k=${k:-sliding}; x=CTX_$k; x=${!x}
        LC=$W/cache/${!cv}
        [ -d "$LC" ] || { echo "KEYS_REFUSED: $tag $arm cache $LC missing"; exit 3; }
        case " $RECIPE " in *" PYTHONHASHSEED=0 "*) ;; *) echo "KEYS_REFUSED: $tag RECIPE lacks PYTHONHASHSEED=0"; exit 3;; esac
        export $RECIPE ${!kv} $RUN_T8
        export MUSE_KIND=$k MUSE_CHAIN_LAYERS=$CHAIN_LAYERS FLYDSL_RUNTIME_CACHE_DIR=$LC FLYDSL_RUNTIME_RUN_ONLY=1 \
          TPN_TEST_DIR=$tr/test/kernels TPN_WORK=$W/work PYTHONDONTWRITEBYTECODE=1 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
          MB8_MODE=lr8 MB8_TREE=$tr MB8_CYC8_HOME=$tr/test/kernels MB8_KIT=$KF MB8_CACHE=$LC MB8_CDIG="$(bash "$CDIG" "$LC")" \
          MB8_CTX=$x MB8_KIND=$k MB8_CL=$CHAIN_LAYERS MB8_KEYMD5=$(md5sum < "$KF" | cut -c1-12) MB8_BUD_DIR=$BD
        python3 -c 'import json, os, sys; json.dump(dict(os.environ), open(sys.argv[1], "w"), sort_keys=True)' "$f.tmp" && mv "$f.tmp" "$f"
      ) || exit 3
      lc=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["MB8_CACHE"])' "$f")
      printf '%s\t%s\t%s\t%s\n' "$tag" "$arm" "$f" "$lc" >> "$ARMSF"
      say "ARM $tag:$arm lr8 keys $KF env $(md5sum < "$f" | cut -c1-12) cache $lc [$(bash "$CDIG" "$lc")]"
    done
    continue
  fi
  got=$(md5sum < "$KD/arms.env" 2>/dev/null | cut -c1-12)
  [ "$got" = "$KM" ] || { echo "KEYS_REFUSED: KITCHK $tag $KD/arms.env md5 ${got:-missing} != $KM"; exit 3; }
  for arm in ${SEL//,/ }; do
    f=$O/env/$tag.$arm.json
    (
      set +u
      . "$KD/arms.env" || { echo "KEYS_REFUSED: $KD/arms.env"; exit 3; }
      set -u
      case " $ARMS " in *" $arm "*) ;; *) echo "KEYS_REFUSED: $tag arm $arm is not one of: $ARMS"; exit 3;; esac
      [ "${DEADLINE_S:-}" = 5 ] || { echo "DEADLINE_BAD: $tag $KD/arms.env DEADLINE_S=${DEADLINE_S:-unset} (must be 5)"; exit 3; }
      TV=TREE_$arm; RV=TREE_REV_$arm; HV=HKNOBS_$arm; LV=LCACHE_$arm; EV=ENV_$arm
      TR=${!TV:-$B_TREE}; TREV=${!RV:-$TREE_REV}; HK=${!HV-$HKNOBS}; LC=$W/cache/${!LV:-$LCACHE}
      ev=C8S_ENVD_$tag; ENVD=${!ev:-}
      [ -n "$ENVD" ] || { if [ -d "$KD/envd" ]; then ENVD=$KD/envd; else ENVD=$KD; fi; }
      rev=$(cat "$TR/.rev" 2>/dev/null)
      case $rev in "$TREV"*) ;; *) echo "KEYS_REFUSED: $tag $arm tree $TR .rev ${rev:-none} is not $TREV"; exit 3;; esac
      [ -f "$TR/test/kernels/test_muse_spark_tpn_layer_gfx1250.py" ] || { echo "KEYS_REFUSED: no layer harness in $TR"; exit 3; }
      want=$(printf '%s\n' $MODS_MD5 | sed -n 's/^cyc8_layers.py=//p')
      got=$(md5sum < "$CH/cyc8_layers.py" 2>/dev/null | cut -c1-12)
      [ -n "$want" ] && [ "$got" = "$want" ] || { echo "KEYS_REFUSED: $tag $CH/cyc8_layers.py md5 ${got:-missing} != MODS_MD5 ${want:-none}"; exit 3; }
      [ -d "$LC" ] || { echo "KEYS_REFUSED: $tag $arm layers cache $LC missing (kc.sh cyc8_keys.sh)"; exit 3; }
      envf() { case " $TREE_ENV " in *" $1 "*) echo "$TR/scripts/muse_spark_tp4/env/$1" ;; *) echo "$ENVD/$1" ;; esac; }
      ENVF="$ENV_COMMON ${!EV}"
      for e in $ENVF; do
        v=MD5_${e%.env}; p=$(envf "$e"); g=$(md5sum < "$p" 2>/dev/null | cut -c1-12)
        [ -n "${!v:-}" ] && [ "$g" = "${!v}" ] || { echo "KEYS_REFUSED: $tag $arm env $p md5 ${g:-missing} != ${!v:-unset}"; exit 3; }
      done
      case " $RECIPE " in *" PYTHONHASHSEED=0 "*) ;; *) echo "KEYS_REFUSED: $tag RECIPE lacks PYTHONHASHSEED=0"; exit 3;; esac
      # run_cyc8_np8.sh's run1 env, minus what cyc8's other segments alone read
      for v in $(compgen -e | grep -E '^(SGLANG_AMD_MONO_|SGLANG_SIMULATE_|SGLANG_MUSE_|SGLANG_OPT_|SGLANG_PF_|SGLANG_GFX1250_|SGLANG_ROCM_MUSE_|FLYDSL_|MUSE_|TPN_|AG_|LLVM_GFX1250_|COMPILE_|XN1_|CYC8_|KT_|VK_|MB8_)'); do unset "$v"; done
      unset PYTHONPATH TRITON_CACHE_DIR AITER_CONFIG_GROUPED_FMOE NCCL_MIN_NCHANNELS NCCL_NET NCCL_IB_DISABLE NCCL_IB_HCA NCCL_CUMEM_ENABLE NCCL_MNNVL_ENABLE
      CFG_DIR=$TR/scripts/muse_spark_tp4/cfg
      set -a
      for e in $ENVF; do . "$(envf "$e")" || exit 3; done
      set +a
      unset e v p g got want rev  # (allexport also exported the loop variables: not part of the arm's env)
      export $RECIPE $HK $RUNENV
      export TPN_TEST_DIR=$TR/test/kernels PYTHONDONTWRITEBYTECODE=1 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 \
        FLYDSL_RUNTIME_RUN_ONLY=1 FLYDSL_RUNTIME_CACHE_DIR=$LC CYC8_PATH=${CYC8_MODS:-$CH/mods} \
        MB8_TREE=$TR MB8_CYC8_HOME=$CH MB8_KIT=$KD MB8_CACHE=$LC MB8_CDIG="$(bash "$CDIG" "$LC")" \
        MB8_ENVF="$ENVF" MB8_HKNOBS="$HK"
      python3 -c 'import json, os, sys; json.dump(dict(os.environ), open(sys.argv[1], "w"), sort_keys=True)' "$f.tmp" && mv "$f.tmp" "$f"
    ) || exit 3
    lc=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["MB8_CACHE"])' "$f")
    printf '%s\t%s\t%s\t%s\n' "$tag" "$arm" "$f" "$lc" >> "$ARMSF"
    say "ARM $tag:$arm env $(md5sum < "$f" | cut -c1-12) cache $lc [$(bash "$CDIG" "$lc")]"
  done
done
# (TWIN, default on: MB8_TWIN=0 off) each kit's base again as the last arms: the same env and objects at another memory
# placement; twin - base is the placement term of every D's noise (E2EW 22:4xZ: identical objects read 0.44 apart)
if [ "${MB8_TWIN:-1}" = 1 ]; then
  awk -F'\t' '!seen[$1]++ { printf "%s\t%s~2\t%s\t%s\n", $1, $2, $3, $4 }' "$ARMSF" > "$ARMSF.tw" && cat "$ARMSF.tw" >> "$ARMSF" && rm -f "$ARMSF.tw"
  say "TWIN $(cut -f1,2 "$ARMSF" | grep '~2' | tr '\t\n' ': ')"
fi
mv "$ARMSF" "$O/arms.tsv"
cdig_all() { cut -f4 "$O/arms.tsv" | sort -u | while read -r c; do echo "$c $(bash "$CDIG" "$c")"; done; }
C0=$(cdig_all)

# ---- the 4 local ranks of the one 8-rank world (tpn_launch.sh's form: one process a GPU, nothing kills a rank) ----
[ -n "${HIP_VISIBLE_DEVICES:-}" ] || { echo "refusing: HIP_VISIBLE_DEVICES unset (not under gpulock)"; exit 64; }
pids=()
for i in $(seq 0 $((LN - 1))); do
  r=$((RB + i))
  RANK=$r LOCAL_RANK=$i WORLD_SIZE=$WD LOCAL_WORLD_SIZE=$LN MASTER_ADDR=$MA MASTER_PORT=$((MP + 1)) \
    PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 PYTHONPATH=/k/pylib \
    python3 -u "$H/mb8.py" "$O" > "$O/logs/r$r.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
for i in $(seq 0 $((LN - 1))); do
  r=$((RB + i)); f=$O/logs/r$r.log
  if [ "$r" = 0 ]; then grep -E '^MB8 |^CYC8 layers r0 (setup|warm)|^KNOBS|^PICKS_HOT|^TPNBUD|KEYSRC' "$f" | cut -c1-600
  else grep -E 'MB8 (FAIL|ERR)|setup error|Traceback|Error|FAIL|NaN|illegal|fault|HANG' "$f" | grep -v '^\[aiter\]' | tail -n 12 | cut -c1-300 | sed "s/^/r$r: /"; fi
done
C1=$(cdig_all)
if [ "$C1" != "$C0" ]; then
  echo "CACHE CHANGED $(hostname -s) before=[$(echo $C0)] after=[$(echo $C1)]: a rank compiled at run time"; [ $rc = 0 ] && rc=3
fi
ft=$(grep -lE "Memory access fault|illegal instruction|HSA_STATUS_ERROR|page fault" "$O"/logs/r*.log 2>/dev/null | wc -l)
say "done rc=$rc ranks=$RB..$((RB + LN - 1))/$WD ranks_with_fault_text=$ft"
exit $rc
