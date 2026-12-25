#!/bin/bash
# th_cpu.sh <arm>... (TP8S2 12-24 18:4xZ, DRH T-H1 / T-H2a pre-hold CPU gates; run on node-a0 or node-a1 HOST side after the T-H push):
#   bash ~/tp4mono/tp8s/b11/kf/tp8s/th_cpu.sh th1 [th2]
# Every check in a --rm 12-15 image container (335bbec778cb), --network none, no GPU device passed, HIP_VISIBLE_DEVICES=-1, kf bound
# READ-ONLY at /kt8s, nice 19:
#   S3   FK12 s1s3/run_s3.sh /sgl-workspace/sglang/python cpu (FK12's own S2 v3 cut over the image tree): "S3_OK []", S3_ISA_MD5
#        f24ec29d20ad (DRH). H2's .hip a7ac2fb91bbd and kernels/ops dflash_sparse_verify.py 10a88e468dd4 are the same blobs in both kits.
#   PG   (th2) FK12 s1ed2/run_s1ed2.sh /sgl-workspace/sglang/python: "PG_OK []" (FK12's 89a14da857 cut: 59 of its 60 files == T-H2a's;
#        only dflash_worker_v2.py differs: the DRH/R6K merge)
#   per arm, the arm's kit copied over /sgl-workspace/sglang/python/sglang as the session does (throwaway container):
#   PYC  every overlay .py compiles (compile(), nothing written)
#   DRY  XFAB's xfab_dryrun.py 836aa4b2eb20 with PYTHONPATH = FlyDSL + tree drhxag_1811fb9 and the 3 XFAB lines -> DRY lines,
#        DRY_ALL (the tool's own; FAIL expected: written for XFAB's 2-file overlay) and DRY_XAG (DRH 18:4xZ: pin only parallel_state.py
#        88d64687901c; sequence_parallel.py must equal the arm kit's own file, not XFAB's 8161cc05; hooks 1-6 + 8 True, hook 7 (sp a2a)
#        False expected; plugin OK; refusal OK)
# Prints THCPU <arm> PASS | FAIL lines; rc 0 iff all PASS.
# (TP8S3 12-24 19:5xZ) DRY: SGLANG_AMD_MONO_ARCH=gfx1250 SGLANG_AMD_MONO_BLOCKS=256 (kc.sh's compile form). Without a device sgl_amd_mono.common.arch
#   falls back to gfx950 -> WAVE 64 -> xfab_kernels build_bgather(8) asserts 'a wave a peer' (TPB // 64 < 8). Env only.
set -u
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215; R=$HOME/tp4mono/tp8s/b11
[ $# -ge 1 ] || { echo "usage: th_cpu.sh th1 [th2]"; exit 5; }
[ "$(docker images --no-trunc -q "$IMG" | head -1 | cut -c8-19)" = 335bbec778cb ] || { echo "THCPU refusing: image 335bbec778cb missing on $(hostname -s)"; exit 3; }
[ "$(md5sum < "$R/kf/tp8s/xag/xfab_dryrun.py" 2> /dev/null | cut -c1-12)" = 836aa4b2eb20 ] || { echo "THCPU refusing: xfab_dryrun.py md5"; exit 3; }
OUT=$R/th_cpu_$(date -u +%m%d_%H%M%S).out; rc=0
# arch shim (TP8S2 19:2xZ: the first pre failed with aiter "No gfx arch found in rocminfo output" in the no-device container; FK12's
# node-c runs see the host's real rocminfo): a rocminfo on PATH that prints the node's arch (gfx1250) + GPU_ARCHS=gfx1250 (kc.sh's
# compile form). Only arch detection changes; still no /dev/kfd, no device opened.
SHIM='mkdir -p /tmp/rshim && printf "#!/bin/sh\necho \"  Name:                    gfx1250\"\n" > /tmp/rshim/rocminfo && chmod +x /tmp/rshim/rocminfo && export PATH=/tmp/rshim:$PATH GPU_ARCHS=gfx1250 AITER_GPU_ARCHS=gfx1250 && echo "THCPU arch shim: rocminfo -> $(rocminfo | tr -s " " | cut -c1-40), GPU_ARCHS=$GPU_ARCHS (no device in this container)"; '
dr() { local cn=yyq_thcpu_$1_$(date -u +%H%M%S); shift
  timeout 1500 nice -n 19 docker run --rm --name "$cn" --init --ulimit core=0 --network none -e HIP_VISIBLE_DEVICES=-1 \
    -v "$R/kf:/kt8s:ro" -w /tmp "$IMG" bash -c "$SHIM$*" 2>&1 | grep -v '^\[aiter\]'; return ${PIPESTATUS[0]}; }
echo "THCPU $(hostname -s) $(date -u +%FT%TZ) arms $*" | tee "$OUT"
# S3 (+ PG for th2) on the image tree, FK12's own overlays
G='ls /dev/kfd > /dev/null 2>&1 && { echo "THCPU refusing: /dev/kfd visible"; exit 3; }; cd /tmp && bash /kt8s/tp8s/fk12/s1s3/run_s3.sh /sgl-workspace/sglang/python cpu; echo "THCPU s3 rc=$?"'
case " $* " in *" th2 "*) G="$G"'; cd /tmp && bash /kt8s/tp8s/fk12/s1ed2/run_s1ed2.sh /sgl-workspace/sglang/python; echo "THCPU pg rc=$?"';; esac
dr fk12 "$G" | tee -a "$OUT"
grep -q '^S3_OK \[\]' "$OUT" && grep -q '^S3_ISA_MD5 f24ec29d20ad' "$OUT" && echo "THCPU S3 PASS (S3_OK [], S3_ISA_MD5 f24ec29d20ad)" | tee -a "$OUT" || { echo "THCPU S3 FAIL" | tee -a "$OUT"; rc=1; }
case " $* " in *" th2 "*) grep -q '^PG_OK \[\]' "$OUT" && echo "THCPU PG PASS (PG_OK [])" | tee -a "$OUT" || { echo "THCPU PG FAIL" | tee -a "$OUT"; rc=1; };; esac
for a in "$@"; do
  case $a in th1) K=bstth1; N=54 ;; th2) K=bstth2; N=65 ;; *) echo "THCPU refusing: arm $a"; exit 5 ;; esac
  [ -d "$R/kf/kit/$K/python/sglang" ] || { echo "THCPU $a FAIL: kit $K not on this node (push first)"; rc=1; continue; }
  B='set -u; SG=/sgl-workspace/sglang/python/sglang; KD=/kt8s/kit/'"$K"'/python/sglang
  ls /dev/kfd > /dev/null 2>&1 && { echo "THCPU refusing: /dev/kfd visible"; exit 3; }
  cp -r "$KD/." "$SG/" || { echo "THCPU kit copy failed"; exit 3; }
  bad=$(cd "$KD" && find . -type f -exec cmp -s {} "$SG/{}" \; -o -type f -print | head -3); [ -z "$bad" ] || { echo "THCPU kit copy mismatch $bad"; exit 3; }
  echo "THCPU '"$a"' kit '"$K"' $(cd "$KD" && find . -type f | wc -l) files over $SG (want '"$N"')"
  python3 - "$KD" <<'"'PY'"'
import os, sys
kd = sys.argv[1]; n = bad = 0
for r, _, fs in os.walk(kd):
    for f in fs:
        if f.endswith(".py"):
            n += 1; p = os.path.join(r, f)
            try: compile(open(p, encoding="utf-8").read(), p, "exec")
            except Exception as e: bad += 1; print("PYC_FAIL", os.path.relpath(p, kd), repr(e)[:200])
print(f"PYC {n - bad}/{n} overlay .py compile")
PY
  SP=$(md5sum < "$KD/srt/rocm_muse_spark/sequence_parallel.py" | cut -c1-12); echo "THCPU kit sequence_parallel.py $SP"
  export PYTHONPATH=/kt8s/pylib:/kt8s/s5trees/drhxag_1811fb9 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    FLYDSL_RUNTIME_CACHE_DIR=/tmp/th_fc SGLANG_AMD_MONO_ARCH=gfx1250 SGLANG_AMD_MONO_BLOCKS=256 SGLANG_AMD_MONO_XFAB=1 SGLANG_AMD_MONO_XFAB_MAX_KB=1024 SGLANG_AMD_MONO_XFAB_OPS=ag
  cd /tmp && timeout 300 python3 -B /kt8s/tp8s/xag/xfab_dryrun.py; echo "THCPU dry rc=$?"'
  dr "$a" "$B" > "$OUT.$a" 2>&1; cat "$OUT.$a" | tee -a "$OUT" > /dev/null
  grep -E '^(THCPU|PYC|DRY)' "$OUT.$a"
  python3 - "$OUT.$a" "$a" <<'PY' | tee -a "$OUT"
import ast, re, sys
t = open(sys.argv[1], errors="replace").read(); arm = sys.argv[2]
def line(n):
    m = re.search(rf"^DRY {n} (OK|FAIL) ?(.*)$", t, re.M)
    return (m.group(1), m.group(2)) if m else (None, "")
why = []
m = re.search(r"^PYC (\d+)/(\d+) ", t, re.M)
if not m or m.group(1) != m.group(2): why.append(f"py compile {m.group(0) if m else 'no PYC line'}")
sp = re.search(r"^THCPU kit sequence_parallel.py ([0-9a-f]{12})", t, re.M); sp = sp.group(1) if sp else None
for n in ("plugin", "refusal"):
    if line(n)[0] != "OK": why.append(f"DRY {n} {line(n)[0]}")
try: d = ast.literal_eval(line("overlay")[1].strip())
except Exception: d = {}
if d.get("parallel_state.py") != "88d64687901c" or not sp or d.get("sequence_parallel.py") != sp:
    why.append(f"overlay md5s {d} (want parallel_state 88d64687901c, sequence_parallel == the kit's {sp})")
try: h = ast.literal_eval(line("hooks")[1].strip())
except Exception: h = []
if len(h) != 8 or not all(h[i] for i in (0, 1, 2, 3, 4, 5, 7)): why.append(f"hooks {h} (want 1-6 and 8 True)")
da = re.search(r"^DRY_ALL (PASS|FAIL)", t, re.M)
print(f"THCPU {arm} DRY_XAG {'PASS' if not why else 'FAIL'} (tool DRY_ALL {da.group(1) if da else '?'}; hook 7 sp a2a = {h[6] if len(h) == 8 else '?'}, expected False)" + ("" if not why else ": " + "; ".join(why)))
print(f"THCPU {arm} {'PASS' if not why else 'FAIL'}")
PY
  grep -q "^THCPU $a PASS" "$OUT" || rc=1
done
echo "THCPU end rc=$rc out $OUT" | tee -a "$OUT"
exit $rc
