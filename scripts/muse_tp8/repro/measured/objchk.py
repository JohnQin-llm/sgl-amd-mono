"""objchk.py <base_cache> <arm_cache> <want_md5[,want_md5...]> (CPU container, PYTHONPATH=/k/pylib): served-object check for
a seeded arm cache (main 04:4xZ): the objects the arm compiled on top of its seed (pkl files in <arm_cache> that are not in
<base_cache>, any launch* subdir) are listed with their ELF md5 next to the base object of the same kernel name, and each
<want_md5> (e.g. ddraft s8 c1p 5281c39f1de3) must be among the arm's new objects.
Exit 1 (FAIL, NO-OP / stale arm) only on: a want md5 missing, or arm-only = 0. An arm-only object whose ELF equals the base
object of the same name is a WARN (reviewer 05:2xZ: an env constant can fold away for widths that do not use it).
Exit 2 "OBJCHK TOOL-ERROR" when pklmeta fails or parses 0 lines for a dir that has .pkl files (the session treats 2 as WARN).
Uses tp8k/s4/pklmeta.py (ELF md5 + kernel name per pkl). Prints OBJ lines and "OBJCHK PASS|FAIL|TOOL-ERROR ..."."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PM = os.path.join(HERE, "..", "..", "tp8k", "s4", "pklmeta.py")
TOOLERR = []


def scan_all(root):
    # every launch* dir: pklmeta reads <x>/launch/*.pkl, so point it at a per-dir symlink view in /tmp
    res = {}
    for d, subs, files in os.walk(root):
        b = os.path.basename(d)
        if not b.startswith("launch") or not any(f.endswith(".pkl") for f in files):
            continue
        view = "/tmp/objchk_view_%d_%s" % (os.getpid(), abs(hash(d)))
        os.makedirs(view, exist_ok=True)
        ln = os.path.join(view, "launch")
        if os.path.islink(ln):
            os.unlink(ln)
        os.symlink(d, ln)
        try:
            r = subprocess.run([sys.executable, PM, view], capture_output=True, text=True, timeout=120)
            rrc, rout, rerr = r.returncode, r.stdout, r.stderr
        except Exception as ex:  # timeout / exec error
            rrc, rout, rerr = -1, "", f"{type(ex).__name__}: {ex}"
        os.unlink(ln)
        os.rmdir(view)
        byp = {}
        for line in rout.splitlines():
            f = line.split()
            if "md5" in f and "name" in f:
                kv = {f[i]: f[i + 1] for i in range(2, len(f) - 1) if f[i] in ("md5", "name")}
                byp.setdefault(f[1], []).append((kv["md5"], kv.get("name", "?")))
        if rrc != 0 or not byp:
            TOOLERR.append(f"pklmeta rc {rrc}, {sum(len(v) for v in byp.values())} parsed lines in {d}: {rerr.strip()[-200:].replace('Traceback', 'TB').replace('HANG', 'H-NG')}")
        for fn in files:
            if fn.endswith(".pkl"):
                rel = os.path.relpath(os.path.join(d, fn), root)
                res[rel] = byp.get(fn[:8], [])
    return res


base_dir, arm_dir, want = sys.argv[1], sys.argv[2], [w for w in sys.argv[3].split(",") if w]
B = scan_all(base_dir)
A = scan_all(arm_dir)
base_by_name = {}
for rel, objs in B.items():
    for md5, name in objs:
        base_by_name.setdefault(name, set()).add(md5)
new = sorted(set(A) - set(B))
print(f"OBJ base {base_dir}: {len(B)} pkl, arm {arm_dir}: {len(A)} pkl, arm-only {len(new)}")
bad, warn = [], []
seen = set()
for rel in new:
    for md5, name in A[rel] or [("?", "?")]:
        same = md5 in base_by_name.get(name, set())
        seen.add(md5)
        print(f"OBJ new {rel[:90]} md5 {md5} name {name[:80]} base_md5 {','.join(sorted(base_by_name.get(name, set()))) or '-'}"
              f"{' SAME-AS-BASE (WARN)' if same else ''}")
        if same:
            warn.append(f"{name[:40]} == base {md5}")
for w in want:
    inb = any(w == m for objs in B.values() for m, _ in objs)
    print(f"OBJ want {w}: {'NEW in arm' if w in seen else 'MISSING from arm-only objects'}{' (also in base!)' if inb else ''}")
    if w not in seen:
        bad.append(f"want {w} missing")
if not new:
    bad.append("arm compiled nothing on top of the seed (NO-OP)")
for t in TOOLERR:
    print(f"OBJ tool-error {t}")
if warn:
    print(f"OBJ WARN {len(warn)} arm-only object(s) equal to base: {'; '.join(warn)[:600]}")
tail = f"arm-only={len(new)} want={','.join(want)}"
if TOOLERR:
    print(f"OBJCHK TOOL-ERROR {tail} :: {len(TOOLERR)} pklmeta error(s){' ; would-be: ' + '; '.join(bad) if bad else ''}")
    sys.exit(2)
print(f"OBJCHK {'PASS' if not bad else 'FAIL'} {tail}{' :: ' + '; '.join(bad) if bad else ''}{' (WARN same-as-base ' + str(len(warn)) + ')' if warn else ''}")
sys.exit(1 if bad else 0)
