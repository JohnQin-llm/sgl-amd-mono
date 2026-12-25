"""kfdmon.py --out DIR --ctr-prefix PFX [--slow 5] [--fast 0.25] [--until EPOCH]: HOST-side, read-only KFD monitor for RANKTERM
(main 09:2xZ). Runs on the node host (not in a container), no sudo, never signals anything. Each sample: the running containers
whose name starts with PFX (docker ps, every 10 s); the KFD processes (/sys/class/kfd/kfd/proc/<host pid>) whose host
/proc/<pid>/cgroup names one of those container ids; for each: NSpid (last field = the pid inside the container), State, and
cu_occupancy of every stats_<gpuid>. Writes DIR/kfd_now.txt (temp + rename): a header "# kfdmon ts=<epoch> ..." and one row a process
  ts=<epoch> ctr=<name> hpid=<h> cpid=<c> state=<S|R|D..> cu=<gpuid>:<n>,... cumax=<n> lastpos=<epoch of the last cu > 0 | 0>
  poscu=<cu at lastpos | -> err=<- | what failed>
and appends DIR/kfd_cal.txt "RANKCAL ..." when a process's cu_occupancy is > 0 (first time, then at most once a minute).
Sampling: every --slow s; every --fast s while a DIR/FAST* file is < 15 s old (the session touches it for its 5-sample idle
check). Exits on DIR/STOP, at --until, or 900 s after the containers are gone."""
import argparse
import glob
import os
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--ctr-prefix", required=True)
p.add_argument("--slow", type=float, default=5.0)
p.add_argument("--fast", type=float, default=0.25)
p.add_argument("--until", type=float, default=0)
p.add_argument("--proc", default="/proc")  # (the root overrides are for the CPU replay only)
p.add_argument("--kfd", default="/sys/class/kfd/kfd/proc")
p.add_argument("--docker", default="docker")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
cumax, lastpos, poscu, lastcal = {}, {}, {}, {}
ctrs, ctr_t, gone = {}, 0.0, None


def rd(path):
    with open(path) as fh:
        return fh.read()


def containers():
    try:
        o = subprocess.run([a.docker, "ps", "--no-trunc", "--filter", "name=" + a.ctr_prefix, "--format", "{{.ID}} {{.Names}}"],
                           capture_output=True, text=True, timeout=20).stdout
    except Exception:  # noqa: BLE001
        return None
    return {i: n for i, n in (l.split(None, 1) for l in o.splitlines() if " " in l) if n.startswith(a.ctr_prefix)}


def fast():
    now = time.time()
    return any(now - os.path.getmtime(f) < 15 for f in glob.glob(os.path.join(a.out, "FAST*")))


while True:
    now = time.time()
    if os.path.exists(os.path.join(a.out, "STOP")) or (a.until and now > a.until):
        break
    if now - ctr_t > 10:
        c = containers()
        ctr_t = now
        if c is not None:
            ctrs = c
    gone = None if ctrs else (gone or now)
    if gone and now - gone > 900:
        break
    rows = []
    try:
        kp = sorted(os.listdir(a.kfd), key=lambda x: int(x) if x.isdigit() else 0)
    except OSError:
        kp = []
    for hp in kp if ctrs else []:
        try:
            cg = rd(os.path.join(a.proc, hp, "cgroup"))
        except OSError:
            continue
        name = next((n for i, n in ctrs.items() if i in cg), None)
        if name is None:
            continue
        err, cpid, state, cu = [], "?", "?", []
        try:
            for l in rd(os.path.join(a.proc, hp, "status")).splitlines():
                if l.startswith("NSpid:"):
                    f = l.split()[1:]
                    cpid = f[-1] if len(f) >= 2 else "?"
                elif l.startswith("State:"):
                    state = l.split()[1]
            if cpid == "?":
                err.append("nspid")
        except OSError as e:
            err.append("status:" + type(e).__name__)
        sd = sorted(glob.glob(os.path.join(a.kfd, hp, "stats_*")))
        if not sd:
            err.append("no_stats")
        for s in sd:
            g = os.path.basename(s)[6:]
            try:
                cu.append((g, int(rd(os.path.join(s, "cu_occupancy")).split()[0])))
            except (OSError, ValueError, IndexError) as e:
                err.append(f"cu_{g}:{type(e).__name__}")
        cus = ",".join(f"{g}:{v}" for g, v in cu) or "-"
        m = max((v for _, v in cu), default=0)
        cumax[hp] = max(cumax.get(hp, 0), m)
        if m > 0:
            lastpos[hp], poscu[hp] = now, cus
            if now - lastcal.get(hp, 0) >= 60:
                lastcal[hp] = now
                with open(os.path.join(a.out, "kfd_cal.txt"), "a") as fh:
                    fh.write(f"RANKCAL {time.strftime('%H:%M:%S', time.gmtime(now))}Z ctr={name} hpid={hp} cpid={cpid} state={state} "
                             f"cu_occupancy={cus}\n")
        rows.append(f"ts={now:.2f} ctr={name} hpid={hp} cpid={cpid} state={state} cu={cus} cumax={cumax[hp]} "
                    f"lastpos={lastpos.get(hp, 0):.2f} poscu={poscu.get(hp, '-')} err={','.join(err) or '-'}")
    tmp = os.path.join(a.out, ".kfd_now.tmp")
    with open(tmp, "w") as fh:
        fh.write(f"# kfdmon ts={now:.2f} ctrs={','.join(sorted(ctrs.values())) or '-'} rows={len(rows)}\n" + "".join(r + "\n" for r in rows))
    os.replace(tmp, os.path.join(a.out, "kfd_now.txt"))
    end = now + a.slow  # slow pace; a fresh FAST* file switches to the fast pace within --fast s
    while time.time() < end and not (time.time() >= now + a.fast and fast()):
        time.sleep(max(0.01, min(a.fast, end - time.time())))
print(f"kfdmon exit {time.strftime('%H:%M:%S', time.gmtime())}Z pids_seen={len(cumax)} with_cu>0={sum(v > 0 for v in cumax.values())}")
