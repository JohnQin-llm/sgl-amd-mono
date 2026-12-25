#!/usr/bin/env python3
"""xq.py: job intake for cross-node TP8 runs through xlock.sh (2-node gpulock). Runs on the workstation.

  xq.py status                       queue per pair, paused pairs, last results
  xq.py check queue/<id>.json        validate a spec, print the xlock command it would become
  xq.py next --pair pod|node-e|pairA [--dry-run|--nogpu-test] [--max-wait 6h]
                                     run the FIFO head of that pair's queue (plus the jobs chained to it) and exit
  xq.py eclear                     read-only: are node-e0 GPUs 0-3 free of other users' jobs? (exit 0 yes, 1 no)
  xq.py resume --pair P              clear a pair's pause (after a precheck abort, hang or failed job)

Job spec: queue/<id>.json (written by agents; FIFO per pair by ("order", file mtime)). Fields:
  owner          required   who submitted it (results go back to them through main)
  pair           required   "pod" (node-b0+node-b1) | "node-e" (node-e0+node-e1). Cross-node TP8 work only.
  image | container         image: a fresh container per run made by xlock (--init, --ulimit core=0, no --privileged,
                            host net/ipc, models bound read-only, run dir at /xrun); container: an existing one, same
                            name on both nodes
  mounts | binds            ["/host/path:/ctr/path[:ro]", ...] extra binds for the per-run container (node paths)
  cmd                       one command for both nodes; uses the RANK env below
  per_node                  {"node-b0": "cmd", "node-b1": "cmd"} instead of cmd
  steps                     [{"name", "cmd"|"per_node", "timeout_s", "gpus_per_node", "fail_on"}, ...] instead of cmd
  gpus_per_node  default 4  GPUs used per node (the first n of the locked 0-3); ranks node-major (A: 0..n-1, B: n..2n-1)
  timeout_s      default 900 per step; host-side watchdog (never kills a busy GPU: hang is reported instead)
  env                       {"K": "V"} exported into every step
  fail_on                   ERE: a step that exits 0 but prints it counts as failed (c1lead "abort_on" list is joined)
  go_wait_s      default 600 (pod: 1200) per-node wait for go after it holds its GPUs
  artifacts                 node paths/globs (~ = node home) copied to results/<id>/<node>/ (<= 200 MB per node)
  chain          default true: consecutive queued jobs of the same pair + image/container + mounts run in ONE
                 gpulock session per node (nothing else lands on the GPUs between them; precheck before each)
  repeat         default false: run even if the same job (id without _e/_pod) already finished ok on the other
                 pair; otherwise such a job is skipped (whichever pair gets there first runs it)
  needs                     ["job id", ...]: run only after each of them finished ok (results/<id> or <id>_e /
                            <id>_pod has exit ok); until then the job stays queued and later jobs go first
  require                   ["~/path", ...]: node paths the job needs on BOTH nodes (agents stage their own trees);
                            checked before submit, a job with a missing path stays queued and later jobs go first
  require_at_start          ["~/path", ...]: like require, but checked on both nodes only once both hold their GPUs
                            (a marker that may appear while the session waits in the queue); missing -> the session
                            ends without running anything (xlock rc 8) and its jobs stay queued
  cache                     ["~/path", ...]: the ONE precompiled cache(s) a 2-node TP8 run loads (main 12-21 23:5xZ: W=8
                            TP8 loop builds compile nondeterministically; no node compiles its own). Each path must be
                            listed in ~/tp4mono/xnode/cache_expect ("<path> <sha256>") on BOTH nodes and match it there
                            (content digest, as in xnode_precheck.sh); else the job stays queued. The xlock precheck
                            re-checks every cache_expect line before every step and after the run (abort on mismatch).
  order, id, what, ...      optional; id defaults to the file stem
Step env: HIP_VISIBLE_DEVICES, XLOCK_NODE=NODE_RANK (0 = sorted-first host), NNODES=XLOCK_NNODES, XLOCK_RANK_BASE,
  XLOCK_LOCAL_N, XLOCK_WORLD=WORLD_SIZE, MASTER_ADDR (node A front-end NIC), MASTER_PORT, GLOO/NCCL_SOCKET_IFNAME,
  XLOCK_HOST, XLOCK_ID, XLOCK_STEP(_NAME), XLOCK_UNDER_LOCK=1, XNODE_UNDER_LOCK=1.
Results: results/<id>/summary.json + REPORT.txt + step logs + precheck.log + coordinator.log (+ artifacts).

Pair pairA (TP8S3 12-24 20:0xZ; node-a0 + node-a1, 4+4 MI455X; submit 14:30-02:05Z, teardown by 02:25Z): a different job form,
the b11 hold stack (stage58x.sh / xlock_a0.sh, lean gates). Template + fields: queue/TEMPLATE_pairA.md. kind:
  hold    push (forge paths, push58.sh) -> build (q58cbm.sh per node, s2_cbmgate.sh 05==08, one-cache, expect digests) ->
          ONE timed hold from "plan" lines (s2_hold.sh; "<lane>_<short> <timeout s> <c8|c8d|gen> <cmd>")
  build   push + build only (CPU; never during a timed step: the runner is serial and runs nothing else meanwhile)
  served  host steps that drive their own xlock hold (T-H chains, trains): [{"name", "cmd", "est_s"}], run in b11, in order
The runner is serial (flock queue/.pairA.lock), refuses while another b11 driver / xlock_a0 coordinator runs, and pauses
the pair (queue/PAUSED_pairA) on HANG or new GPU-fault text; a gate failure fails only that job.

Pair pairB (HARN 12-24 23:xZ; node-b0 + node-b1 in the SAME b11 hold form as pairA; submit 02:30-14:05Z, hold cap 14:20Z; runner
q1112loop.sh, lock queue/.pairB.lock, PAUSED_pairB): push11.sh, q11cbm.sh, s2_cbmgate11.sh, s2_onecache11.sh, s2_hold11.sh ->
stage11x.sh (nodes node-b0:0-3 + node-b1:0-3, id tp8s_b11x_<HT>). 11/12 lane rule (GPU3 UALink drops; main: recover-and-retry, a
fault only on new fault lines): s2_hold11 waits for both nodes' soak11 lanes all-ones >= 120 s (else rc 11 = notrun, back to the
queue) and stops after the running step on a LANEDROP; a failed hold with a LANEDROP record and no fault line is requeued (spec
field lane_retries, <= 2). The pair "pod" (same nodes) is the older xlock.sh job form, unchanged.
"""
import argparse
import base64
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time

D = os.path.dirname(os.path.abspath(__file__))
Q, RES, LOGS = os.path.join(D, "queue"), os.path.join(D, "results"), os.path.join(D, "logs")
TEST_NODE = None  # --test-node: one node instead of the pair (no-GPU tests of the runner only)
PAIRS = {"pod": ["node-b0", "node-b1"], "node-e": ["node-e0", "node-e1"], "pairA": ["node-a0", "node-a1"], "pairB": ["node-b0", "node-b1"]}
B11 = os.path.normpath(os.path.join(D, "..", "campaign", "lanes", "TP8S", "kit", "b11"))
FULL = "node-{}"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR", "-o", "ControlMaster=no",
       "-o", "ControlPath=none"]  # no mux: a wedged master kept timeout-killed clients' pipes open
GL = "GPULOCK_UPDATE=off timeout 30 python3 ~/yyq_e/tools/gpulock/gpulock"


def now_min():
    t = time.gmtime()
    return t.tm_hour * 60 + t.tm_min


def pod_open(submit=True):
    m = now_min()
    return 150 <= m < (845 if submit else 870)


def load(path):
    with open(path) as f:
        d = json.load(f)
    d.setdefault("id", os.path.splitext(os.path.basename(path))[0])
    d["_path"] = path
    return d


def validate(d):
    if d.get("pair") in B58:
        return validate58(d)
    err = []
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(d["id"])):
        err.append("id: letters digits _ . - only")
    for k in ("owner", "pair"):
        if not d.get(k):
            err.append(f"{k} missing")
    if d.get("pair") not in PAIRS:
        err.append("pair must be pod, node-e, pairA or pairB")
    if bool(d.get("image")) == bool(d.get("container")):
        err.append("exactly one of image / container")
    if sum(bool(d.get(k)) for k in ("cmd", "per_node", "steps")) != 1:
        err.append("exactly one of cmd / per_node / steps")
    for s in d.get("steps") or []:
        if bool(s.get("cmd")) == bool(s.get("per_node")):
            err.append(f"step {s.get('name')}: cmd or per_node")
    n = int(d.get("gpus_per_node", 4))
    if not 1 <= n <= 4:
        err.append("gpus_per_node 1-4")
    return err


def per_node_cmd(pn, pair):
    """{alias: cmd} -> one bash command that picks this node's part by host name."""
    arms = []
    for alias in PAIRS[pair]:
        if alias not in pn:
            raise ValueError(f"per_node lacks {alias}")
        b = base64.b64encode(pn[alias].encode()).decode()
        arms.append(f'*{alias}) eval "$(echo {b} | base64 -d)" ;;')
    return 'case "$XLOCK_HOST" in ' + " ".join(arms) + ' *) echo "no command for $XLOCK_HOST"; exit 64 ;; esac'


def steps_of(d):
    """[(name, cmd, timeout, n, fail_on)] of one job."""
    fo = d.get("fail_on") or ""
    if not fo and d.get("abort_on"):  # the c=1 lead's list: plain words / simple patterns
        # plain words are matched as words ("HANG" must not match "CHANGE")
        fo = "|".join(rf"\b{p}\b" if re.fullmatch(r"[A-Za-z ]+", p) else p for p in d["abort_on"])
    n0, t0 = int(d.get("gpus_per_node", 4)), int(d.get("timeout_s", 900))
    env = "".join(f"export {k}={shlex.quote(str(v))}; " for k, v in (d.get("env") or {}).items())
    out = []
    raw = d.get("steps") or [{"name": d["id"], "cmd": d.get("cmd"), "per_node": d.get("per_node")}]
    for i, s in enumerate(raw):
        c = s.get("cmd") or per_node_cmd(s["per_node"], d["pair"])
        name = d["id"] if len(raw) == 1 else f"{d['id']}.{s.get('name', i + 1)}"
        out.append((name, env + c, int(s.get("timeout_s", t0)), int(s.get("gpus_per_node", n0)), s.get("fail_on", fo)))
    return out


def chain_key(d):
    return (d["pair"], d.get("image"), d.get("container"), json.dumps(d.get("mounts") or d.get("binds") or []))


def need_ok(n):
    for i in (n, n + "_e", n + "_pod"):
        try:
            if json.load(open(os.path.join(RES, i, "summary.json"))).get("exit") == "ok":
                return True
        except (OSError, ValueError):
            pass
    return False


def qpath(x):
    """shell word for a node path; ~/ = the node home"""
    return '"$HOME"/' + shlex.quote(x[2:]) if x.startswith("~/") else shlex.quote(x)


def missing_paths(d, pair):
    """[(alias, path)] of the spec's "require" paths that one of the pair's nodes lacks (one ssh per node)."""
    req = [str(x) for x in d.get("require") or []]
    cache = [str(x) for x in d.get("cache") or []]
    if not (req or cache) or TEST_NODE:
        return []
    out = []
    dig = ('p={}; if [ -d "$p" ]; then (cd "$p" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) | '
           'sha256sum | cut -c1-64; else sha256sum < "$p" | cut -c1-64; fi')
    for alias in PAIRS[pair]:
        chk = "; ".join([f"test -e {qpath(x)} || echo MISSING {shlex.quote(x)}" for x in req] +
                        [f"w=$(awk -v p={shlex.quote(x)} '$1==p{{print $2}}' ~/tp4mono/xnode/cache_expect 2>/dev/null | head -1); "
                         f"g=$(timeout 90 bash -c {shlex.quote(dig.format(qpath(x)))} 2>/dev/null); "
                         f"[ -n \"$w\" ] || echo MISSING {shlex.quote('cache ' + x + ' not in cache_expect')}; "
                         f"[ -z \"$w\" ] || [ \"$g\" = \"$w\" ] || echo MISSING {shlex.quote('cache ' + x + ' digest differs from cache_expect')}"
                         for x in cache] + ["true"])
        try:
            r = subprocess.run(SSH + ["${USER}@" + FULL.format(alias), chk], capture_output=True, text=True, timeout=60)
            out += [(alias, ln[8:]) for ln in r.stdout.splitlines() if ln.startswith("MISSING ")]
            if r.returncode == 255:
                out.append((alias, "(ssh failed)"))
        except subprocess.TimeoutExpired:
            out.append((alias, "(ssh timeout)"))
    return out


def queued(pair, quiet=False, keep_unmet=False):
    jobs = []
    for p in glob.glob(os.path.join(Q, "*.json")):
        try:
            d = load(p)
        except Exception as e:  # noqa: BLE001
            print(f"unreadable spec {p}: {e}")
            continue
        if d.get("pair") == pair:
            base = re.sub(r"_(node-e|pod)$", "", d["id"])
            if not d.get("repeat") and need_ok(base):
                if not quiet:
                    print(f"skip {d['id']}: {base} already finished ok on a pair (set \"repeat\": true to run again)")
                continue
            unmet = [n for n in d.get("needs") or [] if not need_ok(str(n))]
            d["_unmet"] = unmet
            if unmet and not keep_unmet:
                if not quiet:
                    print(f"held {d['id']}: needs {unmet} (not finished ok yet)")
                continue
            jobs.append(d)
    return sorted(jobs, key=lambda d: (d.get("order", 1e9), os.path.getmtime(d["_path"]), d["id"]))


def xlock_args(jobs, mode, lead):
    d0 = jobs[0]
    steps = [s for d in jobs for s in steps_of(d)]
    where = ["--node", TEST_NODE + ":0-3"] if TEST_NODE else ["--pair", d0["pair"], "--gpus", "0-3"]
    a = [os.path.join(D, "xlock.sh")] + where + ["--id", d0["id"],
         "--label", f"{d0['owner']} {d0['id']}" + (f" +{len(jobs) - 1}" if len(jobs) > 1 else ""),
         "--names", ",".join(s[0] for s in steps), "--timeouts", ",".join(str(s[2]) for s in steps),
         "--ns", ",".join(str(s[3]) for s in steps),
         "--failons", ",".join(base64.b64encode((s[4] or "").encode()).decode() for s in steps),
         "--go-wait", str(d0.get("go_wait_s", 1200 if d0["pair"] == "pod" else 600))]
    if mode != "dry-run":  # a dry run has no container: steps run on the host (logic test only)
        a += ["--image", d0["image"]] if d0.get("image") else ["--ctr", d0["container"]]
    seen = []
    for d in jobs:
        for b in d.get("mounts") or d.get("binds") or []:
            if b.split(" ")[0] not in seen:
                seen.append(b.split(" ")[0])
    for b in seen:
        a += ["--bind", b]
    if lead:
        a += ["--lead", lead]
    if mode:
        a += ["--" + mode]
    for s in steps:
        a += ["--step", s[1]]
    return a, steps


def until_ts(hhmm):
    """next occurrence of HH:MM UTC as an epoch time"""
    h, m = (int(x) for x in hhmm.split(":"))
    now = time.time()
    t = time.gmtime(now)
    ts = now - (t.tm_hour * 3600 + t.tm_min * 60 + t.tm_sec) + h * 3600 + m * 60
    return ts if ts > now else ts + 86400


def stage(pair):
    """copy the c=1 lead kit (tp4mono/c1lead/xnode without logs/specs/pycache) and the xlock bench dir to both nodes"""
    for alias in PAIRS[pair]:
        h = "${USER}@" + FULL.format(alias)
        for src, dst, ex in ((os.path.join(D, "..", "c1lead", "xnode"), "tp4mono/c1lead/xnode",
                              ["--exclude=logs", "--exclude=specs", "--exclude=__pycache__"]),
                             (os.path.join(D, "bench"), "tp4mono/xnode/bench", [])):
            tar = subprocess.Popen(["tar", "-cf", "-"] + ex + ["."], cwd=src, stdout=subprocess.PIPE)
            r = subprocess.run(SSH + [h, f"mkdir -p ~/{dst} && tar -xf - -C ~/{dst}"], stdin=tar.stdout,
                               capture_output=True, text=True, timeout=180)
            tar.wait()
            print(f"staged {os.path.basename(dst)} on {alias}: rc {r.returncode} {r.stderr.strip()[:200]}", flush=True)


def ssh(alias, cmd, t=60):
    return subprocess.run(SSH + ["${USER}@" + FULL.format(alias), cmd], capture_output=True, text=True, timeout=t)


def gl_status(alias):
    r = ssh(alias, GL + " status --json", 60)
    return json.loads(r.stdout)


def foreign_on(st, gpus=(0, 1, 2, 3), me="${USER}"):
    """Other users' holders / waiters / backlog / processes on these GPUs."""
    out = []
    for g in st["gpus"]:
        if g["gpu"] not in gpus:
            continue
        for t in ([g.get("holder")] if g.get("holder") else []) + g.get("waiting", []) + g.get("backlog", []):
            if t and t.get("user") != me:
                out.append(f"gpu{g['gpu']} {t['user']}")
        for p in g.get("processes", []):
            if not str(p.get("container", "")).startswith("yyq"):
                out.append(f"gpu{g['gpu']} proc {p.get('container')}")
    return sorted(set(out))


def ours_on(st, gpus=(0, 1, 2, 3)):
    n = 0
    for g in st["gpus"]:
        if g["gpu"] in gpus:
            n += bool(g.get("holder")) + len(g.get("waiting", [])) + len(g.get("backlog", []))
    return n


def fetch_artifacts(d, nodes, dest):
    for alias in nodes:
        pats = []
        for a in d.get("artifacts") or []:
            pat = re.sub(r"<[^>]*>", "*", str(a).split(" ")[0])
            if re.fullmatch(r"[A-Za-z0-9_./*~?-]+", pat) and not pat.startswith("/xrun"):
                pats.append(pat)
        pats = " ".join(pats)
        if not pats:
            return
        od = os.path.join(dest, alias)
        os.makedirs(od, exist_ok=True)
        cmd = f"cd ~ && ls -d {pats} 2>/dev/null | head -500 | tar -cf - -T - 2>/dev/null | head -c 200000000"
        with open(os.path.join(od, "artifacts.tar"), "wb") as f:
            try:
                subprocess.run(SSH + ["${USER}@" + FULL.format(alias), cmd], stdout=f, timeout=300)
            except subprocess.TimeoutExpired:
                pass


def write_results(jobs, steps, res, attempts, xrc):
    out = []
    names = [s[0] for s in steps]
    for d in jobs:
        rd = os.path.join(RES, d["id"])
        os.makedirs(rd, exist_ok=True)
        mine = [s for s in res.get("steps", []) if s["name"] == d["id"] or s["name"].startswith(d["id"] + ".")]
        ran = [s for s in mine if s["rc"] != "notrun"]
        ok = bool(mine) and all(s["rc"] == "0" for s in mine)
        exitv = "ok" if ok else ("notrun" if not ran else "fail")
        if xrc == 7 and ran and len(ran) < len(mine) and all(s["rc"] == "0" for s in ran):
            exitv = "partial"  # cut by the hold cap / yield between its steps: the whole job goes back to the queue
        if xrc == 4 and ran and not ok:
            exitv = "HANG"
        ld = res.get("logdir", "")
        for f in glob.glob(os.path.join(ld, "*")):
            b = os.path.basename(f)
            m = re.match(r"step(\d+)_(.*)\.log$", b)
            if m and names[int(m.group(1)) - 1] in [s["name"] for s in mine]:
                os.system(f"cp {shlex.quote(f)} {shlex.quote(os.path.join(rd, b))}")
            elif b in ("precheck.log", "coordinator.log", "result.json") or b.startswith("gpulock_"):
                os.system(f"cp {shlex.quote(f)} {shlex.quote(os.path.join(rd, b))}")
        summ = {"id": d["id"], "owner": d["owner"], "pair": d["pair"], "nodes": res.get("nodes"), "exit": exitv,
                "xlock_rc": xrc, "reason": res.get("reason"), "lock_wait_s": res.get("lock_wait_s"),
                "all_held_after_s": res.get("all_held_after_s"), "run_s": sum(s["s"] or 0 for s in mine),
                "steps": mine, "attempts": attempts, "chain": [j["id"] for j in jobs], "results": rd,
                "start": res.get("start"), "end": res.get("end"), "dry": res.get("dry")}
        with open(os.path.join(rd, "summary.json"), "w") as f:
            json.dump(summ, f, indent=1)
        rep = (f"{d['id']} ({d['owner']}) pair {d['pair']} [{res.get('nodes')}]: exit {exitv} (xlock rc {xrc}: "
               f"{res.get('reason')})\n  lock wait {res.get('lock_wait_s')} s, all held after "
               f"{res.get('all_held_after_s')} s; run {summ['run_s']} s; attempts {len(attempts)}\n  logs {rd}")
        with open(os.path.join(rd, "REPORT.txt"), "w") as f:
            f.write(rep + "\n")
        out.append((d, exitv, rep))
    return out


def cmd_next(a):
    pair = a.pair
    paused = os.path.join(Q, f"PAUSED_{pair}")
    if os.path.exists(paused):
        print(f"pair {pair} is paused: {open(paused).read().strip()} (xq.py resume --pair {pair})")
        return 7
    if pair in B58:
        return next58(a, paused)
    if a.jobs:
        return next_jobs(a)
    jobs = queued(pair)
    if not a.mode:  # specs whose "require" paths are missing on a node stay queued; later jobs go first
        keep = []
        for d in jobs:
            miss = missing_paths(d, pair)
            if miss:
                print(f"held {d['id']}: missing on node: {miss}")
            else:
                keep.append(d)
        jobs = keep
    if not jobs:
        print(f"no queued job for {pair}")
        return 0
    head = jobs[0]
    bad = validate(head)
    if bad:
        os.makedirs(os.path.join(Q, "rejected"), exist_ok=True)
        os.rename(head["_path"], os.path.join(Q, "rejected", os.path.basename(head["_path"])))
        print(f"REJECTED {head['id']} ({head.get('owner')}): {'; '.join(bad)}")
        return 8
    chain = [head]
    if head.get("chain", True):
        for d in jobs[1:]:
            if d.get("chain", True) and not validate(d) and chain_key(d) == chain_key(head):
                chain.append(d)
            else:
                break
    return run_chain(a, pair, chain, paused)


def next_jobs(a):
    """--jobs id,id,...: one session of exactly these queued jobs (in the order given), e.g. a gate plus the jobs
    that need it. A job joins if it is valid, its "require" paths are on both nodes, its "needs" finished ok earlier
    or come earlier in this session (the session stops at the first failed step, so a failed gate leaves the
    dependents queued), it uses the same image/container as the first, and its binds don't map a container path
    differently. Binds are the union. Everything else stays queued."""
    pair = a.pair
    paused = os.path.join(Q, f"PAUSED_{pair}")
    if os.path.exists(paused):
        print(f"pair {pair} is paused: {open(paused).read().strip()} (xq.py resume --pair {pair})")
        return 7
    want = [x for x in a.jobs.split(",") if x]
    byid = {d["id"]: d for d in queued(pair, quiet=True, keep_unmet=True)}
    chain, dsts = [], {}
    for d in (byid[i] for i in want if i in byid):  # in the order given
        have = {c["id"] for c in chain} | {re.sub(r"_(node-e|pod)$", "", c["id"]) for c in chain}
        why = "; ".join(validate(d))
        if not why and [n for n in d["_unmet"] if n not in have]:
            why = f"needs {[n for n in d['_unmet'] if n not in have]} not done and not earlier in this session"
        if not why and chain and (d.get("image"), d.get("container")) != (chain[0].get("image"), chain[0].get("container")):
            why = "different image/container than the session's first job"
        if not why:
            for b in d.get("mounts") or d.get("binds") or []:
                src, dst = (b.split(" ")[0].split(":") + [""])[:2]
                if dsts.get(dst, src) != src:
                    why = f"bind {b} maps {dst} differently than an earlier job"
        if not why and not a.mode:
            miss = missing_paths(d, pair)
            if miss:
                why = f"missing on node: {miss}"
        if why:
            print(f"skip {d['id']}: {why} (stays queued)")
            continue
        for b in d.get("mounts") or d.get("binds") or []:
            src, dst = (b.split(" ")[0].split(":") + [""])[:2]
            dsts[dst] = src
        chain.append(d)
    for i in want:
        if i not in byid:
            print(f"skip {i}: not in queue/")
    if not chain:
        print(f"no runnable job of {want} for {pair}")
        return 0
    return run_chain(a, pair, chain, paused)


def run_chain(a, pair, chain, paused):
    budget = sum(t for d in chain for (_, _, t, _, _) in steps_of(d))
    if pair == "pod":  # the whole chain must fit before 14:25Z; cut it if not
        while len(chain) > 1 and now_min() + (budget + 600) / 60 >= 865:
            chain.pop()
            budget = sum(t for d in chain for (_, _, t, _, _) in steps_of(d))
    os.makedirs(os.path.join(Q, "active"), exist_ok=True)
    for d in chain:
        os.rename(d["_path"], os.path.join(Q, "active", os.path.basename(d["_path"])))
        d["_path"] = os.path.join(Q, "active", os.path.basename(d["_path"]))
    print(f"chain for {pair}: {[d['id'] for d in chain]} (step budget {budget} s)", flush=True)
    attempts, backoff, t_first = [], [300, 600, 1200, 1800], time.time()
    max_wait = a.max_wait_s
    until = until_ts(a.until) if a.until else None
    res, xrc, last_check = {}, None, 0.0
    while True:
        lead, extra = None, []
        if until and time.time() >= until:
            xrc, res = 3, {"reason": f"not started before {a.until}Z (opportunistic window over)", "nodes": "+".join(PAIRS[pair])}
            break
        if pair == "pod" and not pod_open(submit=True) and not TEST_NODE:
            xrc, res = 6, {"reason": "pod window closed (02:30-14:05Z submit)", "nodes": "node-b0+node-b1"}
            break
        if pair == "node-e" and a.mode not in ("dry-run",) and not TEST_NODE:
            # main 12-21 20:5xZ: node-e0 is never idle -> queue there in gpulock's fair order (no exclusive mode, no
            # pre-emption); queue node-e1 once our node-e0 ticket is next in line so it is ready when node-e0 frees;
            # never hold node-e0 idle > 10 min waiting on node-e1; hard cap 60 min on node-e0
            lead, extra = "node-e0", ["--follow-when-next", "--pos-every", "300", "--follow-go-wait", "6000",
                                     "--lead-idle", "540", "--hold-cap", "3600", "--acquire-wait", "5h"]
            if getattr(a, "e_lead", None) == "node-e1":
                # node-e1 (our own queue) is the long wait: lead there in fair order; node-e0 (shared) is queued in its
                # fair order once our node-e1 ticket is next; node-e0 never held > 9 min without node-e1; 60 min cap
                # counted from when both nodes hold (= the node-e0 hold); node-e1 may wait up to 90 min for node-e0
                lead, extra = "node-e1", ["--follow-when-next", "--pos-every", "300", "--follow-go-wait", "600",
                                         "--lead-idle", "5400", "--go-wait", "5600", "--hold-cap", "3600",
                                         "--hold-cap-from", "all", "--acquire-wait", "10h"]
        if not a.mode:
            stage(pair)
        args, steps = xlock_args(chain, a.mode, lead)
        args[1:1] = extra
        ras = [x for d in chain for x in d.get("require_at_start") or []]
        if ras:
            test = " && ".join(f"test -e {qpath(str(x))}" for x in ras)
            args[1:1] = ["--pre-go", base64.b64encode(test.encode()).decode()]
        if "--go-wait" in extra:  # the mode's go-wait wins over the spec default added by xlock_args
            j = len(extra) + 1 + args[len(extra) + 1:].index("--go-wait")
            del args[j:j + 2]
        t0 = time.time()
        print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} attempt {len(attempts) + 1}: xlock {chain[0]['id']} "
              f"lead={lead}", flush=True)
        with open(os.path.join(LOGS, f"xq_{chain[0]['id']}.log"), "a") as lf:
            p = subprocess.run(args, stdout=lf, stderr=subprocess.STDOUT)
        xrc = p.returncode
        cand = sorted(glob.glob(os.path.join(LOGS, f"xlock_{chain[0]['id']}_*/result.json")), key=os.path.getmtime)
        res = json.load(open(cand[-1])) if cand and os.path.getmtime(cand[-1]) >= t0 else {"reason": f"xlock rc {xrc}"}
        attempts.append({"rc": xrc, "reason": res.get("reason"), "start": res.get("start"),
                         "lock_wait_s": res.get("lock_wait_s")})
        print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} attempt {len(attempts)} rc {xrc}: {res.get('reason')}",
              flush=True)
        if xrc == 3 and time.time() - t_first < max_wait and (until or len(attempts) <= len(backoff)):
            wait = backoff[min(len(attempts), len(backoff)) - 1]
            print(f"not acquired: back off {wait} s, then try again", flush=True)
            time.sleep(wait)
            continue
        break
    out = write_results(chain, [s for d in chain for s in steps_of(d)], res, attempts, xrc)
    if xrc in (0, 1, 2, 4, 7) and not a.mode and (pair != "pod" or pod_open(submit=False)):
        for d, exitv, _ in out:
            if exitv != "notrun":
                fetch_artifacts(d, PAIRS[pair], os.path.join(RES, d["id"]))
    os.makedirs(os.path.join(Q, "done"), exist_ok=True)
    for d, exitv, rep in out:
        if exitv in ("notrun", "partial"):  # back to the queue (the pair is paused below on 1/2/4)
            os.rename(d["_path"], os.path.join(Q, os.path.basename(d["_path"])))
        else:
            os.rename(d["_path"], os.path.join(Q, "done", os.path.basename(d["_path"])))
        print("REPORT " + rep.replace("\n", "\nREPORT "))
    if xrc == 7:
        print(f"YIELDED {pair}: another user waits on the shared node; the rest stays queued")
    if xrc == 8:
        print(f"CONDITION not met for {pair} ({res.get('reason')}): nothing ran, the jobs stay queued")
    if xrc in (1, 2, 4):
        why = {1: "a job failed", 2: "vPod precheck abort", 4: "HANG"}[xrc]
        with open(paused, "w") as f:
            f.write(f"{why} at {time.strftime('%FT%TZ', time.gmtime())} ({chain[0]['id']}: {res.get('reason')})\n")
        print(f"PAUSED {pair}: {why}")
    return xrc


# ---------------------------------------------------------------- pair pairA (TP8S3 12-24 20:0xZ)
STEP_RE = re.compile(r"^([A-Za-z0-9]+_[A-Za-z0-9]+) (\d+) (c8|c8d|gen) (\S.*)$")
FAULT_RE = re.compile(r"Memory access fault|page fault|HSA_STATUS_ERROR|illegal instruction|GPU reset|VM_L2_PROTECTION|"
                      r"ranks_with_fault_text=[1-9]|fault_word=[1-9]|NEW GPU EVENT|GPU_EVENT_NEW|amdgpu.*(ring .* timeout|MES .* fail)")
DRIVERS = r"^(/usr)?(/bin/)?bash (\S*/)?(\.s2w[0-9]run\.sh|\.c58run\.sh|xlock_a0\.sh|\.s2h[A-Za-z0-9]+run\.sh|\.th[0-9]run[0-9]*\.sh)( |$)"  # (12-24 23:2xZ, TP8S5: Train-3 writes .th3run1.sh)


def pairA_open(submit=True):
    """submit 14:30-02:05Z; the pair is ours until 02:25Z (teardown)"""
    m = now_min()
    return m >= 870 or m < (125 if submit else 145)


def min_to_0205():
    m = now_min()
    return (125 - m) if m < 125 else (1440 - m + 125)


def pairB_open(submit=True):
    """(HARN 12-24) node-b0/12 in the b11 hold form: submit 02:30-14:05Z; the pair is ours until 14:30Z"""
    m = now_min()
    return 150 <= m < (845 if submit else 870)


def min_to_1405():
    return max(0, 845 - now_min())


# the b11 hold-form pairs (TP8S3 pairA 12-24 20:0xZ; HARN pairB 12-24 23:xZ): scripts, hosts, window, lock, the node tag
# the build gate prints. pairA's entries are the literals this path had before pairB (its behaviour is unchanged).
B58 = {
    "pairA": {"pair": "pairA", "hosts": ["node-a0", "node-a1"], "push": "push58.sh", "cbm": "q58cbm.sh", "gate": "s2_cbmgate.sh",
              "onecache": "s2_onecache.sh", "hold": "s2_hold.sh", "lock": ".pairA.lock", "open": pairA_open,
              "left": min_to_0205, "n0": "05", "win": "14:30-02:05Z", "cap": "02:20Z", "close": "02:05Z", "bw": "05/08"},
    "pairB": {"pair": "pairB", "hosts": ["node-b0", "node-b1"], "push": "push11.sh", "cbm": "q11cbm.sh", "gate": "s2_cbmgate11.sh",
              "onecache": "s2_onecache11.sh", "hold": "s2_hold11.sh", "lock": ".pairB.lock", "open": pairB_open,
              "left": min_to_1405, "n0": "11", "win": "02:30-14:05Z", "cap": "14:20Z", "close": "14:05Z", "bw": "11/12"},
}
PX = B58["pairA"]


def plan_lines58(d):
    if d.get("plan_file"):
        pf = d["plan_file"] if os.path.isabs(d["plan_file"]) else os.path.join(B11, d["plan_file"])
        raw = open(pf).read().splitlines()
    else:
        raw = list(d.get("plan") or [])
    return [ln.strip() for ln in raw if ln.strip() and not ln.strip().startswith("#")]


def budget58(d):
    if d.get("kind") == "served":
        return sum(int(s.get("est_s", 3600)) for s in d.get("steps") or [])
    b = 0
    try:
        for ln in plan_lines58(d):
            m = STEP_RE.match(ln)
            b += int(m.group(2)) if m else 0
    except OSError:
        pass
    nb = len((d.get("build") or {}).get("items") or [])
    return b + (1200 if nb else 0) + (300 if d.get("push") or d.get("stage") else 0)


def validate58(d):
    err = []
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(d["id"])):
        err.append("id: letters digits _ . - only")
    for k in ("owner", "kind", "what"):
        if not d.get(k):
            err.append(f"{k} missing")
    kind = d.get("kind")
    if kind not in ("hold", "build", "served"):
        err.append("kind must be hold | build | served")
    for p in d.get("push") or []:
        if not re.fullmatch(r"forge/[A-Za-z0-9_./-]+", str(p)) or ".." in str(p):
            err.append(f"push path {p}: forge/<path> under b11/bundle/x")
        elif not os.path.exists(os.path.join(B11, "bundle", "x", p)) and p not in [s.get("dst") for s in d.get("stage") or []]:
            err.append(f"push path {p} not in b11/bundle/x (install it there first)")
    for s in d.get("stage") or []:
        dst = str(s.get("dst", ""))
        if not re.fullmatch(r"forge/[A-Za-z0-9_./-]+", dst) or ".." in dst:
            err.append(f"stage dst {dst!r}: forge/<path> (lands in b11/bundle/x/forge, node ~/tp4mono/tp8s/b11/kf = /k)")
        if not os.path.isabs(str(s.get("src", ""))):
            err.append(f"stage {dst}: src must be an absolute workstation path")
    b = d.get("build") or {}
    items, rel = b.get("items") or [], b.get("rel") or []
    names = []
    for it in items + rel:
        n = str(it.get("name", ""))
        if not re.fullmatch(r"q_[A-Za-z0-9]+(_[A-Za-z0-9]+)*", n):
            err.append(f"build name {n!r}: q_<letters digits _>")
        if not str(it.get("keys", "")).startswith("/k/"):
            err.append(f"build {n}: keys must be a /k path")
        if not it.get("key"):
            err.append(f"build {n}: key missing")
        names.append(n)
    for it in items:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(it.get("cache", ""))):
            err.append(f"build {it.get('name')}: cache (the h3/cache dir its key writes) missing")
    for it in rel:
        if not str(it.get("key", "")).startswith("diff:"):
            err.append(f"build.rel {it.get('name')}: key diff:<A>:<B>")
    for x in names:
        if names.count(x) > 1 or any(y != x and y.startswith(x + "_") for y in names):
            err.append(f"build name {x}: unique, and not a prefix of another (+ '_')")
    if kind == "build" and not items:
        err.append("kind build needs build.items")
    if kind == "hold":
        try:
            lines = plan_lines58(d)
        except OSError as e:
            lines = []
            err.append(f"plan_file: {e}")
        if not lines:
            err.append("hold needs plan (or plan_file) lines")
        for ln in lines:
            m = STEP_RE.match(ln)
            if not m:
                err.append(f"plan line {ln[:60]!r}: '<lane>_<short> <timeout s> <c8|c8d|gen> <cmd>'")
                continue
            if int(m.group(2)) > 1800:
                err.append(f"plan {m.group(1)}: timeout <= 1800 s a step")
            if m.group(3) == "c8d" and "DROPOK=1" not in m.group(4):
                err.append(f"plan {m.group(1)}: c8d (timed non-base arm) needs DROPOK=1")
            if m.group(3) == "c8" and "DROPOK=1" in m.group(4):
                err.append(f"plan {m.group(1)}: DROPOK=1 only on c8d (non-base) steps")
            if re.search(r"c8step2\.sh .* run \S+ \S+ \S+ warn\b", m.group(4)):
                err.append(f"plan {m.group(1)}: no 'warn' refs (strict digest vs base)")
        if d.get("new_code") and d.get("mode") == "screen":
            # SCREEN (TP8S4 12-24 21:1xZ, main 21:2xZ "SCREEN -> CONFIRM"): lane arms only through /k/tp8s4/scr8.sh in ONE step
            # (base:bench first + last = A-A, ONE timed bench per arm, node 0 strict digest of each arm's timed run vs the base:
            # a DIFF = ARM_INVALID, the screen goes on); no chain / graph / twin; CONFIRM (the full form) only for arms that
            # screen >= 1.0 us/layer faster
            # "instrument": [<plan step names>] = base-only traced twins (main 21:2xZ: tw_bf) exempt from the screen rules
            ins = set(d.get("instrument") or [])
            ok_lines = [ln for ln in lines if STEP_RE.match(ln) and STEP_RE.match(ln).group(1) not in ins]
            for ln in lines:
                m = STEP_RE.match(ln)
                if m and m.group(1) in ins and not (":trace" in ln and "lr8.sh" in ln and ":bench" not in ln and ":chain" not in ln):
                    err.append(f"screen: instrument step {m.group(1)} must be an lr8 trace-only run")
            if any("lr8.sh" in ln for ln in ok_lines):
                err.append("screen: lane runs go through /k/tp8s4/scr8.sh only (no direct lr8.sh step)")
            if not any("/k/tp8s4/scr8.sh" in ln for ln in ok_lines):
                err.append("screen: no /k/tp8s4/scr8.sh step")
            if any(":trace" in ln or "c8step2.sh" in ln for ln in ok_lines):
                err.append("screen: no twin / cyc8 steps (CONFIRM only)")
            if not (rel or d.get("noop_evidence")):
                err.append("new_code: build.rel (diff:<base>:<arm>: arm md5 != base) or noop_evidence (where it was shown)")
        elif d.get("new_code"):
            ok_lines = [ln for ln in lines if STEP_RE.match(ln)]
            lr = [ln for ln in ok_lines if "lr8.sh" in ln]
            if lr and not (":chain" in lr[0] and ":graph" in lr[0]):
                err.append("new_code: the first lr8 step must run the strict chain AND graph (<base>:chain <arm>:chain <arm>:graph)")
            if lr:
                fb = next((i for i, ln in enumerate(ok_lines) if ":bench" in ln or ":trace" in ln), len(ok_lines))
                if not any("lrcmp.sh" in ln and ln.rstrip().endswith(" chain") for ln in ok_lines[:fb]):
                    err.append("new_code: an 'lrcmp.sh <label> <base> <arm> chain' step before the first bench / trace")
            c8 = [ln for ln in ok_lines if "c8step2.sh" in ln]
            if c8 and STEP_RE.match(c8[0]).group(3) != "c8":
                err.append("new_code: the first cyc8 step must be the base run (class c8) the arms' strict refs point at")
            if not (rel or d.get("noop_evidence")):
                err.append("new_code: build.rel (diff:<base>:<arm>: arm md5 != base) or noop_evidence (where it was shown)")
    if kind == "served":
        st = d.get("steps") or []
        if not st:
            err.append("served needs steps [{name, cmd, est_s}]")
        for s in st:
            if not s.get("name") or not s.get("cmd"):
                err.append("served step: name + cmd")
    return err


def sh58(cmd, t=None, log=None):
    """run a host command in b11 (PYTHONHASHSEED=0), output appended to log; rc"""
    env = dict(os.environ, PYTHONHASHSEED="0")
    with open(log or os.devnull, "a") as lf:
        lf.write(f"\n### {time.strftime('%H:%M:%SZ', time.gmtime())} $ {cmd}\n")
        lf.flush()
        try:
            return subprocess.run(["bash", "-c", cmd], cwd=B11, stdout=lf, stderr=subprocess.STDOUT, env=env,
                                  timeout=t).returncode
        except subprocess.TimeoutExpired:
            return 124


def busy58():
    r = subprocess.run(["pgrep", "-af", DRIVERS], capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if "pgrep" not in ln]


def qctr58(alias):
    try:
        r = ssh(alias, "docker ps --format '{{.Names}}' | grep -cE '^yyq_tp8s_q_'", 60)
        return int(r.stdout.strip() or "9")
    except (ValueError, subprocess.TimeoutExpired):
        return 9


def wait_q58(maxs):
    t0 = time.time()
    while time.time() - t0 < maxs:
        if all(qctr58(h) == 0 for h in PX["hosts"]):
            return True
        time.sleep(15)
    return False


def stage58(d, log):
    """step 0a: install lane files into b11/bundle/x/<dst> (temp + mv; an existing different dst = fail) -> (ok, lines, dsts)"""
    out, dsts = [], []
    bx = os.path.join(B11, "bundle", "x")
    for s in d.get("stage") or []:
        src, dst = str(s.get("src", "")), str(s.get("dst", ""))
        tgt = os.path.join(bx, dst)
        if not os.path.exists(src):
            return False, out + [f"STAGE {dst}: src {src} missing"], dsts
        if s.get("md5"):
            got = subprocess.run(["md5sum", src], capture_output=True, text=True).stdout[:len(str(s["md5"]))]
            if os.path.isfile(src) and got != str(s["md5"]):
                return False, out + [f"STAGE {dst}: src md5 {got} != {s['md5']}"], dsts
        tmp = os.path.join(os.path.dirname(tgt), f".stg_{os.path.basename(tgt)}_{os.getpid()}")
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        if s.get("untar"):
            ex = tmp + ".x"
            os.makedirs(ex)
            r = subprocess.run(["tar", "-xf", src, "-C", ex, "--no-same-owner"], capture_output=True, text=True)
            if r.returncode:
                return False, out + [f"STAGE {dst}: untar rc {r.returncode} {r.stderr[:120]}"], dsts
            inner = os.path.join(ex, str(s.get("subdir", ".")))
            if not os.path.isdir(inner):
                return False, out + [f"STAGE {dst}: subdir {s.get('subdir')} not in the tar"], dsts
            if s.get("rev_src"):
                subprocess.run(["cp", str(s["rev_src"]), os.path.join(inner, ".rev")], check=True)
            src_eff = inner
        else:
            src_eff = src
        if os.path.exists(tgt):
            same = subprocess.run(["diff", "-rq", "-x", "__pycache__", src_eff, tgt], capture_output=True).returncode == 0
            if not same:
                return False, out + [f"STAGE {dst}: exists in the bundle and differs (pick a new dst name / version)"], dsts
            out.append(f"STAGE {dst}: already staged (identical)")
        else:
            subprocess.run(["cp", "-a", src_eff, tmp], check=True)
            os.rename(tmp, tgt)
            out.append(f"STAGE {dst}: installed from {os.path.basename(src)}")
        dsts.append("forge/" + dst[len("forge/"):] if dst.startswith("forge/") else dst)
    return True, out, dsts


def build58(d, rd, log):
    """step 0: stage + push + per-node builds + gate. -> (ok, lines)"""
    ok, out, dsts = stage58(d, log)
    if not ok:
        return False, out
    push = list(dict.fromkeys(list(d.get("push") or []) + dsts))
    if push:
        rc = sh58(f"bash {PX['push']} " + " ".join(shlex.quote(p) for p in push), 1800, log)
        tail = open(log, errors="replace").read().splitlines()[-40:]
        if rc != 0 and not (rc == 7 and any(x.startswith("PARITY OK") for x in tail)
                            and any("b11_expect lists" in x for x in tail)):
            return False, [f"PUSH rc={rc} (see runner.log)"]
        out.append(f"PUSH rc={rc}" + (" WARN: full-expect miss = other bundle files; our paths parity OK" if rc else " OK"))
    b = d.get("build") or {}
    items, rel = b.get("items") or [], b.get("rel") or []
    if not items and not rel:
        return True, out
    if not PX["open"](submit=True):
        return False, out + [f"BUILD refused: outside the {PX['bw']} build window"]
    for alias in PX["hosts"]:
        for it in items:
            sh58(f"bash {PX['cbm']} {alias} {it['name']} {it['cache']} {it['keys']} {it['key']} {it.get('env', '')}", 300, log)
    time.sleep(20)
    if not wait_q58(3000):
        return False, out + ["BUILD: yyq_tp8s_q_ containers still running after 50 min"]
    if rel:  # relations read the built caches: after the items ended
        for alias in PX["hosts"]:
            for it in rel:
                sh58(f"bash {PX['cbm']} {alias} {it['name']} - {it['keys']} {it['key']} {it.get('env', '')}", 300, log)
        time.sleep(20)
        if not wait_q58(900):
            return False, out + ["BUILD: relation containers still running after 15 min"]
    names = [it["name"] for it in items + rel]
    gl = os.path.join(rd, "build_gate.out")
    sh58(f"bash {PX['gate']} {' '.join(names)} > {shlex.quote(gl)} 2>&1", 900, log)
    g = open(gl, errors="replace").read()
    ok = True
    for n in names:
        m = re.search(rf"S2GATE {re.escape(n)} (PASS|FAIL)(.*)$", g, re.M)
        if not m or m.group(1) != "PASS":
            ok = False
        out.append(f"S2GATE {n} {m.group(1) + m.group(2) if m else 'NO LINE'}"[:300])
        if m and "ONECACHE_NEEDED" in m.group(2):
            c = re.search(PX["n0"] + r" \[(\S+) ", m.group(2))
            if c and c.group(1) in (b.get("onecache") or []):
                rc = sh58(f"bash {PX['onecache']} {c.group(1)} >> {shlex.quote(gl)} 2>&1", 900, log)
                oc = re.search(rf"ONECACHE (OK|FAIL) {re.escape(c.group(1))}.*", open(gl, errors="replace").read())
                out.append((oc.group(0) if oc else f"ONECACHE rc={rc} (no line)")[:200])
                ok = ok and bool(oc) and oc.group(1) == "OK"
            else:
                out.append(f"ONECACHE_NEEDED {n}: its cache is not in build.onecache -> job fails")
                ok = False
        want = (b.get("expect_digest") or {}).get(n)
        if want and m:
            hit = want in m.group(2)
            out.append(f"EXPECT_DIGEST {n} {'OK' if hit else 'FAIL'} want {want}")
            ok = ok and hit
    for ln in re.findall(r"^.*\[" + PX["n0"] + r"\].*$", g, re.M):
        out.append(ln.strip()[:240])
    return ok, out


def hold58(d, rd, log):
    """ONE timed hold through s2_hold.sh. -> (rc, ht)"""
    ht = "Q" + re.sub(r"[^A-Za-z0-9]", "", d["id"])[:14]
    pf = os.path.join(B11, f"q_{ht}.plan")
    with open(pf + ".tmp", "w") as f:
        f.write(f"# xq {PX['pair']} {d['id']} ({d['owner']}): {d.get('what', '')}\n" + "\n".join(plan_lines58(d)) + "\n")
    os.rename(pf + ".tmp", pf)
    run = os.path.join(B11, f".s2h{ht}run.sh")
    subprocess.run(["cp", os.path.join(B11, PX["hold"]), run + ".tmp"], check=True)
    os.rename(run + ".tmp", run)
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in (("HT", ht), ("PLAN", pf), ("LANES", d.get("lanes", "")),
                                                        ("FAB", "1" if d.get("fab") else "0"), ("TWFETCH", d.get("twfetch", ""))))
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} hold {d['id']} -> b11/s2_{ht}.out", flush=True)
    rc = sh58(f"env {env} bash {shlex.quote(run)} > s2_{ht}.out 2>&1", None, log)
    for f in (f"s2_{ht}.out", f"s2_{ht}_results.txt", f"s2_{ht}_table.txt", f"s2_{ht}hold.log", f"s2_{ht}.logdir", f"q_{ht}.plan",
              f"s2_{ht}_lanes.txt"):
        if os.path.exists(os.path.join(B11, f)):
            subprocess.run(["cp", os.path.join(B11, f), rd])
    return rc, ht


def served58(d, rd, log):
    rc = 0
    for s in d["steps"]:
        o = os.path.join(rd, f"served_{re.sub(r'[^A-Za-z0-9_.-]', '_', s['name'])}.out")
        print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} served {d['id']} step {s['name']}", flush=True)
        rc = sh58(f"{s['cmd']} > {shlex.quote(o)} 2>&1", None, log)
        last = " | ".join(open(o, errors="replace").read().splitlines()[-2:])
        print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} served {d['id']} step {s['name']} rc={rc}: {last[:300]}", flush=True)
        if rc != 0:
            break
    return rc


def scan58(rd):
    """gate / result lines + GPU-fault lines of the job's results dir"""
    keys = re.compile(r"ARM_INVALID|KEYSRC|LRCMP|DIGEST_MISMATCH|EAGER_REPLAY_DIFF|CACHE CHANGED|KEYS_REFUSED|ARM_NOOP|"
                      r"SLOW_LAUNCH|PF LOW|C8TAB|LR8 D|^D |\bD=|us_layer|us_per_layer|deadline_hit=[1-9]|S2_HOLD|TWDUMP|"
                      r"THCPU .*(PASS|FAIL)|PRE_OK|KEEP|REVERT|P90|GSM|SREF|\bREF\b|STOP|ABORT|hold rc")
    hits, fault = [], []
    for f in sorted(glob.glob(os.path.join(rd, "*"))):
        if f.endswith((".json", ".tar", "runner.log")):
            continue
        for ln in open(f, errors="replace"):
            if keys.search(ln):
                hits.append(ln.rstrip()[:300])
            if FAULT_RE.search(ln) and not re.search(r"FAIL=|failon|fail_on|STOP WORDS|grep|ERE", ln):
                fault.append(f"{os.path.basename(f)}: {ln.rstrip()[:240]}")
    return list(dict.fromkeys(hits)), list(dict.fromkeys(fault))


def next58(a, paused):
    import fcntl
    global PX
    PX = B58[a.pair]
    P = PX["pair"]
    lk = open(os.path.join(Q, PX["lock"]), "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"another {P} runner holds queue/{PX['lock']}")
        return 9
    if not PX["open"](submit=True):
        print(f"{P} submit window closed ({PX['win']}); now {time.strftime('%H:%MZ', time.gmtime())}")
        return 6
    bz = busy58()
    if bz:
        print(f"{P} busy: another b11 driver / xlock coordinator runs: " + " | ".join(x[:120] for x in bz))
        return 10
    jobs = queued(P, quiet=True)
    if not jobs:
        print(f"no queued job for {P}")
        return 0
    left = PX["left"]() * 60
    pick = None
    for d in jobs:
        bad = validate58(d)
        if bad:
            os.makedirs(os.path.join(Q, "rejected"), exist_ok=True)
            os.rename(d["_path"], os.path.join(Q, "rejected", os.path.basename(d["_path"])))
            print(f"REJECTED {d['id']} ({d.get('owner')}): {'; '.join(bad)}", flush=True)
            continue
        if budget58(d) > left + 15 * 60:  # stage58x / xlock_a0 refuse a step past 02:20Z anyway
            print(f"held {d['id']}: budget {budget58(d)} s does not fit before {PX['cap']} ({left // 60} min to {PX['close']})")
            continue
        pick = d
        break
    if not pick:
        return 0
    d = pick
    if a.mode:
        print(f"[dry] would run {d['id']} kind {d['kind']} budget {budget58(d)} s")
        for ln in (plan_lines58(d) if d["kind"] == "hold" else [s["cmd"] for s in d.get("steps") or []]):
            print("  " + ln[:200])
        return 0
    os.makedirs(os.path.join(Q, "active"), exist_ok=True)
    ap = os.path.join(Q, "active", os.path.basename(d["_path"]))
    os.rename(d["_path"], ap)
    rd = os.path.join(RES, d["id"])
    os.makedirs(rd, exist_ok=True)
    log = os.path.join(rd, "runner.log")
    t0, start = time.time(), time.strftime("%FT%TZ", time.gmtime())
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} START {d['id']} ({d['owner']}) kind {d['kind']}: {d.get('what', '')[:160]}", flush=True)
    rc, ht, lines = 0, None, []
    if d["kind"] in ("hold", "build"):
        ok, lines = build58(d, rd, log)
        for ln in lines:
            print("  " + ln, flush=True)
        rc = 0 if ok else 3
        if ok and d["kind"] == "hold":
            rc, ht = (10, None) if busy58() else hold58(d, rd, log)
    else:
        rc = served58(d, rd, log)
    hits, fault = scan58(rd)
    exitv = {0: "ok", 4: "HANG", 10: "notrun"}.get(rc, "fail")
    if rc == 0 and any("ARM_INVALID" in h or "KEYSRC" in h for h in hits):
        exitv = "ok_with_invalid_arms"
    lane_note = ""
    if P == "pairB" and ht:  # (11/12 lane rule, main 12-24: recover-and-retry; a fault only on new fault lines)
        if rc == 11:
            exitv, lane_note = "notrun", "lanes not all-ones for 120 s before the hold (nothing ran)"
        elif exitv == "fail" and not fault and os.path.exists(os.path.join(rd, f"s2_{ht}_lanes.txt")):
            nret = int(d.get("lane_retries", 0))
            if nret < 2:
                exitv, lane_note = "notrun", f"LANEDROP during the hold, no fault line: requeued (lane retry {nret + 1} of 2)"
                dd = {k: v for k, v in d.items() if not k.startswith("_")}
                dd["lane_retries"] = nret + 1
                with open(ap + ".tmp", "w") as f:
                    json.dump(dd, f, indent=1)
                os.replace(ap + ".tmp", ap)
            else:
                lane_note = "LANEDROP during the hold again: no more lane retries (2 used)"
    summ = {"id": d["id"], "owner": d["owner"], "pair": P, "kind": d["kind"], "what": d.get("what"), "exit": exitv,
            "rc": rc, "ht": ht, "build": lines, "gate_lines": hits[-80:], "fault_lines": fault[:20], "start": start,
            "end": time.strftime("%FT%TZ", time.gmtime()), "run_s": int(time.time() - t0), "results": rd,
            "b11_out": f"{B11}/s2_{ht}.out" if ht else None, "report_to": d.get("report_to")}
    with open(os.path.join(rd, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    rep = (f"{d['id']} ({d['owner']}) {P} kind {d['kind']}: exit {exitv} rc {rc}, {summ['run_s']} s; results {rd}"
           + (f"; hold b11/s2_{ht}*" if ht else "") + (f"; FAULT {len(fault)} line(s)" if fault else "")
           + (f"; {lane_note}" if lane_note else ""))
    with open(os.path.join(rd, "REPORT.txt"), "w") as f:
        f.write(rep + "\n" + "\n".join(lines + hits[-60:]) + "\n" + ("FAULT:\n" + "\n".join(fault) + "\n" if fault else ""))
    if exitv == "notrun":
        os.rename(ap, os.path.join(Q, os.path.basename(ap)))
    else:
        os.makedirs(os.path.join(Q, "done"), exist_ok=True)
        os.rename(ap, os.path.join(Q, "done", os.path.basename(ap)))
    print("REPORT " + rep, flush=True)
    if rc == 4 or fault:
        why = "HANG" if rc == 4 else "GPU fault text"
        with open(paused, "w") as f:
            f.write(f"{why} at {time.strftime('%FT%TZ', time.gmtime())} ({d['id']})\n")
        print(f"PAUSED {P}: {why}", flush=True)
    return rc


def cmd_plan(a):
    """What `next --pair P` would run now (chain + steps), without touching any node."""
    jobs = queued(a.pair)
    if not jobs:
        print(f"no queued job for {a.pair}")
        return 0
    if a.pair in B58:
        for d in jobs:
            bad = validate58(d)
            print(f"  {d['id']} ({d['owner']}) kind {d.get('kind')} budget {budget58(d)} s" + (f" INVALID: {'; '.join(bad)}" if bad else ""))
        return 0
    head = jobs[0]
    bad = validate(head)
    if bad:
        print(f"head {head['id']} INVALID: {'; '.join(bad)}")
        return 1
    chain = [head]
    if head.get("chain", True):
        for d in jobs[1:]:
            if d.get("chain", True) and not validate(d) and chain_key(d) == chain_key(head):
                chain.append(d)
            else:
                break
    args, steps = xlock_args(chain, None, None)
    print(f"{a.pair}: chain {[d['id'] for d in chain]}, then {[d['id'] for d in jobs[len(chain):]]}")
    for i, st in enumerate(steps, 1):
        print(f"  step {i} {st[0]}: n={st[3]} T={st[2]} fail_on={st[4]!r}")
    print(f"  budget {sum(st[2] for st in steps)} s; xlock " + " ".join(shlex.quote(x) for x in args[1:22]) + " ...")
    return 0


def cmd_status(_a):
    for pair in PAIRS:
        js = queued(pair)
        ps = os.path.join(Q, f"PAUSED_{pair}")
        print(f"{pair}: {len(js)} queued {[d['id'] for d in js]}" + (f"  PAUSED: {open(ps).read().strip()}" if os.path.exists(ps) else ""))
    act = glob.glob(os.path.join(Q, "active", "*.json"))
    print(f"active: {[os.path.basename(p) for p in act]}")
    for s in sorted(glob.glob(os.path.join(RES, "*", "summary.json")), key=os.path.getmtime)[-8:]:
        d = json.load(open(s))
        print(f"  {d['id']}: {d['exit']} rc {d['xlock_rc']} [{d['nodes']}] {d['end']}")
    return 0


def cmd_check(a):
    d = load(a.spec)
    bad = validate(d)
    if bad:
        print("INVALID: " + "; ".join(bad))
        return 1
    if d.get("pair") in B58:
        print(f"OK {d['id']} kind {d['kind']} budget {budget58(d)} s")
        for ln in (plan_lines58(d) if d["kind"] == "hold" else [s["cmd"] for s in d.get("steps") or []]):
            print("  " + ln[:220])
        return 0
    args, steps = xlock_args([d], None, None)
    for s in steps:
        print(f"step {s[0]}: n={s[3]} T={s[2]} fail_on={s[4]!r}\n  {s[1]}")
    print("xlock: " + " ".join(shlex.quote(x) for x in args[:24]) + " ...")
    return 0


def cmd_eclear(_a):
    st = gl_status("node-e0")
    fo = foreign_on(st)
    print("node-e0 GPUs 0-3: " + ("clear" if not fo else "busy: " + ", ".join(fo)))
    return 0 if not fo else 1


def cmd_resume(a):
    p = os.path.join(Q, f"PAUSED_{a.pair}")
    if os.path.exists(p):
        os.remove(p)
    print(f"{a.pair} resumed")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="c", required=True)
    n = sp.add_parser("next")
    n.add_argument("--pair", required=True, choices=list(PAIRS))
    g = n.add_mutually_exclusive_group()
    g.add_argument("--dry-run", dest="mode", action="store_const", const="dry-run")
    g.add_argument("--nogpu-test", dest="mode", action="store_const", const="nogpu-test")
    n.add_argument("--max-wait-s", type=int, default=6 * 3600)
    n.add_argument("--until", help="HH:MM UTC: start no attempt after this (node-e opportunistic runs)")
    n.add_argument("--test-node", help="no-GPU runner test on ONE node (needs --dry-run or --nogpu-test)")
    n.add_argument("--node-e-lead", choices=["node-e0", "node-e1"], default="node-e0",
                   help="node-e node whose ticket goes in first (the other is queued when it is next)")
    n.add_argument("--jobs", help="id,id,...: one session of exactly these jobs (gate + dependents); see next_jobs")
    ap.add_argument("--queue-dir")
    ap.add_argument("--results-dir")
    sp.add_parser("status")
    pl = sp.add_parser("plan")
    pl.add_argument("--pair", required=True, choices=list(PAIRS))
    c = sp.add_parser("check")
    c.add_argument("spec")
    sp.add_parser("eclear")
    r = sp.add_parser("resume")
    r.add_argument("--pair", required=True, choices=list(PAIRS))
    a = ap.parse_args()
    global Q, RES, TEST_NODE
    Q, RES = a.queue_dir or Q, a.results_dir or RES
    if getattr(a, "test_node", None):
        if not a.mode:
            ap.error("--test-node needs --dry-run or --nogpu-test")
        TEST_NODE = a.test_node
    for x in (Q, RES, LOGS):
        os.makedirs(x, exist_ok=True)
    return {"next": cmd_next, "plan": cmd_plan, "status": cmd_status, "check": cmd_check, "eclear": cmd_eclear,
            "resume": cmd_resume}[a.c](a)


if __name__ == "__main__":
    sys.exit(main())
