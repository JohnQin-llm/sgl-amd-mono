"""mk_xq1112.py <xq.py> <out>: xq.py + the "pairB" pair (node-b0 + node-b1) in the b11 hold form, by parameterizing the pairA
path with a per-pair table B58 (pairA's entries = today's literals: its behaviour does not change). pairB differences: push11.sh,
q11cbm.sh, s2_cbmgate11.sh, s2_onecache11.sh, s2_hold11.sh (stage11x.sh, lane gate + live stop feed), window 02:30-14:05Z submit
(hold cap 14:20Z), lock queue/.pairB.lock, PAUSED_pairB, and the 11/12 lane rule (main 12-24: recover-and-retry; a fault only on
new fault lines): rc 11 from s2_hold11 (lanes not ready, nothing ran) = notrun (job back to the queue); a failed hold with a
LANEDROP record and no fault line is requeued (spec field lane_retries, at most 2), else it ends as usual."""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b, n=1):
    global s
    c = s.count(a)
    assert c == n, (c, n, a[:100])
    s = s.replace(a, b)


rep('''PAIRS = {"pod": ["node-b0", "node-b1"], "node-e": ["node-e0", "node-e1"], "pairA": ["node-a0", "node-a1"]}''',
    '''PAIRS = {"pod": ["node-b0", "node-b1"], "node-e": ["node-e0", "node-e1"], "pairA": ["node-a0", "node-a1"], "pairB": ["node-b0", "node-b1"]}''')
rep('''def validate(d):
    if d.get("pair") == "pairA":
        return validate58(d)''', '''def validate(d):
    if d.get("pair") in B58:
        return validate58(d)''')
rep('''        err.append("pair must be pod, node-e or pairA")''', '''        err.append("pair must be pod, node-e, pairA or pairB")''')
rep('''def min_to_0205():
    m = now_min()
    return (125 - m) if m < 125 else (1440 - m + 125)
''', '''def min_to_0205():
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
''')
rep('''        if qctr58("node-a0") == 0 and qctr58("node-a1") == 0:''', '''        if all(qctr58(h) == 0 for h in PX["hosts"]):''')
rep('''        rc = sh58("bash push58.sh " + " ".join(shlex.quote(p) for p in push), 1800, log)''',
    '''        rc = sh58(f"bash {PX['push']} " + " ".join(shlex.quote(p) for p in push), 1800, log)''')
rep('''    if not pairA_open(submit=True):
        return False, out + ["BUILD refused: outside the 05/08 build window"]
    for alias in PAIRS["pairA"]:
        for it in items:
            sh58(f"bash q58cbm.sh {alias} {it['name']} {it['cache']} {it['keys']} {it['key']} {it.get('env', '')}", 300, log)''',
    '''    if not PX["open"](submit=True):
        return False, out + [f"BUILD refused: outside the {PX['bw']} build window"]
    for alias in PX["hosts"]:
        for it in items:
            sh58(f"bash {PX['cbm']} {alias} {it['name']} {it['cache']} {it['keys']} {it['key']} {it.get('env', '')}", 300, log)''')
rep('''        for alias in PAIRS["pairA"]:
            for it in rel:
                sh58(f"bash q58cbm.sh {alias} {it['name']} - {it['keys']} {it['key']} {it.get('env', '')}", 300, log)''',
    '''        for alias in PX["hosts"]:
            for it in rel:
                sh58(f"bash {PX['cbm']} {alias} {it['name']} - {it['keys']} {it['key']} {it.get('env', '')}", 300, log)''')
rep('''    sh58(f"bash s2_cbmgate.sh {' '.join(names)} > {shlex.quote(gl)} 2>&1", 900, log)''',
    '''    sh58(f"bash {PX['gate']} {' '.join(names)} > {shlex.quote(gl)} 2>&1", 900, log)''')
rep('''            c = re.search(r"05 \\[(\\S+) ", m.group(2))''', '''            c = re.search(PX["n0"] + r" \\[(\\S+) ", m.group(2))''')
rep('''                rc = sh58(f"bash s2_onecache.sh {c.group(1)} >> {shlex.quote(gl)} 2>&1", 900, log)''',
    '''                rc = sh58(f"bash {PX['onecache']} {c.group(1)} >> {shlex.quote(gl)} 2>&1", 900, log)''')
rep('''    for ln in re.findall(r"^.*\\[05\\].*$", g, re.M):''', '''    for ln in re.findall(r"^.*\\[" + PX["n0"] + r"\\].*$", g, re.M):''')
rep('''        f.write(f"# xq pairA {d['id']} ({d['owner']}): {d.get('what', '')}\\n" + "\\n".join(plan_lines58(d)) + "\\n")''',
    '''        f.write(f"# xq {PX['pair']} {d['id']} ({d['owner']}): {d.get('what', '')}\\n" + "\\n".join(plan_lines58(d)) + "\\n")''')
rep('''    subprocess.run(["cp", os.path.join(B11, "s2_hold.sh"), run + ".tmp"], check=True)''',
    '''    subprocess.run(["cp", os.path.join(B11, PX["hold"]), run + ".tmp"], check=True)''')
rep('''    for f in (f"s2_{ht}.out", f"s2_{ht}_results.txt", f"s2_{ht}_table.txt", f"s2_{ht}hold.log", f"s2_{ht}.logdir", f"q_{ht}.plan"):''',
    '''    for f in (f"s2_{ht}.out", f"s2_{ht}_results.txt", f"s2_{ht}_table.txt", f"s2_{ht}hold.log", f"s2_{ht}.logdir", f"q_{ht}.plan",
              f"s2_{ht}_lanes.txt"):''')
rep('''def next58(a, paused):
    import fcntl
    lk = open(os.path.join(Q, ".pairA.lock"), "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another pairA runner holds queue/.pairA.lock")
        return 9
    if not pairA_open(submit=True):
        print(f"pairA submit window closed (14:30-02:05Z); now {time.strftime('%H:%MZ', time.gmtime())}")
        return 6
    bz = busy58()
    if bz:
        print("pairA busy: another b11 driver / xlock coordinator runs: " + " | ".join(x[:120] for x in bz))
        return 10
    jobs = queued("pairA", quiet=True)
    if not jobs:
        print("no queued job for pairA")
        return 0
    left = min_to_0205() * 60''', '''def next58(a, paused):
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
    left = PX["left"]() * 60''')
rep('''        if budget58(d) > left + 15 * 60:  # stage58x / xlock_a0 refuse a step past 02:20Z anyway
            print(f"held {d['id']}: budget {budget58(d)} s does not fit before 02:20Z ({left // 60} min to 02:05Z)")''',
    '''        if budget58(d) > left + 15 * 60:  # stage58x / xlock_a0 refuse a step past 02:20Z anyway
            print(f"held {d['id']}: budget {budget58(d)} s does not fit before {PX['cap']} ({left // 60} min to {PX['close']})")''')
rep('''    exitv = {0: "ok", 4: "HANG", 10: "notrun"}.get(rc, "fail")
    if rc == 0 and any("ARM_INVALID" in h or "KEYSRC" in h for h in hits):
        exitv = "ok_with_invalid_arms"
    summ = {"id": d["id"], "owner": d["owner"], "pair": "pairA", "kind": d["kind"], "what": d.get("what"), "exit": exitv,''',
    '''    exitv = {0: "ok", 4: "HANG", 10: "notrun"}.get(rc, "fail")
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
    summ = {"id": d["id"], "owner": d["owner"], "pair": P, "kind": d["kind"], "what": d.get("what"), "exit": exitv,''')
rep('''    rep = (f"{d['id']} ({d['owner']}) pairA kind {d['kind']}: exit {exitv} rc {rc}, {summ['run_s']} s; results {rd}"
           + (f"; hold b11/s2_{ht}*" if ht else "") + (f"; FAULT {len(fault)} line(s)" if fault else ""))''',
    '''    rep = (f"{d['id']} ({d['owner']}) {P} kind {d['kind']}: exit {exitv} rc {rc}, {summ['run_s']} s; results {rd}"
           + (f"; hold b11/s2_{ht}*" if ht else "") + (f"; FAULT {len(fault)} line(s)" if fault else "")
           + (f"; {lane_note}" if lane_note else ""))''')
rep('''        print(f"PAUSED pairA: {why}", flush=True)''', '''        print(f"PAUSED {P}: {why}", flush=True)''')
rep('''    if a.pair == "pairA":
        for d in jobs:
            bad = validate58(d)''', '''    if a.pair in B58:
        for d in jobs:
            bad = validate58(d)''')
rep('''    if pair == "pairA":
        return next58(a, paused)''', '''    if pair in B58:
        return next58(a, paused)''')
rep('''    if d.get("pair") == "pairA":
        print(f"OK {d['id']} kind {d['kind']} budget {budget58(d)} s")''', '''    if d.get("pair") in B58:
        print(f"OK {d['id']} kind {d['kind']} budget {budget58(d)} s")''')
rep('''The runner is serial (flock queue/.pairA.lock), refuses while another b11 driver / xlock_a0 coordinator runs, and pauses
the pair (queue/PAUSED_pairA) on HANG or new GPU-fault text; a gate failure fails only that job.
''', '''The runner is serial (flock queue/.pairA.lock), refuses while another b11 driver / xlock_a0 coordinator runs, and pauses
the pair (queue/PAUSED_pairA) on HANG or new GPU-fault text; a gate failure fails only that job.

Pair pairB (HARN 12-24 23:xZ; node-b0 + node-b1 in the SAME b11 hold form as pairA; submit 02:30-14:05Z, hold cap 14:20Z; runner
q1112loop.sh, lock queue/.pairB.lock, PAUSED_pairB): push11.sh, q11cbm.sh, s2_cbmgate11.sh, s2_onecache11.sh, s2_hold11.sh ->
stage11x.sh (nodes node-b0:0-3 + node-b1:0-3, id tp8s_b11x_<HT>). 11/12 lane rule (GPU3 UALink drops; main: recover-and-retry, a
fault only on new fault lines): s2_hold11 waits for both nodes' soak11 lanes all-ones >= 120 s (else rc 11 = notrun, back to the
queue) and stops after the running step on a LANEDROP; a failed hold with a LANEDROP record and no fault line is requeued (spec
field lane_retries, <= 2). The pair "pod" (same nodes) is the older xlock.sh job form, unchanged.
''')
open(out, "w").write(s)
print("ok")
