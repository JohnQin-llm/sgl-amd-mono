"""xn1_s1.py: parsers for xn1/xnode_precheck.sh (read-only; reads files / stdin, writes only into the snapshot dir).
  fabric <fabric_t.txt> "<pair accels>" <n>          -> verdict lines (GOOD / BAD ...)
  klog <snap> <uptime_s> <prev_ts|""> "<flat doms>"  -> kernel log (stdin) summary; writes snap/klog_*.txt
  metric <metric.json> <n>                           -> GOOD/BAD + per-GPU power/temp/gfx
  lock <status.json> "<gpus>" <me>                   -> FREE / BUSY <who>
  diff <snap> <prev|"">                              -> counters summary + DIFFOK / DIFFBAD
"""
import collections
import json
import os
import re
import sys
import time


def fabric(path, need, nexp):
    txt = open(path, errors="replace").read()
    need = set(need.split())
    gpus = []
    for b in re.split(r"\n(?=GPU: \d+)", "\n" + txt):
        m = re.match(r"\s*GPU: (\d+)", b)
        if not m:
            continue
        st = re.search(r"ACCEL_STATE:\s*(\S+)", b)
        aid = re.search(r"ACCELERATOR_ID:\s*(\d+)", b)
        la = re.search(r"LOCAL_ACTIVE_ACCELERATORS:(.*?)(?:\n\s*[A-Z_]+:|\Z)", b, re.S)
        act = set(re.findall(r"\b(\d+)\b", la.group(1))) if la else set()
        gpus.append((m.group(1), aid.group(1) if aid else "?", st.group(1) if st else "?", act))
    bad = []
    for g, aid, st, act in gpus:
        if st.upper() != "ACTIVE":
            bad.append(f"gpu{g}(accel {aid}) state {st}")
        if not need <= act:
            bad.append(f"gpu{g}(accel {aid}) misses active {sorted(need - act, key=int)}")
    allact = sorted(set().union(*[a for *_, a in gpus]) if gpus else [], key=int)
    print(f"gpus={len(gpus)} accel_ids={','.join(a for _, a, _, _ in gpus)} active_list={','.join(allact)}")
    if len(gpus) != int(nexp):
        bad.append(f"{len(gpus)} GPUs in fabric -t, want {nexp}")
    print("BAD " + "; ".join(bad) if bad else "GOOD")


PAT = re.compile(r"IMPORT:|NPA-|XA import|LSDMA|SMU: No response|[Uu]ncorrect|MES(?!: (vmid_uq_mask|gfx_hqd_mask))|reset|Reset|ring .*timeout|page fault|integrity fail")
# TP8S 15:3xZ (node-a0/08 boot log): systemd unit names with "reset" are not GPU events
SYSNOISE = re.compile(r"systemd\[\d+\]: .*factory-reset|systemd-factory-reset")
# TP8S 15:4xZ (user "健康检查过于严格了" via main): lean policy gate = NEW kernel-log lines that are real GPU events only
GPUEV = re.compile(r"((amdgpu|kfd|\[drm\]).*(GPU reset|reset begin|reset succeeded|reset failed|recover|[Pp]age fault|VM fault|retry fault|protection fault|MES.{0,40}(timeout|fail|hang|error)|ring \S+ timeout|ring .{0,40}timeout|\bhang|SMU: No response))|[Uu]ncorrect")
NONRESET = re.compile(r"IMPORT:|NPA-|XA import|LSDMA|SMU: No response|[Uu]ncorrect|MES(?!: (vmid_uq_mask|gfx_hqd_mask))|ring .*timeout|page fault|integrity fail")
# TP8S A0 (node-a0/08, main 23:1xZ "健康门槛不用那么久"): FLAT = < A0_FLAT_MAX + 1 ACA lines a GPU domain in the last A0_FLAT_WIN_S;
# ACAOVER also when any one minute since PREV has >= A0_MIN_JUMP lines; pattern hits before A0_CUTOFF_EPOCH (S0 22:50Z:
# the 19:28Z app page fault on node-a1 0003, boot-time lines) are PRE (listed, not hits); new ones after it count.
A0_FLAT_WIN_S, A0_FLAT_MAX, A0_MIN_JUMP = 300.0, 9, 50
A0_CUTOFF_EPOCH = float(os.environ.get("A0_CUTOFF_EPOCH", "1798066200"))  # 2026-12-23T22:50:00Z
TS = re.compile(r"^\[ *(\d+\.\d+)\]")
BDF = re.compile(r"\b([0-9a-f]{4}):[0-9a-f]{2}:[0-9a-f]{2}\.\d\b")
ACA = re.compile(r"ACA|\[Hardware Error\]|Machine check|mce:|MCE|[Cc]orrected", re.I)
# TP8S 11/12 (main 03:1xZ 12-24): ONE corrected-ACA signature is log-only, counted as EVENTS (not lines): STATUS
# 0xd4604000003e0119 + SYND 0x02010018 + "Corrected error, no action required" (seen idle on node-b0 0004 / node-b1 0001).
# Its lines are dropped from every line count (FLAT / ACAOVER); each event is printed (CETOL). CESTOP (a miss at every
# tag) on >= CE_BURST_N events a domain within CE_BURST_S, or any GPU ACA cluster that is not exactly this signature.
CE_STATUS, CE_SYND = "0xd4604000003e0119", "0x0000000002010018"
CE_STATUS_OK = {"0xd4604000003e0119", "0x94604000003e0119"}  # main 12-24 04:3xZ ruling (a): bit 62 OVERFLOW clear = one logged CE, same class (UC=0)
CE_BURST_N, CE_BURST_S = 3, 300.0
# main 12-24 06:0xZ rule amendment: HARD STOP only on uncorrect text / a parsed STATUS with UC (bit 61) or PCC (bit 57)
# set / a parsed STATUS outside CE_STATUS_OK / a rate jump above the baseline (> CE_RATE_MAX events a domain in any 60 s;
# baseline: FK12 ~0.6/s under load, busiest idle minute on 11/12 today 72). An unparsed or partial record (ring start
# cut, interleaved CPU MCE text, no "Corrected" line, other SYND) with none of these is a WARN (CEWARN), not a stop.
CE_RATE_MAX = 120
UNC = re.compile(r"uncorrect", re.I)
EVL = re.compile(r"\b(000[0-9a-f]):01:00\.[01]: \{(\d+)\}\[Hardware Error\]:(?: ACA\[[^]]*\]\.(STATUS|SYND)=(0x[0-9a-f]+))?")


def ce_events(lines):
    """ACA-pattern lines <= 1 s apart form one cluster; a cluster with GPU ACA lines is an event (one per {seq})."""
    cl, cur, lt = [], None, None
    for i, l in enumerate(lines):
        m = TS.match(l)
        if not m or not ACA.search(l):
            continue
        ts = float(m.group(1))
        if cur is None or ts - lt > 1.0:
            cur = {"idx": [], "t0": ts, "dom": set(), "seq": set(), "STATUS": set(), "SYND": set(), "corr": False,
                   "unc": False, "seqts": {}, "bad": []}
            cl.append(cur)
        lt = ts
        cur["idx"].append(i)
        if "Corrected error, no action required" in l:
            cur["corr"] = True
        if UNC.search(l):
            cur["unc"] = True
        e = EVL.search(l)
        if e:
            cur["dom"].add(e.group(1))
            cur["seq"].add(e.group(2))
            cur["seqts"].setdefault(e.group(2), ts)
            if e.group(3):
                cur[e.group(3)].add(e.group(4))
    tol, ev = set(), []
    for c in cl:
        if not c["dom"]:
            continue  # CPU-only cluster: the line rules below as before
        bad = ["uncorrect text"] if c["unc"] else []
        for st in sorted(c["STATUS"]):
            v = int(st, 16)
            bad += [f"UC=1 in {st}"] * ((v >> 61) & 1) + [f"PCC=1 in {st}"] * ((v >> 57) & 1)
            if st not in CE_STATUS_OK:
                bad.append(f"STATUS {st} not in the log-only set")
        c["bad"] = bad
        full = len(c["dom"]) == 1 and c["corr"] and c["STATUS"] and c["STATUS"] <= CE_STATUS_OK and c["SYND"] == {CE_SYND}
        ok = False if bad else (True if full else "warn")
        if ok:
            tol.update(c["idx"])
        ev.append((c["t0"], ",".join(sorted(c["dom"])), sorted(c["seq"]), ok, c))
    return tol, ev


def klog(snap, up, prevts, flat, prevdir=""):
    up = float(up)
    flat = flat.split()
    lines = sys.stdin.read().splitlines()
    first_amdgpu = None
    for l in lines:
        m = TS.match(l)
        if m and "amdgpu" in l:
            first_amdgpu = float(m.group(1))
            break
    hits, boot, new = [], [], []
    aca30 = collections.Counter()
    buckets = collections.defaultdict(lambda: [0] * 6)
    aca_new = collections.Counter()
    kinds = collections.Counter()
    pts = float(prevts) if prevts else None
    cut_ts = A0_CUTOFF_EPOCH - (time.time() - up)  # the S0 cutoff in this boot's dmesg seconds
    win = collections.Counter()  # A0: ACA lines a key in the last A0_FLAT_WIN_S
    permin = collections.defaultdict(collections.Counter)  # A0: ACA lines a key a minute since PREV
    last = 0.0
    storm = {}  # "CPUn BANKm" -> (state, age_s): CMCI storm mode polls the bank at 1 Hz, so a storm caps at 60 ev/min
    tol, cev = ce_events(lines)
    for li, l in enumerate(lines):
        m = TS.match(l)
        ts = float(m.group(1)) if m else -1.0
        last = max(last, ts)
        age = up - ts if ts >= 0 else -1
        sm = re.search(r"(CPU\d+ BANK\d+) CMCI storm (detected|subsided)", l)
        if sm:
            storm[sm.group(1)] = (sm.group(2), age)
        if PAT.search(l) and not SYSNOISE.search(l):
            only_reset = not NONRESET.search(l)
            if (only_reset and first_amdgpu is not None and 0 <= ts < first_amdgpu) or 0 <= ts < cut_ts:
                boot.append(l)  # boot-time reset lines, and (A0) every pattern line before the S0 cutoff: listed, not hits
            else:
                hits.append((age, l))
            if pts is not None and ts > pts:
                new.append(l)
        if ACA.search(l) and li not in tol:
            b = BDF.search(l)
            key = ("gpu-dom" + b.group(1)) if (b and re.search(r"\b000[0-9a-f]:01:00\.[01]\b", l)) else "cpu/other"
            if 0 <= age <= 1800:
                aca30[key] += 1
                buckets[key][min(5, int(age // 300))] += 1
                kinds[re.sub(r"\d+", "#", l[l.find("]") + 1:][:100])] += 1
            if 0 <= age <= A0_FLAT_WIN_S:
                win[key] += 1
            if pts is not None and ts > pts:
                aca_new[key] += 1
                permin[key][int(ts // 60)] += 1
    with open(os.path.join(snap, "klog_mark"), "w") as f:
        f.write(f"{last} {up}\n")
    with open(os.path.join(snap, "klog_ualink.txt"), "w") as f:
        f.write("\n".join([l for l in lines if re.search(r"ualink|vpod", l, re.I)][-40:]) + "\n")
    with open(os.path.join(snap, "klog_summary.txt"), "w") as f:
        # bounded (file stays well under 1 MB): counts are exact, only the first/last lines are kept
        f.write(f"uptime_s {up:.0f} amdgpu_first_ts {first_amdgpu} lines {len(lines)} last_ts {last} "
                f"hits {len(hits)} bootreset {len(boot)} new {len(new)}\n")
        for a, l in (hits[:100] + hits[-200:] if len(hits) > 300 else hits):
            f.write(f"HIT age_s={a:.0f} {l[:400]}\n")
        for l in boot[:100]:
            f.write(f"BOOTRESET {l[:400]}\n")
        for l in (new[:200] + new[-200:] if len(new) > 400 else new):
            f.write(f"NEW {l[:400]}\n")
        for k in sorted(aca30):
            f.write(f"ACA30 {k} total={aca30[k]} by5min(newest..oldest)={buckets[k]}\n")
        for k, c in kinds.most_common(10):
            f.write(f"ACAKIND {c} {k}\n")
        for k in sorted(aca_new):
            f.write(f"ACANEW {k} {aca_new[k]}\n")
        for k in sorted(storm):
            f.write(f"STORM {k} last={storm[k][0]} age_s={storm[k][1]:.0f}\n")
        # the last 30 min of ACA/MCE lines themselves (bounded), for the report
        recent = [l for l in lines if ACA.search(l) and TS.match(l) and up - float(TS.match(l).group(1)) <= 1800]
        for l in recent[-60:]:
            f.write(f"ACALINE {l}\n")
    print(f"KLOG lines={len(lines)} hits={len(hits)} bootreset={len(boot)} new_since_prev={len(new) if pts is not None else 'n/a'}")
    for a, l in hits[-12:]:
        print(f"   hit age {a / 60:.0f} min: {l[:220]}")
    for l in new[-12:]:
        print(f"   NEW: {l[:220]}")
    if pts is not None:
        ng = [l for l in lines if TS.match(l) and float(TS.match(l).group(1)) > pts and GPUEV.search(l) and not SYSNOISE.search(l)]
        print(f"NEWGPU {len(ng)}")
        for l in ng[-6:]:
            print(f"   NEWGPU: {l[:220]}")
    print("ACA30 " + (" ".join(f"{k}={aca30[k]}{buckets[k]}" for k in sorted(aca30)) or "none"))
    print("STORM " + (" ".join(f"{k}:{v[0]}@{v[1] / 60:.0f}min_ago" for k, v in sorted(storm.items())) or "none")
          + ("  (ONGOING: " + ",".join(k for k, v in storm.items() if v[0] == "detected") + ")"
             if any(v[0] == "detected" for v in storm.values()) else ""))
    if pts is not None:
        print("ACANEW " + (" ".join(f"{k}={aca_new[k]}" for k in sorted(aca_new)) or "none"))
        # ACA above baseline (stage rule): baseline rate = the PREV snapshot's 30-min count per key
        base, pup = {}, None
        try:
            for l in open(os.path.join(prevdir, "klog_summary.txt")):
                if l.startswith("ACA30 "):
                    p = l.split()
                    base[p[1]] = int(p[2].split("=")[1])
                if l.startswith("uptime_s "):
                    pup = float(l.split()[1])
        except Exception:  # noqa: BLE001
            pass
        el = max(1.0, up - pup) if pup else 1800.0
        over = []
        for k, c in sorted(aca_new.items()):
            exp = base.get(k, 0) / 1800.0 * el
            lim = 0 if base.get(k, 0) == 0 else 2 * exp + 2
            lim = max(lim, (A0_FLAT_MAX + 1) * el / A0_FLAT_WIN_S)  # A0: the 5-min rate rule (< 10 a 5 min), not 0
            jump = max(permin[k].values()) if permin[k] else 0
            if c > lim or jump >= A0_MIN_JUMP:
                over.append(f"{k} new={c} in {el / 60:.1f} min (limit {lim:.1f}), busiest minute {jump} (stop at >= {A0_MIN_JUMP})")
        print(("ACAOVER " + "; ".join(over)) if over else f"ACAOK new ACA/MCE within baseline over {el / 60:.1f} min")
    now = time.time()
    utc = lambda t: time.strftime("%H:%M:%SZ", time.gmtime(now - (up - t)))  # noqa: E731
    stop, per, tolp, burst, warns = [], collections.defaultdict(list), collections.defaultdict(list), [], []
    for t0, dom, seqs, ok, c in cev:
        if t0 < cut_ts:
            continue
        isnew = pts is not None and t0 > pts
        if ok == "warn":
            per[dom] += sorted(c["seqts"].values()) or [t0]
            warns.append(f"CEWARN dom={dom} seq={','.join(seqs)} at={utc(t0)} STATUS={','.join(sorted(c['STATUS'])) or '?'} "
                         f"SYND={','.join(sorted(c['SYND'])) or '?'} corrected_text={c['corr']} (unparsed/partial record, "
                         f"no uncorrect text, STATUS ok or not visible: warn, not a stop)")
            continue
        if ok:
            per[dom] += sorted(c["seqts"].values()) or [t0]
            if up - t0 <= 1800 or isnew:
                tolp[dom].append(f"CETOL dom={dom} seq={','.join(seqs)} at={utc(t0)} age_s={up - t0:.0f}{' NEW' if isnew else ''} (log-only signature)")
        else:
            stop.append(f"dom={dom} seq={','.join(seqs)} at={utc(t0)} STATUS={','.join(sorted(c['STATUS'])) or '?'} "
                        f"SYND={','.join(sorted(c['SYND'])) or '?'} corrected_text={c['corr']} ({'; '.join(c['bad'])})")
    if len(warns) > 5:
        print(f"CEWARN ... {len(warns) - 5} earlier warn records not printed")
    for w in warns[-5:]:
        print(w)
    for dom, tl in sorted(per.items()):  # rate rule: the busiest 60 s window a domain (distinct seq, first-line time)
        tl.sort()
        j0, mx, mend = 0, 0, None
        for j in range(len(tl)):
            while tl[j] - tl[j0] > 60.0:
                j0 += 1
            if j - j0 + 1 > mx:
                mx, mend = j - j0 + 1, tl[j]
        print(f"CERATE dom={dom} busiest 60 s: {mx} events (ending {utc(mend) if mend else '-'}; stop at > {CE_RATE_MAX})")
        if mx > CE_RATE_MAX:
            stop.append(f"dom={dom} rate {mx} events in 60 s ending {utc(mend)} (> {CE_RATE_MAX}: jump above the baseline)")
    for dom, pl in sorted(tolp.items()):  # TP8S 12-24 03:5xZ: bursts print ~1 event/s; keep the last 3 a domain
        if len(pl) > 3:
            print(f"CETOL dom={dom} ... {len(pl) - 3} earlier log-only events not printed")
        for p in pl[-3:]:
            print(p)
    for dom, tl in sorted(per.items()):
        tl.sort()
        for j in range(CE_BURST_N - 1, len(tl)):
            if tl[j] - tl[j - CE_BURST_N + 1] <= CE_BURST_S:
                burst.append(f"dom={dom} burst: {CE_BURST_N} events within {tl[j] - tl[j - CE_BURST_N + 1]:.0f} s ending {utc(tl[j])}"
                             f", last event {utc(tl[-1])} ({up - tl[-1]:.0f} s ago), {len(tl)} events since cutoff")
                break
    # main 12-24 03:5xZ (user "must run"): a burst of the exact log-only signature only pauses (the local driver waits);
    # it is info here (CEBURST), not a miss. CESTOP = any GPU ACA cluster that is not exactly the signature.
    for b in burst:
        print("CEBURST " + b + " (log-only signature: info, not a stop)")
    ue = [x for x in stop if re.search(r"UC=1|PCC=1|ncorrect", x)]
    print("CEUE " + ("; ".join(ue) if ue else "none"))
    print(("CESTOP " + "; ".join(stop)) if stop else
          "CEOK log-only CE events since cutoff: " + (" ".join(f"{d}={len(v)}" for d, v in sorted(per.items())) or "none")
          + (f" (burst on {len(burst)} domain(s): pause rule is local)" if burst else ""))
    for d in flat:
        k = "gpu-dom" + d
        n = aca30.get(k, 0)
        w = win.get(k, 0)
        print(f"FLAT {d} {'FLAT' if w <= A0_FLAT_MAX else 'NOT_FLAT'} last{A0_FLAT_WIN_S:.0f}s={w} (A0 rule < {A0_FLAT_MAX + 1}) "
              f"last30min={n} by5min={buckets[k] if k in buckets else [0] * 6}")


def _num(x):
    if isinstance(x, dict):
        x = x.get("value", x.get("current"))
    try:
        return float(str(x).split()[0])
    except Exception:
        return None


def _find(d, keypat):
    """first numeric value under a key matching keypat (recursive)"""
    if isinstance(d, dict):
        for k, v in d.items():
            if re.search(keypat, k, re.I) and _num(v) is not None:
                return _num(v)
        for v in d.values():
            r = _find(v, keypat)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find(v, keypat)
            if r is not None:
                return r
    return None


def metric(path, n):
    try:
        d = json.load(open(path))
        d = d.get("gpu_data", d) if isinstance(d, dict) else d
    except Exception as e:  # noqa: BLE001
        print(f"BAD unparsable metric json ({e})")
        return
    out, bad = [], []
    for g in d:
        i = g.get("gpu")
        pw = _find(g.get("power", {}), r"socket_power|power")
        tm = _find(g.get("temperature", {}), r"hotspot|edge|junction|temp")
        ua = _find(g.get("usage", {}), r"gfx_activity")
        mu = _find(g.get("mem_usage", {}), r"used_vram")
        out.append(f"gpu{i}:P={pw}W,T={tm}C,gfx={ua}%,vram_used={mu}")
        if pw is None or tm is None:
            bad.append(f"gpu{i} no power/temperature (SMU?)")
    if len(d) != int(n):
        bad.append(f"{len(d)} GPUs answered, want {n}")
    print(("BAD " + "; ".join(bad) + " | " if bad else "GOOD ") + " ".join(out))


def lock(path, gpus, me):
    want = {int(x) for x in gpus.split()}
    try:
        d = json.load(open(path))
    except Exception:  # noqa: BLE001
        print("BUSY status unreadable")
        return
    who = []
    for g in d.get("gpus", []):
        if g.get("gpu") not in want:
            continue
        h = g.get("holder")
        if h:
            who.append(f"gpu{g['gpu']} held by {h.get('user')} ({str(h.get('note', ''))[:60]})")
        for t in (g.get("waiting") or []) + (g.get("backlog") or []):
            if t:
                who.append(f"gpu{g['gpu']} waiter {t.get('user')}")
    for t in (d.get("any_gpu") or {}).get("waiting", []) + (d.get("any_gpu") or {}).get("backlog", []):
        if t:
            who.append(f"any-gpu waiter {t.get('user')}")
    mine = [w for w in who if f" {me} " in w + " " or w.endswith(me)]
    print(("FREE" if not who else "BUSY " + "; ".join(sorted(set(who))[:8])) + (f" (ours: {len(mine)})" if mine else ""))


FABRIC_FILES = {"smi_fabric_t.txt", "smi_fabric_tel.txt", "smi_xgmi.txt", "smi_xgmi_m.txt", "ualink_sysfs.txt"}
ERR = re.compile(r"err|fail|crc|replay|nak|drop|lost|uncorr|corr|retr|timeout|poison|fatal|degrad|down|flap|deskew|reset", re.I)
STATE = re.compile(r"state|status|link_up|up_down|active|width|speed|lanes|bitmap", re.I)


def _parse(d):
    kv = {}
    for fn in sorted(os.listdir(d)):
        if not ((fn.startswith("smi_") and fn.endswith(".txt")) or fn == "ualink_sysfs.txt"):
            continue
        gpu, path = "-", []
        for line in open(os.path.join(d, fn), errors="replace"):
            if fn == "ualink_sysfs.txt":
                if " = " in line:
                    k, v = line.rstrip("\n").split(" = ", 1)
                    kv[(fn, k)] = v.strip()
                continue
            m = re.match(r"^(\s*)([A-Za-z0-9_ ./()-]+?):\s*(.*)$", line.rstrip("\n"))
            if not m:
                continue
            ind, k, v = len(m.group(1)), m.group(2).strip(), m.group(3).strip()
            if k == "GPU" and ind == 0:
                gpu, path = v, []
                continue
            path = [p for p in path if p[0] < ind] + [(ind, k)]
            if v:
                kv[(fn, gpu + ":" + "/".join(p[1] for p in path))] = v
    return kv


def diff(snap, prev):
    cur = _parse(snap)
    print(f"counters={len(cur)} errorlike_keys={sum(1 for (_, k) in cur if ERR.search(k))}")
    if not prev or not os.path.isdir(prev):
        return
    old = _parse(prev)
    bad, info = [], []
    for key, v in cur.items():
        if key not in old or old[key] == v:
            continue
        o = old[key]
        fn, k = key
        try:
            fo, fv = float(o.split()[0]), float(v.split()[0])
        except Exception:  # noqa: BLE001
            fo = fv = None
        tgt = bad if fn in FABRIC_FILES else info
        if ERR.search(k) and fo is not None and fv > fo:
            tgt.append(f"ROSE {fn}:{k} {o} -> {v}")
        elif fo is None and (STATE.search(k) or ERR.search(k)):
            tgt.append(f"CHANGED {fn}:{k} '{o}' -> '{v}'")
    for k in [k for k in old if k not in cur and STATE.search(k[1]) and k[0] in FABRIC_FILES][:5]:
        bad.append(f"MISSING {k[0]}:{k[1]}")
    with open(os.path.join(snap, "fabric_diff.txt"), "w") as f:
        f.write("\n".join(bad + ["INFO " + x for x in info]) + "\n")
    print(("DIFFBAD " + " | ".join(bad[:8])) if bad else "DIFFOK no fabric/link error counter rose, no link/state change")
    if info:
        print("DIFFINFO (non-fabric, vs the ACA baseline) " + " | ".join(info[:6]))


NOISE_CONT = re.compile(r"^\S+\s+[|,\]]|Syndrome:|\bCECC\b|mem-tx:|\btx: GEN")
NOISE_AUDIT = re.compile(r"audit: type=|apparmor=|kauditd_printk_skb")


def dmesgw(base, main_cap_mb="6", raw_cap_mb="3"):
    """Capped writer for the `sudo -n dmesg -w` follower (stdin). Nothing is ever truncated or deleted:
      <base>.log : every other line in full; ACA/MCE lines (per GPU domain / cpu), their continuation fragments and
                   apparmor audit spam only as the first 2 lines per (minute, source) plus a per-minute count line; capped at main_cap MB, after which only incident-pattern (PAT) lines are kept
                   (hard cap main_cap + 2 MB).
      <base>.raw : every line verbatim until raw_cap MB, then stops (the first minutes around the start).
    Both files are line-buffered and fsynced every 2 s by a thread, at once on incident lines, and at EOF."""
    import time
    mcap, rcap = float(main_cap_mb) * 2**20, float(raw_cap_mb) * 2**20
    hard = mcap + 2 * 2**20
    import threading
    fm, fr = open(base + ".log", "a", buffering=1), open(base + ".raw", "a", buffering=1)  # line-buffered
    mb = rb = 0
    mnote = rnote = False
    minute, cnt, sampled = None, collections.Counter(), collections.Counter()

    def wm(s, pat=False):
        nonlocal mb, mnote
        if mb < mcap or (pat and mb < hard):
            fm.write(s)
            mb += len(s)
        elif not mnote:
            fm.write("[dmesgw] main log capped; keeping incident-pattern lines only\n")
            mnote = True

    def flush_minute():
        if minute is not None and cnt:
            wm(f"[dmesgw aca] {minute}Z " + " ".join(f"{k}={v}" for k, v in sorted(cnt.items())) + "\n")

    def sync():
        for f in (fm, fr):
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

    def syncer():  # every line reaches the OS at once (line buffering); this pushes it to disk every 2 s
        while True:
            time.sleep(2)
            sync()
    threading.Thread(target=syncer, daemon=True).start()

    for l in sys.stdin:
        now = time.gmtime()
        mn = time.strftime("%m-%d %H:%M", now)
        if mn != minute:
            flush_minute()
            minute, cnt, sampled = mn, collections.Counter(), collections.Counter()
        if rb < rcap:
            fr.write(l)
            rb += len(l)
        elif not rnote:
            fr.write("[dmesgw] raw capped\n")
            rnote = True
        pat = bool(PAT.search(l))
        key = None
        if not pat:
            if ACA.search(l):
                b = BDF.search(l)
                key = ("gpu-dom" + b.group(1)) if (b and re.search(r"\b000[0-9a-f]:01:00\.[01]\b", l)) else "cpu/other"
            elif NOISE_CONT.search(l):
                key = "aca-cont"   # continuation fragments of multi-line MCE/ACA decodes
            elif NOISE_AUDIT.search(l):
                key = "audit"      # apparmor DENIED audit spam (foreign containers), ~100/min on 12-23
        if key is not None:
            cnt[key] += 1
            sampled[key] += 1
            if sampled[key] <= 2:
                wm(l)
        else:
            wm(l, pat)
        if pat:
            sync()
    flush_minute()
    fm.write(f"[dmesgw] input ended {time.strftime('%FT%TZ', time.gmtime())} main_bytes={mb} raw_bytes={rb}\n")
    sync()


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"fabric": fabric, "klog": klog, "metric": metric, "lock": lock, "diff": diff, "dmesgw": dmesgw}[cmd](*args)
