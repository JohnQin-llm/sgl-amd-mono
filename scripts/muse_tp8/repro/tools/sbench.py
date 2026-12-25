"""sbench.py: TP8K2 short serving arm readout (Q4, TP8K2 07:50Z), node 0 of a TEP8 hold, c=1 only. Phase sbench of
tep8_s5_session.sh v8; stdlib only (urllib), every output line starts with "SBENCH ".
1. bench : one random-id prompt of --isl tokens (default = AgentX BP median input length 120720), OSL --osl (4096,
           ignore_eos, --sampling: greedy = temperature 0 | agentx = temperature 1.0, top_k 64, top_p 1.0 (AgentX's
           effective params: generation_config 3e87f6cd via sampling_defaults='model') | default = no sampling keys (the
           server default applies)), streamed via /generate, sent back to back for --dur s (no request starts after the
           deadline; the last one runs to its end). Requests 2.. resend the same ids -> prefix-cached after the first.
           Client per request: TTFT (first streamed chunk), ITL = (last chunk - first chunk) / (completion_tokens - 1),
           cached_tokens, and when the server returns spec_verify_ct: client ms/cycle + accept.
2. prefill: --pf-n fresh random-id prompts of --pf-isl (32768) tokens (own seed: no shared prefix), --pf-osl (8) tokens,
           streamed: TTFT + total.
3. readout: the server-log bytes written during the bench window: TP0 'Decode batch' lines at #running-req 1, ms/cycle =
           1000 * accept len / gen throughput (token/s), median + p90 in the context bucket [--blo, --bhi) of '#full token' /
           '#token'; 'all' and 'steady' (= without the first Decode line after a Prefill line: its window holds a prefill).
           STEPTIME: /get_server_info step_time_dict before and after the bench; the entries added in between (s per decode
           forward, averaged over the log interval) -> median / p90 ms.
Admin key: only when the server has one (session: prof also in PHASES); read from --admin-key-file, sent as Bearer on
/get_server_info only (2081 may rate it admin_optional), never printed. rc 0 ok | 2 no complete bench request | 3 readout
incomplete (no bucket line or no STEPTIME): the session fails the step only on rc 2."""
import argparse
import json
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--url", required=True)
p.add_argument("--log", required=True, help="node 0's server log (TP0 'Decode batch' lines)")
p.add_argument("--isl", type=int, default=120720)
p.add_argument("--osl", type=int, default=4096)
p.add_argument("--dur", type=float, default=120)
p.add_argument("--max-req", type=int, default=200)
p.add_argument("--pf-isl", type=int, default=32768)
p.add_argument("--pf-osl", type=int, default=8)
p.add_argument("--pf-n", type=int, default=1)
p.add_argument("--blo", type=int, default=115000)
p.add_argument("--bhi", type=int, default=135000)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--req-timeout", type=float, default=600)
p.add_argument("--settle", type=float, default=2.0, help="s to wait for the last log lines before the readout")
p.add_argument("--admin-key-file", default=None)
p.add_argument("--tag", default="")
p.add_argument("--label", default="", help="arm label printed in the cfg / cycle lines")
p.add_argument("--json-out", default=None)
p.add_argument("--sampling", choices=("greedy", "agentx", "default"), default="greedy",
               help="decode + prefill requests: greedy (T 0) | agentx (T 1.0, top_k 64, top_p 1.0) | default (server default)")
a = p.parse_args()
HDR = {}
if a.admin_key_file:
    k = open(a.admin_key_file).read().strip()
    if k:
        HDR = {"Authorization": "Bearer " + k}
    del k


def out(s):
    print("SBENCH " + s, flush=True)


def pct(xs, q):
    """linear interpolation (numpy's default) on sorted xs"""
    if not xs:
        return None
    s = sorted(xs)
    i = (len(s) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def f(x, d=3):
    return "na" if x is None else f"{x:.{d}f}"


def stats(xs, d=3):
    return f"n={len(xs)} med={f(statistics.median(xs) if xs else None, d)} p90={f(pct(xs, 0.9), d)}"


SAMP = {"greedy": {"temperature": 0}, "agentx": {"temperature": 1.0, "top_k": 64, "top_p": 1.0}, "default": {}}[a.sampling]


def gen_stream(ids, n):
    body = {"input_ids": ids, "sampling_params": dict(max_new_tokens=n, ignore_eos=True, **SAMP), "stream": True}
    req = urllib.request.Request(a.url + "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    meta, chunks = {}, 0
    with urllib.request.urlopen(req, timeout=a.req_timeout) as r:
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            if line == b"data: [DONE]":
                break
            now = time.time()
            d = json.loads(line[5:])
            chunks += 1
            first = first or now
            last = now
            meta = d.get("meta_info") or meta
    ct = meta.get("completion_tokens")
    vc = meta.get("spec_verify_ct")
    dec = (last - first) if first and last else None
    return {"ttft_s": (first - t0) if first else None, "total_s": time.time() - t0, "dec_s": dec, "chunks": chunks,
            "completion_tokens": ct, "prompt_tokens": meta.get("prompt_tokens"), "cached_tokens": meta.get("cached_tokens"),
            "spec_verify_ct": vc, "itl_ms": (dec * 1e3 / (ct - 1)) if dec and ct and ct > 1 else None,
            "cyc_ms": (dec * 1e3 / vc) if dec and vc else None, "accept": (ct / vc) if ct and vc else None}


def server_info():
    try:
        r = urllib.request.urlopen(urllib.request.Request(a.url + "/get_server_info", headers=HDR), timeout=30)
        return json.loads(r.read()), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        return None, type(e).__name__


def find_st(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "step_time_dict":
                return v
            r = find_st(v)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = find_st(v)
            if r is not None:
                return r
    return None


def logsize():
    try:
        with open(a.log, "rb") as fh:
            fh.seek(0, 2)
            return fh.tell()
    except OSError:
        return 0


def logslice(b0, b1):
    with open(a.log, "rb") as fh:
        fh.seek(b0)
        return fh.read(max(0, b1 - b0)).decode(errors="replace").splitlines()


DEC = re.compile(r"Decode batch.*?#running-req: (\d+), .*?#(?:full )?token: (\d+),.*?accept len: ([0-9.]+).*?"
                 r"gen throughput \(token/s\): ([0-9.]+)")
TPR = re.compile(r"^\[[^\]]*? TP(\d+)[ \]]")
COMPILE = "to compile after serving started"

out(f"cfg tag={a.tag} label=[{a.label}] isl={a.isl} osl={a.osl} dur_s={a.dur:g} bucket=[{a.blo},{a.bhi}) pf_isl={a.pf_isl} pf_osl={a.pf_osl} "
    f"pf_n={a.pf_n} seed={a.seed} admin_header={'yes' if HDR else 'no'} sampling={a.sampling} {json.dumps(SAMP, sort_keys=True)}")
res = {"cfg": vars(a).copy(), "req": [], "pf": []}
res["cfg"].pop("admin_key_file", None)
rng = random.Random(a.seed)
ids = [rng.randrange(1000, 100000) for _ in range(a.isl)]
si0, e0 = server_info()
st0 = find_st(si0) if si0 else None
b0 = logsize()
t_bench = time.time()
deadline = t_bench + a.dur
errs = 0
while time.time() < deadline and len(res["req"]) < a.max_req and errs < 2:
    try:
        r = gen_stream(ids, a.osl)
    except Exception as e:  # noqa: BLE001
        errs += 1
        out(f"req {len(res['req']) + 1} error {type(e).__name__}: {str(e)[:160]}")
        continue
    errs = 0
    res["req"].append(r)
    i = len(res["req"])
    out(f"req {i} ttft_s={f(r['ttft_s'])} dec_s={f(r['dec_s'])} ctoks={r['completion_tokens']} cached={r['cached_tokens']} "
        f"verify_ct={r['spec_verify_ct']} itl_ms={f(r['itl_ms'])} cyc_ms_client={f(r['cyc_ms'])} accept={f(r['accept'], 2)}")
t_bench_end = time.time()
time.sleep(a.settle)
b1 = logsize()
si1, e1 = server_info()
st1 = find_st(si1) if si1 else None
for j in range(a.pf_n):
    prng = random.Random(a.seed * 1000 + 7 + j)
    pids = [prng.randrange(1000, 100000) for _ in range(a.pf_isl)]
    try:
        r = gen_stream(pids, a.pf_osl)
        res["pf"].append(r)
        out(f"prefill {j + 1} fresh isl={a.pf_isl} ttft_s={f(r['ttft_s'])} total_s={f(r['total_s'])} cached={r['cached_tokens']} "
            f"prompt_tokens={r['prompt_tokens']} ctoks={r['completion_tokens']}")
    except Exception as e:  # noqa: BLE001
        out(f"prefill {j + 1} error {type(e).__name__}: {str(e)[:160]}")
time.sleep(a.settle)
b2 = logsize()

# client summary
R = res["req"]
ok = [r for r in R if r["completion_tokens"]]
itl = [r["itl_ms"] for r in ok if r["itl_ms"]]
cyc = [r["cyc_ms"] for r in ok if r["cyc_ms"]]
acc = [r["accept"] for r in ok if r["accept"]]
ttc = [r["ttft_s"] for r in ok[1:] if r["ttft_s"] is not None]
p90itl = pct(itl, 0.9)
out(f"client [M] n_req={len(ok)} window_s={t_bench_end - t_bench:.1f} ttft_first_s={f(ok[0]['ttft_s'] if ok else None)} "
    f"(first request: cold {a.isl}-token prefill, cached={ok[0]['cached_tokens'] if ok else 'na'}) ttft_cached_s {stats(ttc)} | "
    f"itl_ms {stats(itl)} tok/s/user@p90itl={f(1e3 / p90itl if p90itl else None, 1)} | cyc_ms_client {stats(cyc)} "
    f"accept_client mean={f(statistics.mean(acc) if acc else None, 3)}")
_tw = t_bench_end - t_bench
_tt = sum(r["completion_tokens"] for r in ok)
out(f"thru [M] c=1 output_tokens={_tt} window_s={_tw:.1f} tok/s={f(_tt / _tw if _tw > 0 else None, 1)} "
    f"tok/s/chip(8 GPUs)={f(_tt / _tw / 8 if _tw > 0 else None, 2)} (window includes the first request's cold prefill)")

def readout():
    global cy_all, cy_st, inb, sts
    # server-log readout (bench window)
    L = logslice(b0, b1)
    tps = {m[1] for m in (TPR.match(x) for x in L if "Decode batch" in x) if m}
    only = "0" if "0" in tps else None
    rows, after_pf, other_bs, nlines = [], False, 0, 0
    for x in L:
        m = TPR.match(x)
        if only is not None and (not m or m[1] != only):
            continue
        if "Prefill batch" in x:
            after_pf = True
            continue
        d = DEC.search(x)
        if not d:
            continue
        nlines += 1
        if d[1] != "1":
            other_bs += 1
            continue
        tok, al, gt = int(d[2]), float(d[3]), float(d[4])
        if gt > 0:
            rows.append((tok, al, 1e3 * al / gt, after_pf))
        after_pf = False
    inb = [r for r in rows if a.blo <= r[0] < a.bhi]
    cy_all = [r[2] for r in inb]
    cy_st = [r[2] for r in inb if not r[3]]
    al_in = [r[1] for r in inb]
    dsum = sum(r["dec_s"] for r in res["req"] if r["dec_s"])
    hm = lambda t: time.strftime("%H:%M:%S", time.gmtime(t))
    out(f"cycle [M] [{a.label}] window {hm(t_bench)}-{hm(t_bench_end)}Z wall_s={t_bench_end - t_bench:.1f} decode_s={dsum:.1f} "
        f"lines_in_bucket n={len(inb)} | server log TP{only if only is not None else '*'} bucket [{a.blo},{a.bhi}): all {stats(cy_all)} ms | steady "
        f"{stats(cy_st)} ms | accept mean={f(statistics.mean(al_in) if al_in else None, 3)} | decode lines {nlines} "
        f"(bs1 {len(rows)}, in bucket {len(inb)}, below {sum(r[0] < a.blo for r in rows)}, above {sum(r[0] >= a.bhi for r in rows)}, bs>1 {other_bs})")
    # STEPTIME
    sts = None
    if isinstance(st1, dict):
        new = []
        for k, v in st1.items():
            v1 = [float(x) for x in (v if isinstance(v, list) else [v]) if isinstance(x, (int, float))]
            v0 = (st0 or {}).get(k, []) if isinstance(st0, dict) else []
            n0 = len(v0) if isinstance(v0, list) else 0
            new += [(k, x) for x in v1[n0:]] if len(v1) > n0 else []
        ms = [x * 1e3 for k, x in new if str(k) == "1"]
        sts = ms
        out(f"steptime [M] bs1 entries added in the bench window: {stats(ms)} ms (s per decode forward over the log interval; "
            f"keys {sorted(str(k) for k in st1)}; before {sum(len(v) for v in (st0 or {}).values() if isinstance(v, list)) if isinstance(st0, dict) else 'na'})")
    else:
        out(f"steptime none (before: {e0 or ('ok' if st0 is not None else 'no step_time_dict')}, after: {e1 or 'no step_time_dict'})")
    # window flags
    Lp = logslice(b1, b2)
    # TP8K2 08:07Z: the expert re-placement lines (time, layers) so a decode delta vs control can be attributed
    pl = [x for x in logslice(0, b2) if "Muse expert placement (" in x and (only is None or (TPR.match(x) and TPR.match(x)[1] == only))]
    out(f"placement lines={len(pl)} (TP{only if only is not None else '*'}; 0 expected with SP off)")
    for x in pl[:4]:
        out("placement | " + x.strip()[:300])
    pf_lines = [x for x in Lp if "Prefill batch" in x and (only is None or (TPR.match(x) and TPR.match(x)[1] == only))]
    out(f"flags compiles_in_bench={sum(COMPILE in x for x in L)} compiles_in_prefill={sum(COMPILE in x for x in Lp)} "
        f"prefill_lines_in_pf_window={len(pf_lines)} log_bytes bench={b1 - b0} pf={b2 - b1}")


cy_all, cy_st, inb, sts = [], [], [], None
try:
    readout()
except Exception as e:  # noqa: BLE001
    out(f"readout error {type(e).__name__}: {str(e)[:200]}")
    inb, sts = [], None
res.update(cycle_all=cy_all, cycle_steady=cy_st, steptime_ms=sts, window=[t_bench, t_bench_end])
if a.json_out:
    with open(a.json_out, "w") as fh:
        json.dump(res, fh)
rc = 0 if ok else 2
if rc == 0 and (not inb or sts is None):
    rc = 3
out(f"rc={rc} (0 ok | 2 no complete bench request | 3 readout incomplete)")
sys.exit(rc)
