"""C1 trace client, two bounded GPU-only captures (main 05:4xZ):
--mode decode : one long-context request (random token ids, --isl), streamed; /start_profile (num_steps = --steps) is posted
                0.5 s after the FIRST streamed output chunk, i.e. after the whole prefill -> the trace holds decode steps only.
--mode prefill: /start_profile (num_steps = --steps, e.g. 3) is posted right BEFORE a fresh random-id request of --isl tokens
                (e.g. 32K) -> the trace holds the first cold prefill chunks.
Both wait for --ranks per-rank trace files in --outdir (this node's ranks; the other node's ranks write the same path on their
own disk); past --cap-s after start_profile: /stop_profile and exit 5."""
import argparse
import glob
import os
import random
import threading
import time

import requests

p = argparse.ArgumentParser()
p.add_argument("--url", required=True)
p.add_argument("--mode", choices=["decode", "prefill"], default="decode")
p.add_argument("--isl", type=int, default=32768)
p.add_argument("--osl", type=int, default=1200)
p.add_argument("--steps", type=int, default=25)
p.add_argument("--outdir", required=True)
p.add_argument("--prefix", default="c1")
p.add_argument("--seed", type=int, default=7)
p.add_argument("--ranks", type=int, default=4)
p.add_argument("--key", default=None)
p.add_argument("--admin-key-file", default=None, help="file holding the server's --admin-api-key (sent as Authorization: Bearer; never printed)")
p.add_argument("--activities", default="GPU", help="comma list for /start_profile (CPU,GPU); bounded by --steps")
p.add_argument("--with-stack", action="store_true")
p.add_argument("--sampling", choices=("greedy", "agentx", "default"), default="greedy",
               help="TP8S E0 A1: greedy (T 0) | agentx (T 1.0, top_k 64, top_p 1.0 = AgentX's effective params) | default (server default)")
p.add_argument("--cap-s", type=float, default=0, help="wall-clock cap from start_profile: past it, /stop_profile, exit 5")
a = p.parse_args()
os.makedirs(a.outdir, exist_ok=True)
KEY = a.key
if a.admin_key_file:
    KEY = open(a.admin_key_file).read().strip() or KEY  # main 07:1xZ: /start_profile + /stop_profile are admin endpoints
HDR = {"Authorization": f"Bearer {KEY}"} if KEY else {}


SAMP = {"greedy": {"temperature": 0}, "agentx": {"temperature": 1.0, "top_k": 64, "top_p": 1.0}, "default": {}}[a.sampling]
print(f"sampling {a.sampling} {SAMP}", flush=True)


def gen(ids, n, stream=False):
    body = {"input_ids": ids, "sampling_params": dict(max_new_tokens=n, ignore_eos=True, **SAMP),
            "stream": stream}
    return requests.post(a.url + "/generate", json=body, stream=stream, timeout=900)


def start_profile():
    body = {"output_dir": a.outdir, "num_steps": a.steps, "activities": a.activities.split(","),
            "with_stack": a.with_stack, "record_shapes": False, "profile_prefix": a.prefix}
    threading.Thread(target=lambda: print("start_profile:", requests.post(a.url + "/start_profile", json=body, timeout=600,
                                                                          headers=HDR).text[:300], flush=True),
                     daemon=True).start()
    return time.time()


rng = random.Random(a.seed + (1 if a.mode == "prefill" else 0))
# warm-up at a short context
r = gen([rng.randrange(1000, 100000) for _ in range(1024)], 64)
print("warmup", r.status_code, flush=True)
ids = [rng.randrange(1000, 100000) for _ in range(a.isl)]
t_prof = None
t0 = time.time()
if a.mode == "prefill":
    t_prof = start_profile()
    time.sleep(1.0)  # the profile request reaches the scheduler before the prefill request
    t0 = time.time()
    resp = gen(ids, a.osl, stream=False)
    print(f"mode prefill: isl {a.isl} request done after {time.time() - t0:.2f} s, status {resp.status_code}", flush=True)
else:
    resp = gen(ids, a.osl, stream=True)
    first, n_chunks = None, 0
    for line in resp.iter_lines():
        if not line or not line.startswith(b"data:"):
            continue
        if line.strip() == b"data: [DONE]":
            break
        n_chunks += 1
        if first is None:
            first = time.time()
            print(f"mode decode: isl {a.isl} first chunk (prefill done) after {first - t0:.3f} s", flush=True)
        if t_prof is None and time.time() - first > 0.5:
            t_prof = start_profile()
    print(f"request done after {time.time() - t0:.2f} s, {n_chunks} chunks", flush=True)
done = False
for _ in range(240):
    f = glob.glob(os.path.join(a.outdir, "*.trace.json.gz"))
    if len(f) >= a.ranks:
        done = True
        break
    if a.cap_s and t_prof is not None and time.time() - t_prof > a.cap_s:
        break
    time.sleep(1)
if not done and a.cap_s:
    print(f"CAP: traces not closed {time.time() - (t_prof or t0):.0f} s after start_profile; /stop_profile", flush=True)
    try:
        print(requests.post(a.url + "/stop_profile", json={}, timeout=60, headers=HDR).text[:200], flush=True)
    except Exception as e:  # noqa: BLE001
        print("stop_profile failed", repr(e), flush=True)
    raise SystemExit(5)
time.sleep(3)
for f in sorted(glob.glob(os.path.join(a.outdir, "*"))):
    print(f, os.path.getsize(f), flush=True)
