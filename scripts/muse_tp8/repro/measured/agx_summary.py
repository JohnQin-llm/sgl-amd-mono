#!/usr/bin/env python3
"""Summarize an aiperf/AgentX artifact dir: InferenceX-style C1 metrics from profile_export.jsonl (+ aggregate cross-check).
P90 interactivity = 1 / round(P90 over profiling requests of full-response ITL [s], 5)
tok/s/chip = (sum ISL + sum OSL of successful profiling requests) / (last end - first start) / chips
usage: agx_summary.py <artifact_dir> [chips=4] [server.log: adds the decode #running-req histogram inside the profiling window]"""
import json, sys, glob, os, re, datetime, collections


def pct(xs, q):  # numpy 'linear' percentile
    xs = sorted(xs)
    if not xs:
        return float('nan')
    k = (len(xs) - 1) * q / 100.0
    f = int(k); c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def mv(m, k):
    v = m.get(k)
    return None if v is None else (v['value'] if isinstance(v, dict) else v)


def to_s(m, k):  # metric in display unit -> seconds
    v = m.get(k)
    if v is None:
        return None
    u = v.get('unit', 'ms') if isinstance(v, dict) else 'ms'
    x = v['value'] if isinstance(v, dict) else v
    return x * {'ns': 1e-9, 'us': 1e-6, 'ms': 1e-3, 's': 1.0}.get(u, 1e-3)


def stats(ok, chips):
    fitl = [x for x in (to_s(r['metrics'], 'full_response_inter_token_latency') for r in ok) if x is not None]
    ttft = [x for x in (to_s(r['metrics'], 'time_to_first_token') for r in ok) if x is not None]
    isl = [mv(r['metrics'], 'input_sequence_length') or 0 for r in ok]
    osl = [mv(r['metrics'], 'output_sequence_length') or 0 for r in ok]
    t0 = min(r['metadata']['request_start_ns'] for r in ok); t1 = max(r['metadata']['request_end_ns'] for r in ok)
    span = (t1 - t0) / 1e9; p90f = pct(fitl, 90); mf = sum(fitl) / len(fitl)
    return {'requests': len(ok), 'p90_interactivity': 1.0 / round(p90f, 5), 'mean_interactivity': 1.0 / round(mf, 5),
            'p90_full_itl_ms': p90f * 1e3, 'median_full_itl_ms': pct(fitl, 50) * 1e3, 'mean_full_itl_ms': mf * 1e3,
            'p90_ttft_s': pct(ttft, 90), 'median_ttft_s': pct(ttft, 50), 'span_s': span,
            'total_tok_s_chip': (sum(isl) + sum(osl)) / span / chips, 'input_tok_s_chip': sum(isl) / span / chips,
            'output_tok_s_chip': sum(osl) / span / chips, 'median_isl': pct(isl, 50), 'median_osl': pct(osl, 50)}


d = sys.argv[1]; chips = int(sys.argv[2]) if len(sys.argv) > 2 else 4
f = sorted(glob.glob(os.path.join(d, '**', 'profile_export.jsonl'), recursive=True))
if not f:
    sys.exit(f'no profile_export.jsonl under {d}')
recs = [json.loads(l) for l in open(f[0]) if l.strip()]
phases = {}
for r in recs:
    p = str(r['metadata'].get('benchmark_phase')); phases[p] = phases.get(p, 0) + 1
prof = [r for r in recs if 'profil' in str(r['metadata'].get('benchmark_phase', '')).lower()]
ok = [r for r in prof if not r.get('error')]
err = [r for r in prof if r.get('error')]
cancel = [r for r in err if 'cancel' in json.dumps(r['error']).lower()]
fitl = [to_s(r['metrics'], 'full_response_inter_token_latency') for r in ok]
fitl = [x for x in fitl if x is not None]
itl = [x for x in (to_s(r['metrics'], 'inter_token_latency') for r in ok) if x is not None]
ttft = [x for x in (to_s(r['metrics'], 'time_to_first_token') for r in ok) if x is not None]
isl = [mv(r['metrics'], 'input_sequence_length') or 0 for r in ok]
osl = [mv(r['metrics'], 'output_sequence_length') or 0 for r in ok]
t0 = min(r['metadata']['request_start_ns'] for r in ok); t1 = max(r['metadata']['request_end_ns'] for r in ok)
span = (t1 - t0) / 1e9
p90f = pct(fitl, 90)
out = {
    'file': f[0], 'phases': phases, 'profiling_records': len(prof), 'completed': len(ok), 'errored': len(err),
    'cancelled': len(cancel), 'error_rate': len(err) / max(1, len(prof)),
    'p90_full_itl_ms': p90f * 1e3, 'median_full_itl_ms': pct(fitl, 50) * 1e3,
    'p90_interactivity_tok_s_user': 1.0 / round(p90f, 5) if p90f == p90f and round(p90f, 5) > 0 else None,
    'mean_full_itl_ms': sum(fitl) / max(1, len(fitl)) * 1e3,
    'mean_interactivity_1_over_round_mean_itl': 1.0 / round(sum(fitl) / len(fitl), 5) if fitl else None,
    'mean_of_per_request_tok_s_user': sum(1.0 / x for x in fitl) / len(fitl) if fitl else None,
    'raw_1_over_p90_full_itl': 1.0 / p90f if p90f else None,
    'p90_itl_ms': pct(itl, 90) * 1e3, 'median_itl_ms': pct(itl, 50) * 1e3,
    'p90_ttft_s': pct(ttft, 90), 'median_ttft_s': pct(ttft, 50), 'mean_ttft_s': sum(ttft) / max(1, len(ttft)),
    'sum_isl': sum(isl), 'sum_osl': sum(osl), 'median_isl': pct(isl, 50), 'max_isl': max(isl) if isl else None,
    'median_osl': pct(osl, 50), 'span_s': span,
    'input_tok_s_chip': sum(isl) / span / chips, 'output_tok_s_chip': sum(osl) / span / chips,
    'total_tok_s_chip': (sum(isl) + sum(osl)) / span / chips,
}
if err:
    out['first_error'] = json.dumps(err[0]['error'])[:400]
agg = sorted(glob.glob(os.path.join(d, '**', 'profile_export_aiperf.json'), recursive=True))
if agg:
    a = json.load(open(agg[0]))
    rec = a.get('records', a)
    pick = {}
    for k in ('full_response_inter_token_latency', 'inter_token_latency', 'time_to_first_token', 'request_count',
              'error_request_count', 'output_token_throughput', 'total_token_throughput'):
        v = rec.get(k) if isinstance(rec, dict) else None
        if isinstance(v, dict):
            pick[k] = {kk: v.get(kk) for kk in ('unit', 'avg', 'p50', 'p90', 'p99') if kk in v} or v
    for k in ('submission_valid', 'scenario_outcome'):
        if k in a:
            pick[k] = a[k] if not isinstance(a[k], dict) else {kk: a[k][kk] for kk in list(a[k])[:6]}
    out['aggregate'] = pick
out['window_utc'] = [datetime.datetime.fromtimestamp(t0 / 1e9, datetime.timezone.utc).isoformat(), datetime.datetime.fromtimestamp(t1 / 1e9, datetime.timezone.utc).isoformat()]
if len(sys.argv) > 3 and os.path.exists(sys.argv[3]):
    pat = re.compile(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP0\b.*Decode batch, #running-req: (\d+).*?accept len: ([\d.]+)')
    h = collections.Counter(); acc = []
    lo, hi = t0 / 1e9, t1 / 1e9
    for line in open(sys.argv[3], errors='replace'):
        m = pat.match(line)
        if not m:
            continue
        t = datetime.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S').replace(tzinfo=datetime.timezone.utc).timestamp()
        if lo - 1 <= t <= hi + 1:
            h[int(m.group(2))] += 1; acc.append(float(m.group(3)))
    n = sum(h.values())
    out['decode_running_req_hist'] = {'lines': n, 'note': 'TP0 Decode batch log lines (one per decode-log interval) inside the profiling window',
                                      'hist': {k: h[k] for k in sorted(h)},
                                      'mean_bs': sum(k * v for k, v in h.items()) / n if n else None,
                                      'mean_logged_accept_len': sum(acc) / len(acc) if acc else None}
    last = float(os.environ.get('HIST_LAST_S', '0') or 0)
    if last > 0:
        dur = float(os.environ.get('AGX_DUR_S', '0') or 0) or (hi - lo)
        cut = lo + dur - last
        sub = [r for r in ok if r['metadata']['request_start_ns'] / 1e9 >= cut]
        if sub:
            out['last_%ds_requests_started_after_cut' % last] = dict(stats(sub, chips), cut_utc=datetime.datetime.fromtimestamp(cut, datetime.timezone.utc).isoformat())
        h2 = collections.Counter(); lo2 = cut
        for line in open(sys.argv[3], errors='replace'):
            m = pat.match(line)
            if m:
                t = datetime.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S').replace(tzinfo=datetime.timezone.utc).timestamp()
                if lo2 <= t <= hi + 1:
                    h2[int(m.group(2))] += 1
        n2 = sum(h2.values())
        out['decode_running_req_hist_last_%ds' % last] = {'lines': n2, 'hist': {k: h2[k] for k in sorted(h2)},
                                                          'mean_bs': sum(k * v for k, v in h2.items()) / n2 if n2 else None}
print(json.dumps(out, indent=1, default=str))
sys.stdout.flush()
if '/c32_180s_' in d and os.path.exists('/work/runs/r1215_hc/LONG_C32'):  # one-off hook: 900 s c=32 on the same server
    import subprocess
    subprocess.run(['bash', '/work/agx_c32_long.sh'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
