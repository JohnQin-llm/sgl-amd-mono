#!/usr/bin/env python3
"""crit_b2.py (mono audit 12-24, CPU only, no torch / numpy): crit_b.py (MONO-B Step 0.3, md5 fb534d04f3c3) with
four fixes. The loader, TRACE_SANITY v1 (port of TP8X xcdfix 96a255875ed7) and the level step / last-CTA math are
crit_b's, unchanged.

1. WTRACE CTAs are DETECTED per dump, not hard-coded (crit_b: (8, 40, 72); every 12-24 twin ran
   SGLANG_AMD_MONO_WTRACE_BIDS=100,140,180). A CTA is a WTRACE CTA when it holds >= 4 stamps in per-wave slots
   32..95 (device.WTRACE0 + point * WAVES + wave) that are not stage slots (a stage slot is stamped by > 16 CTAs:
   k2 40 / 41 on the served build). Their slots 32..95 hold per-wave stamps (k2 40 / 41 overwritten: og_hint /
   og_read), and their clock reads delay them, so they are left out of every level. --wtrace=a,b,c overrides
   (--wtrace= : none); the detected sets are printed.
2. Per arm by default: each positional dir is its own table (crit_b pooled every dir given into one table: the hold
   script's s2_<HT>_critb.txt mixed 4 arms). --pool restores one table.
3. --chain=v2 (default): the served-build chain (K1_XDAF=2). crit_b's "k1_x" level is K1 slot 1, which the XDAF
   build stamps BEFORE the x wait (pre_attn.py:1937-1943: K1 entry); x arrives at K1 slot 6 (pre_attn.py:748,
   stage_gemv_ring after x_poll). v2 splits the boundary and K1 on the stamps every r3lv-based tree already writes
   (TRACE_KEEP is not implemented in f5bb9a9 / mono-a / mono-b / mono-c: every stamp is compiled in):
     R8_in (k3 13) -> b_post (k3 14) -> b_pre (k3 29) -> b_xst (k3 30, x stores issued)
       -> k1_xarr (k1 6, x pairs arrived; k1 1 when a dump has no slot 6) -> k1_gemv (k1 2)
       -> k1_hpoll (k1 10, head partials polled) -> k1_heads (k1 3) -> next_entry
   side rows (not in the sum): b_ack = k3 31 - k3 30 and b_end = k3 7 - k3 31 (the bnd CTAs' own release, off the
   x path), k1_entry = k1 1 - k3 30. --chain=legacy = crit_b's LEVELS.
4. A level whose p50 step is negative is marked ORDER? (its max CTA is not on the chain, e.g. dn_mids / dn under
   UNP_FULL); the sum still telescopes.

usage: crit_b2.py [--npes=8] [--skip-first=1] [--skip-last=1] [--chain=v2|legacy] [--wtrace=...] [--pool]
                  [--json=out.json] <dump dir>...
       crit_b2.py --selftest
"""
import collections
import glob
import io
import json
import os
import pickle
import re
import statistics as st
import sys
import zipfile
from array import array
from collections import Counter

_STORAGE = {"LongStorage": "q", "IntStorage": "i", "FloatStorage": "f", "DoubleStorage": "d", "ShortStorage": "h",
            "ByteStorage": "B", "CharStorage": "b"}


class T2:
    def __init__(self, data, offset, size, stride):
        self.data, self.off, self.shape, self.stride = data, offset, tuple(size), tuple(stride)

    def get(self, i, j):
        return self.data[self.off + i * self.stride[0] + j * self.stride[1]]

    def col(self, j):
        s0, base = self.stride[0], self.off + j * self.stride[1]
        return [self.data[base + i * s0] for i in range(self.shape[0])]


def load_pt(path):
    z = zipfile.ZipFile(path)
    names = z.namelist()
    pkl = next(n for n in names if n.endswith("/data.pkl") or n == "data.pkl")
    prefix = pkl[: -len("data.pkl")]
    big = z.read(prefix + "byteorder").decode().strip() == "big" if (prefix + "byteorder") in names else False

    def rebuild(storage, offset, size, stride, *_):
        return T2(storage, offset, size, stride)

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if mod == "torch" and name in _STORAGE:
                return name
            if mod == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"crit_b2: refused {mod}.{name}")

        def persistent_load(self, pid):
            _, stype, key, _loc, _numel = pid
            a = array(_STORAGE[stype])
            a.frombytes(z.read(f"{prefix}data/{key}"))
            if big:
                a.byteswap()
            return a

    return U(io.BytesIO(z.read(pkl))).load()


# ---------------------------------------------------------------- TRACE_SANITY v1 (crit_b's port, unchanged)
NX = 8
WT0, WAVES_, WPOINTS, WSIMDS = 32, 16, 4, 4
TOL_STRICT, TOL_XCD, TOL_MM, TOL_ENTRY = 0.5, 0.5, 1.2, 0.5
NAN = float("nan")


def clock_kind(d):
    k2 = d.get("k2")
    if k2 is None or k2.shape[1] < WT0 + WPOINTS * WAVES_:
        return "unknown"
    rows = [i for i in range(k2.shape[0]) if any(k2.get(i, WT0 + c) != 0 for c in range(WPOINTS * WAVES_))]
    if not rows:
        return "unknown"
    if any(k2.get(i, WT0 + c) != 0 for i in rows for c in range(WPOINTS * WAVES_) if (c % WAVES_) % WSIMDS != 0):
        return "steady"
    if any(k2.get(i, WT0 + c) != 0 for i in rows for c in range(WPOINTS * WAVES_) if (c % WAVES_) % WSIMDS == 0):
        return "cycle"
    return "unknown"


def _mm(col):
    v = [x for x in col if x > 0]
    return (max(v) - min(v)) / 100.0 if v else NAN


def _xcd(col):
    meds = []
    for x in range(NX):
        u = [v for v in col[x::NX] if v > 0]
        if u:
            meds.append(float(st.median_low(u)))
    return (max(meds) - min(meds)) / 100.0 if len(meds) == NX else NAN


def trace_sanity(d, npes=8, kind=None, x_bound=None):
    kd = kind or clock_kind(d)
    if kd not in ("steady", "cycle"):
        return False, f"VOID {kd} np{npes}: clock kind unknown"
    a, k2 = d["attn"].col(0), d["k2"]
    og, x = k2.col(1), k2.col(4)
    val = {"og_mm": _mm(og), "og_xcd": _xcd(og), "x_mm": _mm(x), "x_xcd": _xcd(x), "entry_mm": _mm(a),
           "entry_xcd": _xcd(a)}
    if "k3" in d and d["k3"].shape[1] > 18 and any(v > 0 for v in d["k3"].col(18)):
        val["xin_mm"] = _mm(d["k3"].col(18))
    if kd == "cycle":
        gate = {"og_mm": TOL_STRICT, "x_mm": TOL_STRICT}
    else:
        gate = {"og_xcd": TOL_XCD, "og_mm": TOL_MM}
        if npes == 1:
            gate["entry_mm"] = TOL_ENTRY
        if x_bound is not None:
            gate["x_mm"] = float(x_bound)
    bad = [k for k, b in gate.items() if not (val[k] <= b)]
    g = " ".join(f"{k} {val[k]:.2f}{'!' if k in bad else ''}<={b}" for k, b in gate.items())
    i = " ".join(f"{k} {v:.2f}" for k, v in val.items() if k not in gate)
    return not bad, f"{'VOID' if bad else 'PASS'} {kd} np{npes}: {g} | info {i}"


# ---------------------------------------------------------------- WTRACE detection (fix 1)
ARRAYS = ("attn", "k2", "k3", "k1", "attn_next")
STAGE_SLOT_MIN_CTAS = 16  # a slot in 32..95 stamped by more CTAs than this is a stage stamp (k2 40 / 41)
WT_MIN_STAMPS = 4


def detect_wtrace(d):
    bids = set()
    for arr in ARRAYS:
        t = d.get(arr)
        if t is None or t.shape[1] <= WT0:
            continue
        hi = min(t.shape[1], WT0 + WPOINTS * WAVES_)
        cols = {j: t.col(j) for j in range(WT0, hi)}
        wave_slots = [j for j, c in cols.items() if 0 < sum(1 for v in c if v > 0) <= STAGE_SLOT_MIN_CTAS]
        for b in range(t.shape[0]):
            if sum(1 for j in wave_slots if cols[j][b] > 0) >= WT_MIN_STAMPS:
                bids.add(b)
    return frozenset(bids)


# ---------------------------------------------------------------- chains
LEGACY = [
    ("entry", "attn", 0, None), ("a_tasks", "attn", 1, None), ("a_merge", "attn", 2, "attn.parts"),
    ("og_hint", "k2", 40, "k2.og.hint"), ("og_read", "k2", 41, "k2.og.rows"), ("og", "k2", 1, None),
    ("o_push", "k2", 2, None), ("R3_in", "k2", 8, "k2.r3.o"), ("x_in", "k2", 4, "k2.x.ss"),
    ("lg_push", "k2", 11, None), ("R4_in", "k2", 22, "k2.r4.logits"), ("route", "k2", 23, None),
    ("picks", "k3", 19, "k3.route_flag"), ("plan", "k3", 2, None), ("ug", "k3", 3, None),
    ("dn_mids", "k3", 12, "k3.dn.mids"), ("dn", "k3", 4, None), ("fin_y", "k3", 15, "k3.fin.y"),
    ("fin_push", "k3", 16, None), ("R7_in", "k3", 17, "k3.r7.fin"), ("fflag", "k3", 8, "k3.unp.fflag"),
    ("unp_push", "k3", 11, None), ("R8_in", "k3", 13, "k3.r8.unp"), ("bnd_end", "k3", 7, None),
    ("k1_x", "k1", 1, "k1.x_flag"), ("k1_gemv", "k1", 2, None), ("k1_heads", "k1", 3, "k1.parts"),
    ("next_entry", "attn_next", 0, None),
]
_I = [n for n, *_ in LEGACY].index
V2 = LEGACY[: _I("R8_in") + 1] + [
    ("b_post", "k3", 14, None), ("b_pre", "k3", 29, None), ("b_xst", "k3", 30, None),
    ("k1_xarr", "k1", 6, "k1.x_pairs (XDAF)"), ("k1_gemv", "k1", 2, None), ("k1_hpoll", "k1", 10, "k1.parts"),
    ("k1_heads", "k1", 3, None), ("next_entry", "attn_next", 0, None),
]
SIDE_V2 = [  # (name, (arr, slot) end, (arr, slot) start): max - max, not in the sum
    ("b_ack", ("k3", 31), ("k3", 30)), ("b_end", ("k3", 7), ("k3", 31)), ("k1_entry", ("k1", 1), ("k3", 30)),
]
TICK_US = 0.01


def _col_max(d, arr, slot, skip):
    t = d.get(arr)
    if t is None or slot >= t.shape[1]:
        return None
    hit = [(v, b) for b, v in enumerate(t.col(slot)) if v > 0 and b not in skip]
    if not hit:
        return None
    vmax, bmax = max(hit)
    return vmax, bmax, st.median_low([v for v, _ in hit]), len(hit)


def chain(d, levels, skip):
    rows, prev = [], None
    for name, arr, slot, _ in levels:
        r = _col_max(d, arr, slot, skip)
        if r is None and name == "k1_xarr":  # a non-XDAF build: K1 slot 1 is the x flag
            r = _col_max(d, "k1", 1, skip)
        if r is None:
            continue
        vmax, bmax, p50, n = r
        rows.append((name, (vmax - prev) * TICK_US if prev is not None else 0.0, bmax, (vmax - p50) * TICK_US, n))
        prev = vmax
    return rows


def side(d, skip):
    out = []
    for name, (ea, es), (sa, ss) in SIDE_V2:
        e, s = _col_max(d, ea, es, skip), _col_max(d, sa, ss, skip)
        if e and s:
            out.append((name, (e[0] - s[0]) * TICK_US))
    return out


def dump_files(dirs, skip_first, skip_last):
    by_rank = {}
    for dd in dirs:
        for f in sorted(glob.glob(os.path.join(dd, "**", "tr*_layer_*_r*.pt"), recursive=True)):
            m = re.search(r"trL?(\d+)_layer_\w+?_r(\d+)\.pt$", os.path.basename(f))
            if m:
                by_rank.setdefault((os.path.dirname(f), int(m.group(2))), []).append((int(m.group(1)), f))
    out = []
    for key, lst in sorted(by_rank.items()):
        lst.sort()
        lst = lst[skip_first: len(lst) - skip_last if skip_last else None]
        out += [(key, li, f) for li, f in lst]
    return out


def report(label, files, levels, npes, wt_override):
    steps, lasts, spreads, nct, sides, voids, wts, n_ok = {}, {}, {}, {}, {}, [], Counter(), 0
    for key, li, f in files:
        d = load_pt(f)
        ok, why = trace_sanity(d, npes=npes)
        if not ok:
            voids.append(f"{os.path.basename(key[0])}/r{key[1]} L{li:02d}: {why}")
            continue
        n_ok += 1
        skip = detect_wtrace(d) if wt_override is None else wt_override
        wts[tuple(sorted(skip))] += 1
        for name, step, bmax, spr, n in chain(d, levels, skip):
            steps.setdefault(name, []).append(step)
            spreads.setdefault(name, []).append(spr)
            nct.setdefault(name, []).append(n)
            lasts.setdefault(name, Counter())[bmax] += 1
        if levels is V2:
            for name, v in side(d, skip):
                sides.setdefault(name, []).append(v)
    print(f"== {label}")
    print(f"CRITB2 TRACE_SANITY v1: {n_ok} / {n_ok + len(voids)} PASS; WTRACE CTAs left out "
          f"({'override' if wt_override is not None else 'detected'}): "
          + ", ".join(f"{list(k)} x{c}" for k, c in wts.most_common()))
    site = {n: s for n, _, _, s in levels}
    print(f"{'level':<11}{'step p50':>9}{'mean':>7}{'p90':>7}{'spread':>8}{'nCTA':>6}  last CTA bid:count (top 5) | site")
    tot, js = 0.0, {"label": label, "pass": n_ok, "levels": {}, "side": {}}
    for name, *_ in levels:
        if name not in steps:
            continue
        v = sorted(steps[name])
        mean = sum(v) / len(v)
        tot += mean
        p90 = v[min(len(v) - 1, int(0.9 * len(v)))]
        top = " ".join(f"{b}:{c}" for b, c in lasts[name].most_common(5))
        flag = " ORDER?" if st.median(v) < 0 else ""
        print(f"{name:<11}{st.median(v):9.2f}{mean:7.2f}{p90:7.2f}{st.median(spreads[name]):8.2f}"
              f"{int(st.median(nct[name])):6d}  {top} | {site[name] or '-'}{flag}")
        js["levels"][name] = {"p50": st.median(v), "mean": mean, "p90": p90, "last": lasts[name].most_common(5)}
    for name, v in sides.items():
        v = sorted(v)
        m = sum(v) / len(v)
        print(f"  side {name:<9} p50 {st.median(v):6.2f} mean {m:6.2f} p90 {v[int(0.9 * (len(v) - 1))]:6.2f} (not in the sum)")
        js["side"][name] = {"p50": st.median(v), "mean": m}
    print(f"CRITB2 sum of mean steps entry -> next_entry: {tot:.2f} us (one rank's clock, traced)")
    js["sum"] = tot
    return js


def selftest():
    B = 256
    d = {k: T2(array("q", [0] * (B * 96)), 0, (B, 96), (96, 1)) for k in ARRAYS}

    def put(k, i, j, v):
        d[k].data[i * 96 + j] = v

    t = 100000
    for name, arr, slot, _ in V2:
        t += 100
        for b in range(B):
            put(arr, b, slot, t)
        put(arr, 7, slot, t + 50)
    for c in range(WPOINTS * WAVES_):  # per-wave stamps on CTA 140 (k2 40 / 41 among them): detected, left out
        put("k2", 140, WT0 + c, t + 10000)
    assert detect_wtrace(d) == frozenset({140}), detect_wtrace(d)
    rows = chain(d, V2, detect_wtrace(d))
    assert all(r[2] == 7 for r in rows) and all(abs(r[1] - 1.0) < 1e-9 for r in rows[1:]), rows
    ok, why = trace_sanity(d)
    assert ok and why.startswith("PASS steady"), why
    print("CRITB2 SELFTEST PASS")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict((a[2:].split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
    levels = LEGACY if opt.get("chain", "v2") == "legacy" else V2
    wt = None
    if "wtrace" in opt:
        wt = frozenset(int(x) for x in opt["wtrace"].split(",") if x)
    sf, sl, npes = int(opt.get("skip-first", "1")), int(opt.get("skip-last", "1")), int(opt.get("npes", "8"))
    groups = [(" + ".join(args), args)] if "pool" in opt else [(a, [a]) for a in args]
    out = [report(lbl, dump_files(ds, sf, sl), levels, npes, wt) for lbl, ds in groups]
    if opt.get("json"):
        with open(opt["json"], "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
