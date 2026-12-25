#!/usr/bin/env python3
"""md3gate.py (MONO-A4 12-24): the "mono attached on every rank" + word-pin + arm-object gate for an E2E step that
serves MONO-A md3 (tree monoa_md3srv2_46c4ed3), or the same gate in control form for the Train-3 control step.
CPU only, stdlib only, read-only. Fail-closed: a missing required input is a FAIL, never a skip.

usage: md3gate.py --mode md3|control --step <step log dir> [--pin md3_word59.txt] [--control <control step log dir>]
                  [--expect-cache <canon cache md5 list>]
  <step log dir> holds n0/ and n1/ as the session collects them (server_n<k>.log, cache_n<k>.md5,
  cache_n<k>_end.md5, rank_env_n<k>.txt) PLUS, for md3 mode, two files the chain must also collect:
    launch_dry_n<k>.txt   the session's $W/launch_dry_n<k>.txt (launch_tep8.sh DRY_RUN env + CMD)
    objinfo_n<k>.tsv      `PYTHONPATH=/k/pylib python3 objinfo.py <the step's FLYDSL_RUNTIME_CACHE_DIR>` after the step

Gates (one MD3GATE line each, then MD3GATE RESULT):
  G1a word    (md3: required) launch DRY env: all 59 pinned SGLANG_AMD_MONO_ lines present with the pinned values;
              extra SGLANG_AMD_MONO_ lines listed, and with --control they must equal the control step's extras.
  G1b rankenv WARN only: every SGLANG_AMD_MONO_ variable a rank's /proc environ shows that the pin names, against
              the pin. Not fatal: Train-2-era ranks show 10 of 59 launch switches (no MUSE_TP), so /proc environ is not
              the rank's os.environ. The arm pin is G3.
  G2  attach  per node: 4 ranks (n0 TP0-3, n1 TP4-7) log "monokernel muse_spark_hip on gfx1250 ... wait deadline 5 s"
              and the draft's "monokernel muse_spark_dflash2_draft_hip on gfx1250"; ZERO "the normal forward" and
              ZERO "experts layout:" (46c4ed3's expert-layout refusal); md3 mode: each rank's "monokernel first
              launch: waited" (46c4ed3's TP-group barrier: proves the mono forward ran on that rank).
  G3a cache   cache_n<k>.md5 == cache_n<k>_end.md5 (no object compiled during the step: the ranks asked for exactly
              the canon-built keys) AND (md3: required) cache_n<k>.md5 == --expect-cache, the Train-3 pre's canon md3
              build list: a rank that ran with any other word would request other keys and compile (growth).
  G3b objects (md3: required) every muse_spark_layer_ symbol in objinfo carries "_ipf16_8_" and "_pe1_" (md3's key
              bits; the served base's carry neither), 0 VGPR spill and 0 scratch on them; control: none carries them.
"""
import argparse
import os
import re
import sys

LAYER_ATTACH = re.compile(r"TP(\d+) EP\d+ PID\d+\] monokernel muse_spark_hip on gfx1250: widths \[[^\]]*\] built in "
                          r"[0-9.]+ s, .*?wait deadline ([0-9.]+) s")
DRAFT_ATTACH = re.compile(r"TP(\d+) EP\d+ PID\d+\] monokernel muse_spark_dflash2_draft_hip on gfx1250: widths")
BARRIER = re.compile(r"TP(\d+) EP\d+ PID\d+\] monokernel first launch: waited ([0-9.]+) s at the TP group's host barrier")
NORMAL_FWD = "the normal forward"
LAYOUT = "experts layout:"
RANKS = {0: {0, 1, 2, 3}, 1: {4, 5, 6, 7}}
OUT = []
BAD = []


def say(gate, ok, msg):
    OUT.append(f"MD3GATE {gate} {'PASS' if ok else 'FAIL'} {msg}")
    if not ok:
        BAD.append(gate)


def kv_lines(path, prefix="SGLANG_AMD_MONO_"):
    d = {}
    with open(path, errors="replace") as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if ln.startswith(prefix) and "=" in ln:
                k, v = ln.split("=", 1)
                d[k] = v
    return d


def node_file(step, k, name):
    p = os.path.join(step, f"n{k}", name)
    return p if os.path.isfile(p) else None


def g1a(step, pin, control, mode):
    for k in (0, 1):
        p = node_file(step, k, f"launch_dry_n{k}.txt")
        if p is None:
            say(f"G1a_word_n{k}", mode != "md3", f"launch_dry_n{k}.txt not collected" + (" (required in md3 mode)" if mode == "md3" else " (skip in control mode)"))
            continue
        env = kv_lines(p)
        if mode == "md3":
            miss = sorted(x for x in pin if x not in env)
            diff = sorted(f"{x}={env[x]} (pin {pin[x]})" for x in pin if x in env and env[x] != pin[x])
            say(f"G1a_word_n{k}", not miss and not diff, f"{len(pin) - len(miss) - len(diff)}/{len(pin)} pinned switches match"
                + (f"; missing {miss[:6]}" if miss else "") + (f"; differ {diff[:6]}" if diff else ""))
        extra = {x: v for x, v in env.items() if x not in pin}
        if control:
            q = node_file(control, k, f"launch_dry_n{k}.txt")
            if q is None:
                say(f"G1a_extras_n{k}", False, "control launch_dry not collected")
            else:
                cx = {x: v for x, v in kv_lines(q).items() if x not in pin}
                d = sorted(set(extra.items()) ^ set(cx.items()))
                say(f"G1a_extras_n{k}", not d, f"{len(extra)} non-pinned SGLANG_AMD_MONO_ lines; vs control: {d[:6] if d else 'same'}")
        else:
            OUT.append(f"MD3GATE G1a_extras_n{k} INFO {len(extra)} non-pinned SGLANG_AMD_MONO_ lines: {sorted(extra)[:10]}")


def g1b(step, pin, mode):
    for k in (0, 1):
        p = node_file(step, k, f"rank_env_n{k}.txt")
        if p is None:
            say(f"G1b_rankenv_n{k}", False, f"rank_env_n{k}.txt missing")
            continue
        env = kv_lines(p)
        shown = sorted(x for x in env if x in pin)
        if mode == "md3":
            diff = sorted(f"{x}={env[x]} (pin {pin[x]})" for x in shown if env[x] != pin[x])
            # WARN, not FAIL: a Train-2-era rank's /proc environ shows 10 of the 59 launch switches (image ENV + session
            # exports; launch_tep8.sh's set -a lines, MUSE_TP included, are absent), so it is not proof of the rank's
            # os.environ. The arm pin is G3 (canon md3 cache, no growth, md3 key bits).
            OUT.append(f"MD3GATE G1b_rankenv_n{k} {'WARN' if diff else 'INFO'} rank environ shows {len(shown)}/{len(pin)} pinned switches"
                       + (f"; differ {diff[:6]} (see G3)" if diff else ", all equal"))
        else:
            OUT.append(f"MD3GATE G1b_rankenv_n{k} INFO rank environ shows {len(shown)} pinned switches: "
                       f"{[x.replace('SGLANG_AMD_MONO_', '') + '=' + env[x] for x in shown][:12]}")


def g2(step, mode):
    for k in (0, 1):
        p = node_file(step, k, f"server_n{k}.log")
        if p is None:
            say(f"G2_attach_n{k}", False, f"server_n{k}.log missing")
            continue
        att, dl, dr, bar = {}, set(), set(), {}
        nf = lay = 0
        with open(p, errors="replace") as f:
            for ln in f:
                m = LAYER_ATTACH.search(ln)
                if m:
                    att[int(m.group(1))] = float(m.group(2))
                m = DRAFT_ATTACH.search(ln)
                if m:
                    dr.add(int(m.group(1)))
                m = BARRIER.search(ln)
                if m:
                    bar[int(m.group(1))] = float(m.group(2))
                if NORMAL_FWD in ln:
                    nf += 1
                if LAYOUT in ln:
                    lay += 1
        want = RANKS[k]
        say(f"G2_attach_n{k}", set(att) == want and all(v == 5.0 for v in att.values()),
            f"layer attach ranks {sorted(att)} (want {sorted(want)}), deadlines {sorted(set(att.values()))}")
        say(f"G2_draft_n{k}", dr == want, f"draft attach ranks {sorted(dr)}")
        say(f"G2_nofallback_n{k}", nf == 0 and lay == 0, f"'the normal forward' x{nf}, 'experts layout:' x{lay}")
        if mode == "md3":
            say(f"G2_barrier_n{k}", set(bar) == want, f"first-launch barrier ranks {sorted(bar)}, waits {[round(bar[r], 3) for r in sorted(bar)]}")
        else:
            OUT.append(f"MD3GATE G2_barrier_n{k} INFO control tree: {len(bar)} barrier lines (46c4ed3 only)")


def g3(step, mode, expect, allow_growth=False):
    exp = None
    if mode == "md3" and not expect:
        say("G3a_expect", False, "--expect-cache (the Train-3 pre's canon md3 cache md5 list) is required in md3 mode")
    if expect:
        with open(expect) as f:
            exp = sorted(ln.split()[-1] + " " + ln.split()[0] for ln in f if ln.strip())
    for k in (0, 1):
        a, b = node_file(step, k, f"cache_n{k}.md5"), node_file(step, k, f"cache_n{k}_end.md5")
        if a is None or b is None:
            say(f"G3a_cache_n{k}", False, "cache_n<k>.md5 / _end.md5 missing")
        else:
            sa, sb = open(a).read(), open(b).read()
            msg = f"start {len(sa.splitlines())} files, end {len(sb.splitlines())}"
            ok = sa == sb
            if not ok and allow_growth:
                da = {ln.split()[-1]: ln.split()[0] for ln in sa.splitlines() if ln.strip()}
                db = {ln.split()[-1]: ln.split()[0] for ln in sb.splitlines() if ln.strip()}
                changed = sorted(p for p in da if db.get(p) != da[p])
                added = sorted(p for p in db if p not in da)
                p_oi = node_file(step, k, f"objinfo_n{k}.tsv")
                sym = {}
                if p_oi:
                    for ln in open(p_oi):
                        r = ln.rstrip("\n").split("\t")
                        if len(r) >= 11 and r[0] != "name":
                            sym.setdefault(r[10], []).append(r[0])
                bad_add = [p for p in added if not (p.startswith("./muse_tp8/launch/") and sym.get(os.path.basename(p))
                           and all("muse_spark_layer_" in x and "_ipf16_8_" in x and "_pe1_" in x for x in sym[os.path.basename(p)]))]
                if not changed and not bad_add:
                    OUT.append(f"MD3GATE G3a_growth_n{k} WARN {len(added)} md3 layer object(s) compiled during the step: "
                               f"{[sym[os.path.basename(p)][0][:60] for p in added]}")
                    ok = True
                    msg += f"; growth = {len(added)} md3 layer object(s) only (allowed)"
                else:
                    msg += f"; changed {changed[:4]}, disallowed additions {bad_add[:4]}"
            if exp is not None:
                got = sorted(ln.split()[-1] + " " + ln.split()[0] for ln in sa.splitlines() if ln.strip())
                ok = ok and got == exp
                msg += f"; == canon list: {got == exp}"
            say(f"G3a_cache_n{k}", ok, msg + ("" if sa == sb or ok else " (GREW / CHANGED: a rank compiled an object the canon build lacks)"))
        p = node_file(step, k, f"objinfo_n{k}.tsv")
        if p is None:
            say(f"G3b_objects_n{k}", mode != "md3", "objinfo_n<k>.tsv not collected" + (" (required in md3 mode)" if mode == "md3" else " (skip in control mode)"))
            continue
        rows = [ln.rstrip("\n").split("\t") for ln in open(p) if ln.strip() and not ln.startswith("name\t")]
        lay = [r for r in rows if "muse_spark_layer_" in r[0]]
        md3 = [r for r in lay if "_ipf16_8_" in r[0] and "_pe1_" in r[0]]
        spill = [r[1] for r in lay if r[6] not in ("0", "None") or r[8] not in ("0", "None")]
        if mode == "md3":
            say(f"G3b_objects_n{k}", lay and len(md3) == len(lay) and not spill,
                f"{len(md3)}/{len(lay)} layer objects carry _ipf16_8_ + _pe1_; vspill / scratch on {spill or 'none'}")
        else:
            say(f"G3b_objects_n{k}", lay and not md3, f"{len(lay)} layer objects, {len(md3)} with md3 key bits")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("md3", "control"), required=True)
    ap.add_argument("--step", required=True)
    ap.add_argument("--pin", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "md3_word59.txt"))
    ap.add_argument("--control")
    ap.add_argument("--expect-cache")
    ap.add_argument("--allow-layer-growth", action="store_true",
                    help="G3a: entries the step ADDED are WARN (not FAIL) iff each is a muse_tp8/launch pkl whose objinfo "
                         "symbol is a muse_spark_layer_ carrying the md3 bits; any change / removal of a start entry and "
                         "any other addition stay FAIL")
    a = ap.parse_args()
    pin = kv_lines(a.pin)
    if len(pin) != 59:
        print(f"MD3GATE RESULT FAIL pin {a.pin} has {len(pin)} lines, not 59")
        return 2
    OUT.append(f"MD3GATE start mode {a.mode} step {a.step} pin {a.pin} ({len(pin)} switches)")
    g1a(a.step, pin, a.control, a.mode)
    g1b(a.step, pin, a.mode)
    g2(a.step, a.mode)
    g3(a.step, a.mode, a.expect_cache, a.allow_layer_growth)
    print("\n".join(OUT))
    print(f"MD3GATE RESULT {'PASS' if not BAD else 'FAIL'}" + (f" ({', '.join(BAD)})" if BAD else ""))
    return 0 if not BAD else 1


if __name__ == "__main__":
    sys.exit(main())
