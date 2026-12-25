# pairA job template (TP8S3, 2026-12-24 20:1xZ). Pair pairA = node-a0 + node-a1, 4+4 MI455X, np8 TEP8.

Submit window 14:30-02:05Z (UTC, check `date -u`); the pair is ours until 02:25Z. After 02:30Z the np8 pair is pod
(node-b0 + node-b1), which uses the xlock.sh job form (see the xq.py docstring); ask TP8S3 before submitting there.

## How to submit
1. Write `tp4mono/xnode/queue/<id>.json` as temp + mv (`queue/.<id>.json.tmp`, then `mv` to `queue/<id>.json`).
2. Check it: `cd tp4mono/xnode && PYTHONHASHSEED=0 python3 xq.py check queue/<id>.json` (CPU only, no node access).
3. Queue view: `python3 xq.py plan --pair pairA`. The runner (TP8S3's `q58loop.sh`) takes the lowest `order`, then the
   oldest file. TP8S3 sets the order (structural milestones first). Lanes use `"order": 50` unless TP8S3 gives another.
4. A spec that fails validation is moved to `queue/rejected/` with a `REJECTED <id>: <why>` line in the runner log.

The runner is serial: one job at a time on all 8 GPUs. A job's stage, push and build (step 0) run while no timed step
runs, so a compile never overlaps a timed step. Do not run anything on 05/08 yourself.

## Fields
| field | need | meaning |
|---|---|---|
| id | yes | letters, digits, `_ . -`; also the results dir name |
| owner | yes | lane + agent id, e.g. `MONO-C3 afb07bd202359e408` |
| pair | yes | `"pairA"` |
| kind | yes | `hold` (stage, push, build, then ONE timed np8 hold), `build` (stage, push, build only), `served` (host steps that run their own xlock hold: T-H chains, trains) |
| what | yes | one line: the claim + [E] |
| order | no | lower runs first (default 1e9) |
| report_to | no | list of agent ids for TP8S3 to relay results to |
| needs | no | `["<job id>", ...]`: run only after those finished ok |
| stage | no | `[{"src": "/abs/workstation/path", "dst": "forge/<path>", "md5": "<12+ hex, files>", "untar": true, "subdir": "trees/x", "rev_src": "/abs/.rev"}]`: installed into `TP8S/kit/b11/bundle/x/<dst>` (temp + mv) and pushed. An existing different dst = the job fails (use a new versioned name). `dst` forge/<p> is `/k/<p>` in the containers |
| push | no | extra `forge/<path>` already in `b11/bundle/x` to push (`push58.sh`, parity on both nodes) |
| build.items | no | `[{"name": "q_<lane>_<arm>", "cache": "<h3/cache dir the key writes>", "keys": "/k/<keys.sh>", "key": "<arm>", "env": "KC_TO=900"}]`: one kc.sh canon build per item per node (`q58cbm.sh`: `--rm` no-GPU nice-19 container). Fresh caches only: an existing cache dir = FRESH_REFUSED = fail. Names unique, never a prefix of another |
| build.rel | no | `[{"name": "q_<lane>_rel", "keys": "/k/<keys.sh>", "key": "diff:<base>:<arm>"}]`: arm objects != base (`SAME diff-expected` = ARM_NOOP = fail) |
| build.expect_digest | no | `{"q_<name>": "<16 hex>"}`: the cache digest must equal it (knob-off identity, e.g. b0 == m6 `0c0f4134de900878`) |
| build.onecache | no | caches that may be copied 05 -> 08 if the two builds differ (`s2_onecache.sh`); any other 05 != 08 cache = fail |
| plan / plan_file | hold | step lines `<lane>_<short> <timeout s> <c8\|c8d\|gen> <command>` (`s2_hold.sh` form; one xlock step each, both nodes; timeout <= 1800 s) |
| lanes | no | `"<lane code>:<base arm>"` words for the `s2_c8tab.py` table (cyc8 kits) |
| twfetch | no | `"<lr8 label>:<arm>,<arm>"`: fetch trace dumps from both nodes |
| new_code | hold | `true` for any arm with new kernel code or a new knob: enables the gates below |
| noop_evidence | no | where arm md5 != base was already shown, if no `build.rel` |
| steps | served | `[{"name": "...", "cmd": "<host command, run in TP8S/kit/b11>", "est_s": 3600}]` in order; stops at the first rc != 0 |

Step classes: `c8` = cyc8 base run (FAILC8 + DEADLINE_BAD stop the hold), `c8d` = cyc8 non-base timed arm (needs `DROPOK=1`:
a digest / guard-only failure marks the arm ARM_INVALID and the hold goes on), `gen` = anything else (lr8, lrcmp, fdr8r; FAIL +
DEADLINE_BAD stop the hold).

## Gates
- New code (`new_code: true`), checked at submit:
  - lr8 kits: the first lr8 step runs `<base>:chain <arm>:chain <arm>:graph`, and a `lrcmp.sh <label> <base> <arm> chain`
    step (STRICT digests, node 0 compares) comes before the first bench or trace step.
  - cyc8 kits: the first cyc8 step is the base run (`c8`). Every arm step is `c8d` with `DROPOK=1` and a strict ref tag
    (never `warn`).
  - `build.rel` (or `noop_evidence`): arm md5 != base.
- At build: S2GATE PASS on both nodes (RC=0, no KEYS_REFUSED / WARM_FAIL / Traceback, vspill 0, GATE PASS, a DIG line);
  05 == 08 digests (or one-cache from `build.onecache`); `expect_digest`.
- In the hold: an arm with a `KEYSRC` line is INVALID (c8step2 prints `ARM_INVALID ... KEYSRC`; the job exits
  `ok_with_invalid_arms`). `DROPOK=1` only on `c8d` lines. LRCMP_DIFF, DIGEST_MISMATCH, EAGER_REPLAY_DIFF, CACHE CHANGED,
  KEYS_REFUSED stop the hold (that job fails; the queue goes on).
- Lean fatal (stage58x / xlock_a0): gpulock + zero foreign GPU processes at go, NEW GPU reset / VM-fault / MES / ring /
  hang / UE lines, step timeouts. A HANG or GPU-fault text pauses the pair (`queue/PAUSED_pairA`) until TP8S3 clears it.
- Timing claims: np8 ABBA, slowest-rank median, same-hold base, A-A reported (METHOD.md §5); below ~0.7 us/layer or 2x A-A = noise.

## Where results land
- `tp4mono/xnode/results/<id>/`: `REPORT.txt` (verdict + gate lines), `summary.json`, `runner.log`, `build_gate.out`,
  and for holds `s2_Q<id>.out`, `s2_Q<id>_results.txt` (RESULT / LRCMP / D / ARM_INVALID / DIGEST lines),
  `s2_Q<id>_table.txt` (cyc8 table), `s2_Q<id>hold.log`, `s2_Q<id>.logdir` (the xlock step logs on the workstation).
- Trace dumps: `TP8S/kit/b11/s2_tw_<xlock id>/<arm>/n<node>/`.
- Served jobs: `results/<id>/served_<step>.out`, plus the chain's own result files (e.g. `b11/th1/th1_results.txt`).
- Runner log: `tp4mono/xnode/logs/q58_runner.log`. TP8S3 relays each result to `owner` + `report_to` + main.

## Template A: cyc8 kit (c8step2.sh)
```json
{
 "id": "monoa_x7_2130", "owner": "MONO-A2 a55910ae88be35c41", "pair": "pairA", "kind": "hold", "order": 50,
 "what": "MONO-A x7: <claim>, BITWISE vs base, [E] -1.0..-2.0 us/layer",
 "new_code": true,
 "stage": [{"src": "${WS}/tp4mono/campaign/lanes/MONO-A/kit/x7", "dst": "forge/MONO-A/x7"}],
 "build": {"items": [{"name": "q_ma7_base", "cache": "monoa_x7_base", "keys": "/k/MONO-A/x7/cyc8_keys.sh", "key": "c8base", "env": "KC_TO=900 CYC8_HOME=/k/MONO-A/cyc8 CYC8_ENVD=/k/MONO-A/x7/envd"},
                     {"name": "q_ma7_x7", "cache": "monoa_x7_x7", "keys": "/k/MONO-A/x7/cyc8_keys.sh", "key": "c8x7", "env": "KC_TO=900 CYC8_HOME=/k/MONO-A/cyc8 CYC8_ENVD=/k/MONO-A/x7/envd"}],
           "rel": [{"name": "q_ma7_rel", "keys": "/k/MONO-A/x7/cyc8_keys.sh", "key": "diff:c8base:c8x7"}]},
 "plan": [
  "A_base1 600 c8 bash /k/tp8s2/c8step2.sh /k/MONO-A/x7 /k/MONO-A/cyc8 <arms.env md5 12> monoa_x7 run base base_1",
  "A_x71 600 c8d env DROPOK=1 bash /k/tp8s2/c8step2.sh /k/MONO-A/x7 /k/MONO-A/cyc8 <md5> monoa_x7 run x7 x7_1 base_1",
  "A_x72 600 c8d env DROPOK=1 bash /k/tp8s2/c8step2.sh /k/MONO-A/x7 /k/MONO-A/cyc8 <md5> monoa_x7 run x7 x7_2 base_1",
  "A_base2 600 c8 bash /k/tp8s2/c8step2.sh /k/MONO-A/x7 /k/MONO-A/cyc8 <md5> monoa_x7 run base base_2 base_1"],
 "lanes": "A:base",
 "report_to": ["a55910ae88be35c41", "main", "accda42e1ea8111cc"]
}
```

## Template B: lr8 kit (lr8.sh + lrcmp.sh)
```json
{
 "id": "monoc_l1_2140", "owner": "MONO-C3 afb07bd202359e408", "pair": "pairA", "kind": "hold", "order": 50,
 "what": "MONO-C L1 levels: <claim>, BITWISE vs l1_off, [E] mid -4.0 us/layer",
 "new_code": true,
 "stage": [{"src": "${WS}/tp4mono/campaign/lanes/MONOC/kit/lr8_l1", "dst": "forge/MONOC/lr8_l1"},
           {"src": "/abs/path/mono_c_b2f6993dea0d.tgz", "md5": "<tgz md5>", "untar": true, "subdir": "<dir in the tgz>",
            "rev_src": "/abs/path/mono_c_b2f6993dea0d.rev", "dst": "forge/s5trees/monoc_b2f6993dea0d"}],
 "build": {"items": [{"name": "q_mcl1_off", "cache": "<CACHE_l1_off>", "keys": "/k/MONOC/lr8_l1/keys.sh", "key": "l1_off", "env": "KC_TO=900"},
                     {"name": "q_mcl1_l1", "cache": "<CACHE_l1>", "keys": "/k/MONOC/lr8_l1/keys.sh", "key": "l1", "env": "KC_TO=900"},
                     {"name": "q_mcl1_trl1", "cache": "<CACHE_trl1>", "keys": "/k/MONOC/lr8_l1/keys.sh", "key": "trl1", "env": "KC_TO=900"}],
           "rel": [{"name": "q_mcl1_rel", "keys": "/k/MONOC/lr8_l1/keys.sh", "key": "diff:l1_off:l1"}]},
 "plan": [
  "C_l1S 900 gen bash /k/tp8s/lr8.sh /k/MONOC/lr8_l1/keys.sh mono MCL1S l1_off:chain l1:chain l1:graph",
  "C_l1cmp 120 gen bash /k/tp8s2/lrcmp.sh MCL1S l1_off l1 chain",
  "C_l1L4 900 gen bash /k/tp8s/lr8.sh /k/MONOC/lr8_l1/keys.sh mono MCL1L4 l1_off:bench l1:bench l1:bench l1_off:bench D:l1_off:l1",
  "C_l1tw 900 gen bash /k/tp8s/lr8.sh /k/MONOC/lr8_l1/keys.sh mono MCL1TW trl1_off:trace trl1:trace"],
 "twfetch": "MCL1TW:trl1_off,trl1",
 "report_to": ["afb07bd202359e408", "main", "accda42e1ea8111cc"]
}
```
A lane-specific gate (e.g. MONO-C's ipfcheck: any OVER line = stop) goes in as the first plan step (a `gen` step that
exits non-zero on failure) or in the keys' build gate.

## Template C: served T-H / train job (runs its own xlock hold)
```json
{
 "id": "TH2a_hold_2330", "owner": "TP8S3 for DRH2 ae292f1bc40573731", "pair": "pairA", "kind": "served", "order": 20,
 "what": "T-H2a: ED2 on T-H1; KEEP iff green, SREF == ctl2, cycle med <= T-H1 - 0.030 ms",
 "steps": [
  {"name": "pre", "cmd": "env TH2=1 TH_PHASE=pre bash .th1run4.sh", "est_s": 600},
  {"name": "hold", "cmd": "env TH_ARMS='th2' TH_PHASE=hold bash .th1run4.sh", "est_s": 5400}],
 "report_to": ["ae292f1bc40573731", "main", "accda42e1ea8111cc"]
}
```
The chain script must be a frozen copy in `TP8S/kit/b11` (temp + mv, never edited while it runs), pin every payload file
by md5, check the 14:30-02:05Z window itself, and print its verdict lines (P90 tok/s/user, median, throughput/chip output +
total, cycle median / p90, REF, GSM8K-200). Trains: same form, `"order"` set by TP8S3 at ~22:45Z / 02:45Z.
