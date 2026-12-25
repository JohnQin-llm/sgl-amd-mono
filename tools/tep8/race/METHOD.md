# Race method: the KernelForge campaign loop, adapted for TEP8 mono-kernel lanes (12-24 18:4xZ)

Source repo: ${HOME}/dev/KernelForge. Required reading before the next booking (each lane, once):
- knowledge_base/shared/serving_campaign_method.md (§1 loop, §2 directions + 2% rule, §3 microbench first,
  §4 ledger, §5 critic, §7 kernel lane, §9 two-number roofline, §11 failure guards)
- knowledge_base/flydsl/gfx1250_persistent_multigpu_kernel.md (§4 measured hop costs, §6 critical-path table,
  §7 hazards, §8 gates)
- knowledge_base/flydsl/gfx1250_persistent_moe_optimization_log.md (dead ends: cross off before booking)
- knowledge_base/skills/: persistent_multigpu_hop_ledger, close_or_reopen_direction_with_evidence,
  consult_prior_ledger_first, two_number_roofline_ceiling, persistent_kernel_adversarial_stress_gate,
  persistent_kernel_task_split_capacity_check, amdahl_prioritize_by_p, noise_floor_before_output_identity_gate

What is already in place and stays: per-lane task YAMLs (race/<LANE>/tasks/), ACCEPTANCE.md ladder with the
12-24 18:1xZ changes, candidates.jsonl, traced twin per np8 hold, strict digest == base, no cross-lane merge.
What this file adds is below.

## 0. Goal: beat Vera Rubin (user 12-24 18:4xZ: "我们的目标是超过vera rubin，不要在局部反复细小调优")
VR200: P90 ≥ 1087 tok/s/user, cycle ≤ 3.69 ms. Our served cycle is 5.41 ms (P90 742 [M E0 arm c]), so we need
−1.72 ms per cycle; plan for ≤ 3.5 ms to leave margin. Where it has to come from (cyc8 C8E segments [M]):

| piece | today [M] | VR-path budget | delta / cycle |
|---|---|---|---|
| 60 sliding layers | 68.0-69.5 µs/layer lr8 (73.3 in cyc8) | ≤ 45-50 µs/layer | −1,100..−1,700 |
| draft | 440-456 | ≤ 255 (strict) | −185..−200 |
| host / eager / idle (served − cyc8) | ~200-370 | ≤ 100 | −100..−270 |
| L0 + L61 + lm_head | 312 | ≤ 220 | −90 |

Everything outside the layer, done fully, reaches only ~4.85 ms. **Beating VR needs the layer at ≤ ~50 µs: −19 µs
per layer or more.**

**Basis correction (18:5xZ).** The cycle is built from cyc8 segments, measured at the served context of 120K. There
a sliding layer costs 73.3 µs (4397 / 60), while the lr8 layer chain measures 68.0-69.5, so the gap is ~4-5
µs/layer. With draft realistic at ~300-325 (DRH: D-draft ~280 + head ~45), host ≤ 100, L0 + L61 + lm_head ≤ 220
and edges 44, a served cycle ≤ 3.69 ms leaves ≤ ~3,030 µs for 60 layers. That means **≤ 50 µs/layer on the cyc8
basis, ≈ ≤ 45-46 µs/layer on the lr8 basis.**
**Per-kind targets (audit 21:2xZ, analysis/mono_audit_1224.md §5d).** The cyc8 "73.3 per layer" is a mean over
45 sliding (~69.5) and 15 full (~85) layers; the twins were sliding-only at ctx 32768. At a 3.69 ms cycle the
layers get ~2,930-2,950 µs: **sliding ≤ ~45, full ≤ ~61**. The 3.5 ms plan: sliding ≤ ~42, full ≤ ~58. Judge
every lever per kind (screen holds report sliding and full separately; cyc8 kind split, analysis/
cyc8_layers_kindsplit.patch). Twin reader of record: analysis/mono_audit_tools/crit_b2.py.
**Update 19:5xZ (DRH, node-c [M]):** the draft hand-off forms are at a local optimum (PF1, CTS and ACTF all
killed, D2 neutral). D-draft now lands at ~330-355 + head ~45 ≈ 375-400, so the layers get ≤ ~2,940 µs:
**≤ ~49 µs/layer cyc8.** Every budget must say which basis it uses. E2EW measures the
lr8 → cyc8 delta on the same tree from R1's m0 (cyc8 layers segment / 60) against the lr8 base. No set of knobs reaches that. The 12-h knob book is −9 µs/layer mid, and history
realizes 0.57 of that. Each lane now owes a **VR-path layer design**:
- A per-step budget, one row per serial step that remains (cross-GPU rounds, device hand-offs, compute, skew), each
  priced at measured in-kernel costs: XGMI 4.1-5.8 µs, device hop 1.3-3.4 µs, bytes at 16.5 TB/s, skew from the
  traced twin. The rows must sum to ≤ 50 µs/layer at realistic (not best-case) prices.
- The structural moves it takes, e.g. 4 → 2 cross-GPU rounds, half the device hand-offs fused, expert skew
  → ≤ 2 µs.
- Milestones, each an np8 kit that removes whole steps with [E] ≥ 3 µs/layer, plus the build order.
Knob tuning stops. A knob reaches np8 only as part of a milestone. Small items are no longer iterated alone.

## 1. Directions map and the gate rule
- Each task YAML is one direction. Add `share` = its measured µs/layer and µs/cycle (×60 layers; cycle 5.40 ms
  [M C8E]), `floor_pure` and `ceiling_realistic` (two numbers; say which one `bar` uses), and `status`:
  open | done | below_floor | killed.
- Unit conversion: 1 µs/layer ≈ 60 µs/cycle ≈ 1.1% of the cycle ≈ +8 tok/s/user at P90.
- A direction stays open only while (remaining gap) × (plausible fraction) ≥ 1 µs/layer.
- **np8 entry bar (user 12-24 18:5xZ: "收益太小的需要继续迭代优化，不要反复8卡测试").** An np8 arm needs a
  predicted gain (mid of its [E] range) ≥ 1.0 µs/layer, or ≥ 60 µs/cycle for draft/host items. Below that the
  candidate does NOT go to np8. The lane keeps iterating it off np8 until the prediction clears the bar:
  workstation ISA / CPU gate, node-c single-GPU component microbench (npes-1 chain, the row it attacks), trace
  read-outs, redesign, or merging into a structural change.
- A bundle of bitwise parts may enter np8 once, if its summed mid [E] ≥ the bar and each part's own component
  already moved off np8 (as_predicted on node-c / ISA).
- No np8 re-tests: a candidate whose np8 result came in below the bar returns to np8 only with a new mechanism
  that predicts ≥ 1.0 µs/layer more than it measured. A parameter tweak is not a new mechanism.
- Control or attribution arms with [E] ≈ 0 (e.g. an unstaged twin) do not take np8 slots. Attribute from the
  traced twin rows instead.
- Close a direction as done (measured vs floor, unit), below_floor (what is left < 1 µs/layer) or killed
  (evidence id). Reopen only with a new measurement.

## 2. Iteration record (one candidates.jsonl row per candidate per level)
Required fields: `t` (real `date -u`), `id`, `intent` (WIN | FIX | LEARN | PROBE | MEASURE), `direction` (task id),
`row` (the profile row attacked, with its [M]), `E` (predicted µs/layer), `microbench`
{component, unit, before, after, predicted, as_predicted, evidence}, `level` (L0..L4, host), `M`, `noise` (A-A of
that hold), `verdict` (KEEP | REVERT | LEARN | INVALID | CLOSED), `failed_runs` (every failed run of this
candidate, none omitted), `ledger` (ids touched).
- `as_predicted` = the named row moved by about [E] in the traced twin AND the untraced layer moved. A win whose
  row did not move is a LEARN until explained.

## 3. Knowledge ledger: race/<LANE>/ledger.jsonl
One line per finding: `id`, `type` FACT | UNKNOWN | ASSUMPTION, `claim` (numbers + shape), `evidence`,
`instrument`, `falsifier`, `revisit_if`, `status` open | closed, `gates` (directions it blocks), `cost_est_min`,
`amdahl_share`, `scope` (np8 TEP8 4+4, node pair, image, ctx, word md5). A later line with the same id resolves
it. Close or correct an entry in the first turn that learns the answer, including off-loop findings.
Before booking any candidate: consult the ledger, the closed lists and the KernelForge optimization log; mark the
candidate `new` or `reopened(<evidence>)`.

## 4. Profile loop: hop ledger, not bytes
- From every traced twin, build the critical-path table: segment, start/end (per-CTA medians, XCD-aligned),
  kind (HBM | XGMI | device hop | compute), measured µs, floor (bytes / 16.5 TB/s; 2.0 µs a relaxed XGMI push;
  ~1 µs a device hop). In-kernel under load a cross-GPU hop costs 4.1-5.8 µs and a device hop 1.3-3.4 µs
  whatever the size: price hop removal and fusion in those, never in bytes.
- Before shortening one branch, find every near-critical chain: inject a debug delay into the parallel branch
  (delay knob, trace build only) and see whether the layer moves.
- A hop removal that replicates work goes ahead only if the replicated work on the gating CTAs is clearly shorter
  than the hop's measured cost.
- Trace stamps inflate (tracer ~2% at np8; stamps can stall stores): confirm every trace finding with the
  untraced A/B.

## 4b. Where iteration runs (user 12-24 19:5xZ: "做kernel迭代需要8卡，直接放在8卡上做…不要经过1p1g中转")
- Every kernel timing and correctness run happens on np8. **No 1-process-1-GPU (npes-1, node-c GPU) step** for any
  kernel item, mono or draft: no npes-1 chain / graph / ABBA, neither as a gate nor as "off-np8 iteration".
- The CPU compile gate stays (canon build, VGPR, spill, LDO, PFCHECK, 5 s deadline). It is not a GPU test. Run
  it on node-c's CPU in parallel with a timed np8 hold, or in the pod build window, whichever comes first.
- Small items are not iterated on one GPU. They are designed into a structural candidate on CPU (ISA, trace
  read-outs, budget rows) and measured on np8 as part of it. The np8 entry bar (§1) still applies.
- Make np8 holds short and frequent: one lane per slot, ~15-25 min (strict chain + ABBA + twin), caches built in
  the previous build window, lanes in rotation.
- **Submit through the gpulock queue (user 12-24 19:5xZ: "都用gpulock 提交任务，可以提高gpu 利用率").** Once its CPU
  gate passes, each lane writes its own job spec into tp4mono/xnode/queue/ (pair pairA until 02:05Z; pod =
  11+12 after 02:30Z), following TP8S2's template. A runner loop takes the next job as soon as the GPUs free up.
  Builds are queued jobs too, so a compile never overlaps a timed step. TP8S2 owns the queue: gates, incidents,
  results.

## 5. Gates (KernelForge §8 adapted to tonight's ladder)
1. ISA identity: with every new knob off, objects == parent (already: strict SITES / LAYOUT / md5).
2. Arm check: arm object md5 != base, no KEYSRC override line, env word == the claim. Else the arm is INVALID.
3. Timing: np8 ABBA, slowest-rank median, same-hold base. Report the A-A of that hold. Below ~0.7 µs/layer, or
   below 2× A-A, the result is noise.
4. New kernel code (not knob-only), before it enters a train: 30 back-to-back eager launches with 0 give-ups;
   adversarial routing (nu 58-64, 8 rows sharing one expert); the build-time task-split capacity check for every
   nu in 1..64.
5. E2E (trains only): zero give-ups / deadline faults in the window. One give-up reverts, whatever the speed.

## 6. Critic (E2EW), before a result goes on LEADERBOARD.md as KEEP
Four checks: (1) the kit/diff implements the claim (arm md5, env word, no KEYSRC); (2) the intent is honest (bitwise
claim == digests; non-bitwise only for approved deviations #1-#3); (3) the measurement matches the predicted
mechanism (named row moved in the twin, layer moved untraced, about [E]); (4) health: no new fault lines, no
give-ups, all failed runs listed. The critic can only downgrade (KEEP -> LEARN / INVALID), never create a KEEP.

## 7. Driver policy per lane
- A WIN names an open direction. Moving to another direction first closes the current one (§1).
- At most 2 consecutive PROBE/LEARN candidates. After 3 non-improving candidates on a direction: a structural
  hypothesis from the latest critical-path table, or report to main.
- A sub-bar candidate is a measured LEARN, not a lost slot. A lane may carry several candidate rounds.
- A miss gets an implementation-vs-method call: ≥2 checks (ISA diff + an alternative form), ≤3 rewrites, then
  CLOSED.
