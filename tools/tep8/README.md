# TEP8 c=1 infra snapshot (non-runnable as is)

Snapshot taken 2026-12-24 23:57:11Z (UTC) of the tooling around the TEP8 (TP8 + EP8, 2 x 4 MI455X) c=1 decode campaign:
the mb8 microbench harness, the cross-node queue / lock tools, the serving-hold chain scripts and the race-lane
analysis tools. These files were copied from a workstation work area that is not in git. They are COPIES:
the live files kept running. Host names, user ids and home paths were replaced by the variables and labels below,
so the scripts do not run as they are. Set the variables first, and check every ssh / docker line.

## Pieces (one line each)

- harn/mb8/, harn/mb8_v1d/, harn/mb8_v11d/: mb8, the np8 mono-layer A/B microbench (one xlock 2x4 step; every arm
  loaded into one process a rank, measured in turn). v1d = the cyc8-kit form (ctx 120720, mix / sl / fu graphs);
  v11d = the lr8-kit form; mb8/ = the current working copy.
- harn/tools/: mb8 helpers (mb8cmp.py result compare; mk_*.py generators of the second-pair hold / queue drafts).
- queue/xq.py: job intake for cross-node runs through the 2-node lock (spec validation, FIFO per pair, pause / resume).
- queue/q58loop.sh, queue/q1112loop.sh: serial runners of `xq.py next --pair pairA|pairB` (one job at a time).
- queue/q58watch.sh: read-only watcher of the pairA runner.
- queue/xlock.sh, queue/xlock_node.sh: two-phase cross-node GPU lock (coordinator / node side); queue/xnode_precheck.sh:
  per-node health precheck; queue/pod_open.sh: window-open helper.
- queue/TEMPLATE_pairA.md: the job-spec template for the pairA queue; queue/examples/train2_spec.json: the Train-2
  served-hold spec as queued (example).
- b11/*.sh: the serving / bench hold scripts of the TP8S kit (stage_*.sh = one hold's xlock steps; chain*.sh = pre +
  install + push + hold + collect; s2_*.sh, kc.sh-style helpers; mkmanifest*.sh = RUN_MANIFEST writers).
- b11/chain_th1_v6.sh: the Train-2 chain v6 (copied from the hidden run copy .th1run6.sh).
- b11/xl/: the xlock_a0 harness (xlock_a0.sh coordinator, xlock_node_xn1.sh node side incl. the container recipe,
  xnode_precheck.sh, s1a0.sh / xn1_s1.py fabric-error gate, dmesgw.sh).
- race/METHOD.md: the race-lane method (targets, gates, critic rules).
- race/tools/audit/crit_b2.py: critical-path reader of traced np8 twins (chain v2).
- race/tools/ATTN/, race/tools/MOE/: the attention / MoE lanes' premise and split calculators.

## Variables and labels introduced by the scrub

| name | meaning |
|---|---|
| ${NODE_A0_SSH}, ${NODE_A1_SSH} | ssh target (user@host) of node a0 / a1 |
| ${NODE_B0_SSH}, ${NODE_B1_SSH} | ssh target of node b0 / b1 |
| ${NODE_C_SSH} | ssh target of node c |
| ${NODE_IP} | a node's front-end IP (rendezvous / master address) |
| ${WS} | the workstation work area root (this snapshot's source root) |
| ${HOME}, ${USER}, ${SSH_USER} | the workstation / node user's home and user id |
| ${FORK_OWNER} | owner of the git fork |
| ${HOST_DOMAIN} | the nodes' DNS suffix (stripped for display only) |
| node-a0 / node-a1 | the 2 x 4 MI455X pair used for the TEP8 runs of 12-24 evening (node 0 / node 1) |
| node-b0 / node-b1 | the second 2 x 4 pair |
| node-c | the 1-GPU CPU-gate / loopback box |
| node-e*, node-d, node-f | other single nodes named in comments |
| pairA / pairB | queue pair names (a0 + a1 / b0 + b1); "58" / "1112" in file names keep the old pair tags |
| pod | the node family of pairs A and B |
| user-r, user-y, user-x, user-d, user-l | other users of the shared nodes (foreign-job filters) |
| ROCm-ticket | a ticket id that was dropped |

## Source paths (relative to ${WS})

- harn/ <- tp4mono/campaign/lanes/HARN/{mb8,mb8_v1d,mb8_v11d,tools}
- queue/ <- tp4mono/xnode/{xq.py,q58loop.sh,q1112loop.sh,q58watch.sh,xlock.sh,xlock_node.sh,xnode_precheck.sh,pod_open.sh},
  tp4mono/xnode/queue/TEMPLATE_pairA.md, tp4mono/xnode/queue/active/TRAIN2_0010.json
- b11/ <- tp4mono/campaign/lanes/TP8S/kit/b11/*.sh (+ .th1run6.sh); b11/xl/ <- tp4mono/campaign/lanes/TP8S/kit/a0/xl/
- race/ <- analysis/mono_audit_tools/crit_b2.py, tp4mono/campaign/tep8/race/METHOD.md, tp4mono/campaign/tep8/race/{ATTN,MOE}/tools

Not included: logs, results, expect lists, tarballs, caches, backups (.bak / .pre_*), outputs, files over 1 MB.
MANIFEST.md5 lists the md5 of every file in this snapshot (after the scrub).
