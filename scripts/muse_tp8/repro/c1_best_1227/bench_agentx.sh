#!/usr/bin/env bash
# AgentX c=1 over the official 3,600 s window, then the metric of record and the step time (../c1_best_1226/bench_agentx.sh).
#   AIPERF=<aiperf binary of the AgentX harness> bash bench_agentx.sh
DURATION=${DURATION:-3600} exec bash "$(dirname "${BASH_SOURCE[0]}")/../c1_best_1226/bench_agentx.sh" "$@"
