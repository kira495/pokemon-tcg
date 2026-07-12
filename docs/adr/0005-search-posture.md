# ADR-0005: Search posture

Status: Accepted (2026-07), amended 2026-07-12 (fork spike NO-GO)

## Decision
Exact simulator-backed search (MCTS, rollouts, counterfactual action values)
is UNSUPPORTED by the current public engine API and out of scope unless a
bounded feasibility spike finds a reliable cloning mechanism. This is an
evidence statement, not a permanent prohibition.

## Evidence
`libcg.so` exports only GameInitialize/BattleStart/Select/GetBattleData/
BattleFinish/VisualizeData; `BattleStart` takes 120 card ids and NO seed;
there is no clone/restore; prefix-replay branching dies on the unseeded
shuffle. Spike candidates (unscheduled, non-blocking): process forking after
reaching a decision; hidden serialization in GetBattleData buffers; a
reimplemented forward model for deterministic transitions.

## Amendment 2026-07-12: process-fork candidate is dead

A pre-registered fork spike ran to a verdict of **NO-GO**, failure class
`parent_corruption`: 17 probes, 0 crashes, fd/rss stable over a 50-cycle
soak, but `all_prefixes_match_control: false` and `no_parent_corruption:
false` — forking a process at a decision point corrupts the parent's engine
state, so fork-based branching cannot be trusted even when children behave.
Evidence blob (content-addressed):
`models/evidence/5b0da906862bedd80fb15307965f1004e3e647dcb6a1394c71fa0cb64a8b94e1.json`
(kind `engine_fork_spike_report`). Caveat of record: the spike harness
source (`scripts/spike_engine_fork.py`) was not preserved — only a compiled
`__pycache__` artifact and the report remain; any rerun requires
re-authoring the harness against the report's phase structure.

Remaining candidates, in order:

1. **State serialization** — the spike's symbol inventory found
   `State::deserialize(BinaryReader&)` and `serial*` exports in `libcg.so`.
   A symbol string does not prove the private C++ deserializer is callable:
   spike B1 (ABI/symbol/access feasibility) must pass before spike B2
   (restore-and-branch validation, GO = bit-identical replay prefixes).
2. **Reimplemented forward model**, evaluated per transition family —
   aggregate match rates hide catastrophic rare-effect errors. Partially
   verified families still yield exact one-ply features even if unsafe for
   full search.
