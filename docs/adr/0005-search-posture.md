# ADR-0005: Search posture

Status: Accepted (2026-07)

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
