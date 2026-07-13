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

## Amendment 2026-07-13: serialization DEAD (B1 NO-GO); forward model PARTIAL-GO (C)

**Spike B1 — serialization feasibility: NO-GO** (evidence
`models/evidence/6c6d16e87ad4….json`, kind `spike_b1_serialization`).
Parsing the ELF symbol tables directly (no binutils in the image; pure-Python
in `research/spikes/spike_b1_serialization.py`): `State::deserialize` is
present in the full `.symtab` (617 symbols — the object is NOT stripped of
locals) but ABSENT from the 99-entry `.dynsym`, so it is an internal symbol
`dlsym` cannot resolve — uncallable via the shipped ABI. The `serial*` names
were never symbols at all: they are `.rodata` strings the fork spike's
`strings` scan surfaced (confirming "a symbol string proves nothing"). Only
`GetBattleData` is a genuine exported callable. Restore-and-branch via the
deserializer is unreachable; **spike B2 is foreclosed** and is not attempted.

**Spike C — reimplemented forward model per family: PARTIAL-GO** (evidence
`models/evidence/6c602eb37d56….json`, kind `spike_c_forward_model`;
`research/spikes/spike_c_forward_model.py`, tests `tests/test_spike_c.py`).
Over 18,507 recorded within-turn transitions (240 games), the deterministic
post-conditions of two families hold at **100%**: **attach** (1796/1796) and
**evolve** (676/676) — both touch only the visible board, no deck. `play`
(83.5%) and `retreat`/`end_turn` (0% under an atomicity assumption) are NOT
single-observation atomic transitions: they cascade into follow-up selects
(retreat-cost discard, play-then-draw), and deck-touching families
(draw/search) are unverifiable by design (the unseeded shuffle). The
discrimination across families is evidence the 100%s are real, not
rubber-stamps.

**Consequence:** exact one-ply lookahead features are available for the
attach and evolve families — enough to upgrade the `DERIVED_ESTIMATED`
interaction terms whose stated limitation is "effects not applied" (e.g.
`joint_attach_target_ready_after_one_exact`) into `DERIVED_EXACT`. This is a
FEATURE-QUALITY improvement, not a search capability: full simulator-backed
search remains UNSUPPORTED (B1 dead, fork dead, deck shuffle unseeded).
Whether the exact-feature upgrade is worth building is itself falsifier-gated
— it only matters once there is a model whose ceiling is the estimate
quality of those terms, which the R5 reweighting negatives show we do not yet
have.
