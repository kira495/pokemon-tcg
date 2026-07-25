# Basicheavyaggro

> Extracted from `basicheavyaggro.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

PTCG AI Battle Challenge — vFinal Repaired (Rules-Safe)

**Title, Scope, and Honest Objective.** This notebook is the repaired,
rules-safe successor of `pokemon-cpt.ipynb`. It builds a legal 60-card deck,
*actually* repairs it to reach a healthy Basic-Pokémon count, measures opening
consistency with an honest Monte-Carlo, generates a self-contained `main.py`
agent, validates the agent locally, packages a submission archive that contains
**only** `deck.csv` + `main.py`, and reports readiness through a *separated*
status matrix (static legality vs. strategic quality vs. opening consistency vs.
local mock vs. official cg validation vs. archive).

**What this notebook does NOT claim.** No official win-rate, leaderboard score,
or battle strength is asserted unless the official `cg` engine actually runs.
If `cg` is unavailable, that status is reported as `SKIPPED` (never `PASS`).
