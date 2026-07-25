# Simple Baseline + Matchup Tests

> Extracted from `makthanithin__pokemon-tcg-ai-battle-1084-5-baseline.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Simple Baseline + Matchup Tests

This is a simple rule-based Mega Lucario ex baseline for the PTCG AI Battle Simulation competition.

The notebook writes `deck.csv`, writes a readable `main.py`, packages `submission.tar.gz`, and includes local matchup-test tables from my offline validation.

What changed in this version:

- baseline agent updated to `exp00014_20260617_202758`
- same compact Mega Lucario ex shell
- Crustle wall guard: avoid wasting Mega Lucario ex attacks into Crustle
- keep the non-ex Hariyama route available against Crustle
- no model weights, no internet, no external runtime dependency beyond the official competition data

<!-- notebook cell 2 -->

## 1. Deck

The deck is written as a plain 60-line `deck.csv`, which is the format expected by this simulation competition.

<!-- notebook cell 4 -->

## 2. Agent

The agent only receives legal options from the environment and returns option indices.
Most of the work is scoring legal options in a stable order. The Crustle-specific guard is intentionally small and rule-based.

<!-- notebook cell 6 -->

## 3. Build Submission Bundle

The competition expects `main.py` and `deck.csv` at the top level of `submission.tar.gz`.
The official `cg` SDK is copied from the competition input before packaging.

<!-- notebook cell 8 -->

## 4. Archive Check

<!-- notebook cell 10 -->

## 5. Matchup Tests

These are local validation tables, not official leaderboard results.

Summary embedded from local runs:

- Crustle confirmation: `output/diagnostic_exp13_crustle_skip_ex_wall_public13_confirm_100_20260617_000001/summary/matchup_summary.csv`
- Public21 selected gate: `output/diagnostic_exp15_public21_selected_30_20260619_000001/summary/matchup_summary.csv`
- exp14 validation metric: `Crustle matchup win rate with public13 guarded regression review`
- Crustle matchup improvement in 100-game confirmation: `0.47` -> `0.77`
- Public21 selected mean win rate for exp14 rows: `0.7092`

<!-- notebook cell 12 -->

## 6. Small Smoke Test

This is only a quick local sanity check against a random agent. The real validation is the matchup table above and the Kaggle validation episode after submission.
