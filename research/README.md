# Research Layer

`research/` is the lab around the clean `src/pokemon_tcg_ai` core package. It
owns eval schedules, run manifests, metrics, heuristic loss labels, decision
mining, and archives. It does not own game rules or policy feature computation.

Analyze an existing eval without mutating it:

```bash
python3 scripts/analyze_losses.py --run outputs/evals/v1_policy_tuned_vs_dragapult_ex_50
```

Run a small AutoArena smoke loop:

```bash
python3 scripts/run_research_loop.py --experiment research/configs/experiments/smoke_v1.yaml --max-games 2
```

Then run full smoke and the 200-game Kaggle training schedule:

```bash
python3 scripts/run_research_loop.py --experiment research/configs/experiments/smoke_v1.yaml
python3 scripts/run_research_loop.py --experiment research/configs/experiments/kaggle_50_each_v1.yaml
```

Generate and validate the static deck corpus:

```bash
PYTHONPATH=src python3 scripts/generate_research_decks.py
PYTHONPATH=src python3 scripts/generate_research_decks.py --check
```

The generated deck index lives at `research/configs/decks/index.yaml`.
`quality` decks are coherent benchmark decks. `coverage` decks are still valid
60-card decks, but they rotate through enough cards to cover the entire local
card DB at least once.

Run deck sweeps:

```bash
python3 scripts/run_research_loop.py --experiment research/configs/experiments/deck_quality_v1.yaml
python3 scripts/run_research_loop.py --experiment research/configs/experiments/deck_coverage_v1.yaml
```

Expected schedules:

```text
deck_quality_v1: 30 decks x 4 Kaggle opponents x 2 seats = 240 games
deck_coverage_v1: 134 decks x 4 Kaggle opponents x 1 candidate seat = 536 games
```

Mine unresolved action tuples from policy traces:

```bash
PYTHONPATH=src python3 scripts/mine_unknown_actions.py outputs/research/<run_id>
```

The miner reports only tuples still unknown to the current parser, chooses a
small replay set that covers them, and renders HTML viewers for those battles.

Legacy analysis outputs are written to `outputs/research/analysis/<legacy_run>`.
New research runs are written to `outputs/research/<run_id>`.

The arena defaults to local Python on Linux and Docker on macOS/non-Linux hosts.
Override with `POKEMON_CABT_RUNNER=local` or `POKEMON_CABT_RUNNER=docker` when
debugging the runtime. The `--max-games` flag caps an expanded schedule; it does
not increase the number of games in an experiment.

Current caveat: completed research runs overwrite run-level `summary.json` with
analysis summary. Use `summary.csv`, `games/<game_id>/summary.json`,
`games.jsonl`, `metrics.json`, and `reports/` as reliable post-run artifacts
until the run/analysis summary split is cleaned up.
