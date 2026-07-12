# Pokemon TCG AI

> **2026-07 update — learned-policy layer.** The repo now includes the full
> learned-policy stack on top of the frozen v1 baseline: a policies runtime
> (`src/pokemon_tcg_ai/policies/` — hybrid learned/v1 dispatch, dual-view
> encoding, JSON model artifacts), versioned feature manifests with joint
> interaction features, a replay->dataset exporter with an online==offline
> verification gate, a pairwise linear trainer, a unified promotion gate with
> provenance-checked baselines, model experiment records, and two Kaggle
> bundle profiles. Start with
> [docs/learned-policy-architecture.md](docs/learned-policy-architecture.md)
> for the current architecture, what is experimentally validated, and what
> remains future work. Dev setup: `make setup && make test` (Python >= 3.13;
> CABT battles run in the `pokemon-cabt-dev` Docker image).

Pokemon TCG AI is a local research codebase for building, evaluating, and
debugging Pokemon TCG policies against CABT/Kaggle-style battle environments.
The repo is split into a clean reusable core package and a separate research
lab for tournaments, trace analysis, deck sweeps, and policy experiments.

## Architecture

The core package lives in `src/pokemon_tcg_ai`. It owns the stable agent logic:

- card and deck models
- card database loading
- effect taxonomy
- CABT observation parsing
- legal action normalization
- feature extraction
- baseline policy scoring
- deck validation

The research layer lives in `research/` and `scripts/`. It owns the messy,
experimental loop around the core:

- arena schedules
- Kaggle opponent evaluation
- normalized game and policy traces
- heuristic loss/suspect labels
- suspicious decision mining
- promotion gates and leaderboard records
- generated quality and coverage deck corpora

The core package should not import `research`, `scripts`, `kaggle_agents`, or
Kaggle/CABT runtime dependencies. The research layer may call into the core.

Start with:

- [Architecture](/docs/architecture.md)
- [Research Layer](/docs/research.md)
- [Research README](/research/README.md)
- [Policy Notes](/docs/policy.md)

## Repository Map

```text
src/pokemon_tcg_ai/   core models, state parsing, actions, features, policy
cg/                   compatibility shim for copied Kaggle agents
kaggle_agents/        eval-only copied Kaggle reference agents
configs/              small hand-authored decks and feature lists
research/             research configs, runners, stores, analysis, deck corpus
scripts/              CLI entrypoints for evals, research, validation, reports
tests/                unit tests for core and research behavior
docs/                 architecture, policy, and research documentation
outputs/              local generated eval/research artifacts
```

## Setup

Most commands expect the package to be importable from `src`:

```bash
PYTHONPATH=src python3 -m unittest
```

Some battle/eval commands require the CABT/Kaggle runtime dependencies used by
the local environment. If imports fail for `kaggle_environments`, fix the runtime
before trusting research results.

## Validation

Run the unit tests:

```bash
PYTHONPATH=src python3 -m unittest
```

Validate the card database, effects, evolution graph, and configured decks:

```bash
PYTHONPATH=src python3 scripts/validate_domain.py
```

Validate one deck:

```bash
PYTHONPATH=src python3 scripts/validate_deck.py configs/decks/charizard_fire.csv
```

Validate the generated research deck corpus:

```bash
PYTHONPATH=src python3 scripts/generate_research_decks.py --check
```

Expected current corpus shape:

```text
quality_decks: 30
coverage_decks: 134
uncovered_cards: 0
invalid_decks: 0
```

## Low-Level Evals

Use the low-level evaluator when you want direct CABT battle outputs without the
research wrapper:

```bash
PYTHONPATH=src python3 scripts/run_battles.py \
  --p0-kind v1 \
  --p1-kind random \
  --p0-deck configs/decks/charizard_fire.csv \
  --p1-deck configs/decks/grass_test.csv \
  --out outputs/evals/local_debug \
  --games 2 \
  --debug-policy
```

Typical outputs include `summary.csv`, `summary.json`, `run.log`, replay JSON,
visualization JSON, and optional policy JSONL traces.

Render a replay:

```bash
PYTHONPATH=src python3 scripts/render_battle.py \
  outputs/evals/local_debug/battle_0001/replay.json
```

## Research Loop

Use the research loop when you want reproducible schedules across opponents,
seats, seeds, and decks:

```bash
PYTHONPATH=src python3 scripts/run_research_loop.py \
  --experiment research/configs/experiments/smoke_v1.yaml \
  --max-games 2
```

Recommended flow:

1. Run tiny smoke with `--max-games 2`.
2. Run full smoke without `--max-games`.
3. Run larger experiments only after smoke has no runner/dependency errors.

Useful larger configs:

```bash
PYTHONPATH=src python3 scripts/run_research_loop.py \
  --experiment research/configs/experiments/kaggle_50_each_v1.yaml

PYTHONPATH=src python3 scripts/run_research_loop.py \
  --experiment research/configs/experiments/deck_quality_v1.yaml

PYTHONPATH=src python3 scripts/run_research_loop.py \
  --experiment research/configs/experiments/deck_coverage_v1.yaml
```

Research outputs land under:

```text
outputs/research/<run_id>/
  manifest.json
  metrics.json
  gate_result.json
  summary.csv
  games.jsonl
  traces/decisions.jsonl
  reports/diagnostic_report.md
  reports/suspicious_decisions.csv
```

## Loss Analysis

Analyze an existing low-level eval:

```bash
PYTHONPATH=src python3 scripts/analyze_losses.py \
  --run outputs/evals/v1_policy_tuned_vs_dragapult_ex_50
```

Analysis for legacy evals is written to
`outputs/research/analysis/<legacy_run_name>/` instead of mutating historical
`outputs/evals/*` directories.

Loss labels and decision-miner labels are heuristic suspect labels, not causal
proof. Reports should be read as investigation hints such as:

```text
suspected=BAD_PROMOTION confidence=0.35 reason=promotion/switch context occurred in an eventual non-win
```

## Unknown Action Mining

Policy traces preserve CABT action triples as `(select_type, context, raw_type)`.
Mine runs for unresolved triples and render compact debug replay sets:

```bash
PYTHONPATH=src python3 scripts/mine_unknown_actions.py \
  outputs/research/deck_quality_v1_20260707-172733 \
  outputs/research/deck_coverage_v1_20260707-174856 \
  --out outputs/research/unknown_actions/deck_sweeps_after_mapping_check
```

The goal is to keep `src/pokemon_tcg_ai/actions.py` explicit about known CABT
action contexts while preserving unknown raw payloads for future debugging.

## Research Deck Corpus

The static research deck corpus lives under `research/configs/decks/`.

- `generated/quality/`: 30 coherent benchmark decks
- `generated/coverage/`: 134 coherent coverage decks
- `index.yaml`: manifest used by research schedules
- `coverage_report.md`: card/type/subtype coverage report

Regenerate only when intentionally updating the corpus:

```bash
PYTHONPATH=src python3 scripts/generate_research_decks.py
```

Normal research runs should consume the checked-in deck files rather than
generating fresh decks on the fly.

