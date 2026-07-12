# Research Layer

> **2026-07 update.** The 'later phases' this document anticipated are now
> implemented: trace schema v2 persists full feature vectors (immutable
> decision records + a separate game/outcome table), the replay exporter
> reconstructs both seats with an online==offline verification gate, the
> promotion gate is the versioned intersection-union test with interim/
> confirmation phases and provenance-checked baselines (compat_hash_v2),
> teacher qualification is a paired-manifest comparison, and locked-tier
> (iono) consultations are ledgered in `research/records/`. See
> [learned-policy-architecture.md](learned-policy-architecture.md) and ADRs
> 0006/0008/0009/0010/0011.

`research/` is the automated lab around `src/pokemon_tcg_ai`. It exists to
answer one question repeatedly:

```text
Is this policy, config, or patch actually better across opponents, seats, decks, and seeds?
```

The research layer must not own game rules, feature computation, card models, or
policy internals. Those stay in `src/pokemon_tcg_ai`. Research owns schedules,
arena orchestration, normalized traces, loss mining, reports, gates, and
archives.

## Boundary

```mermaid
flowchart LR
    subgraph Core["src/pokemon_tcg_ai"]
        Models["models.py"]
        CardDB["card_db.py"]
        State["state.py"]
        Actions["actions.py"]
        Features["features.py"]
        Registry["features_registry.py"]
        Policy["policy.py"]
        Decks["decks.py"]
    end

    subgraph LowEval["low-level eval"]
        Battles["scripts/run_battles.py"]
        Kaggle["kaggle_agents/*"]
        Shim["cg/api.py"]
        EvalOut["outputs/evals/*"]
    end

    subgraph Research["research"]
        Configs["configs/*"]
        Runners["runners/*"]
        Stores["stores/*"]
        Analysis["analysis/*"]
        Leaderboard["stores/leaderboard_store.py"]
        ResearchOut["outputs/research/*"]
    end

    Battles --> Core
    Battles --> Kaggle
    Kaggle --> Shim
    Battles --> EvalOut

    Configs --> Runners
    Runners --> Battles
    EvalOut --> Stores
    Runners --> Stores
    Stores --> Analysis
    Analysis --> ResearchOut
    Leaderboard --> ResearchOut

    Core -. "must not import" .-> Research
    Core -. "must not import" .-> LowEval
```

Important boundaries:

- `src/pokemon_tcg_ai` must not import `research`, `scripts`, `kaggle_agents`,
  `kaggle_environments`, or YAML.
- `kaggle_agents/` remains top-level for now to avoid breaking existing imports
  and historical evals. Research configs reference it.
- `scripts/run_battles.py` remains the stable low-level evaluator. Research
  wraps it instead of rewriting it.
- `outputs/evals/*` are historical/source artifacts. Research analysis writes
  to `outputs/research/analysis/<legacy_run_name>/` instead of mutating them.

## Folder Map

```text
research/
  configs/
    experiments/          # run definitions such as smoke_v1.yaml
    opponents/            # named opponent/deck pools
    gates/                # promotion/rejection thresholds
    decks/                # generated research deck corpus and coverage report
    policy_search_spaces/ # reserved for later config search
  runners/
    matchmaker.py         # expands experiment configs into explicit MatchSpec rows
    arena.py              # invokes scripts/run_battles.py and combines summaries
    scheduler.py          # small schedule helpers
  stores/
    trace_store.py        # GameRecord and DecisionTrace normalization
    leaderboard_store.py  # accepted/rejected/inconclusive records
  analysis/
    matchup_report.py     # metrics and matchup summaries
    loss_taxonomy.py      # heuristic suspect labels
    decision_miner.py     # suspicious decision ranking
    regression_report.py  # baseline comparison helper
```

User-facing entrypoints:

```text
scripts/analyze_losses.py
scripts/generate_research_decks.py
scripts/mine_unknown_actions.py
scripts/run_research_loop.py
```

## Analyze Existing Evals

Use this when you already have an `outputs/evals/*` run:

```bash
python3 scripts/analyze_losses.py --run outputs/evals/v1_policy_tuned_vs_dragapult_ex_50
```

The script writes:

```text
outputs/research/analysis/<legacy_run_name>/
  games.jsonl
  metrics.json
  summary.json
  traces/
    decisions.jsonl
  reports/
    diagnostic_report.md
    loss_taxonomy.json
    suspicious_decisions.csv
```

This path is intentionally separate from the legacy eval. It lets old runs stay
as immutable source material while analysis can be regenerated.

If no `p0_policy.jsonl` or `p1_policy.jsonl` files exist, analysis still writes
summary and matchup metrics. Decision mining is marked as skipped:

```json
{
  "decision_mining": "skipped_no_policy_traces"
}
```

## Run Research Loop

Use this for a new reproducible research run:

```bash
python3 scripts/run_research_loop.py \
  --experiment research/configs/experiments/smoke_v1.yaml \
  --max-games 2
```

The smoke experiment expands opponents, seats, seeds, and decks into explicit
match specs. Each spec stores `candidate_player_index` and
`opponent_player_index`; downstream code must not infer the candidate seat only
from `p0`/`p1` filenames.

The script writes:

```text
outputs/research/<run_id>/
  manifest.json
  summary.csv
  summary.json
  metrics.json
  gate_result.json
  games.jsonl
  games/<game_id>/
    arena_command.json
    summary.json
    summary.csv
    battle_0001/
      meta.json
      replay.json
      visualize.json
      p0_policy.jsonl or p1_policy.jsonl
  traces/
    decisions.jsonl
  reports/
    diagnostic_report.md
    loss_taxonomy.json
    suspicious_decisions.csv
```

On Linux, the arena runs `scripts/run_battles.py` with the local Python
environment by default. On macOS and other non-Linux hosts, the arena uses the
Linux CABT Docker runtime by default because the CABT native extension is
platform-specific.

Runtime selection is controlled by environment variables:

```text
POKEMON_CABT_RUNNER=auto|local|docker
POKEMON_CABT_PYTHON=/path/to/python
POKEMON_CABT_DOCKER_IMAGE=pokemon-cabt-dev
```

The default is `POKEMON_CABT_RUNNER=auto`, which chooses local execution on
Linux and Docker elsewhere. If Docker is unavailable, the image is missing, or
the local Python environment lacks `kaggle_environments`, the low-level
evaluator records runner errors and the research gate rejects the run with
`runner_error_rate_nonzero`. That means the evaluation environment failed, not
that the candidate policy is worse.

The `--max-games` flag is only a cap on the expanded schedule. It does not ask
the harness to create more games. For example, `--max-games 2` on
`smoke_v1.yaml` runs the first two scheduled games, while omitting it runs the
full smoke schedule.

Current caveat: `run_research_loop.py` writes low-level battle summaries and
then writes analysis outputs into the same run directory. That means the
run-level `summary.json` is currently an analysis summary after the run
finishes, while `summary.csv`, `games/<game_id>/summary.json`,
`games.jsonl`, `metrics.json`, traces, and reports remain the reliable
artifacts. Prefer `outputs/research/analysis/<legacy_run_name>/` for
post-hoc analysis of legacy evals.

## Research Deck Corpus

The core deck contract stays simple: a deck file is 60 lines of card IDs and is
validated by `src/pokemon_tcg_ai/decks.py`. Research owns a generated static
corpus on top of that format:

```text
research/configs/decks/
  index.yaml
  coverage_report.md
  generated/
    quality/
    coverage/
```

Generate or validate the corpus with:

```bash
PYTHONPATH=src python3 scripts/generate_research_decks.py
PYTHONPATH=src python3 scripts/generate_research_decks.py --check
```

Current corpus:

```text
quality_decks: 30
coverage_decks: 134
total_cards_in_db: 1267
covered_cards: 1267
uncovered_cards: 0
invalid_decks: 0
```

Quality decks are coherent benchmark decks. Coverage decks are also standard
60-card decks with sensible shells, but they intentionally rotate through
less-used cards so every card in the local DB appears at least once.

Experiment configs can use a deck manifest:

```yaml
candidate:
  id: v1_deck_quality
  agent: v1
  deck_manifest: research/configs/decks/index.yaml
  deck_bucket: quality
```

The matchmaker expands each selected deck into explicit matches and records
`candidate_deck_id`, `candidate_deck_bucket`, and `candidate_deck_tags` in the
manifest and summary rows. Candidate deck identity must not be inferred from
p0/p1 deck filenames.

## Data Contracts

All research-owned records include:

```json
{
  "schema_version": "research.v1"
}
```

Versioned records include manifests, metrics, leaderboard records, normalized
game records, normalized decision traces, gate results, loss labels, and matchup
rows.

### GameRecord

`GameRecord` is the normalized per-game contract in
`research/stores/trace_store.py`.

Required concepts:

- `run_id`
- `game_id`
- `candidate_player_index`
- `opponent_player_index`
- `candidate_agent`
- `opponent_agent`
- raw `statuses` and `rewards`
- seat-aware `candidate_result` and `opponent_result`
- `adjudicated_result`
- replay and visualize paths when available
- original raw summary row

Candidate result values:

```text
clean_win
clean_loss
draw
our_error
opponent_error
unknown
runner_error
```

Opponent errors are not clean candidate wins. For example, a game with
`statuses == ["DONE", "ERROR"]` and the candidate in seat 0 records
`candidate_result == "opponent_error"`, even if the pre-error board adjudication
favored the candidate.

### DecisionTrace

`DecisionTrace` is the normalized policy-decision contract. It is designed to
bridge policy debugging now and ML training later.

Important fields:

- `run_id`
- `game_id`
- `policy_id`
- `player_index`
- `decision_index`
- `turn`
- `select_type`
- `context`
- `state_features`
- `action_features`
- `ranked_actions`
- `chosen_index`
- `legal_count`
- `final_reward`
- `clean_result`
- `replay_path`

Legacy traces may not have state/action feature dictionaries. In that case:

```json
{
  "state_features": {},
  "action_features": []
}
```

Analysis must continue with partial data.

## Metrics

The MVP metrics separate clean outcomes from noisy outcomes:

```text
clean_win_rate
clean_loss_rate
our_error_rate
opponent_error_rate
runner_error_rate
unknown_result_rate
adjudicated_win_rate
```

Other metrics include suspect-label aggregates and decision-ranking signals:

```text
avg_prizes_taken
avg_prizes_allowed
avg_steps_to_clean_win
avg_steps_to_clean_loss
missed_lethal_count
missed_final_prize_count
board_wipe_losses
dead_hand_losses
bad_discard_suspects
bad_promote_suspects
bad_search_pick_suspects
unknown_action_kind_count
unknown_context_count
policy_tie_rate
near_tie_rate
top_score_first_diff_index_counts
top_score_first_diff_name_counts
```

Counts such as `missed_lethal_count`, `bad_promote_suspects`, and
`board_wipe_losses` are counts of heuristic suspect labels. They are useful for
triage, but they are not proven root-cause counts.

Replay-derived metrics are optional in Phase 1. If replay/adjudication fields
are missing, metrics should record `null` or `false` and continue.

For lexicographic policy tuples, the MVP stores exact-tie and first-difference
information instead of pretending the tuple has a single reliable numeric
margin.

## Heuristic Suspect Labels

Loss taxonomy labels are heuristic suspects unless proven. Every label includes
confidence and a reason string:

```json
{
  "label": "MISSED_LETHAL",
  "confidence": 0.55,
  "reason": "an alternative had lethal/prize reasons that the chosen action lacked"
}
```

Reports should phrase labels like this:

```text
Suspected BAD_PROMOTION, confidence 0.35, reason: promotion/switch context occurred in an eventual non-win
```

Current suspect labels:

```text
MISSED_LETHAL
MISSED_PRIZE
LOST_TO_BOARD_WIPE
OVERDEVELOPED_INSTEAD_OF_ATTACKING
BAD_ENERGY_ATTACH
BAD_PROMOTION
BAD_DISCARD
BAD_SEARCH_PICK
HAND_DEADLOCK
UNKNOWN_ACTION_CONTEXT
INFRA_ERROR
OPPONENT_ERROR
```

These labels are meant to direct investigation, not to prove causality. Avoid
wording such as “lost because BAD_PROMOTION.”

## Decision Mining

Decision mining scans candidate decisions in losses, errors, and unknown games.
It prioritizes decisions where:

- an alternative had prize/lethal reasons that the chosen action lacked
- the policy developed or drew instead of using an attack payoff
- action context or kind was unknown
- the top two policy scores tied or nearly tied
- a heuristic suspect label points at that decision

The top suspicious rows are written to:

```text
reports/suspicious_decisions.csv
```

The report includes game id, turn, decision index, context, chosen action, top
alternatives, reasons, state summary when available, eventual outcome,
suspected label, suspect confidence, suspect reason, and replay path. The
`suspicion_score` ranks decisions for review; it is not causal confidence.

## Unknown Action Mining

Unknown CABT action tuples mostly appear around card effects. Do not rely on
manual ad-hoc searches forever. Use:

```bash
PYTHONPATH=src python3 scripts/mine_unknown_actions.py outputs/research/<run_id>
```

The miner:

- scans `p*_policy.jsonl` traces
- reparses ranked actions through the current `actions.py`
- reports only tuples that are still unresolved
- greedily chooses the smallest replay set that covers the unresolved tuples
- renders HTML replay viewers for those selected battles
- reports old `kind=unknown` rows that are now fixed by the current parser

After the July 2026 deck sweeps, all previously observed unknown rows reparse
to named action kinds:

```text
legacy_unknown_total: 21968
legacy_fixed_total: 21968
unresolved_total: 0
```

The next tracing upgrade should record the triggering card/effect text in
policy JSONL. The current miner can find the tuple and replay, but it cannot
always infer the exact source card from the policy trace alone.

## Promotion Gate

The MVP gate is deliberately simple:

```text
reject if runner_error_rate > 0
reject if our_error_rate > 0
reject if unknown_result_rate > 0.2
reject if no clean wins and no baseline comparison exists
otherwise archive as inconclusive until baseline comparison is implemented
```

This is not the final gate. SPRT-style promotion, holdout comparisons, and
population archives are later phases. The first job is to make every run
reproducible and debuggable.

## Current Commands

```bash
python3 -m unittest
python3 scripts/validate_domain.py --skip-steps
python3 scripts/analyze_losses.py --run outputs/evals/v1_policy_tuned_vs_dragapult_ex_50
PYTHONPATH=src python3 scripts/generate_research_decks.py --check
PYTHONPATH=src python3 scripts/mine_unknown_actions.py outputs/research/<run_id>
python3 scripts/run_research_loop.py --experiment research/configs/experiments/smoke_v1.yaml --max-games 2
python3 scripts/run_research_loop.py --experiment research/configs/experiments/smoke_v1.yaml
python3 scripts/run_research_loop.py --experiment research/configs/experiments/kaggle_50_each_v1.yaml
```

Recommended workflow:

1. Run the tiny smoke cap first:

   ```bash
   python3 scripts/run_research_loop.py --experiment research/configs/experiments/smoke_v1.yaml --max-games 2
   ```

2. If `runner_error_rate` is `0.0`, run the full smoke schedule:

   ```bash
   python3 scripts/run_research_loop.py --experiment research/configs/experiments/smoke_v1.yaml
   ```

3. If full smoke is clean, run the 200-game Kaggle training experiment:

   ```bash
   python3 scripts/run_research_loop.py --experiment research/configs/experiments/kaggle_50_each_v1.yaml
   ```

4. For generated deck coverage, run the quality and coverage deck sweeps:

   ```bash
   python3 scripts/run_research_loop.py --experiment research/configs/experiments/deck_quality_v1.yaml
   python3 scripts/run_research_loop.py --experiment research/configs/experiments/deck_coverage_v1.yaml
   ```

   Expected schedules:

   ```text
   deck_quality_v1: 30 decks x 4 opponents x 2 seats = 240 games
   deck_coverage_v1: 134 decks x 4 opponents x 1 candidate seat = 536 games
   ```

For `kaggle_50_each_v1.yaml`, the expected schedule is:

```text
4 opponents x 25 seeds x 2 candidate seats x 1 game_per_matchup = 200 games
```

Start review with:

```text
outputs/research/<run_id>/metrics.json
outputs/research/<run_id>/reports/diagnostic_report.md
outputs/research/<run_id>/reports/suspicious_decisions.csv
outputs/research/<run_id>/summary.csv
outputs/research/<run_id>/manifest.json
```

## Future Work

Do not implement core policy interface changes or policy search until the Phase
1 analyzer and Phase 2 runner acceptance commands pass.

Later phases:

1. Add richer tracing from core policy scoring so new traces include full
   state/action feature dictionaries.
2. Add a backward-compatible `ActionPredictor` protocol and policy input helper.
3. Add config-only policy search spaces.
4. Add true feature ablation once weighted/context policy configs exist.
5. Add Optuna/LLM patch proposers only after gates, archives, and boundary tests
   are reliable.
