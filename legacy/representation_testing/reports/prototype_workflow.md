# Archived agent-testing prototype

> Historical note: the commands and active modules described below were
> removed after the representation smoke-test phase. The measurements are
> retained as evidence, not as the current project architecture.

The short answer is: use both replays and agents, but for different jobs.

1. Recorded Kaggle replays test whether the representation can parse real
   games losslessly.
2. Live matches test whether policies can act through the representation and
   whether every decision is recorded.
3. Paired evaluations compare policies only after the first two layers pass.
4. New heuristics come after this foundation, so improvements can be measured
   instead of guessed.

## Do not mass-convert `notebook_splits`

`notebook_splits/` remains the legacy evidence corpus. Its code is never
imported or executed by the project runner. A static inventory can be produced
with:

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_notebook_agents.py \
  --out outputs/notebook_audit/catalog.json
```

The July 28 promotion pass reviewed all 286 split directories. It selected 149
callable agent sources, 110 exact source families, 101 structural source
families, 133 generated `main.py` artifacts, and 66 engine-valid generated
decks. Thirty-seven distinct source structures cleared the automatic depth
gate. These are static triage signals, not claims that every detected
entrypoint is correct or strong.

The full result lives in
[`notebook_policy_review.md`](notebook_policy_review.md) and the per-split
[`notebook_policy_review.csv`](notebook_policy_review.csv). Every directory has
a `promoted`, `hold`, `duplicate`, or `reject` verdict plus a reason. Exact
source/deck duplication is distinguished from similar code used with a
different deck.

Mass conversion would create a large, unreviewed compatibility layer around
duplicates, simple random/first-option callbacks, notebook setup code, and
deck-specific globals. Instead, port one policy at a time into
`src/pokemon_tcg_ai/policies/`, preserve its source path as provenance, give it
fresh per-match state, and verify it in live matches.

The reviewed package contains:

- `GenericHeuristicPolicy`: deck-agnostic scoring from
  `maximim-ptcg-generic-heuristic-baseline-agent`.
- `LucarioNotebookPolicy`: deck-specific attack planning from
  `yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit`.
- `DragapultTempoPolicy`: tempo/spread-damage play from
  `zoli800-top-dragapult-ex-tempo-control-agent`.
- `ArchaludonJudgePolicy`: energy acceleration and hand disruption from
  `masamikobayashi-a-sample-archaludon-75-wr-vs-my-1300-starmie`.
- `AlakazamHandPolicy`: hand-size damage planning from
  `ryotasueyoshi-rule-based-not-psychic-alakazam-best-5th`.
- `CrustleWallPolicy`: single-prize wall play from
  `biohack44-beating-the-day-2-new`.
- `CynthiaGarchompPolicy`: evolution and bench development from
  `masamikobayashi-a-sample-cynthia-garchomp-ex-deck`.
- `LibraryOutControlPolicy`: deck-out/control play from
  `soutasakurai-max-elo-1208-libraryout-w-crustle-great-tusk`.

They no longer import `cg.api`. They consume `ParsedObservation`, typed legal
options, runtime-to-definition links, and linked Effect IR IDs. Deck loading
belongs to the runner. Module globals became instance state.

The registry labels Generic and Lucario `full_canonical_port`. The other six
are `reviewed_strategy_port`: their archetype, priorities, and tactical
identity are expressed through one clean typed scoring engine, but they are not
claimed to be line-for-line translations of the monolithic notebook code.

The four separately recovered v1 teachers are documented in
[`teacher_agents.md`](teacher_agents.md). They retain their exact source behind
a tested `cg.api` compatibility boundary and are registered as
`teacher_reference`, not as additional canonical promotions.

## Policy contract

A match creates one fresh `Policy` instance per seat. The policy receives only
an actionable `ParsedObservation` and returns a `Decision` containing:

- `selected_indices`
- a ranked option list with scores and reasons
- optional diagnostics, including linked Effect IR IDs or an attack plan

The runner calls `SelectionPrompt.validate_selection`. An invalid choice or
policy exception is recorded as a policy failure; it is not silently repaired.
Representation problems and engine problems remain separately visible.

`ActionView` joins each legal option with its subject and target runtime
objects, card definitions, component candidates, and Effect IR IDs. That is the
intended input to future heuristics.

## Recorded match artifacts

Run one inspectable match:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_match.py \
  --p0 lucario --p1 generic \
  --p0-deck configs/decks/mega_lucario_ex.csv \
  --seed 2718 --out outputs/match/lucario-vs-generic
```

Each match directory contains:

- `replay.json`: Kaggle-compatible complete episode.
- `visualize.json`: native CABT visualizer frames.
- `decisions.jsonl`: policy input summary, legal options, ranking, reasons,
  selected indices, validation result, timing, and representation fingerprints.
- `match.json`: seed, policies/provenance, deck hashes, result, failures,
  protocol/definition/semantic-replay/decision-trace fingerprints, and a
  post-match representation audit.
- `viewer.html`: local decision-trace browser plus the v1-style form handoff to
  the rich HEROZ board replay.

The local engine patch makes game RNG deterministic. Repeated runs with the
same seed produce the same decisions and semantic game trajectory. Kaggle's
episode UUID and `remainingOverageTime` measurements are intentionally not
stable identifiers.

## Real replay fixtures

The downloader reads Kaggle's public daily episode index and stores a small,
reproducible sample under ignored `data/replays/raw/`:

```bash
PYTHONPATH=src .venv/bin/python scripts/download_kaggle_replays.py \
  --dates oldest latest --per-date 3
```

By default it considers 200 files for each date and chooses the smallest
episodes with a filename tie-break. This is useful for fast representation
fixtures, not for statistically representative policy evaluation.

Audit every observation and the recorded decisions:

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_replays.py \
  data/replays/raw --out outputs/replay_audit/report.json --strict
```

Kaggle stores the action for observation step `t` in the same player's cell at
step `t + 1`. `iter_recorded_decisions` owns this alignment. The audit parses
both seats for representation coverage but validates actions only for the
active seat.

The initial three-replay smoke sample covered 131 steps, 262 seat
observations, 1,052 typed events, and 125 recorded decisions with zero material
representation issues and zero invalid recorded actions.

## Evaluation

Before comparing strength, run the promotion gate:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_policy_gate.py \
  --seed 9001 --out outputs/policy_gate/reviewed_9001
```

It plays every deck-specific promoted policy against Generic in both seat
orders with the promoted source deck. The initial gate completed all 14
matches: 1,906 engine steps, 3,812 parsed seat observations, 1,878 recorded
actions, and 20,150 typed events, with zero policy failures, material
representation issues, or invalid recorded actions.

For a complete all-pairs regression tournament:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_policy_tournament.py \
  --seeds 101 202 303 \
  --out outputs/tournament/promoted_round_robin_s3
```

This produces resumable per-game artifacts plus `summary.json`,
`standings.csv`, `matchups.csv`, and `report.md`. The first 168-game result is
documented in
[`promoted_policy_tournament.md`](promoted_policy_tournament.md).

Use paired seeds so each policy/deck pair plays both seats:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_eval.py \
  --policy-a lucario --policy-b generic \
  --deck-a configs/decks/mega_lucario_ex.csv \
  --seeds 101 202 303 404 505 \
  --out outputs/eval/lucario-vs-generic
```

Every child match retains the full artifacts above. `summary.json` reports the
outcomes from policy A's perspective. A handful of matches is only a plumbing
smoke test. Strength claims need many paired seeds, confidence intervals, and
multiple decks/metagame opponents.

## What to build next

The corpus review and plumbing gate are complete. The next useful layer is a
small evaluation report over perhaps 50–100 paired seeds, followed by one
heuristic change at a time:

1. add reusable board, prize-race, attack-payability, and effect-query features
   over `ActionView`;
2. compare each change to both reviewed ports and random/first baselines;
3. use failure slices from `decisions.jsonl` and real replay coverage to choose
   the next heuristic;
4. only port another notebook when it adds a distinct policy/deck archetype or
   becomes a valuable regression opponent.
