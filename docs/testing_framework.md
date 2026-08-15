# Testing and evaluation framework

This document is the operational map for validating representation changes,
heuristic decisions, generated policies, native CABT integration, arena
tournaments, and replay-derived evidence. The architecture and authority
boundaries are in [architecture.md](architecture.md); heuristic semantics are
in [heuristic_core.md](heuristic_core.md).

## Evidence ladder

Use the cheapest gate that can identify the failing layer, then move outward:

```mermaid
flowchart TB
    Contracts["Pure contracts and corpus audits"] --> Scenarios["Semantic decision cases"]
    Scenarios --> Smoke["Live CABT smoke"]
    Smoke --> Matrix["Small seat-swapped legality/telemetry matrix"]
    Matrix --> Grind["Frozen heuristic grind"]
    Matrix --> Arena["Identity-pinned arena tournament"]
    Replays["External replay extraction"] --> Reports["Versioned evidence reports"]
    Grind --> Reports
    Arena --> Reports
```

The layers answer different questions:

| Layer | What a green result establishes | What it does not establish |
| --- | --- | --- |
| Contract tests | Types, invariants, fingerprints, deterministic transforms, and fail-closed behavior match their versioned contracts. | Strategic strength in a live match. |
| Semantic scenarios | The acceptable action set, forbidden actions, required retention, and stated pairwise preferences survive metamorphic changes. | Broad matchup performance. |
| Live smoke | The installed CABT engine still agrees with parsing, linking, terminal, and lifecycle assumptions. | Policy quality. |
| Paired battle matrix | Policies complete legally and telemetry/fallback paths work across both seats. | A causal baseline-vs-search effect; CABT RNG is uncontrolled. |
| Heuristic grind | One frozen baseline-only schedule produces complete v2 traces and broad style coverage. | Search quality or common-random-number comparisons. |
| Arena tournament | A pinned participant/deck schedule completed with authenticated results and reportable matchup/seat statistics. | Counterfactual quality of unchosen actions. |
| Replay analysis | Observed ladder frequencies, outcomes, decisions, and first-player associations under recorded data. | Why an action was optimal or how another action would have performed. |

## Default pytest suite

`pytest.ini` is the source of truth for the routine suite:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  .venv/bin/python -m pytest -q
```

The current collection contains 2,943 tests. That count is informational, not
a frozen acceptance criterion; the configured suite directories and their
invariants are the contract.

| Directory | Ownership |
| --- | --- |
| `tests/unit/` | Wire protocol, observations, definitions, links, decks, beliefs, role/profile contracts, CLI, and grind-manifest identity. |
| `tests/effects/` | Effect IR schema, grammar registry, goldens, deep audit, and adversarial paraphrases. |
| `tests/audits/` | Full-corpus Effect IR/semantics, checked CABT identity, and mechanic-role manifest invariants. |
| `tests/heuristics/` | Strategic facts, transition programs, deadline probabilities, observer scopes, plan allocation/portfolio, agenda, probes, traces, planners, evaluator, and baseline. |
| `tests/policies/` | Policy contract/registry, strategic adapter, deterministic policy synthesis, plan graphs, artifact lookup, and deck binding. |
| `tests/search/` | Posterior/world selection, chance, native lifecycle, root projection, boundaries, rollout, aggregation, pipeline, and traces. |
| `tests/learning/` | Frozen datasets/features, trace bridge, priors/value models, artifacts, splits, metrics/gates, advisors, and self-play contracts. |
| `tests/scenarios/` | Semantic action acceptability, forbidden actions, partial preferences, must-retain candidates, metamorphic invariance, and search differentials. |
| `tests/arena/` | Schedule fingerprints, both-seat coverage, worker/watchdog/retry behavior, strict resume, result reconciliation, reports, and statistics. |
| `tests/replays/` | Paced/retried access, episode parsing, `t -> t+1` decisions, ingestion/deduplication, archetype labels, and ladder reports. |

Useful focused runs are:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  .venv/bin/python -m pytest -q tests/heuristics tests/scenarios

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  .venv/bin/python -m pytest -q tests/policies tests/arena tests/replays

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  .venv/bin/python -m pytest -q tests/search tests/learning

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  .venv/bin/python -m pytest -q tests/effects tests/audits
```

`tests/audits/` is deliberately part of the default run. Target it whenever
the card CSV, CABT identity snapshot, Effect IR compiler/grammar, semantic
manifest, role ontology, deck corpus, or simulator snapshot changes.

## Static drift and artifact checks

Run domain and Effect IR validation before native evaluation:

```bash
PYTHONPATH=src .venv/bin/python scripts/validation/validate_domain.py

PYTHONPATH=src .venv/bin/python scripts/validation/audit_effects.py \
  --fail-on schema --summary-json
```

Generated tournament policies are checked by re-deriving every artifact in
memory. `--check` never writes:

```bash
PYTHONPATH=src .venv/bin/python \
  scripts/development/generate_deck_policies.py --check
```

The check covers all validated tournament decks, static plan-graph validity,
definition/deck provenance, machine policy payloads, human plan documents, and
the fingerprint-keyed manifest. Any skipped or invalid deck is a gate failure;
do not silently compare a smaller corpus.

## Semantic decision framework

Strategic regressions belong in `tests/scenarios/`, not in large match
batches. A `SemanticDecisionCase` describes meaning rather than transient
prompt indices:

- acceptable semantic actions;
- explicitly forbidden actions;
- only the pairwise preferences established by the position;
- candidates that must survive role-diverse retention; and
- applicable metamorphic transforms.

The generic transforms permute prompt options, swap player seats, renumber
physical card serials, change irrelevant opponent hidden identity, add an
irrelevant legal option, and repeat deterministic evaluation. Assertions
follow semantic identity after transformation; stable CABT list positions are
not expected.

Use exact-action goldens only for forced lines. Equivalent or uncertain lines
should use acceptable sets and partial orders. Search differential cases also
record rescue, preservation, harmful override, fallback, and the closed failure
stages `candidate_retention`, `root_projection`, `chance_certificate`,
`native`, and `aggregation`. The acceptance target is zero harmful overrides,
not a high override rate.

## Live CABT gates

First verify the installed engine and representation boundary:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  .venv/bin/python scripts/development/smoke_simulator.py
```

Then run the checked small matrix. Its default is three matchups, two policy
seed labels, two seats, and two candidate arms:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  .venv/bin/python scripts/development/run_paired_battles.py \
  --pairs 2 \
  --out outputs/paired_battles/final_heuristic_vs_search.json
```

The second arm is labeled `strategic_search`, but that registered policy
currently has `search_enabled = False`; until the gate is deliberately
re-enabled, the matrix is a two-arm telemetry/legality check of the heuristic
path, not evidence about search improvement. Confirm actual search execution
from search-opportunity and trace telemetry rather than the policy label.

The report separates legal completion, invalid selection, policy callback,
telemetry integrity, fallback causes, latency, search disposition, world/chance
coverage, and analytic candidate certificates. An `episodeSteps` cutoff is
`episode_step_limit_reached`, not a legal draw.

CABT exposes no match seed through `battle_start`/`battle_select`. The harness
controls policy seed labels and swaps seats, but reports
`simulator_rng_controlled: false` and `common_random_numbers: false`.
Cross-arm win differences are diagnostic only. Rescue and harmful-override
labels require semantic cases with an external expected answer because a live
match executes only the selected branch.

## Heuristic-only grind

The frozen manifest at `configs/evaluation/heuristic_grind_v1.json` pins eight
decks, policy seeds 0–9, both seats, four suite types, 520 games, the
`strategic` candidate, explicit exclusion of `strategic_search`, and
`heuristic-decision-trace.v2.ndjson`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  .venv/bin/python scripts/development/run_paired_battles.py \
  --heuristic-manifest configs/evaluation/heuristic_grind_v1.json \
  --out outputs/grind/heuristic_grind_v1.json \
  --trace-out outputs/grind/heuristic_grind_v1.traces.ndjson
```

The run is valid only when all 520 schedule entries produce match records,
every candidate decision has one authenticated full trace, legal completion is
reported separately from fallback, and the report manifest fingerprint matches
the checked input. This is a heuristic-first evidence set; it must not be
quietly widened to search during baseline calibration.

### Heuristic discovery campaign

The successor discovery plan at
`configs/evaluation/heuristic_discovery_v1.json` preserves the 520-game core
and expands it to 1,004 games: native mirrors for all eleven specialist
policies, a minimal `first` floor, and a stratified eight-deck by six-specialist
cross-archetype panel. Policy seeds 100–109 are reserved for confirmation and
do not appear in discovery jobs.

Prepare and validate its execution manifest without starting CABT:

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/arena/run_heuristic_discovery.py \
  --prepare-only --out outputs/heuristic/discovery-v1
```

The discovery runner uses the arena's spawned-process isolation, append-only
attempt records, watchdog, and strict resume behavior. It additionally writes
full decision traces associated with job and attempt identities, matchup-cell
analysis, and a deterministic loss/win review queue. See
`docs/evaluation/heuristic_discovery_v1.md` for execution and interpretation.

## Arena tournament framework

Arena schedules are immutable, self-fingerprinting manifests. Participant
policy keys, exact 60-card decks, both-seat jobs, policy seeds, mirror/swap
conditions, step limit, and scheduling version all contribute to identity.
The `non_strategic_v1` preset is explicitly pinned and does not expand when the
registry gains a policy.

Smoke a partial schedule before a long run:

```bash
PYTHONPATH=src:. .venv/bin/python scripts/arena/run_tournament.py \
  --policies first random generic --games-per-pairing 6 --workers 2 \
  --max-matches 12 --out outputs/arena/smoke
```

Run the checked Stage-1 shape with:

```bash
PYTHONPATH=src:. .venv/bin/python scripts/arena/run_tournament.py \
  --preset non_strategic_v1 --games-per-pairing 96 --deck-plan default \
  --workers 6 --seed 20260815 --out outputs/arena/stage1-nonstrategic
```

Resume reads only the stored schedule; do not repeat scheduling flags:

```bash
PYTHONPATH=src:. .venv/bin/python scripts/arena/run_tournament.py \
  --resume --workers 6 --out outputs/arena/stage1-nonstrategic
```

Worker results are append-only per-process JSONL. The loader authenticates the
manifest fingerprint and job ID, tolerates one torn final line, reconciles only
the documented watchdog-completion race, and rejects other duplicate attempts
or corruption. Reports expose schedule health before win rates, followed by
standings, Wilson intervals, Newcombe score differences, matchup/seat tables,
telemetry, and Bradley–Terry strengths.

## Replay pipeline

Replay acquisition is the only networked part of this framework and is not a
pytest prerequisite. The access layer paces and retries requests; the ingest
layer streams daily zips into versioned Parquet episode and decision
partitions, deduplicates episode IDs, records source hashes, and owns the
`t -> t+1` action alignment.

```bash
PYTHONPATH=src:. .venv/bin/python scripts/replays/download_replays.py --latest 2
PYTHONPATH=src:. .venv/bin/python scripts/replays/ingest_replays.py --all-zips
PYTHONPATH=src:. .venv/bin/python scripts/replays/analyze_replays.py \
  --out outputs/replays/ladder
```

Keep acquisition, extraction, and analysis separate so a report can identify
its raw zip provenance and extraction version. First-player association,
archetype performance, and recorded action frequencies are observational; do
not present them as randomized or counterfactual evidence.

## Promotion and checked evidence

Do not begin a grind or tournament until default pytest, drift checks, live
smoke, semantic scenarios, and the small legality matrix are green. When a
later gate fails, return to the earliest layer that can explain the failure
instead of tuning against aggregate win rate.

Checked reports live under `docs/evaluation/<date>/`; raw per-match JSONL,
large manifests, replay zips, and Parquet extracts remain reproducible run
data. A checked report should record:

- schema/report version and input manifest fingerprint;
- exact command and participant/deck identity;
- legal completion and missing/failed-job counts before performance metrics;
- policy-seed, seat-balance, and CABT RNG-control statements;
- relevant trace/extraction versions; and
- enough provenance to reject comparisons after schedule or schema drift.

Battle win rate is an end-to-end symptom. Candidate recall, tactical proof,
plan feasibility, opponent conditioning, world coverage, native routing,
aggregation, fallback, and telemetry each have a narrower gate and should be
diagnosed there first.
