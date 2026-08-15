# Repeatable project commands

Only commands expected to remain useful during normal development live here:

- `development/build_simulator.sh`: compile and install the local CABT native
  library;
- `development/smoke_simulator.py`: play and parse one complete local match;
- `development/run_paired_battles.py`: run a small two-arm, seat-swapped policy
  battle matrix and emit machine-readable legality, search, chance, and latency
  diagnostics, or execute the frozen heuristic-only grind manifest with full
  v2 decision traces;
- `development/generate_deck_policies.py`: generate or drift-check the
  fingerprinted per-deck policy and plan artifact library;
- `arena/run_tournament.py`: build or strictly resume a fingerprinted,
  both-seat round-robin tournament and write reports;
- `arena/run_heuristic_discovery.py`: prepare, run, strictly resume, or report
  the frozen 1,004-game heuristic-only discovery campaign with job-associated
  decision traces and a deterministic failure-review queue;
- `arena/report_tournament.py`: regenerate reports from an authenticated arena
  manifest and append-only results;
- `replays/download_replays.py`, `replays/ingest_replays.py`, and
  `replays/analyze_replays.py`: acquire, extract, and analyze versioned ladder
  evidence;
- `validation/validate_deck.py`: validate a 60-card CSV deck;
- `validation/validate_domain.py`: validate definitions, identities, links,
  query vocabulary, and decks;
- `validation/audit_effects.py`: write the exhaustive Effect IR corpus report;
- `maintenance/snapshot_cabt_identity.py`: regenerate the compact native
  identity catalog; and
- `maintenance/snapshot_effect_semantics.py`: check or regenerate the frozen
  Effect IR semantic manifest.

Run Python commands with `PYTHONPATH=src .venv/bin/python`. Catalog generators
are deliberate maintenance operations; use their check/audit paths before
replacing a checked snapshot.

Historical corpus acquisition and analysis tools are archived under
`legacy/research/`.

The paired-battle harness uses the registered policies and immutable CABT
simulator directly. Every matchup runs two candidate arms against the same
`strategic` opponent: baseline `strategic` and search `strategic_search`. Both
arms use the same deck, seat, and policy-seed labels, and each arm runs both
seat assignments. The registered `strategic_search` runtime gate is currently
disabled, so the default search-labeled arm delegates to the heuristic path;
check the emitted search telemetry before interpreting it as a search run. For
a faster plumbing check, pass one matchup and override both candidate arms plus
the common opponent with lightweight policies:

```bash
PYTHONPATH=src .venv/bin/python \
  scripts/development/run_paired_battles.py \
  --baseline-policy first --search-policy first --reference-policy first \
  --matchup configs/decks/fire_test.csv configs/decks/grass_test.csv \
  --pairs 2 --out outputs/paired_battles/first_vs_first.json
```

CABT exposes no simulator seed through `battle_start`/`battle_select`. Swapped
legs and cross-arm records therefore reuse policy-seed labels, but are not
common-random-number trials. Reports always state
`simulator_rng_controlled: false` and `common_random_numbers: false`. Cross-arm
win-differential changes are diagnostic only. Rescue and harmful-override rates
remain unavailable in battle reports because CABT executes only the chosen
branch; those labels belong in semantic decision cases with an external
expected answer. An `episodeSteps` cutoff is reported as
`episode_step_limit_reached`, not as a legal draw even though Kaggle normalizes
the final statuses to `DONE`/`DONE`.

Analytic candidate-draw certificates are reported separately from native leaf
chance coverage, including attempted, certified, rejected, comparable, and
dominance counts plus rejection reasons. Their native-leaf and override
authority fields are always false. Telemetry-integrity errors are also separate
from policy callback errors and never change the action sent to CABT. Caught
search-pipeline fallbacks retain their reason, exception type, and bounded
unique error examples so a legal heuristic recovery does not hide the defect
that triggered it.
