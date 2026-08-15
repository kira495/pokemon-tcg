# Heuristic discovery v1

This evaluation is an idea-discovery campaign for the `strategic` heuristic,
not a search comparison and not a single aggregate leaderboard. It freezes the
deck assignments, repetitions, seats, trace format, and ten unused holdout
policy seeds before any results are examined.

The authoritative plan is
`configs/evaluation/heuristic_discovery_v1.json`. Its fingerprint prevents a
schedule change from being mistaken for another result from the same study.
`strategic_search` is explicitly excluded.

## Schedule

| suite | purpose | games |
| --- | --- | ---: |
| `mirror_random` | eight same-deck floor matchups, ten repetitions, both seats | 160 |
| `mirror_generic` | eight same-deck generalist matchups, ten repetitions, both seats | 160 |
| `cross_style_ring_generic` | eight adjacent cross-style matchups, ten repetitions, both seats | 160 |
| `native_specialist_mirror` | all eleven specialists on their native decks, ten repetitions, both seats | 220 |
| `first_floor` | eight same-deck smoke matchups, one repetition, both seats | 16 |
| `cross_archetype_discovery` | eight candidate decks versus six representative native specialists, three repetitions, both seats | 288 |
| **Total** | | **1,004** |

Native mirrors give `strategic` and the specialist the specialist's native
deck. They are the cleanest available policy-quality comparison. Cross-
archetype games give `strategic` one of the frozen eight generalization decks
while the specialist retains its native deck; they measure practical matchup
performance and are reported separately because deck effects are confounded
with policy effects.

Policy seeds 100 through 109 are reserved and never appear in discovery jobs.
They are the first holdout labels for confirming future heuristic changes.
CABT does not expose simulator RNG control, so policy-seed and seat matching
must not be described as common-random-number pairing.

## Prepare without running games

```bash
PYTHONPATH=src:. .venv/bin/python scripts/arena/run_heuristic_discovery.py \
  --prepare-only \
  --out outputs/heuristic/discovery-v1
```

Preparation validates all deck lists and writes the immutable execution
manifest. It does not start CABT.

## Execute or resume

```bash
PYTHONPATH=src:. .venv/bin/python scripts/arena/run_heuristic_discovery.py \
  --resume \
  --workers 7 \
  --out outputs/heuristic/discovery-v1
```

Workers use spawned processes for native-library isolation. Results and full
heuristic decision traces are append-only per worker. A crash or timeout loses
at most the in-flight attempt, and `--resume` schedules only unfinished jobs.
The discovery runner allows 300 seconds per trace-heavy game before invoking
the watchdog; this is an execution-health limit, not a CABT episode limit.
Use `--max-matches N` for a bounded partial run; it does not alter the frozen
manifest.

Reports can be regenerated without playing games:

```bash
PYTHONPATH=src:. .venv/bin/python scripts/arena/run_heuristic_discovery.py \
  --resume --report-only \
  --out outputs/heuristic/discovery-v1
```

Terminal worker failures have no played outcome. If a reviewed timeout limit
was too low, retry only those frozen jobs with a higher global attempt ceiling:

```bash
PYTHONPATH=src:. .venv/bin/python scripts/arena/run_heuristic_discovery.py \
  --resume --retry-terminal-failures --max-attempts 3 \
  --match-timeout 600 --workers 1 \
  --out outputs/heuristic/discovery-v1
```

This option never retries a played legal or illegal game. Its next attempt
index continues from the append-only history.

## Outputs

- `manifest.json`: immutable 1,004-job execution identity.
- `results-*.jsonl`: append-only attempts and game telemetry.
- `traces-*.jsonl.gz`: compressed, authenticated, job-associated decision
  traces. Legacy uncompressed trace shards from an interrupted run remain
  readable.
- `report.json`: machine-readable health, suites, matchup cells, deck,
  opponent, seat, terminal-reason, latency, trace-category, comparator,
  transition-coverage, and component-availability summaries.
- `report.md`: compact human-readable report, led by the weakest cells.
- `review_queue.json`: deterministic samples of up to ten losses and five wins
  per matchup cell, with empty human-review fields.

The primary strength statistic is macro matchup-cell score rate, which gives
each matchup cell equal weight. Raw pooled win rate must not dominate the
analysis because suites and match lengths differ. Every report also preserves
seat-specific results and Wilson win-rate intervals.

## Improvement loop

1. Rank matchup cells by score rate and inspect legality, seat gaps, terminal
   reason, game length, and candidate telemetry.
2. Review the queued losses alongside a smaller win sample. Mark the first
   materially bad decision rather than the final losing action.
3. Classify the failure as setup, resource management, tactical, strategic, or
   robustness. Automated trace categories are routing signals, not mistake
   labels.
4. Treat specialist behavior as evidence, not ground truth.
5. Prioritize patterns repeated in at least three games and preferably across
   multiple decks or opponents.
6. Turn an accepted mistake into a focused behavioral regression case, then
   evaluate the affected matchup with fresh repetitions.
7. Run the full frozen discovery schedule for regression detection and use the
   reserved holdout seeds only for confirmation.

Search remains outside this loop until the heuristic baseline is stable.

The first completed campaign and its prioritized failure hypotheses are
recorded in `docs/evaluation/heuristic_discovery_v1_findings.md`.
