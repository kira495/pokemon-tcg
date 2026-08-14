# Evaluation artifacts — 2026-08-15

Checked-in evidence for
[`docs/insights/arena_stage1_and_ladder_2026-08-15.md`](../../insights/arena_stage1_and_ladder_2026-08-15.md).
Reports are copied verbatim from the gitignored `outputs/` tree; the raw
per-match JSONL, the 9.1 MB job manifest, and the 1.5 GB replay corpus are
not committed because both are deterministically reproducible from the
commands below.

| file | what it is |
| --- | --- |
| `arena_stage1_report.md` / `.json` | Stage-1 round-robin: 14 non-strategic policies, 10,080 matches, `arena-tournament-report.v1` |
| `ladder_report.md` / `.json` | Kaggle ladder mining: 9,219 episodes / 1.51M decisions, `replay-ladder-report.v1` |
| `arena_throughput_bench.json` | matches/second at 7 workers, used to size the run |

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python scripts/arena/run_tournament.py \
  --preset non_strategic_v1 --games-per-pairing 96 --deck-plan default \
  --workers 6 --seed 20260815 --out outputs/arena/stage1-nonstrategic

PYTHONPATH=src:. .venv/bin/python scripts/replays/download_replays.py --latest 2
PYTHONPATH=src:. .venv/bin/python scripts/replays/ingest_replays.py --all-zips
PYTHONPATH=src:. .venv/bin/python scripts/replays/analyze_replays.py \
  --out outputs/replays/ladder
```

The tournament schedule is identity-pinned: those arguments must rebuild
manifest fingerprint
`82df68352907751caf494e6ec1094cd871137dce09a9618735e3d736a5c4d652`.
A different fingerprint means the participant set, decks, seed, or
scheduling logic changed — compare against the participant table below
before comparing results.

Match outcomes themselves are **not** reproducible run to run: CABT
exposes no simulator seed, so only policy RNG is controlled. Seat-swapped
pairs are matched labels, not common random numbers.

## Stage-1 participants (seed 20260815, 96 games per pairing, mirrors on)

| policy | deck | deck fingerprint |
| --- | --- | --- |
| abomasnow | `configs/decks/mega_abomasnow_ex.csv` | `164b63b62845…` |
| alakazam | ryotasueyoshi alakazam | `7c20268d6be8…` |
| archaludon | masamikobayashi archaludon | `9336479f911e…` |
| crustle | biohack44 crustle | `bfc98d974bf6…` |
| dragapult | zoli800 dragapult | `676849e9a1f8…` |
| first | `configs/decks/mega_lucario_ex.csv` | `fed6cd8c5627…` |
| garchomp | masamikobayashi garchomp | `18a41918a64f…` |
| generic | `configs/decks/dragapult_ex.csv` | `676849e9a1f8…` |
| iono | `configs/decks/iono.csv` | `824100dcca16…` |
| kiyotah_dragapult | zoli800 dragapult | `676849e9a1f8…` |
| kiyotah_lucario | yaroslavkholmirzayev lucario | `fed6cd8c5627…` |
| library_out | soutasakurai library-out | `19aff59257da…` |
| lucario | yaroslavkholmirzayev lucario | `fed6cd8c5627…` |
| random | `configs/decks/mega_lucario_ex.csv` | `fed6cd8c5627…` |

**Deck sharing is deliberate and changes how rows should be read.** Four
policies share the Mega Lucario list (`fed6cd8c5627`) and three share the
Dragapult list (`676849e9a1f8`), because `first`, `random`, and `generic`
have no registry default deck and were assigned one.  Consequences:

- `first` (0.292) and `random` (0.206) versus `lucario` (0.651) is a clean
  **pilot-skill control on an identical deck** — the ~0.36–0.45 score-rate
  spread is entirely decision quality.
- Pairings between deck-sharing policies are effectively mirror-deck
  games, so their matchup cells measure pilot difference only, not deck
  matchup.  Do not read them as archetype-vs-archetype evidence.
- Archetype-vs-archetype claims should come from the ladder report, or
  from a future Stage-2 `--deck-plan default_plus_swap` run.
