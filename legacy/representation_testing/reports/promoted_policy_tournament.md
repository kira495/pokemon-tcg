# Promoted-policy tournament

> Historical July 2026 result. Its runner and evaluation stack were removed;
> the command below is retained only to document how the archived report was
> produced and is not expected to run in the current tree.

This is the first complete round robin over the reviewed policy registry. It is
a deterministic regression benchmark, not a claim about general metagame
strength.

## Design

- Participants: all eight promoted policies.
- Pairings: all 28 unique combinations.
- Seeds: `101`, `202`, and `303`.
- Each seed was played twice with policy/deck pairs swapped across seats.
- Games per pairing: 6.
- Total games: 168.
- `generic` used `configs/decks/dragapult_ex.csv` as its fixed tournament deck
  because the policy is intentionally deck-agnostic.
- Match points: 3 for winning a six-game series, 1 for tying it, 0 for losing.

Reproduce or resume the tournament with:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_policy_tournament.py \
  --seeds 101 202 303 \
  --out outputs/tournament/promoted_round_robin_s3
```

The runner resumes completed games by reading their `match.json` artifacts.

## Standings

| Rank | Participant | MP | Series W-D-L | Games W-L | Win rate |
|---:|---|---:|---:|---:|---:|
| 1 | `crustle` | 18 | 6-0-1 | 34-8 | 81.0% |
| 2 | `library_out` | 14 | 4-2-1 | 29-13 | 69.0% |
| 3 | `dragapult` | 12 | 3-3-1 | 22-20 | 52.4% |
| 4 | `archaludon` | 10 | 3-1-3 | 22-20 | 52.4% |
| 5 | `lucario` | 10 | 3-1-3 | 19-23 | 45.2% |
| 6 | `garchomp` | 9 | 3-0-4 | 17-25 | 40.5% |
| 7 | `alakazam` | 6 | 2-0-5 | 15-27 | 35.7% |
| 8 | `generic` | 1 | 0-1-6 | 10-32 | 23.8% |

## Head-to-head game wins

Each cell is row wins-column wins across six games.

| Participant | Crustle | Library | Dragapult | Archaludon | Lucario | Garchomp | Alakazam | Generic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Crustle** | — | 5-1 | 6-0 | 5-1 | 5-1 | 6-0 | 1-5 | 6-0 |
| **Library-out** | 1-5 | — | 3-3 | 5-1 | 5-1 | 6-0 | 6-0 | 3-3 |
| **Dragapult** | 0-6 | 3-3 | — | 3-3 | 3-3 | 4-2 | 4-2 | 5-1 |
| **Archaludon** | 1-5 | 1-5 | 3-3 | — | 5-1 | 2-4 | 5-1 | 5-1 |
| **Lucario** | 1-5 | 1-5 | 3-3 | 1-5 | — | 4-2 | 5-1 | 4-2 |
| **Garchomp** | 0-6 | 0-6 | 2-4 | 4-2 | 2-4 | — | 4-2 | 5-1 |
| **Alakazam** | 5-1 | 0-6 | 2-4 | 1-5 | 1-5 | 2-4 | — | 4-2 |
| **Generic** | 0-6 | 3-3 | 1-5 | 1-5 | 2-4 | 1-5 | 2-4 | — |

## What the result says

Crustle was the clear winner in this seed set. It finished first under every
individual seed as well (tied for first under seed 101) and won six of seven
series. Its one strong counter was Alakazam, which beat it 5-1 despite finishing
seventh overall.

Library-out was the other stable top performer. It swept Alakazam and Garchomp,
beat Archaludon and Lucario 5-1, and lost badly only to Crustle. This makes it a
particularly valuable non-damage regression opponent.

The middle is less settled. Dragapult and Archaludon had the same 22-20 game
record, but Dragapult earned more match points by distributing those wins
across more tied/won series. Their results also moved substantially between
the three seeds. More seeds are needed before treating places three through
seven as a stable ordering.

Generic finished last with the fixed Dragapult deck. That should be interpreted
as the performance of `generic@dragapult`, not as a deck-independent statement
about the Generic policy.

## Integrity and seat audit

All 168 matches completed:

- 23,681 engine steps
- 47,362 parsed seat observations
- 23,345 recorded actions
- 221,764 typed events
- 0 policy failures
- 0 representation issues
- 0 invalid recorded actions
- 0 drawn or invalid games

Seat 0 won 90 games and seat 1 won 78 (53.6% versus 46.4%). A two-sided exact
binomial test gives `p = 0.396`, so this run does not provide strong evidence of
a global seat advantage. Seat swapping remains necessary because some
individual matchups showed much larger seat-correlated splits.

The compact summary, standings, and matchup table are stored beside this
report. Full replay and decision-trace artifacts are retained only in the
ignored `../local/outputs/` archive on the machine that ran the experiment.
