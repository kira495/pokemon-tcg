# Learned candidate ranker and the IS_FIRST rule — two refuted hypotheses

Date: 2026-08-16. Both changes failed their precommitted gates. Neither ships.
The IS_FIRST change was a measured regression and has been reverted.

Evidence: `/data/results/arena/ranker-ab/report.md` (1,200 games, manifest
`582497e27e8d…`, 1200/1200 legal, zero illegal selections, zero fallbacks,
zero callback errors).

## What was tested and why

The shadow corpus says candidate *generation* is not the bottleneck: retention
recall 0.988 against semantic agreement 0.366, and on `MAIN` — 62% of all
decisions — recall 1.000 against agreement 0.245. The heuristic almost always
holds the strong player's action and ranks something else above it.

Two hypotheses followed:

1. **Ranker.** A learned prior over the *existing* candidate set should recover
   part of that gap.
2. **IS_FIRST.** `deck_prefers_going_first` sent any deck holding a productive
   one-Energy Basic attack second. That branch fired on 49.7% of `IS_FIRST`
   prompts (n=384), splitting the choice 51/49, while winning seats of strong
   teams chose to go **first** on 93.0% of them (304 of 327). The ladder
   separately measures a 0.529 [0.519, 0.539] first-player win rate over 9,207
   decisive seat-games.

## Result: both fail

All four arms played the same deck (`configs/decks/dragapult_ex.csv`), so the
only difference between them is decision quality.

| policy | games | score rate | 95% CI |
| --- | ---: | ---: | --- |
| generic | 600 | 0.730 | [0.693, 0.764] |
| strategic_ranker | 600 | 0.453 | [0.414, 0.493] |
| strategic_legacy_first | 600 | 0.432 | [0.393, 0.472] |
| strategic | 600 | 0.385 | [0.347, 0.425] |

Isolated head-to-heads, n=200 each:

| comparison | score rate | 95% CI | verdict |
| --- | ---: | --- | --- |
| ranker vs its own baseline | 0.505 | [0.436, 0.574] | **no effect** — CI spans 0.50 |
| new IS_FIRST rule vs old | 0.425 | [0.359, 0.494] | **regression** — CI wholly below 0.50 |

The ranker also failed its offline gate: holdout top-1 rose 0.3455 → 0.3524
(+0.0069) against a required +0.03, and `MAIN` moved +0.0018 on n=8,281.

## Why the IS_FIRST result is the important one

The replay evidence for that change was as strong as replay evidence gets: a
93% behavioural consensus among winning strong players, a mechanically obvious
defect (the branch fired on half of all prompts), and independent ladder
support for the direction. It was still wrong.

`docs/evidence_improvement_loop.md` predicts exactly this. Replay evidence tops
out at rung 3, held-out predictive, and is *structurally incapable* of
establishing counterfactual action quality. "Strong players go first" is a fact
about their decks and their skill. It is not a claim about what our policy
should do from the same position, and the simulator disagreed.

The only reason this was caught rather than shipped is that the change was
A/B'd against an explicit control arm in the same schedule. Running the new
tree against a separately-scheduled old tree would have confounded it with
everything else in flight — the misattribution
`heuristic_discovery_v1_rerun.md` spent four campaigns untangling.

## Why the ranker failed, as far as the evidence supports

A first hypothesis — that the ranker was blind wherever the comparator ties —
was **tested and refuted**. Splitting holdout decisions by whether the
heuristic's top two candidates were exactly tied:

| context | top1-top2 | n | heuristic | ranker | delta |
| --- | --- | ---: | ---: | ---: | ---: |
| MAIN | separated | 4118 | 0.2042 | 0.2188 | +0.0146 |
| other | separated | 1108 | 0.5253 | 0.6264 | +0.1011 |
| other | tied | 765 | 0.3190 | 0.6497 | +0.3307 |

The ranker's *largest* gain is in the tied bucket. It discriminates fine where
the comparator cannot. And `MAIN` decisions are essentially never exactly tied,
so the 35.8% exact-tie rate measured across all contexts does not describe
`MAIN` at all.

What survives is narrower and duller: the ranker helps everywhere except
`MAIN`, and `MAIN` is 62% of decisions. Both policies sit near 0.20-0.22 there
against roughly nine options per prompt. That is not a weighting problem, and
it is not something a model over the evaluator's own component scores can fix.

## What this rules out

- **More planner rules.** `915a8a4` added ~2,000 lines of exactly that and moved
  `MAIN` agreement by 0.000.
- **Reweighting the comparator.** A learned ranker over the current candidate
  representation is that, done optimally, and it moved `MAIN` by +0.0018.
- **Search.** The overnight A/B recorded 1-2 overrides per ~25,000
  opportunities at 4x latency.

The remaining candidate is the candidate representation itself: what reaches
the comparator does not describe what a main-phase action does to the board.
Testing that means putting real state — hand composition, card identity, board
threat — into the vector, which is a larger piece of work than a gate cycle.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python scripts/arena/run_tournament.py \
  --policies strategic strategic_ranker generic --no-mirrors \
  --fallback-deck strategic=configs/decks/dragapult_ex.csv \
  --fallback-deck strategic_ranker=configs/decks/dragapult_ex.csv \
  --fallback-deck generic=configs/decks/dragapult_ex.csv \
  --games-per-pairing 200 --workers 24 --seed 20260816 \
  --match-timeout 1800 --max-attempts 6 --out outputs/arena/ranker-ab
```

`strategic_legacy_first` was a temporary control arm and has been removed along
with the reverted rule; reconstructing it means restoring
`legacy_deck_prefers_going_first` and a `PrimitivePlanner` subclass that binds
it, then swapping that planner into `HeuristicBaselineConfig.planners`.

## Assets left behind

- `/data/lake/rank_shadow_v1` — 111,258 traced decisions over 44 dates (14 GB),
  the first corpus here with traces on **agreements** as well as disagreements.
  `/data/ops/run_shadow.py` stores traces only for disagreements, which makes
  the 595k-row corpus unusable for training: every example would say "not what
  the heuristic picked". Resumable to 59 dates.
- `learning/encoding.py` — `encode_ranker_context` / `encode_ranker_candidate`,
  one definition shared by offline distillation and the online advisor, with
  parity verified on 40 live decisions.
- `learning/advisors.py` — `RankerCandidatePriorAdvisor`.
- `policies/strategic_ranker.py` — registered, **experimental**, not a default.

## Open, unaddressed

`DISCARD` candidate generation degrades with selection size: 95.9% of recorded
3-card discards are generated, 42.9% at four, 13-20% at six to ten, 0% at
twelve and sixteen. The generator enumerates small subsets and gives up as
C(n,k) grows. This is a generation defect, so no ranker touches it; it needs
heuristic-guided subset construction (discard-all, discard-k-least-valuable).
