# Evaluation snapshot: Stage-1 arena round-robin + final-week ladder mining

Date: 2026-08-15.  Sources: a local round-robin (10,080 matches, manifest
`82df6835…`) and Kaggle ladder mining (9,219 episodes / 1.51M recorded
decisions, 2026-08-12 → 13, from the official daily episode datasets).
The reports themselves are committed in
[`docs/evaluation/2026-08-15/`](../evaluation/2026-08-15/README.md), whose
README carries the exact reproduction commands and the participant/deck
table — **read the deck-sharing caveat there before quoting any local
matchup cell as archetype evidence**.

Statistical honesty: CABT exposes no simulator seed, so local seat-swapped
pairs are matched labels, not common random numbers; all intervals are
Wilson 95%.  Every local game completed legally (10,080/10,080; zero
fallbacks, zero invalid selections across ~1.3M decisions).

## Ladder meta (what the strategic agent must beat)

| finding | number |
| --- | --- |
| Marnie Grimmsnarl: most played, worst top-tier WR | 21.1% share, 0.416 [0.400, 0.431] |
| Dragapult: apex — 2nd most played, best common WR | 18.5% share, 0.566 [0.549, 0.582] |
| Festival Lead (Dipplin) beats Marnie / Froslass | 0.697 / 0.673 |
| Mega Kangaskhan quietly beats Dragapult | 0.563 [0.508, 0.617] (n=316) |
| Alakazam beats Festival Lead, loses to Dragapult | 0.584 / 0.321 |
| First-player advantage (decisive games) | 0.529 [0.519, 0.539] (n=9,207) |
| Game length p50 / p95 steps | 165 / 244 |

Top-6 archetypes (Marnie Grimmsnarl, Dragapult, Alakazam, Festival Lead,
Mega Froslass, Mega Kangaskhan) cover ~88% of ladder seats.  **Marnie
Grimmsnarl and Festival Lead have no counterpart in our policy roster or
deck fixtures** — the opponent prior and any gate panel are blind to a
third of the meta until decks/profiles for them are added
(`configs/decks/tournaments/` should be checked for matching lists).

## Local round-robin (14 non-strategic policies, default decks)

Standings by score rate (1,344 games each):

1. crustle 0.834 [0.813, 0.853] — Bradley-Terry strength 6.10, far ahead
2. library_out 0.700
3. lucario 0.651
4. abomasnow 0.569
5. dragapult 0.532
6. kiyotah_lucario 0.525
7. archaludon 0.504
8. garchomp 0.494
9. kiyotah_dragapult 0.483
10. generic 0.417
11. alakazam 0.415
12. iono 0.389
13. first 0.292 (deterministic floor)
14. random 0.206 (random floor)

Reading:

- **The two registry "regression opponents" earn the label empirically.**
  Wall/denial (crustle) and deck-out control (library_out) crush this
  field; abomasnow wins 5/96 against crustle.  Any heuristic improvement
  that only tunes prize racing will bleed against denial — keep both in
  every gate panel.
- **Rock-paper-scissors is strong.** Alakazam is 11th overall yet beats
  crustle 0.760 [0.666, 0.835]; garchomp beats alakazam 0.781.  Single
  aggregate win rate is a bad promotion metric — matchup-stratified
  comparison (the `learning/metrics.py` scenario pairing) is the right
  gate currency.
- **Local strength ≠ ladder strength.** Crustle Wall is only 0.4% of
  ladder seats (0.556 WR); its local dominance reflects a field without
  the ladder's top archetypes and without top-ladder pilot quality.  Use
  the local table for regression/stress coverage, the ladder table for
  meta weighting — not interchangeably.
- **Seat assignment is fair locally**: seat-0 score 0.499 [0.490, 0.509]
  overall, 0.488 in mirrors.  The ladder's 0.529 edge is for the *first
  player* (coin winner), a different variable — the arena result records
  don't yet capture `firstPlayer`, worth adding before seat/turn-order
  analysis of local games.
- **A clean pilot-skill control fell out of the deck assignment.**
  `first`, `random`, and `lucario` all play the same Mega Lucario list
  (fingerprint `fed6cd8c5627`), so their spread — 0.292, 0.206, 0.651 —
  is pure decision quality on identical material.  Conversely, cells
  between deck-sharing policies (four share Lucario, three share
  Dragapult) are mirror-deck games and carry no archetype signal; see the
  evidence README for the full table.
- Port quality: zero fallbacks / invalid selections / callback errors
  anywhere; heaviest policy ~0.2 ms per decision (crustle p95 13.9 ms).
  Throughput at 6 workers: 7.7 matches/s (~0.73 s/match mean).

## Recorded-decision facts (ladder, 1.51M decisions)

- Recorded actions are 100% in-range against their prompts — the daily
  datasets are clean enough for behavioral cloning without repair.
- Main-turn prompts average ~9 options; ladder agents choose the first
  listed option only 23.9% of the time (uniform would be ~11%; naive
  first-legal is heavily exploitable, consistent with `first` finishing
  13th locally).
- Select-type codes are still numeric in the extract; map through
  `cabt_protocol.SelectType` in the next ingest revision.

## Known gaps / next steps

1. Daily-dataset episodes embed no ladder scores → score-band tables
   read "unknown".  Join episode ids against `ListEpisodes` metadata (or
   the leaderboard) to restore band splits.
2. Add `firstPlayer` capture to arena result records.
3. Stage-2 deck-swap tournament (`--deck-plan default_plus_swap`)
   separates pilot skill from deck strength — not yet run.
4. Marnie Grimmsnarl / Festival Lead decks (and eventually reviewed
   policies) are the highest-value roster additions for gate realism.
