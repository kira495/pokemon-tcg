# Arena tournament report: ranker-ab

Manifest `582497e27e8d…` — 
1200/1200 legal completions of 1200 scheduled (1.000).

## Standings (legal games only)

| policy | games | W-D-L | score rate | win rate 95% CI | pts | BT strength | seat0 WR | seat1 WR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| generic | 600 | 438-0-162 | 0.730 | [0.693, 0.764] | 1314 | 2.111 | 0.743 | 0.717 |
| strategic_ranker | 600 | 272-0-328 | 0.453 | [0.414, 0.493] | 816 | 0.857 | 0.463 | 0.443 |
| strategic_legacy_first | 600 | 259-0-341 | 0.432 | [0.393, 0.472] | 777 | 0.801 | 0.460 | 0.403 |
| strategic | 600 | 231-0-369 | 0.385 | [0.347, 0.425] | 693 | 0.690 | 0.430 | 0.340 |

## Matchups

| A | B | condition | n | A wins | draws | A score rate | A win rate 95% CI | steps p50 | steps p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| generic | strategic | default_decks | 200 | 153 | 0 | 0.765 | [0.702, 0.818] | 198.0 | 245.0 |
| generic | strategic_legacy_first | default_decks | 200 | 141 | 0 | 0.705 | [0.638, 0.764] | 189.0 | 250.0 |
| generic | strategic_ranker | default_decks | 200 | 144 | 0 | 0.720 | [0.654, 0.778] | 191.0 | 248.0 |
| strategic | strategic_legacy_first | default_decks | 200 | 85 | 0 | 0.425 | [0.359, 0.494] | 227.0 | 262.0 |
| strategic | strategic_ranker | default_decks | 200 | 99 | 0 | 0.495 | [0.426, 0.564] | 231.0 | 262.0 |
| strategic_legacy_first | strategic_ranker | default_decks | 200 | 85 | 0 | 0.425 | [0.359, 0.494] | 237.0 | 267.0 |

## Seat advantage (seat 0 perspective)

| scope | games | seat0 wins | draws | win rate | 95% CI |
| --- | --- | --- | --- | --- | --- |
| all_games_seat0 | 1200 | 629 | 0 | 0.524 | [0.496, 0.552] |
| mirror_games_seat0 | 0 | 0 | 0 | — | — |

## Per-policy telemetry (legal games)

| policy | decisions | fallback rate | invalid | cb errors | attack share | mean s/decision | p95 ub |
| --- | --- | --- | --- | --- | --- | --- | --- |
| generic | 51793 | 0.000 | 0 | 0 | 0.076 | 0.1ms | 0.5ms |
| strategic | 58055 | 0.000 | 0 | 0 | 0.049 | 486.1ms | 2294.7ms |
| strategic_legacy_first | 59002 | 0.000 | 0 | 0 | 0.049 | 485.1ms | 2602.3ms |
| strategic_ranker | 58140 | 0.000 | 0 | 0 | 0.050 | 474.2ms | 2386.5ms |

Game length steps p50/p95/max: 212.0/260.0/291. Match wall time mean 74.920s, p95 175.732s, total 89904s.
