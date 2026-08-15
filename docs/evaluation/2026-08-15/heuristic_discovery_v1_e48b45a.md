# Heuristic discovery report: heuristic-discovery-v1

1004/1004 recorded games completed legally; 1004 scheduled.

CABT simulator RNG is uncontrolled. Seat swaps and policy seeds are balanced labels, not common-random-number pairs.

Macro matchup-cell score rate: 0.315.

## Suites

| suite | scheduled | legal | W-D-L | score rate | win-rate 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| cross_archetype_discovery | 288 | 288 | 71-0-217 | 0.247 | [0.200, 0.299] |
| cross_style_ring_generic | 160 | 160 | 61-0-99 | 0.381 | [0.310, 0.458] |
| first_floor | 16 | 16 | 10-0-6 | 0.625 | [0.386, 0.815] |
| mirror_generic | 160 | 160 | 54-0-106 | 0.338 | [0.269, 0.414] |
| mirror_random | 160 | 160 | 81-0-79 | 0.506 | [0.430, 0.583] |
| native_specialist_mirror | 220 | 220 | 40-1-179 | 0.184 | [0.136, 0.238] |

## Weakest matchup cells

| suite | candidate deck | reference | n | W-D-L | score | steps p50 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| cross_archetype_discovery | configs/decks/dragapult_ex.csv | crustle | 6 | 0-0-6 | 0.000 | 132.0 |
| cross_archetype_discovery | configs/decks/dragapult_ex.csv | dragapult | 6 | 0-0-6 | 0.000 | 85.0 |
| cross_archetype_discovery | configs/decks/mega_lucario_ex.csv | crustle | 6 | 0-0-6 | 0.000 | 96.0 |
| cross_archetype_discovery | configs/decks/mega_lucario_ex.csv | dragapult | 6 | 0-0-6 | 0.000 | 60.0 |
| cross_archetype_discovery | configs/decks/tournaments/012_raging-bolt-ogerpon.csv | crustle | 6 | 0-0-6 | 0.000 | 118.0 |
| cross_archetype_discovery | configs/decks/tournaments/012_raging-bolt-ogerpon.csv | dragapult | 6 | 0-0-6 | 0.000 | 130.0 |
| cross_archetype_discovery | configs/decks/tournaments/012_raging-bolt-ogerpon.csv | iono | 6 | 0-0-6 | 0.000 | 113.0 |
| cross_archetype_discovery | configs/decks/tournaments/046_mega-charizard-x-ex.csv | crustle | 6 | 0-0-6 | 0.000 | 119.0 |
| cross_archetype_discovery | configs/decks/tournaments/046_mega-charizard-x-ex.csv | dragapult | 6 | 0-0-6 | 0.000 | 49.0 |
| cross_archetype_discovery | configs/decks/tournaments/046_mega-charizard-x-ex.csv | iono | 6 | 0-0-6 | 0.000 | 117.0 |
| cross_archetype_discovery | configs/decks/tournaments/055_joltik-box.csv | crustle | 6 | 0-0-6 | 0.000 | 139.0 |
| cross_archetype_discovery | configs/decks/tournaments/061_dudunsparce-control.csv | crustle | 6 | 0-0-6 | 0.000 | 117.0 |
| cross_archetype_discovery | configs/decks/tournaments/061_dudunsparce-control.csv | dragapult | 6 | 0-0-6 | 0.000 | 119.0 |
| cross_archetype_discovery | configs/decks/tournaments/061_dudunsparce-control.csv | iono | 6 | 0-0-6 | 0.000 | 209.0 |
| cross_archetype_discovery | configs/decks/tournaments/086_feraligatr-tef.csv | archaludon | 6 | 0-0-6 | 0.000 | 191.0 |
| cross_archetype_discovery | configs/decks/tournaments/086_feraligatr-tef.csv | crustle | 6 | 0-0-6 | 0.000 | 157.0 |
| cross_archetype_discovery | configs/decks/tournaments/086_feraligatr-tef.csv | dragapult | 6 | 0-0-6 | 0.000 | 153.0 |
| cross_archetype_discovery | configs/decks/tournaments/112_iron-thorns-ex.csv | archaludon | 6 | 0-0-6 | 0.000 | 69.0 |
| cross_archetype_discovery | configs/decks/tournaments/112_iron-thorns-ex.csv | crustle | 6 | 0-0-6 | 0.000 | 83.0 |
| cross_archetype_discovery | configs/decks/tournaments/112_iron-thorns-ex.csv | dragapult | 6 | 0-0-6 | 0.000 | 129.0 |
| first_floor | configs/decks/dragapult_ex.csv | first | 2 | 0-0-2 | 0.000 | 237.0 |
| first_floor | configs/decks/tournaments/046_mega-charizard-x-ex.csv | first | 2 | 0-0-2 | 0.000 | 251.0 |
| native_specialist_mirror | notebook_splits/zoli800-top-dragapult-ex-tempo-control-agent/generated/deck.csv | dragapult | 20 | 0-0-20 | 0.000 | 135.0 |
| native_specialist_mirror | configs/decks/iono.csv | iono | 20 | 1-0-19 | 0.050 | 152.0 |
| native_specialist_mirror | notebook_splits/masamikobayashi-a-sample-archaludon-75-wr-vs-my-1300-starmie/generated/deck.csv | archaludon | 20 | 1-0-19 | 0.050 | 67.0 |
| native_specialist_mirror | notebook_splits/yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit/generated/deck.csv | lucario | 20 | 1-0-19 | 0.050 | 99.0 |
| native_specialist_mirror | notebook_splits/yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit/generated/deck.csv | kiyotah_lucario | 20 | 2-0-18 | 0.100 | 135.0 |
| native_specialist_mirror | notebook_splits/zoli800-top-dragapult-ex-tempo-control-agent/generated/deck.csv | kiyotah_dragapult | 20 | 2-0-18 | 0.100 | 137.0 |
| cross_style_ring_generic | configs/decks/mega_lucario_ex.csv | generic | 20 | 3-0-17 | 0.150 | 148.0 |
| mirror_generic | configs/decks/dragapult_ex.csv | generic | 20 | 3-0-17 | 0.150 | 179.0 |

## Candidate decks

| candidate deck | n | W-D-L | score rate |
| --- | ---: | ---: | ---: |
| configs/decks/dragapult_ex.csv | 98 | 37-0-61 | 0.378 |
| configs/decks/iono.csv | 20 | 1-0-19 | 0.050 |
| configs/decks/mega_abomasnow_ex.csv | 20 | 3-0-17 | 0.150 |
| configs/decks/mega_lucario_ex.csv | 98 | 33-0-65 | 0.337 |
| configs/decks/tournaments/012_raging-bolt-ogerpon.csv | 98 | 25-0-73 | 0.255 |
| configs/decks/tournaments/046_mega-charizard-x-ex.csv | 98 | 38-0-60 | 0.388 |
| configs/decks/tournaments/055_joltik-box.csv | 98 | 46-0-52 | 0.469 |
| configs/decks/tournaments/061_dudunsparce-control.csv | 98 | 33-0-65 | 0.337 |
| configs/decks/tournaments/086_feraligatr-tef.csv | 98 | 29-0-69 | 0.296 |
| configs/decks/tournaments/112_iron-thorns-ex.csv | 98 | 36-0-62 | 0.367 |
| notebook_splits/biohack44-beating-the-day-2-new/generated/deck.csv | 20 | 3-1-16 | 0.175 |
| notebook_splits/masamikobayashi-a-sample-archaludon-75-wr-vs-my-1300-starmie/generated/deck.csv | 20 | 1-0-19 | 0.050 |
| notebook_splits/masamikobayashi-a-sample-cynthia-garchomp-ex-deck/generated/deck.csv | 20 | 10-0-10 | 0.500 |
| notebook_splits/ryotasueyoshi-rule-based-not-psychic-alakazam-best-5th/generated/deck.csv | 20 | 6-0-14 | 0.300 |
| notebook_splits/soutasakurai-max-elo-1208-libraryout-w-crustle-great-tusk/generated/deck.csv | 20 | 11-0-9 | 0.550 |
| notebook_splits/yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit/generated/deck.csv | 40 | 3-0-37 | 0.075 |
| notebook_splits/zoli800-top-dragapult-ex-tempo-control-agent/generated/deck.csv | 40 | 2-0-38 | 0.050 |

## Reference policies

| reference | n | W-D-L | candidate score rate |
| --- | ---: | ---: | ---: |
| abomasnow | 20 | 3-0-17 | 0.150 |
| alakazam | 20 | 6-0-14 | 0.300 |
| archaludon | 68 | 18-0-50 | 0.265 |
| crustle | 68 | 3-1-64 | 0.051 |
| dragapult | 68 | 1-0-67 | 0.015 |
| first | 16 | 10-0-6 | 0.625 |
| garchomp | 20 | 10-0-10 | 0.500 |
| generic | 320 | 115-0-205 | 0.359 |
| iono | 68 | 16-0-52 | 0.235 |
| kiyotah_dragapult | 20 | 2-0-18 | 0.100 |
| kiyotah_lucario | 20 | 2-0-18 | 0.100 |
| library_out | 68 | 38-0-30 | 0.559 |
| lucario | 68 | 12-0-56 | 0.176 |
| random | 160 | 81-0-79 | 0.506 |

## Candidate seat split

| seat | n | W-D-L | score rate |
| ---: | ---: | ---: | ---: |
| 0 | 502 | 154-1-347 | 0.308 |
| 1 | 502 | 163-0-339 | 0.325 |

Observed terminal reasons: none available.

## Candidate health and traces

Decisions: 70189; fallbacks: 0; invalid selections: 0; callback errors: 0.

Loaded 70189/70189 selected-attempt decision traces (complete: true).

Among multi-choice decisions, the generated fallback candidate was selected 24477 times (0.401). This is a comparator diagnostic, not a runtime-fallback count.

Selected-transition unresolved fields: 23743 (0.338); mean selected assessment confidence: 0.113.

Review `review_queue.json` in weakest-cell order. Mark the first materially bad decision and classify it as setup, resource management, tactical, strategic, or robustness. Specialist actions are evidence, not automatic ground truth.
