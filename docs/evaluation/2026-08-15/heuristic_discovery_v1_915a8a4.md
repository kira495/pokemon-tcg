# Heuristic discovery report: heuristic-discovery-v1

1004/1004 recorded games completed legally; 1004 scheduled.

CABT simulator RNG is uncontrolled. Seat swaps and policy seeds are balanced labels, not common-random-number pairs.

Macro matchup-cell score rate: 0.323.

## Suites

| suite | scheduled | legal | W-D-L | score rate | win-rate 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| cross_archetype_discovery | 288 | 288 | 54-0-234 | 0.188 | [0.147, 0.237] |
| cross_style_ring_generic | 160 | 160 | 75-0-85 | 0.469 | [0.393, 0.546] |
| first_floor | 16 | 16 | 11-0-5 | 0.688 | [0.444, 0.858] |
| mirror_generic | 160 | 160 | 68-0-92 | 0.425 | [0.351, 0.502] |
| mirror_random | 160 | 160 | 94-0-66 | 0.588 | [0.510, 0.661] |
| native_specialist_mirror | 220 | 220 | 61-0-159 | 0.277 | [0.222, 0.340] |

## Weakest matchup cells

| suite | candidate deck | reference | n | W-D-L | score | steps p50 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| cross_archetype_discovery | configs/decks/dragapult_ex.csv | crustle | 6 | 0-0-6 | 0.000 | 133.0 |
| cross_archetype_discovery | configs/decks/mega_lucario_ex.csv | crustle | 6 | 0-0-6 | 0.000 | 93.0 |
| cross_archetype_discovery | configs/decks/mega_lucario_ex.csv | dragapult | 6 | 0-0-6 | 0.000 | 149.0 |
| cross_archetype_discovery | configs/decks/mega_lucario_ex.csv | lucario | 6 | 0-0-6 | 0.000 | 134.0 |
| cross_archetype_discovery | configs/decks/tournaments/012_raging-bolt-ogerpon.csv | archaludon | 6 | 0-0-6 | 0.000 | 140.0 |
| cross_archetype_discovery | configs/decks/tournaments/012_raging-bolt-ogerpon.csv | crustle | 6 | 0-0-6 | 0.000 | 159.0 |
| cross_archetype_discovery | configs/decks/tournaments/012_raging-bolt-ogerpon.csv | dragapult | 6 | 0-0-6 | 0.000 | 148.0 |
| cross_archetype_discovery | configs/decks/tournaments/012_raging-bolt-ogerpon.csv | iono | 6 | 0-0-6 | 0.000 | 136.0 |
| cross_archetype_discovery | configs/decks/tournaments/046_mega-charizard-x-ex.csv | crustle | 6 | 0-0-6 | 0.000 | 140.0 |
| cross_archetype_discovery | configs/decks/tournaments/046_mega-charizard-x-ex.csv | dragapult | 6 | 0-0-6 | 0.000 | 140.0 |
| cross_archetype_discovery | configs/decks/tournaments/046_mega-charizard-x-ex.csv | iono | 6 | 0-0-6 | 0.000 | 136.0 |
| cross_archetype_discovery | configs/decks/tournaments/055_joltik-box.csv | crustle | 6 | 0-0-6 | 0.000 | 121.0 |
| cross_archetype_discovery | configs/decks/tournaments/061_dudunsparce-control.csv | crustle | 6 | 0-0-6 | 0.000 | 110.0 |
| cross_archetype_discovery | configs/decks/tournaments/061_dudunsparce-control.csv | dragapult | 6 | 0-0-6 | 0.000 | 132.0 |
| cross_archetype_discovery | configs/decks/tournaments/061_dudunsparce-control.csv | iono | 6 | 0-0-6 | 0.000 | 161.0 |
| cross_archetype_discovery | configs/decks/tournaments/061_dudunsparce-control.csv | lucario | 6 | 0-0-6 | 0.000 | 159.0 |
| cross_archetype_discovery | configs/decks/tournaments/086_feraligatr-tef.csv | archaludon | 6 | 0-0-6 | 0.000 | 190.0 |
| cross_archetype_discovery | configs/decks/tournaments/086_feraligatr-tef.csv | crustle | 6 | 0-0-6 | 0.000 | 194.0 |
| cross_archetype_discovery | configs/decks/tournaments/086_feraligatr-tef.csv | dragapult | 6 | 0-0-6 | 0.000 | 176.0 |
| cross_archetype_discovery | configs/decks/tournaments/112_iron-thorns-ex.csv | crustle | 6 | 0-0-6 | 0.000 | 112.0 |
| cross_archetype_discovery | configs/decks/tournaments/112_iron-thorns-ex.csv | dragapult | 6 | 0-0-6 | 0.000 | 139.0 |
| cross_archetype_discovery | configs/decks/tournaments/112_iron-thorns-ex.csv | lucario | 6 | 0-0-6 | 0.000 | 101.0 |
| native_specialist_mirror | notebook_splits/biohack44-beating-the-day-2-new/generated/deck.csv | crustle | 20 | 0-0-20 | 0.000 | 45.0 |
| cross_style_ring_generic | configs/decks/tournaments/061_dudunsparce-control.csv | generic | 20 | 2-0-18 | 0.100 | 147.0 |
| native_specialist_mirror | configs/decks/iono.csv | iono | 20 | 2-0-18 | 0.100 | 146.0 |
| native_specialist_mirror | configs/decks/mega_abomasnow_ex.csv | abomasnow | 20 | 2-0-18 | 0.100 | 56.0 |
| mirror_generic | configs/decks/dragapult_ex.csv | generic | 20 | 3-0-17 | 0.150 | 202.0 |
| native_specialist_mirror | notebook_splits/zoli800-top-dragapult-ex-tempo-control-agent/generated/deck.csv | dragapult | 20 | 3-0-17 | 0.150 | 152.0 |
| native_specialist_mirror | notebook_splits/zoli800-top-dragapult-ex-tempo-control-agent/generated/deck.csv | kiyotah_dragapult | 20 | 3-0-17 | 0.150 | 171.0 |
| cross_archetype_discovery | configs/decks/dragapult_ex.csv | dragapult | 6 | 1-0-5 | 0.167 | 177.0 |

## Candidate decks

| candidate deck | n | W-D-L | score rate |
| --- | ---: | ---: | ---: |
| configs/decks/dragapult_ex.csv | 98 | 41-0-57 | 0.418 |
| configs/decks/iono.csv | 20 | 2-0-18 | 0.100 |
| configs/decks/mega_abomasnow_ex.csv | 20 | 2-0-18 | 0.100 |
| configs/decks/mega_lucario_ex.csv | 98 | 44-0-54 | 0.449 |
| configs/decks/tournaments/012_raging-bolt-ogerpon.csv | 98 | 25-0-73 | 0.255 |
| configs/decks/tournaments/046_mega-charizard-x-ex.csv | 98 | 41-0-57 | 0.418 |
| configs/decks/tournaments/055_joltik-box.csv | 98 | 48-0-50 | 0.490 |
| configs/decks/tournaments/061_dudunsparce-control.csv | 98 | 30-0-68 | 0.306 |
| configs/decks/tournaments/086_feraligatr-tef.csv | 98 | 36-0-62 | 0.367 |
| configs/decks/tournaments/112_iron-thorns-ex.csv | 98 | 37-0-61 | 0.378 |
| notebook_splits/biohack44-beating-the-day-2-new/generated/deck.csv | 20 | 0-0-20 | 0.000 |
| notebook_splits/masamikobayashi-a-sample-archaludon-75-wr-vs-my-1300-starmie/generated/deck.csv | 20 | 9-0-11 | 0.450 |
| notebook_splits/masamikobayashi-a-sample-cynthia-garchomp-ex-deck/generated/deck.csv | 20 | 8-0-12 | 0.400 |
| notebook_splits/ryotasueyoshi-rule-based-not-psychic-alakazam-best-5th/generated/deck.csv | 20 | 8-0-12 | 0.400 |
| notebook_splits/soutasakurai-max-elo-1208-libraryout-w-crustle-great-tusk/generated/deck.csv | 20 | 16-0-4 | 0.800 |
| notebook_splits/yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit/generated/deck.csv | 40 | 10-0-30 | 0.250 |
| notebook_splits/zoli800-top-dragapult-ex-tempo-control-agent/generated/deck.csv | 40 | 6-0-34 | 0.150 |

## Reference policies

| reference | n | W-D-L | candidate score rate |
| --- | ---: | ---: | ---: |
| abomasnow | 20 | 2-0-18 | 0.100 |
| alakazam | 20 | 8-0-12 | 0.400 |
| archaludon | 68 | 21-0-47 | 0.309 |
| crustle | 68 | 0-0-68 | 0.000 |
| dragapult | 68 | 5-0-63 | 0.074 |
| first | 16 | 11-0-5 | 0.688 |
| garchomp | 20 | 8-0-12 | 0.400 |
| generic | 320 | 143-0-177 | 0.447 |
| iono | 68 | 10-0-58 | 0.147 |
| kiyotah_dragapult | 20 | 3-0-17 | 0.150 |
| kiyotah_lucario | 20 | 5-0-15 | 0.250 |
| library_out | 68 | 36-0-32 | 0.529 |
| lucario | 68 | 17-0-51 | 0.250 |
| random | 160 | 94-0-66 | 0.588 |

## Candidate seat split

| seat | n | W-D-L | score rate |
| ---: | ---: | ---: | ---: |
| 0 | 502 | 193-0-309 | 0.384 |
| 1 | 502 | 170-0-332 | 0.339 |

Observed terminal reasons: none available.

## Candidate health and traces

Decisions: 80447; fallbacks: 0; invalid selections: 0; callback errors: 0.

Loaded 80447/80447 selected-attempt decision traces (complete: true).

Among multi-choice decisions, the generated fallback candidate was selected 29360 times (0.416). This is a comparator diagnostic, not a runtime-fallback count.

Selected-transition unresolved fields: 27919 (0.347); mean selected assessment confidence: 0.111.

Review `review_queue.json` in weakest-cell order. Mark the first materially bad decision and classify it as setup, resource management, tactical, strategic, or robustness. Specialist actions are evidence, not automatic ground truth.
