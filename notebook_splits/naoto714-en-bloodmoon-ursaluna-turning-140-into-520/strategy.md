# Turning 140 Damage into 520: A Diggersby-to-Bloodmoon Ursaluna Relay

> Extracted from `naoto714__en-bloodmoon-ursaluna-turning-140-into-520.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Turning 140 Damage into 520: A Diggersby-to-Bloodmoon Ursaluna Relay

<!-- notebook cell 2 -->

## TL;DR

- I built a mostly single-Prize deck where Diggersby's 140-damage Earthquake primes the opponent's Active Pokémon for Bloodmoon Ursaluna's 520-damage Mad Bite.
- Excluding draws, the final local build went 94.75% over 2,000 games into Great Tusk / Crustle deck-out, 64.66% over 1,000 games into Dragapult ex, and 77.35% over 2,000 games into Mega Starmie ex.
- Its first 41 PUBLIC Kaggle games ended 19-22. At 22:58 JST on July 11, 2026, `publicScore` was 544.4. It went 3-2 into Mega Starmie ex and 4-1 into Mega Abomasnow ex / Kyogre, but 0-2 into Dragapult ex.
- It never met the Great Tusk / Crustle deck-out family that motivated the submission. A targeted deck must be evaluated by both its win rate into the target and its probability of actually meeting that target.

In this challenge, each participant submits a 60-card deck and an agent that selects from the legal actions supplied by the game engine. “Local” results below are repeated games in that engine against fixed agents reconstructed from public Notebooks. “PUBLIC games” are ladder games visible in Kaggle's public Game History.

<!-- notebook cell 3 -->

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Diggersby plus Bloodmoon Ursaluna |
| Damage relay | Earthquake for 140, then Mad Bite for 520 |
| Consistency | Buddy-Buddy Poffin, Fighting Gong, Salvatore, Colress's Tenacity |
| Defensive cards | Neutralization Zone and Mist Energy |
| Target matchups | Great Tusk / Crustle deck-out and Pokémon ex-heavy agents such as Dragapult ex |
| Accepted risks | Archaludon ex, Mega Lucario ex, and Alakazam families |
| Agent style | Lightweight rule-based policy that prioritizes placing damage before sending in Bloodmoon Ursaluna |

<!-- notebook cell 4 -->

## The 140-to-520 Calculation

Mad Bite does 100 damage plus 30 for each damage counter already on the opponent's Active Pokémon.

If Diggersby's Earthquake deals 140 damage without taking a Knock Out, it leaves 14 damage counters. The next Mad Bite becomes:

```text
100 + 14 × 30 = 520
```

If the same damaged Pokémon remains Active and is not healed, stripped of damage counters, or protected by damage reduction, the two attacks total 660 damage. Switching or healing can break the relay, so the 140 damage is not automatically converted into the follow-up.

Both attackers give up only one Prize. If Diggersby is Knocked Out and Bloodmoon Ursaluna answers a Pokémon ex, the relay can trade one Prize for two or more.

Bloodmoon Ursaluna's Battle-Hardened Ability attaches up to two Basic Fighting Energy from the hand when it is played onto the Bench. Mad Bite costs two Fighting and one Colorless, so the Ability supplies the colored part while a normal attachment or Mist Energy completes the attack.

<!-- notebook cell 5 -->

## Why Diggersby Won the Comparison

I first compared the idea with a Lunatone / Solrock version. Solrock could place 70 damage without evolving, making the next Mad Bite 310. Diggersby was slower to establish, but its one-Colorless Earthquake did much more useful work by itself. Each reported matchup in this comparison used 1,000 games. “Tuned Diggersby” was the pre-Mist Energy comparison build, not the final list.

| Version | Great Tusk / Crustle | Dragapult ex | Mega Lucario ex |
|---|---:|---:|---:|
| Lunatone / Solrock | 65.4% | 41.5% | 13.3% |
| Initial Diggersby | not measured | not measured | 24.0% |
| Tuned Diggersby (before Mist Energy) | 93.7% | 66.7% | 31.5% |

Earthquake can Knock Out a small single-Prize Pokémon directly. Against a larger target, 140 is more than enough to enable Mad Bite. That dual role was more reliable than using Solrock only as a damage marker.

<!-- notebook cell 6 -->

## What Changed the Build

I used Mega Lucario ex as a repeated stress test, running each sequential version for 1,000 games under the same conditions.

| Stage | Main change | Win rate |
|---|---|---:|
| Initial | Fighting-only Diggersby plus Bloodmoon Ursaluna | 24.02% |
| Attack readiness | Count Energy reduction when checking whether an attacker was ready | 22.81% |
| Setup gates | Do not Bench Bloodmoon Ursaluna early without two Fighting Energy | 24.90% |
| Stadium access | Four Colress's Tenacity to reach Neutralization Zone | **31.48%** |
| Stadium bait | Wait for the opponent's Stadium before playing Neutralization Zone | 24.52% (rejected) |
| More recovery | Add more recovery to reduce empty-board losses | 30.92% (rejected) |

The largest gain did not come from another Bloodmoon Ursaluna-specific card. It came from reaching Neutralization Zone sooner. Preventing Pokémon ex attack damage to the deck's non-Rule-Box Pokémon created the extra turn needed to complete the relay.

Waiting to protect the Stadium was worse. Saving Neutralization Zone for later mattered less than protecting the current turn.

<!-- notebook cell 7 -->

## Local Evaluation

On July 11, 2026, I tested with the competition engine against fixed agents reconstructed from the public Notebooks [I have one REAR card](https://www.kaggle.com/code/makthanithin/i-have-one-rear-card), [Top Dragapult ex Tempo Control Agent](https://www.kaggle.com/code/zoli800/top-dragapult-ex-tempo-control-agent), and [Pokemon EDA+test random](https://www.kaggle.com/code/evgendvorkin/pokemon-eda-test-random). I link the sources but do not redistribute those agents.

The final list replaced two Counter Gain slots with two Mist Energy. Mist Energy fills Mad Bite's Colorless requirement while protecting the attached Pokémon from effects of attacks. The reported rates exclude draws and use only games with a win or loss as the denominator.

| Matchup | Games | Record | Win rate | Reading |
|---|---:|---:|---:|---|
| Great Tusk / Crustle deck-out | 2,000 | 1,878-104-18 | **94.75%** | Main target; single-Prize attackers bypass the ex wall and race deck-out |
| Mega Starmie ex | 2,000 | 1,530-448-22 | **77.35%** | The targeted build still retained a strong basic tempo matchup |
| Dragapult ex | 1,000 | 644-352-4 | **64.66%** | Neutralization Zone and the one-Prize trade worked locally |

My agent went second in all 2,000 Mega Starmie ex games, so 77.35% is a fixed-condition result rather than a general first/second matchup estimate. The other two rows retain the first/second choices produced by the engine and the paired agents.

Before the Mist Energy change, 1,000-game screening results were 31.48% into Mega Lucario ex, 19.68% into Alakazam, and 15.16% into Archaludon. I did not rerun those three matchups with the final two-card change, so I do not present them as exact final-list rates. They still show the intended shape: this was a targeted deck, not an attempt to become even everywhere.

<!-- notebook cell 8 -->

## PUBLIC Result: The Target Never Appeared

At 22:58 JST on July 11, 2026, the submission had played 41 PUBLIC games and gone 19-22. `publicScore`, Kaggle's changing public ladder rating, was 544.4. The table uses overlapping tags based on Pokémon visible in public replays, so one game can belong to more than one row.

| Matchup tag | Record | Reading |
|---|---:|---|
| Mega Starmie ex | **3-2** | Directionally positive, but too small to validate the local estimate |
| Mega Abomasnow ex / Kyogre | **4-1** | A positive result in this small sample |
| Alakazam / Dunsparce | **3-3** | Better than the local screen, but still a small sample |
| Mega Lucario ex / Hariyama | **1-4** | The expected bad matchup remained bad |
| Dragapult ex / Munkidori | **0-2** | Did not reproduce the local advantage |
| Archaludon ex / Duraludon | **0-3** | Directionally consistent with the local weakness |
| Hop family | **1-3** | Games where Hop's Pokémon were visible ended in a losing record |

The submission did not directly meet Great Tusk / Crustle deck-out in those 41 games. It did beat one opponent showing Crustle and Mega Kangaskhan ex, but that was not the Great Tusk deck-out family, so I do not count it as evidence for the primary target matchup.

The 0-2 Dragapult ex result matters too. Two games cannot overturn a 1,000-game local result, but the local reconstructed agent and the PUBLIC Dragapult ex / Munkidori builds were not identical. A matchup label is not enough; variants and agent behavior can change the result.

<!-- notebook cell 9 -->

## Reusable Takeaway

The first reusable idea is to treat incomplete damage as a resource for the next attacker.

Earthquake's 140 is insufficient against a high-HP Pokémon ex. Paired with Mad Bite, however, the same 140 becomes the input for a 520-damage follow-up. Evaluating attack order and Prize exchange as one plan can give single-Prize attackers a role against very large targets.

The second lesson is about targeted metagame decks:

```text
targeted deck value ≈ win rate into the target × probability of meeting the target
```

A 94.75% local matchup contributes no PUBLIC wins if that opponent never appears. This result suggests that rating band, the set of active submissions, and timing are variables worth testing alongside card choice.

<!-- notebook cell 10 -->

## Next Questions

1. Test more public Dragapult ex variants to separate the local 64.66% from the PUBLIC 0-2 result.
2. Review short losses where Diggersby did not evolve by turns four to six, separating opening-deck structure from agent decisions.
3. Observe where and when Great Tusk / Crustle appears before timing another targeted submission.

<!-- notebook cell 11 -->

## Deck and Agent

The submitted 60-card list was:

| Card | Count |
|---|---:|
| Bloodmoon Ursaluna | 4 |
| Bunnelby | 4 |
| Diggersby | 4 |
| Dunsparce | 2 |
| Dudunsparce | 2 |
| Basic {F} Energy | 16 |
| Buddy-Buddy Poffin | 4 |
| Fighting Gong | 4 |
| Switch | 4 |
| Energy Retrieval | 1 |
| Mist Energy | 2 |
| Neutralization Zone | 1 |
| Salvatore | 3 |
| Colress’s Tenacity | 4 |
| Boss’s Orders | 3 |
| Lillie's Determination | 1 |
| Lana’s Aid | 1 |

For reproducibility, the Notebook also includes the submitted `deck.csv` and `main.py`. Running them requires the competition-provided `cg/` files, which are not redistributed here.
