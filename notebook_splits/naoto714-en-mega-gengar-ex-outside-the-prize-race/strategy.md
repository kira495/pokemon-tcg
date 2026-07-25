# Winning Outside the Prize Race: Mega Gengar ex and a Layered Delay Loop

> Extracted from `naoto714__en-mega-gengar-ex-outside-the-prize-race.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Winning Outside the Prize Race: Mega Gengar ex and a Layered Delay Loop

## TL;DR

- I built a deck that keeps Mega Gengar ex on the Bench and repeatedly sends a single-Prize Gengar into the Active Spot.
- Neutralization Zone prevents attack damage from Pokémon ex to Pokémon without a Rule Box, while Gengar's Infinite Shadow returns its Evolution stack to the hand when a non-ex attacker Knocks it Out with attack damage.
- I ran 1,000 local games against each of six matchup families. The submission then went 15-21 in its first 36 publicly visible Kaggle games (PUBLIC games).
- All 15 PUBLIC wins came without taking all six Prize cards: 11 wins by removing every opposing Pokémon from play and four by deck-out.
- When Mega Gengar ex, Gengar, and Neutralization Zone were in play at the same time, the deck went 12-3. Without that simultaneous board, it went 3-18. This is descriptive rather than causal, but it made setup reliability the key question.

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Mega Gengar ex plus single-Prize Gengar |
| Three-piece board | Mega Gengar ex, Gengar, Neutralization Zone |
| Consistency cards | Colress's Tenacity, Dawn |
| Win condition | Deny Pokémon ex damage, recycle Gengar, and outlast the opponent's board or deck |
| Target matchups | Pokémon ex-heavy agents that do not switch attackers efficiently |
| Accepted risks | Fighting Weakness, high-damage single-Prize attackers, and the speed cost of assembling two Stage 2 Pokémon |
| Agent style | Lightweight rule-based policy focused on assembling the three-card core and rebuilding Gengar |

## Preventing Prizes Was Not Enough

The starting point was Mega Gengar ex's Ability, Shadowy Concealment.

While Mega Gengar ex is in play, an opponent takes one fewer Prize card when one of my Darkness Pokémon is Knocked Out by attack damage from a Pokémon ex. If the target is a single-Prize Darkness Pokémon, the opponent takes zero Prizes.

That sounds like a lock, but it does not prevent a loss from an empty board. A player still loses when no Pokémon remain in play.

My first version used Seviper. With Mega Gengar ex in play, Seviper's Excited Power raises Pitch-Black Fangs from 120 to 240 damage. Toxtricity was the Energy accelerator, but the full setup still required Mega Gengar ex, Toxtricity, and three Darkness Energy. Too many games ended before Seviper attacked.

The better attacker was Gengar, because it could come back after being Knocked Out.

## How the Layered Delay Loop Works

The defensive plan changes with the opposing attacker.

| Opposing attacker | Defensive layer |
|---|---|
| Pokémon ex | Neutralization Zone prevents damage to Pokémon without a Rule Box |
| Pokémon ex when the Stadium is missing | Shadowy Concealment reduces the Prize reward for Knocking Out a single-Prize Darkness Pokémon to zero |
| Single-Prize Pokémon | Infinite Shadow returns Gengar's Evolution stack to the hand after an attack-damage Knock Out |

The attacker is the single-Prize Gengar. Mind Jack costs one Darkness Energy and does 10 damage plus 30 for each Pokémon on the opponent's Bench. It is not a fast damage race, but it scales with opposing setup and is cheap to rebuild.

The complete board is Mega Gengar ex on the Bench, Gengar attacking, and Neutralization Zone in play. Pokémon ex cannot deal attack damage to Gengar. A non-ex attacker can Knock it Out, but the Evolution stack returns to the hand. Those are the two delay layers; Shadowy Concealment is insurance when the Stadium is missing.

Neutralization Zone is an ACE SPEC and cannot be recovered from the discard pile. I therefore used three Colress's Tenacity to search for the Stadium and a Darkness Energy together. Dawn searches for a Basic, Stage 1, and Stage 2 Pokémon, which fits a deck that needs to rebuild Evolution stacks repeatedly.

## The Structural Change That Mattered

I compared versions against the same locally reconstructed Archaludon, Mega Lucario, Dragapult, and Starmie agents, using 300 games per matchup. The table reports the simple average across those four matchups.

| Version | Main change | Four-matchup average |
|---|---|---:|
| Initial | Grimsley's Move as the main Darkness Pokémon setup | 15.8% |
| More Basics | Three Marnie's Morpeko for opening stability | 18.6% |
| Layered delay | Neutralization Zone plus Colress's Tenacity | 44.3% |
| Deterministic Evolution search | Two Dawn plus three Haunter | 46.2% |
| Dedicated Lucario answer | Clefable copying Mega Brave | 42.5% (rejected) |

Adding more Basic Pokémon helped a little. Adding Neutralization Zone changed the deck.

I also tried Clefable as a Mega Lucario answer. Metronome could copy Mega Brave and hit Psychic Weakness, but spending two Energy attachments on the counter weakened the board before it was ready. It did not improve the Lucario result and reduced the broader average.

That result became an important design rule for this deck: keeping enough copies and search cards for the main loop mattered more than adding a narrow answer to one bad matchup.

## Local Arena: 1,000 Games per Matchup

On July 10, 2026, I tested against the same set of locally reconstructed public agents for 1,000 games per matchup. The first/second split follows the actual choices produced by the game engine.

| Matchup family | Win rate | Going first | Going second |
|---|---:|---:|---:|
| Alakazam | 25.2% | 26.8% | 23.6% |
| Archaludon | 26.5% | 26.5% | not observed* |
| Great Tusk / Crustle deck-out | 62.6% | 66.0% | 59.2% |
| Mega Lucario ex | 12.4% | 13.0% | 11.8% |
| Dragapult ex | 50.9% | 47.0% | 54.8% |
| Mega Starmie ex | 85.3% | 84.2% | 86.4% |

Using a provisional weighting of Alakazam 30%, Archaludon 22%, deck-out 18%, Mega Lucario ex 15%, Dragapult ex 10%, and Mega Starmie ex 5%, the combined local result was 35.87%. This was not a general-purpose deck. It looked strong into Mega Starmie ex, approximately even into Dragapult ex, and clearly weak into Mega Lucario ex.

The Archaludon run produced no going-second sample for my agent in this agent pairing, so I do not infer a first/second difference from that row.

## PUBLIC Result: All 15 Wins Came Outside the Prize Race

At 22:25 JST on July 10, 2026, the submission had played 36 PUBLIC games and gone 15-21. `publicScore`, Kaggle's changing public ladder rating, was 555.4. The win conditions were more informative than a small-sample rating snapshot.

| Matchup family | Record |
|---|---:|
| Mega Lucario ex / Hariyama | 3-8 |
| Dragapult ex | 2-3 |
| Alakazam / Dunsparce | 2-3 |
| Mega Abomasnow ex / Kyogre | 2-1 |
| Mega Starmie ex | 1-2 |
| Crustle / Mega Kangaskhan ex | 1-1 |
| Other | 4-3 |

The 15 wins ended as follows:

- The opponent ran out of Pokémon in play: 11
- The opponent decked out: 4
- I took all six Prize cards: 0

The three-card core also separated the results sharply.

| Setup state | Record | Win rate |
|---|---:|---:|
| Mega Gengar ex, Gengar, and Neutralization Zone were in play simultaneously | 12-3 | 80.0% |
| The three-piece board was never active simultaneously | 3-18 | 14.3% |
| Gengar never reached play | 0-8 | 0% |

Using the game engine's `turn` counter, wins averaged 27.1 and losses 15.7. Games in which the delay loop appeared tended to last long enough for the opponent's board or deck to run out first.

The 12-3 split after all three pieces were active together is observational, not causal. Longer games naturally provide more time to assemble the board, so the comparison includes survivorship bias. Likewise, the alternate win conditions are consistent with the hypothesis that some opposing agents continued attacking without adapting to a stalled Prize race, but they do not prove what those agents recognized.

## What Failed

Mega Lucario ex / Hariyama was the largest hole at 3-8. The deck's key Darkness Pokémon are weak to Fighting, and Hariyama attacks for 210 as a single-Prize Pokémon, bypassing Neutralization Zone. Infinite Shadow returns Gengar, but the next attacker can remove the replacement board before Gengar evolves again.

The local Mega Starmie ex result was 85.3%, while the first three PUBLIC games in that matchup went 1-2. Both losses ended on turn four without Gengar reaching play. Three games cannot establish a matchup reversal; they may instead reflect the setup variance of assembling two different Stage 2 Pokémon.

There was also a distribution mismatch. At 22:28 JST on July 10, I took the first 20 files, in listing order, from the public Kaggle dataset “[pokemon-tcg-ai-battle-episodes-2026-07-09](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-09)” and classified the 40 decks with overlapping archetype tags. Alakazam/Dunsparce appeared 17 times, Cubchoo/Dunsparce 17, Marnie/Munkidori 7, Great Tusk/Crustle 6, Starmie 5, and Lucario/Hariyama 2. Counts exceed 40 because tags can overlap. This was a convenience sample, not a random sample.

This submission's own PUBLIC schedule contained 11 Lucario/Hariyama games out of 36. A small top-rated public snapshot and the opponents encountered at one rating band are not interchangeable.

## Reusable Takeaway

An AI-exploit deck still needs to be structurally sound. “The opponent will make the wrong decision” is not a complete win condition.

This deck improved when one defensive idea became overlapping layers:

1. Neutralization Zone against Pokémon ex damage.
2. Shadowy Concealment as a zero-Prize backup when an ex can attack.
3. Infinite Shadow when the opponent moves to a single-Prize attacker.

The other reusable lesson is to measure combo strength separately from combo completion. An 80.0% win rate after the full board became active sounds promising, although it includes survivorship bias. The overall record was still 15-21, and the loop never appeared in many losses.

## Next Questions

1. Can the two-Stage-2 setup become more reliable without lowering the density of the main loop?
2. Is there a third defensive layer for high-damage single-Prize attackers such as Hariyama?
3. How much does the Lucario encounter rate change across rating bands and active submission windows?

This was not the strongest all-purpose deck I tested. It did prove the unusual part: winning without completing the Prize race was not just a theoretical interaction. It was the win condition in all 15 PUBLIC wins.

## Deck and Agent

The submitted 60-card list was:

| Card | Count |
|---|---:|
| Gastly | 4 |
| Haunter | 3 |
| Gengar | 3 |
| Mega Gengar ex | 2 |
| Toxel | 2 |
| Pecharunt | 2 |
| Marnie's Morpeko | 3 |
| Buddy-Buddy Poffin | 4 |
| Rare Candy | 4 |
| Pokégear 3.0 | 3 |
| Poké Pad | 2 |
| Ultra Ball | 1 |
| Night Stretcher | 1 |
| Energy Retrieval | 1 |
| Switch | 2 |
| Rescue Board | 1 |
| Neutralization Zone | 1 |
| Grimsley's Move | 2 |
| Dawn | 2 |
| Hilda | 2 |
| Lillie's Determination | 2 |
| Boss’s Orders | 1 |
| Colress’s Tenacity | 3 |
| Basic Darkness Energy | 9 |

The code cells below contain the exact submitted `deck.csv` and `main.py`. The competition-provided `cg/` files are not redistributed.
