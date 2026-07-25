# Empoleon ex + Metang: Steel Acceleration That Preserves Its Energy Density

> Extracted from `naoto714__en-empoleon-ex-metang-steel-acceleration.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Empoleon ex + Metang: Steel Acceleration That Preserves Its Energy Density

## TL;DR

This deck is built around a simple sequence: evolve into Empoleon ex, use Metang to attach several Metal Energy in the same turn, then let Empoleon ex's attack-effect protection and damage reduction make that board awkward to answer.

The strongest local results came from the interaction the deck was designed to exploit: 64.5% over 200 games against an Alakazam / Dunsparce opponent, with a fresh 50-game run at 66%. It also reached 56% over 50 games against a Marnie's Grimmsnarl ex opponent.

The important deckbuilding result was negative only in the useful sense: replacing six Metal Energy with defensive cards dropped the weighted local panel from 0.389 to 0.328. For a top-four Energy accelerator, keeping enough Energy in the deck was more valuable than adding cards that were powerful only after the board was already complete.

## The deck asks a different question than “can a Stage 2 survive?”

Empoleon ex is a 320 HP Stage 2 attacker that deals 210 damage for three Energy, including two Metal. Its ability blocks the effects of the opponent's attacks on Empoleon ex, and its attack reduces damage taken on the following turn by 60.

That combination gives the deck a particular job against effect-based plans. The goal is not to win every matchup by being the largest attacker. It is to establish one protected attacker quickly enough that the opponent's preferred interaction no longer converts cleanly into a knockout.

Metang makes that timing possible. Its ability looks at the top four cards of the deck and attaches any Basic Metal Energy found there. The turn to evaluate is therefore not merely “did Empoleon evolve?” but “did Empoleon evolve and begin attacking on that same turn?”

## Building for the turn Empoleon ex comes online

The list keeps both evolution lines dense: four Piplup, two Prinplup, four Empoleon ex, four Beldum, and four Metang. Buddy-Buddy Poffin establishes the Basics, while Rare Candy and Prinplup give the Empoleon line two ways to evolve. Hilda, Ultra Ball, and Poke Pad are kept as a compact consistency package rather than a collection of matchup-specific one-ofs.

This matters because Metang is not a generic attachment effect. It becomes much better when several copies are in play and when the deck still contains a high density of Basic Metal Energy. The practical plan is to build the board first, then turn the first Empoleon ex into an attacker immediately.

## Why 15 Metal Energy stayed in the final list

I tested a defensive package of four Full Metal Lab and two Iron Defender cards, reducing Basic Metal Energy from 15 to 9. The comparison used the same six-opponent local Arena panel, with 50 games per opponent.

| Build | Weighted local result |
| --- | ---: |
| 15 Metal Energy baseline | 0.389 |
| 9 Metal Energy + six defensive cards | 0.328 |

This is not a claim that defensive cards are generally weak. In this deck, they reduced the probability that Metang would find Energy at exactly the point where the deck needed to turn an evolved Empoleon ex into an active attacker. Other small trials, including Energy recovery, Hero's Cape, and Genesect variants, did not produce a more coherent overall plan than preserving the baseline Energy density.

## Local Arena: where the interaction changed the game

The local panel is best read as a map of interaction boundaries rather than a universal ranking of decks. The Alakazam result was intentionally repeated on a larger sample because it is the matchup where Empoleon ex's protection directly supports the deck's premise.

| Opponent | Local record | Win rate |
| --- | ---: | ---: |
| Alakazam / Dunsparce (independent run, 200 games) | 129–71 | 64.5% |
| Alakazam / Dunsparce (current panel, 50 games) | 33–17 | 66% |
| Marnie's Grimmsnarl ex | 28–22 | 56% |
| Dragapult tempo | 16–34 | 32% |
| Great Tusk / Crustle library-out | 7–43 | 14% |
| Mega Lucario | 2–48 | 4% |
| Archaludon | 1–49 | 2% |

The independent 200-game Alakazam run and the current panel use different opponent snapshots, so they are reported separately rather than merged. The repeated result is the useful signal: when the matchup rewards blocking attack effects and sustaining a single attacker, the engine can deliver the intended plan consistently.

## PUBLIC games as a complementary observation

The first 30 PUBLIC games finished 15–15 at a 473.9 score snapshot on 2026-07-23. This smaller sample is not used to replace the local experiments. It is useful as a check on how often the setup condition appears in a mixed field: in 8 of the 15 recorded losses, Empoleon ex did not reach the field before the game was decided.

That observation points to the next question for this archetype: improve the probability of evolving and attacking in the same turn without diluting Metang's Energy hits. It is a much narrower target than simply adding more defensive cards.

## What to carry forward

For an evolution deck with a top-four Energy accelerator, a tech card should be evaluated against the turn it delays. If it lowers the chance of completing the first evolution-and-attack turn, it has to buy back more than it costs in Energy density.

Empoleon ex + Metang is therefore a useful counter-oriented shell: it is not intended to erase its difficult aggressive matchups, but it has a concrete, repeatable advantage when an opponent relies on attack effects that Empoleon ex can ignore.

## Submitted deck

| Card | Count |
| --- | ---: |
| Piplup | 4 |
| Prinplup | 2 |
| Empoleon ex | 4 |
| Beldum | 4 |
| Metang | 4 |
| Rare Candy | 4 |
| Buddy-Buddy Poffin | 4 |
| Ultra Ball | 4 |
| Poke Pad | 4 |
| Hilda | 4 |
| Dawn | 2 |
| Night Stretcher | 2 |
| Switch | 2 |
| Waitress | 1 |
| Basic Metal Energy | 15 |

The following cells contain the submitted `deck.csv` and `main.py`. They intentionally exclude the competition engine, card database, replay data, and opponent agents.
