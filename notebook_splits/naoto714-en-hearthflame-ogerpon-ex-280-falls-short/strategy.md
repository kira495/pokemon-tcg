# Hearthflame Ogerpon ex: When 280 Damage Falls Short

> Extracted from `naoto714__en-hearthflame-ogerpon-ex-280-falls-short.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Hearthflame Ogerpon ex: When 280 Damage Falls Short

## TL;DR

- I tested a Hearthflame Mask Ogerpon ex deck built around Dynamic Blaze as an anti-evolution attack.
- The version I checked most deeply used Cinderace for early Energy acceleration, then tried to turn 280 damage into the 330-340 range with Risky Ruins, Maximum Belt, and Black Belt's Training.
- The deck reached 61.5% against a minimal baseline over 200 games, but only 18.5% weighted win rate against a local five-opponent suite: Lucario, Starmie, Alakazam, Dragapult, and a Hop-based mixed proxy.
- The public result was 4-5 over 9 PUBLIC games with 437.0 publicScore, which mostly confirmed the weak local read.
- The reusable lesson is simple: 280 damage looks like an anti-evolution number, but it asks for too many extra pieces against the 320-340 HP targets in this local suite.

## Deck Idea

| Item | Summary |
|---|---|
| Main axis | Hearthflame Mask Ogerpon ex |
| Support axis | Cinderace, Hearthflame Mask Ogerpon |
| Target matchups | Evolution-centered decks such as Mega Lucario ex, Mega Starmie ex, Alakazam, Dragapult, and a Hop-based mixed proxy |
| Damage plan | Turn Dynamic Blaze's 280 damage into a 330-340 damage line with Risky Ruins, Maximum Belt, and Black Belt's Training |
| Accepted risks | Water Weakness, discarding all Energy after Dynamic Blaze, and needing multiple support pieces to reach high-HP ex targets |
| Agent style | Lightweight rule-based agent, built to avoid runtime errors and timeouts |

The starting point was tempting.

Hearthflame Mask Ogerpon ex has Dynamic Blaze, which does 140 more damage if the opponent's Active Pokémon is an Evolution Pokémon.
That makes it a 280-damage attack into many of the decks I currently care about in local validation: Mega Lucario ex, Mega Starmie ex, Dragapult, and Alakazam.

The problem is that 280 is also a very awkward number.
Dragapult has 320 HP, Mega Starmie ex has 330 HP, and Mega Lucario ex reaches 340 HP.
Dynamic Blaze does not naturally clear those Pokémon.

The final version therefore used Risky Ruins to place 20 damage on Basic Pokémon when they enter the Bench, while Maximum Belt and Black Belt's Training tried to push the attack into the 330-340 range.
Cinderace's Turbo Flare was the early acceleration plan, putting Basic Energy onto Benched Ogerpon attackers.
This Cinderace has the Explosiveness Ability, which lets it be placed face down as the Active Pokémon during setup if it is in hand.
That is why the deck can play Cinderace without a normal evolution line and still use it as an early accelerator.

## Deck Composition

| Count | Card |
|---:|---|
| 4 | Cinderace |
| 4 | Hearthflame Mask Ogerpon ex |
| 3 | Hearthflame Mask Ogerpon |
| 2 | Gouging Fire ex |
| 1 | Moltres |
| 4 | Tera Orb |
| 3 | Ultra Ball |
| 2 | Energy Search |
| 2 | Energy Retrieval |
| 1 | Night Stretcher |
| 3 | Switch |
| 2 | Powerglass |
| 1 | Maximum Belt |
| 3 | Waitress |
| 2 | Lillie's Determination |
| 2 | Firebreather |
| 2 | Kieran |
| 1 | Carmine |
| 1 | Boss's Orders |
| 1 | Black Belt's Training |
| 2 | Risky Ruins |
| 14 | Basic {R} Energy |

This was the reference version I kept after exploration: Cinderace + Maximum Belt + Risky Ruins.
I also tested a Sparkling Crystal version, a Deluxe Bomb trade version, a version with more Basic attackers and Heatmor, a version without Risky Ruins, and a Ceruledge ex late-game attacker version.

## Local Evaluation

These results come from local Arena tests on July 4, 2026.
The minimal baseline is a simple comparison opponent.
The five-opponent suite uses fixed proxy opponents with these weights: Lucario 25%, Starmie 20%, Alakazam 20%, Dragapult 20%, and Hop-based mixed proxy 15%.
The 20-game variant sweeps are directional; the reference Cinderace version is the only one I reran at 200 games against the minimal baseline and 100 games per proxy opponent.

| Version | Minimal baseline | Weighted five-opponent suite | Lucario | Starmie | Alakazam | Dragapult | Hop |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sparkling Crystal first build | 42.0% / 50 games | 14.7% / 20 games each | 0.0% | 25.0% | 0.0% | 0.0% | 65.0% |
| Cinderace + Maximum Belt + Risky Ruins | 61.5% / 200 games | 18.5% / 100 games each | 3.0% | 26.0% | 16.0% | 7.0% | 53.0% |
| Deluxe Bomb version | 52.0% / 50 games | 22.5% / 20 games each | 0.0% | 30.0% | 20.0% | 25.0% | 50.0% |
| More Basics / Heatmor version | 40.0% / 50 games | 13.3% / 20 games each | 0.0% | 30.0% | 5.0% | 5.0% | 35.0% |
| No Risky Ruins | Not tested | 10.5% / 20 games each | 0.0% | 10.0% | 5.0% | 0.0% | 50.0% |
| Ceruledge late-game attacker | 42.0% / 50 games | 20.3% / 20 games each | 0.0% | 20.0% | 20.0% | 20.0% | 55.0% |

The final version was stable as an agent.
Across the local Arena runs, it had 0 runtime errors and 0 timeouts.

But the win rate was not close to a ladder candidate.
Beating a minimal baseline did not translate into the matchups that mattered most.
Mega Lucario ex and Dragapult remained extremely bad, and the Water Weakness made the Starmie matchup difficult as well.

## Public Result

The PUBLIC result was **4 wins and 5 losses over 9 games, with 437.0 publicScore**.
The deck did win four games, but I would not read that as the original hypothesis succeeding.
The wins mostly came from games where Hearthflame Mask Ogerpon ex was allowed to attack repeatedly.

| Opponent axis | Result | Read |
|---|---:|---|
| Hop-based deck | Win | Similar to local testing, the deck still had a path against slower non-ex leaning decks. |
| Crustle / Teal Mask Ogerpon | Win | Ogerpon ex had enough turns to keep attacking in a longer game. |
| Snover-focused start | Win | The opponent did not develop much, so the game ended before the deck's structural issues mattered. |
| Fire ex mix | Win | Against an ex deck that did not punish Water Weakness, the Prize race could work. |
| Mega Lucario ex / Hariyama | Loss | The 340-HP line and tempo problem showed up exactly as expected. |
| Mega Starmie ex + Cinderace | Loss | Water Weakness and the opponent's acceleration were too much. |
| Team Rocket's Honchkrow / Articuno | Loss | The deck's heavy three-Energy attack plan did not line up well into disruption and non-ex pressure. |
| Ethan's Typhlosion | Loss | The deck fell behind from the opening and did not deal meaningful damage. |
| Tyranitar | Loss | A high-pressure non-ex attacker pushed through before Ogerpon could stabilize. |

The important detail from the public logs is that Cinderace did not become a reliable acceleration engine.
Some games did start with Cinderace visible, but the attacks I could verify were almost entirely from Hearthflame Mask Ogerpon ex.
The ideal line of using Cinderace to accelerate, then chaining Ogerpon attackers, did not happen consistently enough in PUBLIC games.

## What Worked

Cinderace's Turbo Flare clearly helped in local testing.
Hearthflame Mask Ogerpon ex asks for three Fire Energy, so manual attachment alone is too slow.
When Turbo Flare put Energy onto Benched Ogerpon attackers, the deck produced more turns where Dynamic Blaze was actually online.
The public games were the caveat: that acceleration line did not appear consistently enough there.

Risky Ruins was also important.
It puts 2 damage counters on Basic non-Dark Pokémon when they are placed on the Bench.
That matters against setup Pokémon such as Riolu, Staryu, Dreepy, and Abra.
Dynamic Blaze plus Maximum Belt reaches 330 damage against Pokémon ex, and a prior Risky Ruins counter can make the 340-HP line possible.

## What Did Not Work

The problem was the number of conditions.

Dynamic Blaze reaches 280 damage into Evolution Pokémon.
Against 320-340 HP targets, that is not enough by itself.
The deck needs some mix of prior damage, a Pokémon Tool, a Supporter, or another modifier.
Then, after using Dynamic Blaze, Hearthflame Mask Ogerpon ex discards all its Energy.
That makes the second attacker difficult to prepare on time.

The Deluxe Bomb version tried to turn the deck into a trade plan, but it was not stable enough.
The extra-Basic version added more early actions but diluted the main plan.
The Ceruledge ex version added a late-game damage option, but it increased the setup burden and did not beat the cleaner Cinderace version.

## Takeaway

The main reusable lesson is how to treat 280 damage.

An anti-evolution 280-damage attack looks powerful on paper.
In practice, if the targets have 320-340 HP, 280 becomes a number that asks for one more piece every time.
When that extra piece can be a Stadium, a Tool, a Supporter, or prior damage, a simple rule-based agent loses consistency.

Cinderace's Turbo Flare and Risky Ruins still look useful for future Fire decks.
If I return to a Fire axis, I would rather move that acceleration and early damage-counter package to a higher-HP or higher-damage attacker than keep Hearthflame Mask Ogerpon ex as the main attacker.

I see this deck less as a ladder recommendation and more as a useful negative result.
The public result pointed in the same direction as local testing: Mega Lucario ex and Mega Starmie ex remained difficult, and the Cinderace acceleration plan was not reproducible enough.
It shows where a tempting anti-meta text breaks down once real HP lines, Prize racing, and setup consistency enter the picture.

<!-- notebook cell 2 -->

## Code and Deck

The submitted `deck.csv` and `main.py` are below.
The competition engine assets under `cg/` are Competition Use Only, so I do not include them here. To run this locally, place the official competition `cg/` assets separately.
