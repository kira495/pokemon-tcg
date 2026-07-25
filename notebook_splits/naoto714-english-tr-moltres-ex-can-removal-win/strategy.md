# Team Rocket's Moltres ex: Can Removal Win Without Taking Prizes?

> Extracted from `naoto714__english-tr-moltres-ex-can-removal-win.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Team Rocket's Moltres ex: Can Removal Win Without Taking Prizes?

<!-- notebook cell 2 -->

## TL;DR

- I tested a Team Rocket's Moltres ex deck built around Evil Incineration, an attack that discards the opponent's Active Pokemon and all attached cards.
- In 1,000-game local tests, the Powerglass version reached 83.5% into Starmie Water, 69.0% into Alakazam, and 49.9% into Dragapult Tempo.
- The same deck stayed structurally weak into fast prize-race decks: 7.7% into Mega Lucario-style opponents and 4.4% into Iono.
- A public snapshot on 2026-06-29 14:00 JST showed 23 PUBLIC games: 11 wins, 12 losses, and 589.6 publicScore.
- The main lesson: effect removal can be a real tempo weapon, but removal that does not take Prizes still needs a clear conversion plan.

<!-- notebook cell 3 -->

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Team Rocket's Moltres ex |
| Key attack | Evil Incineration |
| Core idea | Remove the opponent's built Active Pokemon without using damage |
| Target matchups | Starmie Water, Alakazam, Dragapult-like tempo decks |
| Accepted risks | Mega Lucario, Iono, fast prize racing, Crustle wall |
| Key cards | Team Rocket's Energy, Powerglass, Energy Retrieval, Team Rocket's Ariana, Team Rocket's Proton, Team Rocket's Giovanni |

Evil Incineration is the reason to play this deck.
It discards a Team Rocket's Energy from Team Rocket's Moltres ex; if it does, it discards the opponent's Active Pokemon and all attached cards.

That is not damage.
It can ignore HP, damage reduction, and the usual math around large evolved Pokemon.

It also does not take Prizes.
That is the whole tension of the deck.

Moltres can erase the opponent's investment, but the deck still has to turn that tempo into an actual win.
Sometimes that means deck-out pressure.
Sometimes it means leaving the opponent with no meaningful board.
Sometimes it means using Flame Screen to play a slow prize race after the big threat is gone.

<!-- notebook cell 4 -->

## Why I Built This

My previous Wugtrio ex experiment tried to win by sniping low-HP Bench Pokemon.
That worked into some Water and Hop-style decks, but it did not reach the main walls of the format: Mega Lucario, Crustle, and Alakazam.

Team Rocket's Moltres ex asks a different question.
Instead of sniping around the Active, what if I simply remove the completed Active itself?

That sounded especially relevant into decks that invest a lot into one front Pokemon.
Alakazam-style decks need time to assemble their board.
Starmie Water decks often commit meaningful Energy to the Active.
If Moltres can repeatedly erase that investment, it may win without needing a clean damage race.

The risk was obvious from the start.
If the opponent takes Prizes quickly, Evil Incineration may be too slow, because it does not advance my own Prize count.

<!-- notebook cell 5 -->

## Deck and Agent Concept

The list is heavily Team Rocket-focused.
That keeps the supporting cards coherent:

- Team Rocket's Ariana becomes a stronger draw card.
- Team Rocket's Proton can find the Basic Pokemon that start the board.
- Team Rocket's Giovanni can bring a prepared Moltres active while forcing a target into the opponent's Active Spot.

One important constraint: Team Rocket's Energy is required for Evil Incineration, but it does not pay the Fire requirement by itself.
Moltres still needs Basic Fire Energy.

That means the deck is not just looking for "three Energy."
It specifically wants Fire Energy plus Team Rocket's Energy, while also keeping enough Energy available to attack again after the removal.

The final submitted version cut Team Rocket's Zapdos and Team Rocket's Wobbuffet for Powerglass and a second Energy Retrieval.
Powerglass cannot recover Team Rocket's Energy, so it does not create extra Evil Incineration uses directly.
It still improved the deck by making Basic Fire Energy recovery more stable, which helped Moltres keep attacking after the first removal.

<!-- notebook cell 6 -->

## Local Evaluation

Short runs initially made the deck look more explosive than it really was.
For example, early tests showed Alakazam around 74%.
After increasing the sample to 1,000 games, that settled to 66.3% for the original version.

The Powerglass version looked like the best small improvement.

| Opponent | Powerglass win rate | Read |
|---|---:|---|
| Starmie Water | **83.5%** | The target matchup. Active removal often punishes Energy investment. |
| Alakazam rule | **69.0%** | Moltres can erase the prepared Active and push toward deck-out wins. |
| Dragapult Tempo | 49.9% | Close to even. Removal matters, but the prize race is still hard. |
| Hop mixed | 42.7% | Playable but unfavored; not taking Prizes hurts. |
| baseline_1084 | 6.3% | Too fast and direct. |
| Crustle-aware Lucario | 7.7% | Moltres is usually too slow. |
| Iono | 4.4% | Disruption plus Lightning weakness is a structural problem. |

The important part is not only the top line.
Powerglass improved Starmie Water, Alakazam, Dragapult Tempo, and Hop mixed by a few points each.
It did not solve Iono or Lucario.

That tells me the remaining weakness is not a small consistency issue.
It is a win-condition issue.

<!-- notebook cell 7 -->

## Public Result

At the 2026-06-29 14:00 JST snapshot, this submission had 23 PUBLIC games, an 11-12 record, and 589.6 publicScore.
This is a moving public snapshot, not a final rating.

| Matchup cluster | Record | Read |
|---|---:|---|
| Mega Lucario / Solrock-Lunatone variants | 4-1 | A surprising public upswing, but it conflicts with 1,000-game local testing. I treat this as small-sample variance and opponent-implementation spread, not as a solved matchup. |
| Water ex / Abomasnow-like decks | 2-3 | The Starmie-targeting idea did not generalize cleanly to the wider public Water ex field. |
| Other non-ex / Dragapult-like games | 3-0 | Thin boards can still be punished by Active removal. |
| Alakazam / Psychic-like decks | 1-1 | The removal plan can work, but the deck can still collapse before Moltres is ready. |
| Crustle / Grass wall | 1-3 | Flame Screen and slow pressure were usually not enough to break the wall. |
| Team Rocket's Honchkrow / Porygon | 0-1 | Another Team Rocket deck, but this one converted Supporters into damage and won the prize race. |
| Steel ex / Zacian-like deck | 0-2 | Fast pressure and large attackers punished the slow setup. |
| Grass / Normal ex deck | 0-1 | Lost the tempo race to Mega Kangaskhan, Meowth, and Ogerpon-style pressure. |

The clearest action-level signal was Evil Incineration itself.
In the 23 public games, Moltres used Evil Incineration at least once in 19 games.
Those games went 11-8.
The four games where Evil Incineration never happened went 0-4.

That is not enough to claim causality.
But it does show that this deck lives or dies by reaching Evil Incineration.

<!-- notebook cell 8 -->

## What Worked

The core idea worked.
Moltres can attack the game from an unusual angle by removing the opponent's Active Pokemon instead of trying to damage through it.

That matters into decks that concentrate resources on the Active.
Starmie Water and Alakazam were the clearest examples in local testing, and the public games showed some of the same pattern.

The Powerglass change was also useful.
It was not a dramatic rebuild, but it gave the deck more stable access to Basic Fire Energy after the first big removal.
In a deck where one missing Fire Energy can stop the whole plan, that small improvement mattered.

<!-- notebook cell 9 -->

## What Did Not Work

The biggest issue is still the Prize race.

If the opponent has another attacker ready, discarding the Active does not automatically win the game.
Moltres may remove a lot of investment and still fall behind on Prizes.

That is why the fast matchups stayed bad locally.
Mega Lucario-style decks, Iono, and baseline aggressive decks can pressure before Moltres turns removal into a win.

The public 4-1 into Lucario-like decks was interesting, but I would not build a conclusion on it.
The larger local result says the matchup is bad.
The public result says the ladder can swing a lot when the sample is small and opponent implementations differ.

<!-- notebook cell 10 -->

## Takeaway

Effect removal is a strong idea for AI deck building because it changes the axis of interaction.
Instead of asking whether my attacker can deal enough damage, it asks whether the opponent can survive losing the Active Pokemon and all attached cards.

But removal without Prizes is not a win condition by itself.
The deck must decide what the removal converts into:

- deck-out pressure,
- no-board wins,
- a delayed prize race,
- or a second attacker that takes Prizes after Moltres clears the way.

This version is a good meta experiment, not a broad ladder answer.
If I keep working on Team Rocket's Moltres ex, the next step is not simply "more removal."
It is finding the cleanest way to turn the removal turn into a real win.

<!-- notebook cell 11 -->

## Reproducible Files

The cells below reproduce the submitted `deck.csv` and `main.py`. The competition-provided `cg/` assets are not included. To run locally, place the `cg/` files from the Kaggle Competition Data separately.
