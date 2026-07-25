# Mega Kangaskhan ex: A Turn-Two High-Damage Speed Deck

> Extracted from `naoto714__en-mega-kangaskhan-ex-turn-two-speed-deck.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Kangaskhan ex: A Turn-Two High-Damage Speed Deck

<!-- notebook cell 2 -->

## TL;DR

- Mega Kangaskhan ex is a Basic Pokémon, but Rapid-Fire Combo costs three Energy. I paired it with Smoochum's zero-Energy Delightful Kiss, chose to go second, and tried to start dealing damage on my second turn.
- In a controlled local comparison across six matchups and 1,000 games per matchup, replacing a durability package with Unfair Stamp and Xerosic's Machinations raised the unweighted average win rate from 29.7% to 33.7%. The Alakazam matchup moved from 23.4% to 47.3%.
- The refined build went 18-27 across 45 matches in Kaggle's public Game History, a 40.0% win rate. Mega Kangaskhan ex or Koraidon selected a damage-capable attack by my second turn in 21/45 games (46.7%), narrowly missing my 50% target.
- The acceleration worked, but matchup coverage did not. The deck went 1-7 into Crustle/deck-out decks and 0-5 into Marnie's Grimmsnarl ex decks.

<!-- notebook cell 3 -->

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Mega Kangaskhan ex + Smoochum |
| Opening plan | Go second, use Delightful Kiss, then move into Rapid-Fire Combo on the second turn |
| Alakazam plan | Reduce the opponent's hand with Unfair Stamp and Xerosic's Machinations to lower Powerful Hand's damage |
| Crustle plan | Use Koraidon's Shred to ignore effects on the opposing Active Pokémon |
| Accepted risk | Mega Kangaskhan ex gives up three Prize cards, and the deck struggles to rebuild when the first attacker is delayed or removed |
| Agent style | Lightweight rule-based policy using public board information |

Mega Kangaskhan ex is a 300 HP Basic Pokémon. Rapid-Fire Combo starts at 200 damage for three Colorless Energy, then adds 50 damage for each heads flipped before the first tails.

Being Basic removes the evolution wait, but one manual attachment per turn would still make the attack slow. Smoochum changes that calculation: Delightful Kiss costs no Energy and attaches up to two Basic Psychic Energy from the deck to one Benched Pokémon.

<!-- notebook cell 4 -->

## Turning Three Energy into a Second-Turn Attack

The ideal line is short:

1. Start Smoochum in the Active Spot and put Mega Kangaskhan ex on the Bench.
2. On the first turn going second, attach one Energy to Mega Kangaskhan ex.
3. Use Delightful Kiss to attach two Basic Psychic Energy to the Benched Mega Kangaskhan ex.
4. On the next turn, move Mega Kangaskhan ex Active and use Rapid-Fire Combo.

Four copies each of Buddy-Buddy Poffin, Mega Signal, and Ultra Ball help assemble Smoochum plus Mega Kangaskhan ex. Crispin provides an attachment and another Energy in hand. Switch, Surfer, and Kieran help move Smoochum out of the Active Spot.

The useful idea is not simply that a three-Energy attack can be accelerated. It is that a Basic attacker with no evolution delay can convert a zero-Energy setup attack into real damage on the next turn. The cost is also important: Smoochum's first attack deals no damage, so this is a second-turn damage plan rather than a true first-turn attack.

Before testing, I set the success threshold at selecting a damage-capable attack by my second turn in at least half of all games. If the line worked in fewer than half of the games, being a Basic Pokémon would not translate into a consistent speed advantage.

<!-- notebook cell 5 -->

## Reducing the Hand Instead of Adding HP

The first version used Hero's Cape to push Mega Kangaskhan ex from 300 to 400 HP. That looked like a direct way to avoid one-hit Knock Outs. It did not solve the Alakazam matchup.

Alakazam's Powerful Hand places two damage counters for every card in its controller's hand. Five additional cards are enough to offset the 100 HP provided by Hero's Cape.

I replaced Hero's Cape with Unfair Stamp, cut Lillie's Determination from four copies to two, and added two Xerosic's Machinations. The submitted agent recognizes Abra, Kadabra, or Alakazam on the opposing field or in the discard pile and then prioritizes hand disruption.

- Unfair Stamp resets the opponent to two cards after one of my Pokémon is Knocked Out.
- Xerosic's Machinations forces the opponent to discard down to three cards.

This changes the question from “How much damage can I survive?” to “Can I reduce the resource that creates the damage?”

<!-- notebook cell 6 -->

## Local Comparison: 1,000 Games per Matchup

I compared the durability build and the hand-disruption build against the same six public-notebook-derived opponents, with 1,000 games per matchup for each build. Each opponent is one reproducible public deck-and-agent proxy, not the entire archetype. My agent preferred to go second; the actual starting order followed both agents' choices and the match procedure.

| Matchup | Durability build | Hand-disruption build | Change |
|---|---:|---:|---:|
| Alakazam | 23.4% | 47.3% | +23.9pp |
| Dragapult ex | 42.3% | 41.4% | -0.9pp |
| Archaludon ex | 11.0% | 15.2% | +4.2pp |
| Great Tusk / Crustle | 32.0% | 30.8% | -1.2pp |
| Mega Starmie ex | 64.6% | 61.4% | -3.2pp |
| Mega Lucario ex | 5.0% | 6.2% | +1.2pp |
| Unweighted average | 29.7% | 33.7% | +4.0pp |

The targeted Alakazam matchup produced the clear movement. The other matchups shifted by only a few percentage points, and the overall gain survived across 6,000 games.

The public sources for the evaluation panel were [Alakazam](https://www.kaggle.com/code/ryotasueyoshi/rule-based-not-psychic-alakazam-best-5th), [Dragapult ex](https://www.kaggle.com/code/zoli800/top-dragapult-ex-tempo-control-agent), [Archaludon ex](https://www.kaggle.com/code/plamen06/pokemon-steel), [Great Tusk / Crustle](https://www.kaggle.com/code/makthanithin/i-have-one-rear-card), [Mega Starmie ex](https://www.kaggle.com/code/evgendvorkin/pokemon-eda-test-random), and [Mega Lucario ex](https://www.kaggle.com/code/pixiux/ptcg-mega-lucario-ex-v63). The 47.3% result therefore means 47.3% against this Alakazam proxy, not every possible Alakazam deck.

The reusable lesson is that durability should not always be measured as additional HP. When the opponent's damage scales with another resource, attacking that resource can be more effective than expanding the HP buffer.

<!-- notebook cell 7 -->

## Public Result: Acceleration Worked, but Repeatability and Coverage Did Not

The submissions listing retrieved at 13:09 JST on July 17, 2026 showed a publicScore—the public leaderboard's rating metric—of 486.5 for the hand-disruption build. The public leaderboard file generated at 13:06 JST ranked it 4,072nd out of 5,165 teams. Its 45 public Game History matches produced an 18-27 record, or a 40.0% win rate.

At the same snapshot, the earlier durability build had a publicScore of 414.4 and a 14-29 record across 43 public matches, or 32.6%. The score and raw record moved in the same direction as the local comparison, but the two submissions faced different opponent schedules. I therefore treat the controlled local games as the stronger evidence for the card change.

The refined build's public matchup breakdown was as follows. I assigned one primary axis to each opposing 60-card deck, so the categories are exclusive and sum to 45 games.

| Opposing axis | Record | Win rate |
|---|---:|---:|
| Crustle / deck-out | 1-7 | 12.5% |
| Mega Abomasnow ex | 4-4 | 50.0% |
| Dragapult ex | 3-3 | 50.0% |
| Mega Lucario ex / Hariyama | 3-3 | 50.0% |
| Marnie's Grimmsnarl ex | 0-5 | 0.0% |
| Alakazam | 2-2 | 50.0% |
| Mega Starmie ex | 3-1 | 75.0% |
| Hop's Trevenant | 0-2 | 0.0% |
| Other | 2-0 | 100.0% |

Each matchup contains only two to eight games, so the individual percentages are noisy. Still, Alakazam moved from 0-5 in the earlier public run to 2-2 in the refined run. That agrees in direction with the local move from 23.4% to 47.3%, but four public games are not enough to isolate the effect.

<!-- notebook cell 8 -->

## Did the Second-Turn Plan Actually Happen?

Smoochum used Delightful Kiss on the first turn going second in 27 of the 45 public matches (60.0%). I measured speed by the first turn on which Mega Kangaskhan ex or Koraidon selected an attack with printed damage, not by whether damage was actually applied. By that definition, the deck reached a damage-capable attack by my second turn in 21 games (46.7%).

That finished two games short of my 50% target. In nine games, neither Mega Kangaskhan ex nor Koraidon used a damage-dealing attack before the loss.

The three-Energy mechanism was real, but the full chain was not yet over 50% reliable. The deck still had to find both Pokémon, attach from hand, use Delightful Kiss, move Smoochum away, and preserve an attacker. Measuring only “three Energy attached” would hide several failure points; measuring the first actual damage-capable attack exposes them.

<!-- notebook cell 9 -->

## A 20-Match Sample from the July 16 Daily Public Dataset

At around 13:00 JST on July 17, I checked the July 16 daily dataset of 4,760 public matches, which is drawn from the higher-average-rating side of the public Game History. For a small convenience sample, I took the first 20 files returned by the Kaggle API and classified both players' 60-card decks with multi-label signature-card rules. Among the 40 decks, Crustle-related tags appeared 11 times, Marnie/Grimmsnarl tags seven times, Alakazam tags five times, and Starmie tags three times. Because a deck can receive multiple tags, the counts do not sum to 40. This was neither a random nor a representative sample; I used it only to choose follow-up matchups.

That snapshot emphasized exactly the wrong matchups for this build.

- Crustle: a single Koraidon with Shred was not a complete plan. The refined build went 1-7 because it still had to find, power, and move the secondary attacker into place.
- Marnie's Grimmsnarl ex: the build went 0-5. Hand disruption aimed at Alakazam was not a direct answer, and several games ended before a damage-dealing attacker came online.
- Alakazam: the local matchup improved sharply and the public sample was 2-2, but Alakazam was not the only major axis in this 20-match sample.

Improving a matchup is not enough if that matchup is not the largest part of the environment. The value of an improvement depends on both its size and the current frequency of the target deck.

<!-- notebook cell 10 -->

## Takeaway

A three-Energy Basic attacker is not automatically slow. A zero-Energy acceleration attack, the choice to go second, and enough switching cards can create a real second-turn damage plan. The acceleration structure and the hand-focused Alakazam countermeasure were the parts that worked. The 46.7% attack-selection rate and the poor Crustle and Marnie's Grimmsnarl ex records show where the build still fell short.

The metric should be the turn of the first damage-capable attack, not just the turn when three Energy appears. Speed also needs a separate matchup check: the deck must be able to connect against the opponents that are actually common.

My next tests would separate three questions:

1. Can more opening and switching consistency push the second-turn damage rate above 50% without damaging the better matchups?
2. Can the Crustle answer become a complete find-power-switch package instead of one Koraidon slot?
3. Against Marnie's Grimmsnarl ex, are the losses caused primarily by delayed setup or by the Prize race after attacking begins?

<!-- notebook cell 11 -->

## Submitted Deck and Agent

The public Notebook includes the exact submitted `deck.csv` and `main.py` as executable code cells. The competition-provided `cg/` assets are not redistributed and must be added separately for local execution.
