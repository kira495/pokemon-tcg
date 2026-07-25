# Team Rocket's Kangaskhan ex: 220 Damage Picks Its Meta

> Extracted from `naoto714__en-team-rocket-s-kangaskhan-ex-220-pressure.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Team Rocket's Kangaskhan ex: 220 Damage Picks Its Meta

## TL;DR

- I started from a Team Rocket's Porygon-Z idea, then moved the main role to Team Rocket's Kangaskhan ex.
- The deck concept is simple: play a Team Rocket Supporter every turn, then attack for 220 damage with Wicked Impact.
- In local validation, this was much better than the Porygon-Z-main version. The final Kangaskhan version reached 57.2% in my five-opponent weighted test.
- On the public ladder sample I checked, it finished 18-19 across 37 PUBLIC games with 484.4 publicScore. It performed well into Mega Abomasnow ex, Dragapult, Hop, and Raging Bolt/Ogerpon-like decks, but lost badly to Mega Lucario ex and Starmie variants.
- The reusable lesson: using Team Rocket Supporters as a repeatable attack condition was more stable than using them mainly as discard fuel for Porygon-Z. The cost is that the deck spends its Supporter for damage, leaving less room for acceleration, gust, and disruption.

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Team Rocket's Kangaskhan ex |
| Secondary plan | Team Rocket's Porygon-Z |
| Main win condition | Play a Team Rocket Supporter, then attack for 220 damage with Wicked Impact |
| Target matchups | Decks where repeated 220-damage attacks can keep up with the prize race |
| Accepted risks | Fighting weakness into Mega Lucario ex, and reduced flexibility from spending the Supporter slot on damage |
| Agent style | Rule-based, prioritizing stability and the main attacker plan |

This deck did not begin as a Kangaskhan deck.
The first idea was Team Rocket's Porygon-Z.

R Command scales with the number of Team Rocket Supporters in the discard pile.
That is an appealing structure: use Team Rocket Supporters early to develop, then let those used Supporters become late-game damage.

In practice, the Porygon-Z-main version was too slow.
A non-ex Stage 2 attacker needs time to evolve, attach Energy, and build enough discard fuel.
By the time R Command became threatening, the board or prize race was often already behind.

So I flipped the role of the Supporters.
Instead of treating Team Rocket Supporters mainly as discard fuel, I treated them as the attack condition for Team Rocket's Kangaskhan ex.
Porygon-Z stayed in the deck, but as a late-game closer rather than the main engine.

That made the deck much cleaner.

## What Changed

The final version played four Team Rocket's Kangaskhan ex, a heavy Dark Energy package, four Team Rocket's Energy, and seventeen Team Rocket Supporters.
The intended turn pattern was straightforward:

1. Play a Team Rocket Supporter.
2. Attack with Team Rocket's Kangaskhan ex for 220 damage.
3. Repeat until Porygon-Z can clean up a late target if needed.

The Porygon-Z line was trimmed to 3-1-2.
It was still useful, but no longer the reason the deck had to function.

I also removed Grand Tree.
When Porygon-Z is the main attacker, accelerating evolution is tempting.
But Grand Tree helps both players, and that was too much of a gift to opposing evolution decks.
Once Kangaskhan became the main attacker, Team Rocket's Factory and Survival Brace fit the plan better.

## Local Evaluation

Moving from Porygon-Z-main to Kangaskhan-main was a large improvement.

| Version | minimal / Mega Abomasnow random | Five-opponent weighted | Starmie | Alakazam | Lucario | Dragapult | Hop |
|---|---:|---:|---:|---:|---:|---:|---:|
| Porygon-Z main | 66.0% (200 games) | 23.8% (50 each) | 42.0% | 14.0% | 4.0% | 10.0% | 54.0% |
| Kangaskhan + Mewtwo | 85.5% (200 games) | 53.2% (50 each) | 72.0% | 80.0% | 2.0% | 26.0% | 73.5% |
| Kangaskhan Factory Brace | 84.6% (500 games) | 57.2% (100 each) | 73.0% | 85.0% | 3.0% | 39.0% | 76.0% |

The warning sign was also clear.
Lucario was almost unwinnable.
Team Rocket's Kangaskhan ex is weak to Fighting, and the deck's three-Energy attack plan does not line up well into Mega Lucario ex's tempo.

Even with that weakness, the local results against Starmie, Alakazam, and Hop were promising enough to test the deck publicly.

## Public Result

At the snapshot I checked on 2026-07-03 08:22 JST, the submission had 37 PUBLIC games:

- Record: 18-19
- publicScore: 484.4

This was not a strong ladder result, but it was a useful diagnostic result.

| Opponent group | Record | Read |
|---|---:|---|
| Mega Abomasnow ex variants | 5-1 | Repeated 220 damage kept the prize race manageable |
| Raging Bolt / Ogerpon variants | 4-1 | Fixed 220 damage was still relevant into high-HP attackers |
| Dragapult variants | 4-2 | Better than local testing suggested; Porygon-Z mattered in some late games |
| Hop variants | 3-0 | The deck kept a real win condition here |
| Archaludon / Cinderace variants | 1-1 | Close to even, depending on tempo |
| Mega Lucario ex variants | 1-5 | The expected structural weakness showed up |
| Starmie variants | 0-4 | The local advantage did not reproduce against public variants |
| Cynthia variants | 0-2 | 220 damage alone was not enough once they established board pressure |
| Other one-off variants | 0-3 | Iono, Mega Kangaskhan ex, and Marnie's Grimmsnarl ex variants |

The most important miss was Starmie.
Locally, the final Kangaskhan version reached 73.0% into my Starmie test opponent.
In PUBLIC games, it went 0-4.

My local Starmie opponent was useful for testing a Water ex prize race, but it did not represent the full range of public Starmie variants.
The public versions included Energy disruption, acceleration, and secondary attackers.
Against that mix, simply presenting a three-Energy Kangaskhan and attacking for 220 was not enough.

The Lucario result was less surprising.
The local test already showed a severe weakness, and the public result confirmed it.

## What Worked

The Kangaskhan pivot worked.

Porygon-Z asks the deck to build damage over time.
Kangaskhan converts the same Supporter package into immediate damage.
For a rule-based agent, that matters a lot.

The deck does not need a delicate combo turn.
It needs to play a Team Rocket Supporter and attack.
That simple plan was enough to beat Mega Abomasnow ex, Dragapult, Hop, and several Raging Bolt/Ogerpon-style decks in the public sample.

## What Did Not Work

The deck spends its Supporter slot to turn on damage.
That is the core strength, but also the core restriction.

If Kangaskhan does not get a Team Rocket Supporter that turn, Wicked Impact drops from 220 to 120.
So the deck wants a very high Team Rocket Supporter count.
But that makes it harder to use the Supporter slot for acceleration, gust, disruption, or hand recovery.

Mega Lucario ex punished the Fighting weakness and tempo gap.
Starmie variants punished the Energy requirements and the lack of flexible Supporter turns.

Those losses look more like deck-structure problems than small agent-priority problems.

## Takeaway

Team Rocket Supporters can be used in two different ways:

1. As discard fuel for Team Rocket's Porygon-Z.
2. As a repeatable attack condition for Team Rocket's Kangaskhan ex.

For this experiment, the second use was much more stable.
Immediate, repeatable 220 damage was easier for the agent to execute than a delayed Stage 2 damage plan.

The open question is how to keep that Supporter density while gaining real counterplay into Energy disruption and Fighting attackers.
If the deck cuts too many Team Rocket Supporters, Kangaskhan loses its 220-damage reliability.
If it keeps too many, it stays inflexible.

That tension is the next thing I would test.

## Deck List

This table was generated from the submitted deck list by Card ID.

| Count | Card | Japanese name |
|---:|---|---|
| 4 | Team Rocket's Kangaskhan ex | ロケット団のガルーラex |
| 3 | Team Rocket's Porygon | ロケット団のポリゴン |
| 1 | Team Rocket's Porygon2 | ロケット団のポリゴン2 |
| 2 | Team Rocket's Porygon-Z | ロケット団のポリゴンZ |
| 1 | Team Rocket's Murkrow | ロケット団のヤミカラス |
| 1 | Team Rocket's Articuno | ロケット団のフリーザー |
| 4 | Team Rocket's Energy | ロケット団エネルギー |
| 9 | Basic {D} Energy | 基本【悪】エネルギー |
| 2 | Rare Candy | ふしぎなアメ |
| 1 | Night Stretcher | 夜のタンカ |
| 4 | Ultra Ball | ハイパーボール |
| 1 | Switch | ポケモンいれかえ |
| 2 | Team Rocket's Great Ball | ロケット団のスーパーボール |
| 4 | Team Rocket's Transceiver | ロケット団のレシーバー |
| 1 | Survival Brace | サバイブギプス |
| 1 | Powerglass | 力の砂時計 |
| 2 | Team Rocket's Factory | ロケット団のファクトリー |
| 4 | Team Rocket's Ariana | ロケット団のアテナ |
| 1 | Team Rocket's Archer | ロケット団のアポロ |
| 4 | Team Rocket's Giovanni | ロケット団のサカキ |
| 4 | Team Rocket's Petrel | ロケット団のラムダ |
| 4 | Team Rocket's Proton | ロケット団のランス |

<!-- notebook cell 2 -->

## Code and Deck

The following cells contain the submitted deck and agent code. The competition engine assets are not included; use the competition-provided engine assets when running locally.
