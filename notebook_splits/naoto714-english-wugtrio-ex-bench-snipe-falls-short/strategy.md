# Wugtrio ex Snipe Test: When Bench Damage Is Not Enough

> Extracted from `naoto714__english-wugtrio-ex-bench-snipe-falls-short.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Wugtrio ex Snipe Test: When Bench Damage Is Not Enough

<!--
Title handoff:
- English H1: # Wugtrio ex Snipe Test: When Bench Damage Is Not Enough
- English metadata title: [English] Wugtrio ex: Bench Snipe Falls Short
- English id: naoto714/english-wugtrio-ex-bench-snipe-falls-short
-->

## TL;DR

- I tested a **Wugtrio ex** deck built around **Tricolor Pump**, trying to win by sniping low-HP setup Pokemon before they evolved.
- The target was not to beat large Mega ex Pokemon head-on. The target was to collapse boards that rely on small Basics and Stage 1 setup lines.
- In 1000-game local checks, the deck was strong into the matchups that naturally expose those targets: **77.2% vs Hop mixed** and **69.0% vs Mega Starmie ex-style water**.
- It failed badly into the main field: **7.8% vs Mega Lucario/Hariyama**, **23.7% vs Alakazam**, and **0.1% vs Crustle**.
- The takeaway: bench sniping can be real, but it is not enough if the prize trade, weakness, and opponent's rebuild speed are all unfavorable.

This is not a success note.

It is still a useful experiment. Wugtrio ex had a real matchup profile: excellent into some setup-heavy decks, almost unplayable into others. That makes it a good case study for when targeted damage becomes a win condition, and when it only looks like one.

## The Idea

Wugtrio ex has one especially interesting attack: **Tricolor Pump**.

It discards up to three Energy cards from hand, then deals 60 damage to one of the opponent's Pokemon for each Energy discarded. At full value, that is 180 damage to any target, Active or Benched.

The plan was not to punch through large Mega ex Pokemon directly.

The plan was to remove the Pokemon that those decks need before they become large:

- Staryu, Finizen, and Feebas in water decks
- Hop's Phantump and Dunsparce in Hop-style decks
- Abra and Kadabra in Alakazam decks
- Riolu and Makuhita in Mega Lucario/Hariyama decks

That is a natural idea: if the final attacker is too large to trade with, attack the setup instead.

The deck was therefore very focused:

| Role | Cards |
|---|---|
| Main line | Wiglett / Wugtrio ex |
| Energy | 20 Basic Water Energy |
| Search and evolution | Buddy-Buddy Poffin, Ultra Ball, Hyper Aroma, Tera Orb |
| Energy refill | Energy Retrieval, Energy Search |
| Rebuild | Night Stretcher, Lana's Aid |
| Supporters | Hilda, Salvatore, Carmine, Naveen |

The agent plan was equally direct:

- Set up Wugtrio ex quickly.
- Keep Water Energy in hand.
- Use Tricolor Pump to remove important low-HP targets.
- Use Numbing Hold only when the snipe plan is not available.

This was a test of the deck concept more than a test of a sophisticated pilot.

## Local Validation

I tested the deck against seven local proxy opponents, 1000 games each.

| Opponent | Record | Win rate | Read |
|---|---:|---:|---|
| Hop mixed | 770-227-3 | **77.2%** | The deck could repeatedly remove small setup Pokemon. This was the cleanest Wugtrio matchup. |
| Mega Starmie ex-style water | 690-310 | **69.0%** | Water setup Basics were easy targets, and Wugtrio ex's Lightning type mattered. |
| Dragapult tempo | 423-576-1 | 42.3% | Unfavored, but not hopeless. Some games were won by removing setup before the board stabilized. |
| Iono disruption | 250-750 | 25.0% | Hand disruption and board pressure made Wugtrio's Energy-based plan unreliable. |
| Alakazam | 237-763 | 23.7% | Sniping Abra/Kadabra helped, but did not stop Alakazam often enough. |
| Mega Lucario/Hariyama | 78-921-1 | 7.8% | Fighting weakness and the two-prize trade were too punishing. |
| Crustle | 1-999 | **0.1%** | Crustle's anti-ex wall almost completely shut off the main attacker. |

The matchup spread is extreme.

The deck is not generically weak. It is sharply targeted. When the opponent exposes the right low-HP targets and cannot rebuild fast enough, Wugtrio ex looks strong. When the opponent's main plan survives the snipes, Wugtrio ex falls behind very quickly.

## Why It Worked Into Water

The water matchup explains the deck's upside.

Mega Starmie ex-style decks tend to put small Basics into play: Staryu, Finizen, Feebas, and similar setup pieces. Wugtrio ex can remove those with Tricolor Pump before they evolve.

Wugtrio ex is also a Tera Lightning Pokemon. That makes the water matchup even cleaner in some board states.

The result shape matched the concept. Against the Starmie water proxy, Wugtrio won 690 games. Of those, 644 ended by leaving the opponent with no Active Pokemon, not by simply taking six prizes through large attackers.

That is exactly what the deck was built to do: collapse the board before the large attackers could matter.

## Why It Failed Into Mega Lucario

Mega Lucario/Hariyama is close to the opposite matchup.

The most important detail is type and weakness:

**Wugtrio ex is a Lightning-type Pokemon with Fighting weakness.**

Mega Lucario ex's **Aura Jab** normally deals 130 damage. Into Wugtrio ex, it becomes 260 damage, enough to knock out a 250-HP Wugtrio ex. Aura Jab also accelerates Basic Fighting Energy from the discard pile to the Bench.

So Mega Lucario is not just taking a two-prize knockout. It is also building the next attacker while doing it.

Wugtrio's plan is to remove Riolu and Makuhita before they evolve. That sounds reasonable, but the trade is poor:

- Tricolor Pump often needs two Energy discards to take one small knockout.
- Those targets are usually one-prize Pokemon.
- Wugtrio ex gives up two prizes.
- Once Mega Lucario ex is established, Wugtrio ex is weak to its main attack.

The result is a broken exchange. Wugtrio spends resources to take small prizes, while Lucario converts one attack into a two-prize knockout and future Energy acceleration.

This is not a small priority bug. It is a structural matchup problem.

## Why It Failed Into Alakazam

Alakazam is less brutal than Mega Lucario, but still unfavorable for a different reason.

Abra and Kadabra are good Tricolor Pump targets. Wugtrio can remove them.

The problem is that Alakazam decks are built to rebuild the line. With multiple Abra, multiple Kadabra, Rare Candy, and search Supporters, removing one or two pieces does not always stop the first or second Alakazam from appearing.

There is also a prize-trade problem:

- Alakazam is a one-prize Pokemon.
- Wugtrio ex is a two-prize Pokemon.
- Alakazam's **Powerful Hand** places damage counters based on hand size and can keep pressuring Wugtrio ex.
- Wugtrio often spends Energy cards to remove setup pieces without creating a lasting lead.

The snipe plan works at the action level, but not enough at the game-plan level.

That distinction matters. A deck can make the intended plays and still be wrong for the matchup.

## Why Crustle Was Almost Unwinnable

Crustle was the worst matchup by far.

Crustle's Ability prevents damage from attacks by the opponent's Pokemon ex. Wugtrio ex is a Pokemon ex, and its main attack is damage from an attack.

There is a narrow idea of sniping Dwebble before it evolves, but the Crustle deck is built around a dense 4-4 line plus durability and healing. Once Crustle appears, Wugtrio's main plan is mostly turned off.

A 1-999 result over 1000 games is not just variance. It is the matchup saying "no."

## What I Learned

This experiment was useful because it separated two questions that are easy to mix together:

1. Can the deck execute its unique plan?
2. Does that plan actually beat the common decks?

For Wugtrio ex, the answer was:

- Yes, the snipe plan works.
- No, it does not beat the current main decks.

The reusable lesson is about targeted damage decks.

### 1. The target must be strategically important

Against water and Hop decks, removing small Pokemon often ended the game or delayed evolution enough to win.

Against Alakazam, removing small Pokemon was useful but not decisive, because the deck could rebuild.

### 2. The prize trade must still make sense

Wugtrio ex is a two-prize attacker.

If it spends resources taking one-prize knockouts and then gets knocked out immediately, the game can still be losing even when the snipes are successful.

### 3. Weakness can override the whole concept

Wugtrio ex's Lightning type helped against water.

Its Fighting weakness destroyed the Mega Lucario matchup.

The same type line created both the best matchup and one of the worst matchups.

## Conclusion

Wugtrio ex is interesting as a targeted answer to water and Hop-style setup decks.

It is not a broad ladder deck for a field full of Mega Lucario ex and Alakazam.

If the public field moved heavily toward water or Hop-style decks, I would consider revisiting Wugtrio ex. If the main goal is to beat Mega Lucario and Alakazam, I would not keep forcing this axis. I would start from a different main attacker or a different prize-trade structure.

The value of this experiment is not the final list. The value is the boundary it draws:

**bench sniping becomes a real win condition only when the targets matter, the opponent cannot rebuild, and the prize exchange still works.**

## Decklist

Human-readable summary:

| Count | Card |
|---:|---|
| 4 | Wiglett |
| 4 | Wugtrio ex |
| 20 | Basic Water Energy |
| 4 | Buddy-Buddy Poffin |
| 4 | Ultra Ball |
| 1 | Hyper Aroma |
| 2 | Tera Orb |
| 4 | Energy Retrieval |
| 3 | Energy Search |
| 2 | Night Stretcher |
| 2 | Lana's Aid |
| 4 | Hilda |
| 2 | Salvatore |
| 2 | Carmine |
| 2 | Naveen |

Raw card IDs, in submission order:

```text
50
50
50
50
52
52
52
52
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
1086
1086
1086
1086
1121
1121
1121
1121
1082
1127
1127
1118
1118
1118
1118
1097
1097
1184
1184
1119
1119
1119
1225
1225
1225
1225
1189
1189
1192
1192
1239
1239
```
