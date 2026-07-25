# Mega Scrafty ex: Can Counter Damage Become a Win Condition?

> Extracted from `naoto714__en-mega-scrafty-ex-can-counter-damage-carry.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Scrafty ex: Can Counter Damage Become a Win Condition?

## TL;DR

- I submitted a Mega Scrafty ex deck built around turning the opponent's attacks into extra damage.
- The first idea was a Punk Helmet-style counter deck, but the best tested version used Deluxe Bomb as the ACE SPEC instead.
- In local validation, the deck was playable into library-out and Mega Starmie ex, but it was very weak into Mega Lucario ex and Archaludon-like high-pressure decks.
- The first public snapshot reached `526.0` publicScore and went `3-7` across 10 PUBLIC games. Mega Scrafty ex evolved in `10/10` games, but Outlaw Leg was used in only `4/10` games.
- The reusable lesson: counter damage is not only a damage-math question. With a 3-Prize Mega ex, the Prize race matters just as much as the damage total.

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Mega Scrafty ex + Deluxe Bomb counter-damage deck |
| Key cards | Mega Scrafty ex, Deluxe Bomb, Spiky Energy, Munkidori, Spiritomb |
| Main idea | Let the opponent attack into Mega Scrafty ex, then convert that hit into damage counters and a follow-up Outlaw Leg KO |
| Target matchups | Mega Starmie ex, Great Tusk / Crustle library-out, slower evolution decks |
| Accepted risks | Mega Lucario ex, Archaludon-style durability, and the 3-Prize liability of Mega ex Pokemon |
| Agent style | Lightweight rule-based pilot |

The starting question was simple: Outlaw Leg only does 160 damage, but what if the opponent's own attack supplies the missing damage?

Mega Scrafty ex places damage counters when it is damaged by an opposing attack. Spiky Energy, Spiritomb, Deluxe Bomb, and Munkidori can add more damage counters around that exchange. In the best case, the opponent attacks first, takes counter damage, and then falls into range of Outlaw Leg.

The catch is also obvious: making the opponent attack your Active Pokemon is dangerous when that Pokemon is a Mega ex worth 3 Prize cards. If the counter damage does not immediately turn into Prize cards, the deck falls behind very quickly.

## Why Deluxe Bomb Over Punk Helmet?

The original version leaned toward Punk Helmet. After testing, that was not enough damage.

- Mega Scrafty ex counter damage: 50
- Punk Helmet: 40
- Total counter package: 90
- Outlaw Leg: 160
- Combined pressure: 250

That number still misses many large Pokemon, including Mega Lucario ex. Spiky Energy and Munkidori can push the total higher, but every extra piece makes the setup less reliable.

Across the variants I tested, Deluxe Bomb performed better than a pure Punk Helmet plan. The reason was not subtle: for this deck, one large counter burst was more useful than several small nuisance effects. If the deck expects Mega Scrafty ex to get hit, the hit needs to convert into a Prize-taking line immediately.

## Local Evaluation

I first tested several Mega Scrafty ex variants. The table below is a 50-game-per-matchup screening sweep.

| Variant | Goal | Weighted win rate | Notes |
|---|---|---:|---|
| Deluxe Bomb | Add a 120-damage counter burst when Mega Scrafty ex is hit | 0.281 | Best overall, and still playable into Mega Starmie ex |
| Punk Helmet / Unfair Stamp | Combine smaller counter damage with hand disruption | 0.268 | 90 counter damage was often not enough into large attackers |
| Survival Brace | Keep Mega Scrafty ex alive for one more counter turn | 0.265 | It bought time, but not enough tempo |
| Wally recovery | Pick up a damaged Mega Scrafty ex and try to reset it | 0.246 | Healing helped, but it often gave up attacking tempo |
| Psychic splash | Add a Psychic attacker for Mega Lucario ex | 0.205 | The splash hurt consistency and did not fix Lucario |

After that screening, I reran the top Scrafty plans at 300 games per matchup.

| Candidate | Weighted win rate | Alakazam | Archaludon-like | Library-out | Mega Lucario ex | Dragapult ex | Mega Starmie ex |
|---|---:|---:|---:|---:|---:|---:|---:|
| Deluxe Bomb | 0.271 | 0.227 | 0.060 | 0.657 | 0.040 | 0.361 | 0.586 |
| Punk Helmet / Unfair Stamp | 0.264 | 0.233 | 0.060 | 0.610 | 0.037 | 0.370 | 0.569 |

I submitted the Deluxe Bomb version. The difference was not huge, but for this counter-damage concept, one large 120-damage counter burst was closer to a real Prize-taking line than stacking smaller 40-damage effects.

The matchup spread was still very polarized. The deck could play real games into library-out and Mega Starmie ex, but Mega Lucario ex was close to hopeless. Mega Scrafty ex is slow, asks for three Energy, and is punished heavily when it gets Knocked Out.

## Public Result Snapshot

The first public snapshot I checked showed `526.0` publicScore and a `3-7` record across 10 PUBLIC games.

| Opponent archetype | Record |
|---|---:|
| Hop's Trevenant/Snorlax | 1-0 |
| Dragapult ex | 0-1 |
| Crustle wall | 0-1 |
| Mega Starmie | 1-0 |
| Mega Lucario / Hariyama | 0-2 |
| Alakazam | 0-1 |
| Marnie's Grimmsnarl ex | 0-2 |
| Great Tusk / Crustle library-out | 1-0 |

The public games mostly supported the local read.

- Mega Scrafty ex evolved in `10/10` games.
- Outlaw Leg was used in `4/10` games, `18` times total.
- Deluxe Bomb was attached to Mega Scrafty ex in `6/10` games.
- Spiky Energy was attached to Mega Scrafty ex in `5/10` games.
- Estimated damage-counter pressure onto the opponent totaled `2780`, compared with `2040` regular damage.

So the concept did function. Mega Scrafty ex was not failing to evolve, and the counter-damage package was producing damage. The larger problem was that the deck often still lost the Prize race after doing the thing it was built to do.

The Mega Lucario / Hariyama matchup was especially rough at 0-2 in the public snapshot. That matched local testing. Mega Lucario ex applies pressure too quickly, and Mega Scrafty ex's 3-Energy attack does not recover tempo fast enough.

On the other hand, the deck did take games from Mega Starmie ex and Great Tusk / Crustle library-out. Ten games is only a small sample, but those results line up with the local panel: when the opponent cannot cleanly turn each attack into a 3-Prize swing, counter damage can matter.

## What Worked

The best part of this experiment was separating the idea of “annoying counter damage” from “counter damage that wins the game.”

Punk Helmet plus Mega Scrafty ex looks cute, but 90 counter damage is not enough by itself. Deluxe Bomb made the damage math more realistic, because it created turns where the opponent's attack actually changed the next KO threshold.

The deck also did not fail because Mega Scrafty ex never appeared. In the 10 public games, it evolved every time. The problem was not setup collapse; it was that the completed board was still underpowered into the wrong matchups.

## What Did Not Work

The biggest miss was treating counter damage as a win condition without solving the Prize race.

Counter damage only happens after the opponent attacks. If Mega Scrafty ex gets Knocked Out, the opponent takes 3 Prize cards. That means the counter damage has to lead into an immediate Prize swing, not just make the board look damaged.

The Mega Lucario ex matchup also stayed bad. If this deck wanted to target Lucario seriously, it would need a different defensive plan or a separate attacker. Mega Scrafty ex alone is not enough.

## Next Questions

If I continued this idea, I would test three directions:

1. Move Mega Scrafty ex from the main plan into a secondary punish card.
2. Add more proactive Prize-taking lines instead of waiting for counter damage.
3. Accept that Mega Lucario ex is a bad matchup and tune the deck only for library-out, Mega Starmie ex, and slower evolution decks.

For now, my conclusion is: the Mega Scrafty ex counter package works, but it is not strong enough to fight the center of the meta head-on.

## Takeaway

When evaluating counter-damage cards, do not stop at the damage total.

I would check three things:

- Does the counter damage put the opponent's main attacker into a real KO range?
- Can the counter-damage Pokemon afford to be Knocked Out in the Prize race?
- Can the agent reliably convert the damaged board into Prize cards?

Mega Scrafty ex + Deluxe Bomb made that lesson very visible.

## Deck

<!-- notebook cell 3 -->

## Agent Code
