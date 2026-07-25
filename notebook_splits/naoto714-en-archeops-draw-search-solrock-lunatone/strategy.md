# Archeops Devolve: Improving Consistency with Solrock/Lunatone

> Extracted from `naoto714__en-archeops-draw-search-solrock-lunatone.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Archeops Devolve: Improving Consistency with Solrock/Lunatone

## TL;DR

- I tested an Archeops deck built around devolving opposing Evolution Pokemon, then using `Rock Throw` for 100 damage to KO the lower-HP pre-evolution.
- The first version often failed before Archeops entered play.
- The improved version added a Solrock/Lunatone draw engine plus Dusk Ball, Poke Pad, Ultra Ball, Fighting Gong, Carmine, and Lillie's Determination.
- That change worked on one axis: Archeops evolved in 13 of 15 public games, compared with 4 of 12 in the earlier version.
- The public result was still poor: 6-9 in PUBLIC games, with a publicScore of 350.2.
- The main lesson is that making a combo happen and making that combo win the game are two different constraints.

## The Deck Idea

The deck is built around Archeops.

The plan is simple: use Archeops to devolve an opposing Evolution Pokemon, then attack with `Rock Throw` for 100 damage. Against targets such as Mega Lucario ex, the idea is to turn a large evolved attacker back into Riolu and take a prize with a single-prize non-ex Pokemon.

The problem is that Archeops is not a normal Stage 1 line. It starts from Antique Plume Fossil, evolves into Archen, and then into Archeops. The first version of the deck lost many games before reaching that point.

So I rebuilt the deck around draw and search.

| Role | Cards |
|---|---|
| Main line | Antique Plume Fossil, Archen, Archeops |
| Draw | Lunatone, Solrock, Lillie's Determination, Carmine |
| Search | Dusk Ball, Poke Pad, Ultra Ball, Fighting Gong |
| Disruption / protection | Neutralization Zone |

The Solrock/Lunatone package was the key change. Lunatone can discard a Basic Fighting Energy from hand to draw 3 cards if Solrock is in play. For a fossil Stage 2 deck, that is a tempting engine: it digs toward the Fossil, Archen, Archeops, and Energy pieces quickly.

But the public result showed the other side of that engine: drawing harder also spends resources faster.

## Local Results Looked Promising

In local Arena tests, the Draw/Search version looked much better than the first version.

| Version | Mega Lucario-like | Mega Starmie-like | Alakazam-like | Dragapult-like |
|---|---:|---:|---:|---:|
| Initial version | 33.0% | 78.0% | 3.0% | 28.5% |
| Draw/Search 2-2 | 41.0% | 83.5% | 26.0% | 68.5% |
| Draw/Search 3-3 | 55.7% | 82.4% | 24.0% | 62.6% |

At this point the deck looked real enough to test publicly. It had improved into Mega Lucario-like opponents, stayed strong into Mega Starmie-like opponents, and became much better into Dragapult-like opponents.

The mistake was assuming those local opponents represented the public sample well enough.

## Public Result: The Setup Improved, But the Deck Still Did Not Win Enough

The Draw/Search 3-3 version went 6-9 in 15 PUBLIC games and reached publicScore 350.2.

That is only a small improvement over the earlier version, which went 3-9 in 12 PUBLIC games and reached publicScore 328.9.

The important part is the setup rate.

| Submission | PUBLIC record | Games where Archeops evolved |
|---|---:|---:|
| Initial version | 3-9 | 4/12 |
| Draw/Search 3-3 | 6-9 | 13/15 |

So the consistency package did solve one problem. Archeops was much more likely to enter play.

But the deck still did not convert that setup into enough wins.

The public opponents were not mostly Mega Lucario-like decks. The visible sample included Mega Abomasnow ex, Hop decks, Jolteon ex, Mega Froslass ex + Mega Starmie ex, Dragapult variants, and Centiskorch / Chansey-style decks. The Mega Lucario improvement from local testing did not translate cleanly into the public score.

## The New Problem: Deck-Out and Energy Exhaustion

The public games suggested a new failure mode.

Among the 9 losses, 5 ended with my deck at 0 cards. None of the 6 wins ended with my deck at 0 cards.

| Result | Games | Finished with 0 deck cards | Average deck remaining | Average discard size | Energy discarded from hand |
|---|---:|---:|---:|---:|---:|
| Wins | 6 | 0 | 14.5 | 23.2 | 3.3 on average |
| Losses | 9 | 5 | 10.9 | 32.4 | 4.8 on average |

This is the most useful finding from the submission.

The deck became better at finding Archeops, but it often paid too much to get there. Lunatone discards Basic Fighting Energy. Ultra Ball discards two cards. Carmine replaces the hand. Lillie's Determination does not directly discard cards, since it shuffles the hand back first, but it still pushes the deck deeper.

For this deck, the hard part is not only drawing enough cards. It is knowing when to stop drawing.

## Why 100 Damage Was Not Enough

The second problem is the payoff.

`Rock Throw` deals 100 damage. That is enough after devolving some targets, such as Riolu or Snover. But the public sample had many games where that was not enough to take over the prize race.

Hop-style non-ex decks do not care much about Neutralization Zone. High-HP and high-pressure attackers such as Mega Abomasnow ex or Jolteon ex can punish even a small delay. Some games reached Archeops, but still failed to take prizes quickly enough.

The deck got closer to doing its thing. It did not yet have a good enough plan after doing its thing.

## What I Would Change Next

I do not think this archetype is dead. The setup problem improved a lot.

But the next iteration should not simply add more draw. It should protect deck and Energy resources after Archeops becomes available.

The next tests I would try are:

1. Use Lunatone more selectively. After the first Archeops is online, or when the deck is low, drawing 3 may be worse than preserving Energy.
2. Rebalance Energy and recovery. The deck may need more Energy, more Night Stretcher, or better discard priorities for Ultra Ball.
3. Add a real post-Archeops prize plan. A 100-damage attack is elegant against some evolved Pokemon, but not enough against every public matchup.

I also tested heavier Premium Power Pro, Boss's Orders, and Dawn variants. Those helped narrow spots, but generally hurt the main local matchups. The deck is sensitive to removing draw/search density.

## Current Conclusion

This deck is not solved, but I do not think the idea is worthless.

The Solrock/Lunatone version proved that Archeops can be made consistent enough to appear in most public games. The next challenge is different: once Archeops appears, the deck must still have enough cards, Energy, and pressure to win.

For AI battles, combo consistency and game-winning pressure compete for the same deck slots. This Archeops experiment made that tradeoff very visible.

## Deck List

This is the submitted Draw/Search 3-3 version.

<!-- notebook cell 4 -->

## Running this notebook

This notebook includes only the submitted `deck.csv` and `main.py`. The competition-provided `cg/` files are Competition Use Only and are not included here.
