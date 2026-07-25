# Archeops Devolve: Can an Anti-Evolution Deck Survive the Fossil Tax?

> Extracted from `naoto714__english-archeops-devolve-fossil-tax.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Archeops Devolve: Can an Anti-Evolution Deck Survive the Fossil Tax?

## TL;DR

- I tested an Archeops deck built around Ancient Wing, devolving the opponent's evolved Pokémon and then using Rock Throw for 100 damage.
- The target was evolution-heavy decks such as Mega Lucario ex, Mega Starmie ex, Alakazam, and Dragapult ex.
- In local testing, the best version used Neutralization Zone plus four Colress's Tenacity. It reached 78.0% against Starmie water policy and 33.0% against Mega Lucario search.
- The public result was poor: 3 wins and 9 losses in the first 12 PUBLIC games, with an observed publicScore of 288.6.
- The main lesson was not that the devolution text is weak. The real failure was setup speed. In 8 of the 9 losses, Archeops never evolved.

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Antique Plume Fossil -> Archen -> Archeops |
| Main plan | Use Archeops's Ancient Wing to devolve an evolved Pokémon, then use Rock Throw for 100 damage |
| Key cards | Neutralization Zone, Colress's Tenacity, Poké Pad, Fighting Gong, Buddy-Buddy Poffin |
| Target matchups | Evolution and ex-heavy decks: Mega Lucario ex, Mega Starmie ex, Alakazam, Dragapult ex |
| Accepted risks | Fossil setup speed, non-ex attackers, damage-counter decks, fast Prize race decks |
| Agent style | Lightweight rule-based policy with crash safety first |

The idea is easy to like.
If Archeops devolves Mega Lucario ex into Riolu, Mega Starmie ex into Staryu, or Alakazam into Kadabra, Rock Throw can often take the knockout.
Archeops is also a single-Prize Pokémon, so the trade looks attractive on paper.

The problem is the word "if."
Archeops is not a simple Stage 1 attacker in this card pool.
It starts from Antique Plume Fossil, evolves into Archen, then evolves again into Archeops.
The local and public games both showed that the deck is mostly about surviving long enough to make that happen.

## Why I Used Neutralization Zone

The first versions focused on reaching Archeops and using devolution for tempo.
That was not enough.
Against fast ex decks, especially Mega Lucario ex and Mega Starmie ex, the board often collapsed before Archeops could become active.

The final version used Neutralization Zone as the ACE SPEC.
Neutralization Zone prevents damage done to Pokémon without a Rule Box by attacks from Pokémon ex and Pokémon V.
Archeops, Archen, Antique Plume Fossil, Larry's Starly, Dunsparce, Makuhita, and Hariyama all benefit from that text.

I also increased Colress's Tenacity to four copies.
The goal was to reach Neutralization Zone and Energy more often, accepting that this deck would become more specialized against ex-heavy matchups.

In practice, the deck became less of a pure "Archeops combo deck" and more of a Neutralization Zone deck that uses Archeops as the payoff.

## Local Evaluation

This is the final version's 200-game local evaluation.

| Opponent | Win rate | Notes |
|---|---:|---|
| Starmie water policy | 78.0% | Both devolution and Neutralization Zone line up well. |
| Mega Lucario search | 33.0% | Still unfavored, but Neutralization Zone creates some deck-out and no-board wins. |
| Dragapult tempo | 28.5% | Dragapult can be devolved, but the opponent's tempo is usually faster. |
| Archaludon/Cinderace | 5.0% | Devolving Archaludon often leaves a Pokémon that Rock Throw cannot cleanly KO. |
| Hop mixed proxy | 4.5% | Non-ex and mixed attackers do not care enough about Neutralization Zone. |
| Alakazam rule | 3.0% | Damage counters bypass the main defensive plan. |

After this test, I treated the deck as a narrow anti-meta probe.
It was not a general ladder deck.
It looked reasonable only if the public field was heavy on Water ex and evolution ex decks.

## Public Result

The first 12 PUBLIC games ended at 3 wins and 9 losses, with an observed publicScore of 288.6.
That is a bad result.

| Group | Record | Visible examples |
|---|---:|---|
| ex-heavy | 2-5 | Mega Lucario ex, Dragapult ex, Raging Bolt ex, Teal Mask Ogerpon ex |
| mostly non-ex | 1-4 | Alakazam, Dragapult lines, Ethan's Typhlosion, Dusknoir, Grass/Water mixed attackers |

The deck did win three games: one against a Raging Bolt ex / Teal Mask Ogerpon ex style deck, one against Mega Lucario ex, and one against a Budew / Dreepy style deck.
But the overall signal was clearly negative.

The key failure was setup.
In 8 of the 9 losses, Archeops never evolved.
In all 3 wins, Archeops did evolve.

That makes the public result much easier to interpret.
The core issue was not only whether devolution is a strong effect.
The deck often lost before it got to play its main card.

## What Worked

The concept did work in the games where Archeops reached the board.
Ancient Wing gives a real way to attack evolved boards from an unusual angle, and Neutralization Zone can buy time against ex-heavy opponents.

The local Starmie result was also not random.
Mega Starmie ex-style decks are naturally vulnerable to this plan: they are evolution ex decks, their pre-evolutions are low-HP, and their main damage often comes from Pokémon ex.

## What Did Not Work

The setup cost was too high.

The deck needs Antique Plume Fossil, Archen, Archeops, Energy, and often a way to move Archeops into the Active Spot.
It also wants Neutralization Zone early enough to buy time.
That is a lot of requirements for a format where Mega Lucario ex and Dragapult ex can attack quickly.

Alakazam-style decks are also a bad fit for this defensive plan.
Neutralization Zone does not stop damage counters, and if the Archeops board is not ready, the deck falls behind fast.

The Starmie matchup also taught an evaluation lesson.
Starmie-style decks may be unusually easy to punish with evolution-ex hate.
Winning that matchup locally does not automatically mean the deck is ready for the broader public field.

## What I Would Try Next

If I continue this direction, I would not start by making Archeops's payoff stronger.
I would start by reducing the time it takes to become a real deck.

Possible next steps:

- Look for a faster devolution or disruption package instead of committing to a Fossil Stage 2 line.
- If Archeops stays, lean harder into Neutralization Zone and deck-out/no-board wins rather than trying to win a clean Prize race.
- Stop treating Starmie as enough proof. Mega Lucario ex, Dragapult ex, Alakazam, and mixed non-ex decks need to be equally weighted in local gates.

## Takeaway

The reusable lesson is that anti-meta text is not enough.

Archeops has a very attractive effect against evolution decks.
But in AI-vs-AI games, the opponent usually executes its basic setup every game.
If your counter card requires a Fossil, a Stage 1, a Stage 2, Energy, and Active access, it may lose before the interesting part begins.

This was another deck that looked strong into Starmie-style opponents and weak almost everywhere else.
That pattern is itself useful.
Starmie can be a good target for narrow experiments, but it is a dangerous validation shortcut.

## Code and Deck

For the published Kaggle notebook, the submitted `deck.csv` and `main.py` should be included as code cells after the article.
The deck list is below.
The runnable agent code should be included as a `main.py` code cell at the end of the notebook.
The competition `cg/` package is not included because it is competition-use-only data.
