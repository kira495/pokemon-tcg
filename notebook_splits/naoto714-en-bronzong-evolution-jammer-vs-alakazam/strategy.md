# Bronzong: Evolution Jammer Did Not Travel as Well as Expected

> Extracted from `naoto714__en-bronzong-evolution-jammer-vs-alakazam.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Bronzong: Evolution Jammer Did Not Travel as Well as Expected

## TL;DR

- I submitted a Bronzong deck built to attack Alakazam's setup, rather than its HP.
- Bronzong's *Evolution Jammer* deals only 30 damage, but prevents the opponent from evolving Pokémon from hand on their next turn. The plan was to repeat that delay, then use Boss's Orders on Abra or Kadabra.
- The local result was encouraging: 572 wins in 1,000 games (57.2%) against one Alakazam/Dunsparce agent, and 298 wins in 500 games (59.6%) against a second implementation of the same broad archetype.
- The public result did not reproduce it. At 10:53 JST on July 20, 2026, the submission's **publicScore**—Kaggle's public rating for the submission—was **558.3**. The 43 public ladder games available then were **19 wins and 24 losses**. Against nine decks whose revealed 60-card lists contained the Alakazam line, the record was **4–5**.
- The useful lesson is not that a narrow counter deck is impossible. It is that an effect which delays setup needs a concrete conversion plan: taking Prizes, removing the stalled evolution line, or making the opponent's recovery fail.

## The Idea: Attack the Setup Window

Bronzong is a Stage 1 Pokémon with a one-Psychic-Energy attack, *Evolution Jammer*. For 30 damage, it stops the opponent from evolving Pokémon from their hand during their next turn.

That is unusually tempting against Alakazam. The Alakazam decks I was targeting use Abra, Kadabra, Alakazam, Rare Candy, and a draw engine to turn a small Basic board into a damage-counter engine. A one-turn interruption can matter most before the first Alakazam is established.

The deck was built to make that interruption early and repeat it:

| Piece | Role |
|---|---|
| Bronzor / Bronzong | The primary lock attacker |
| Salvatore | Evolves Bronzor immediately, including a Bronzor played that turn |
| Buddy-Buddy Poffin, Ultra Ball, Poké Pad, Hilda | Find Bronzor, Bronzong, or the Energy needed to attack |
| Boss's Orders | Pull up Abra or Kadabra once the lock creates a window |
| Dwebble / Crustle | A secondary one-Prize board and a wall against some ex attackers |
| Night Stretcher | Recover a discarded Bronzong line or Psychic Energy |

The accepted risk was deliberate: this is not a fast prize-taking deck, and it was never meant to be favored against Mega Lucario. The question was narrower: could a low-damage, repeated evolution lock create a real positive matchup against Alakazam in the public environment?

## Local Signal Before Submission

I tested the final 60-card list against two local Alakazam agents built around the same broad Alakazam/Dunsparce plan. These are useful measurements of the mechanism, not a claim about every Alakazam list.

| Local opponent | Games | Record | Win rate | First / second |
|---|---:|---:|---:|---:|
| Alakazam/Dunsparce | 1,000 | 572–428 | 57.2% | 66.0% (500 first games) / 48.4% (500 second games) |
| Alakazam rule variant | 500 | 298–202 | 59.6% | 70.4% (250 first games) / 48.8% (250 second games) |

The split was already a warning. Going first gave the Bronzong deck enough time to establish the first Jammer attack; going second was roughly even or worse. Still, the results were strong enough to test the idea in public games rather than keep optimizing against a single local opponent.

## Public Result

At 10:53 JST on July 20, 2026, the submission's publicScore was **558.3**. I downloaded and reviewed the 43 public ladder replays available for this submission at that time.

The matchup rows below are **overlapping observation categories**, not a partition of all 43 games. A row means that the relevant cards appeared in the opponent's revealed 60-card deck list; it does not claim that every list in that row was identical.

| Public slice | Record | What it says |
|---|---:|---|
| All public games | 19–24 | 44.2% overall; below a neutral 50% win rate |
| Alakazam line in the revealed deck | 4–5 | The intended matchup did not become favorable in public |
| Mega Lucario with Solrock/Lunatone in the revealed deck | 3–6 | The known speed matchup remained poor |
| Crustle line in the revealed deck | 3–2 | A small positive sample, not a reason to claim a stable edge |

The agent itself was stable across these games: no recorded agent errors or timeouts. In these 43 games, the replay review found no evidence that an implementation failure caused a loss.

## Why the Alakazam Hypothesis Missed

The public Alakazam group was not one identical list. The revealed cards showed differences in recovery, disruption, and supporting Pokémon. That matters because *Evolution Jammer* buys a turn, but does not remove an evolution card, take a Prize, or prevent every kind of recovery.

I selected three of the five Alakazam losses because they illustrate three different failure modes: a fast opponent setup, a slow Bronzong start, and a missed continuation of the effect. In two games, the first *Evolution Jammer* happened only after Alakazam and Kadabra were already on the board: the effect still worked for the following turn, but it was no longer stopping the key setup turn. In another game, a charged Bronzong sat on the Bench while an uncharged Bronzong was Active; the agent did not switch between identical Bronzong cards, so the evolution-prevention effect ended for a turn and a Kadabra became a third Alakazam. That is a fixable policy issue, but it does not erase the larger setup-speed problem.

The replay review also points to a more structural problem. Bronzong can reach the Active Spot and use *Evolution Jammer*, but the deck often remains a 30-damage attacker after it has created the delay. Boss's Orders can expose an Abra or Kadabra, yet the list has limited ways to turn that exposure into a fast knockout. When the Alakazam player rebuilds, Bronzong has not moved far enough ahead in the Prize race.

This also explains why the local result was plausible without being portable. A fixed opponent can repeatedly expose the exact setup window that the lock attacks. Public Alakazam builds varied more, and a one-turn delay was not enough on its own.

## What Worked

- The deck reliably demonstrated the intended interaction in real matches: early Bronzong plus a one-Energy attack can force Alakazam decks to respect a setup delay.
- Bronzong's setup package was operational rather than fragile. The public logs showed no agent errors or timeouts.
- The Crustle secondary line gave the deck some long-game wins instead of making every game depend on one Bronzong.

## What Did Not Work

- The narrow target did not convert into a positive public Alakazam record: 4–5 is below the local 57–60% signal, even allowing for the small nine-game sample.
- The deck delayed evolution more often than it punished the delayed board. Thirty damage is not a payoff by itself.
- Mega Lucario remained a substantial structural weakness, exactly as the local tests predicted.

## The Next Question

I would not tune this list by adding random damage cards. The next version needs to answer one precise question first:

> After a successful *Evolution Jammer*, how does the deck turn the stalled turn into a Prize or a board state that cannot simply be rebuilt?

Possible answers include a more reliable gust-and-knockout package, a stronger one-Prize attacker that converts the delay into Prizes, or a different target where one delayed evolution is already decisive. Without one of those, the lock remains an interesting interaction rather than a complete deck plan.

## Reusable Takeaway

This experiment made it useful to measure two things separately when testing a counter card with a low-damage disruptive attack:

1. **Does the disruption happen on time?**
2. **What does the deck gain while the opponent is disrupted?**

Local win rate can answer the first question very well. Public games are where the second question is exposed.
