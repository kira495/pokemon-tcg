# Slowking Hit Mega Lucario ex for 500 — The Second Attack Was the Hard Part

> Extracted from `naoto714__en-slowking-copy-attack-follow-up.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Slowking Hit Mega Lucario ex for 500 — The Second Attack Was the Hard Part

<!-- notebook cell 2 -->

## TL;DR

- I built a Slowking deck that uses **Seek Inspiration** to copy Kyurem's **Trifrost** and Conkeldurr's **Gutsy Swing**.
- In a public match, the copied Gutsy Swing dealt 500 damage to Mega Lucario ex. The Weakness calculation used Slowking's Psychic type, not the original attacker's Fighting type.
- In 28 matches visible in Kaggle's public Game History, the deck was 13-15: 7-4 when no Pokémon ex appeared and 6-11 when at least one appeared.
- The first copied attack could be spectacular. The real problem was preparing the second Slowking after Trifrost discarded all Energy.
- Two of four very short losses were policy mistakes: the agent had Kyurem in hand and an empty Bench, but ended the turn instead of putting down a backup Pokémon.
- The reusable lesson is to design both the turn after the combo and the override for a board that loses to the opponent's next attack.

<!-- notebook cell 3 -->

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Slowking — Seek Inspiration |
| Copied attacks | Kyurem's Trifrost and Conkeldurr's Gutsy Swing |
| Setup engine | Telepath Psychic Energy, Smoochum, Latias ex |
| Top-deck control | Academy at Night |
| Intended targets | Evolution decks with small setup Pokémon and Psychic-weak Mega Lucario ex |
| Accepted risks | Slowking's 120 HP, post-attack Energy reset, and a two-Prize Latias ex target |

Seek Inspiration discards the top card of the deck. If that card is a Pokémon without a Rule Box, Slowking can use one of its attacks. Academy at Night turns that random-looking effect into a choice: put Kyurem or Conkeldurr on top, then copy the attack I need.

The early setup uses Telepath Psychic Energy to find Slowpoke, Smoochum, and sometimes Latias ex. Smoochum's Delightful Kiss attaches two basic Psychic Energy to a Benched Slowpoke, while Salvatore can evolve it immediately into Slowking. The ideal line starts copying attacks on turn two when going second.

The two copied attacks have different jobs:

- **Trifrost** deals 110 damage to three opposing Pokémon. It can remove three setup Pokémon and erase the opponent's next evolution routes.
- **Gutsy Swing** deals 250 damage to one large Active Pokémon.
- **Maximum Belt** can add 50 damage to the copied attack against an Active Pokémon ex because Slowking is the Pokémon using the attack.

<!-- notebook cell 4 -->

## The Six-Prize Plan

The cleanest plan was three small Pokémon with Trifrost, then a three-Prize Mega Lucario ex with Gutsy Swing.

That exact line happened in a public match. The first Trifrost Knocked Out two Riolu and one Makuhita. Later, Slowking copied Gutsy Swing and dealt 500 damage to Mega Lucario ex.

This also answered an engine question directly. Gutsy Swing belongs to a Fighting-type Conkeldurr, but Slowking was the attacker. Mega Lucario ex's Psychic Weakness therefore doubled 250 to 500.

That one match does not prove a favorable Mega Lucario matchup. The opponent evolved slowly, and several other public matches with Riolu or Mega Lucario ex ended in losses. It proves the interaction and the intended six-Prize plan — not a broad matchup claim.

<!-- notebook cell 5 -->

## Local Evaluation

I evaluated the final version for 1,000 games against each fixed reference agent reproduced from a public notebook. Slowking chose to go second whenever seat choice was available; the Archaludon sample included both seating orders. Win rate excludes draws, so it is not always wins divided by 1,000.

| Opponent family | Games | Wins | Losses | Draws | Win rate |
|---|---:|---:|---:|---:|---:|
| Mega Lucario | 1,000 | 338 | 658 | 4 | 33.94% |
| Alakazam | 1,000 | 220 | 780 | 0 | 22.00% |
| Hop | 1,000 | 702 | 293 | 5 | 70.55% |
| Archaludon ex | 1,000 | 46 | 954 | 0 | 4.60% |

There were no execution errors or timeouts. The agent ran reliably, but the matchup spread was extreme.

Spread damage worked into the Hop-style board. Mega Lucario was not unwinnable. Alakazam repeatedly disrupted the follow-up line, while Archaludon ex was too fast and too durable for this structure.

<!-- notebook cell 6 -->

## What Worked in Public Matches

At the July 14, 2026 13:48 JST snapshot, Kaggle's public Game History showed a 13-15 record. The 11 matches where no Pokémon ex appeared were 7-4; the 17 matches where at least one appeared were 6-11. The publicScore was 472.1 around that time and moved while I was collecting the matches, so I treat it as a noisy snapshot rather than a fixed measure of strength.

The most repeatable winning position was not “Slowking beats a specific archetype.” It was “the opposing board is still made of small setup Pokémon when Trifrost lands.”

- In one match, Trifrost Knocked Out Drakloak, Munkidori, and Dunsparce, then a second Trifrost removed two rebuilt Drakloak and another Dunsparce.
- Against a Mega Starmie ex deck, the first Trifrost removed Froslass and two Staryu. The final Trifrost took the damaged Mega Starmie ex and two Snorunt together.
- Against a Dragapult ex shell, spread damage removed setup pieces, and Gutsy Swing finished the damaged main attacker.

Some wins also included an opponent that missed Energy or failed to complete its evolution. These examples support the attack pattern, not a claim that Slowking is favored into those archetypes.

<!-- notebook cell 7 -->

## Legal Actions Were Not Enough to Make the Agent Safe

Four public losses ended within two to four turns. Two were genuine bad starts: Kyurem or Latias ex was the only Pokémon in play, and no Basic Pokémon arrived for the Bench.

The other two were policy failures. In both games, my board contained only one Slowpoke or one Smoochum, and Kyurem was available in hand. The agent still ended the turn without playing Kyurem. The opponent Knocked Out the only Pokémon on the next attack and ended the game.

The policy treated Kyurem as a copy target to preserve for Seek Inspiration, so it normally avoided putting Kyurem onto the Bench. That is reasonable until the Bench is empty. An immediate-loss override should have said: if the next Knock Out ends the game, play the copy target as a backup Pokémon.

There were no crashes or timeouts, and every returned action was legal. The agent still selected a line that guaranteed defeat. “Crash-safe” and “game-safe” are different properties.

Another loss exposed a similar priority problem. Telepath Psychic Energy found Smoochum and Latias ex instead of a second Slowpoke when the first Slowpoke was the only evolution base. Mega Lucario ex removed that single Slowpoke, and the copy engine never started. Role scores need to account for redundancy, not only each card's usual job.

<!-- notebook cell 8 -->

## One Great Attack Was Not Enough

Trifrost discards all Energy from the Pokémon using it. In this deck, that Pokémon is Slowking, so the attacker ends the turn with zero Energy.

Powerglass can recover one Energy only if the 120-HP Slowking survives in the Active Spot. If it is Knocked Out, the deck needs another Slowpoke, another Slowking, three Energy, Academy at Night, and another copied Pokémon card on top before it can attack again.

The first Trifrost often took several Prizes. The loss came one turn later, when the next attacker was not ready. Winning the full six-Prize race required the same multi-card structure at least twice.

<!-- notebook cell 9 -->

## Two Trade-offs I Could Not Solve

### Latias ex was both a liability and a consistency card

Latias ex removes the Retreat Cost of Basic Pokémon, which makes the Smoochum-to-Slowking transition much smoother. It also gives the opponent an easy two-Prize target.

I replaced Latias ex with a fourth Smoochum and screened 300 games against each opponent. The results dropped to 17.0% against Alakazam, 30.33% against Mega Lucario, and 59.4% against Hop. Removing the liability cost more consistency than it saved in the six-Prize plan.

### Disruption did not replace direct Knock Outs

I also replaced Maximum Belt with Unfair Stamp to reduce Alakazam's hand — and therefore its damage — after a Knock Out. The 1,000-game results were 20.4% against Alakazam, 30.66% against Mega Lucario, and 69.65% against Hop. It failed to improve the original 22.0% Alakazam result.

Unfair Stamp was powerful when drawn at the right time. A single copy was not reliably available, and losing Maximum Belt lowered important Knock Out thresholds.

<!-- notebook cell 10 -->

## Fixes That Did Not Solve the Structure

The 300-game rows were screening runs. I did not treat differences of a few percentage points as conclusive improvements.

| Change | Evaluation | Alakazam | Mega Lucario | Hop | Decision |
|---|---:|---:|---:|---:|---|
| Maximum Belt → Unfair Stamp | 1,000 each | 20.40% | 30.66% | 69.65% | Rejected |
| Latias ex → fourth Smoochum | 300 each | 17.00% | 30.33% | 59.40% | Setup regression |
| Use Boss's Orders on the Alakazam line | 300 each | 19.33% | 30.33% | 71.33% | Used too much Supporter tempo |
| Play Latias ex only when needed | 300 each | 22.67% | 35.57% | 68.00% | No clear improvement |
| Fourth Wondrous Patch | 300 each | 21.33% | 34.45% | 73.40% | Follow-up still failed |

The required improvement was too large for one- or two-card swaps. The timing of Energy after the first attacker was the problem, not merely the number of search cards.

The public matches also found policy fixes that should come before another deck rebuild: do not preserve a copy target when the Bench is empty, and prioritize a redundant evolution base when only one Slowpoke is in play. Those losses were not matchup problems; the agent failed to recognize its immediate loss condition.

<!-- notebook cell 11 -->

## Deck List

| Count | Card |
|---:|---|
| 4 | Slowpoke |
| 4 | Slowking |
| 3 | Smoochum |
| 3 | Kyurem |
| 1 | Conkeldurr |
| 1 | Latias ex |
| 8 | Basic Psychic Energy |
| 4 | Telepath Psychic Energy |
| 1 | Maximum Belt |
| 2 | Night Stretcher |
| 3 | Pokégear 3.0 |
| 2 | Switch |
| 3 | Wondrous Patch |
| 4 | Poké Pad |
| 1 | Powerglass |
| 2 | Boss's Orders |
| 3 | Salvatore |
| 2 | Colress's Tenacity |
| 2 | Hilda |
| 3 | Lillie's Determination |
| 4 | Academy at Night |

<!-- notebook cell 12 -->

## Takeaway

When building an attack-copy deck, it is tempting to start with the strongest possible attack. My more useful questions now are: what remains on the board after that attack, and can the opponent empty my board on the next one?

Count the turns, Energy, evolution pieces, and Prizes needed for the next copied attack before optimizing the first one. A combo that works once and a deck that takes all six Prizes are different things.

Slowking really did hit Mega Lucario ex for 500. Trifrost really did remove three evolution pieces at once. The idea worked. The missing piece was a structure that could prepare the second attack consistently.

If I revisit this deck, I would first add immediate-loss overrides: play a copy target when the Bench is empty, and protect the only evolution base with a redundant Slowpoke. Then I would redesign the Energy timing so that the next attacker is already complete when the first Slowking is Knocked Out, rather than starting with another one-card change.

<!-- notebook cell 13 -->

## Reproducible Files

The next two cells contain the submitted deck and agent. To run them locally, place the competition-provided `cg/` assets separately.
