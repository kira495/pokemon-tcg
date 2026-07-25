# The Alakazam Mirror Is a Setup-Speed Race —— Two Cards to Draw the Finisher a Turn Sooner

> Extracted from `naoto714__alakazam-mirror-setup-speed-en.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# The Alakazam Mirror Is a Setup-Speed Race —— Two Cards to Draw the Finisher a Turn Sooner

After grinding the Alakazam (Abra → Kadabra → Alakazam) deck on the ladder, one thing became clear:

**The Alakazam mirror isn't really decided by skill — it's decided by tempo: usually, whoever gets Alakazam attacking first takes the game.**

Here is why, the two-card change it led to, and how it held up over 600 self-play games and 34 live ones.

## Why the mirror collapses into a speed race

The deck wins with Alakazam's attack **Powerful Hand**: place 2 damage counters on the opponent's Active Pokémon **for each card in your hand**. That's 20 damage per card — so a hand of 7 is 140, exactly enough to one-shot an opposing Alakazam (140 HP).

That single fact decides the matchup:

- Alakazam decks draw furiously (Kadabra and Alakazam draw on evolution, on top of a dedicated draw package), so by mid-game **both players are sitting on 10+ cards**.
- That means **both sides can one-shot the opposing Alakazam every turn**. Once you're past the 7-card threshold, the actual Powerful Hand number stops mattering.
- All that's left is **who started attacking first**. The player who takes the first KO goes ahead in the prize race, and since the rest of the game is a 1-for-1 trade, that lead rarely closes.

So the thing that matters in the mirror isn't clever play — it's **what turn you can get Alakazam onto the board.** That's a consistency problem, not a board-state problem.

## The losses were just "one turn too slow"

I lined up past mirror games by **the turn each side landed Alakazam**:

| Mirror | My Alakazam | Opponent's | Result |
|---|---|---|---|
| Win | Turn 3 | Turn 6 | Faster player wins |
| Win | Turn 5 | Turn 3 | Behind, but a fat hand let me KO a 2-prize Fezandipiti ex and catch up |
| Loss | Turn 6 | Turn 5 | One turn late; never recovered the trade race |
| Loss | Turn 5 | Turn 4 | One turn late; opponent took the first KO and ran |

Four games isn't proof — and notice the rule isn't absolute: in the second win I was *behind* on setup and still won. So the honest version is two-part:

- **Usually, the faster player wins.** The losses weren't misplays — they were "one turn late." I drew into Alakazam a tempo behind, and in a 1-for-1 race the first attacker stays ahead.
- **A big hand is the comeback button.** Two turns behind on setup, a 16-card hand still knocked out a 2-prize ex and erased the deficit. If you can't be faster, you have to hit harder.

Either way the lever is the same: **get Alakazam down earlier and more reliably.** (The real test of that — over hundreds of games — is in the next section.)

## I changed exactly two cards

No smarter play — just consistency.

| Card | Change | Why |
|---|---|---|
| Alakazam | 3 → 4 | More copies of the finisher = it shows up sooner |
| Rare Candy | 3 → 4 | Skip Kadabra and jump straight to Alakazam a turn earlier |
| (cut) Genesect | 1 → 0 | Niche tech — and a non-combo card |
| (cut) Lucky Helmet | 3 → 2 | Least useful in the mirror, where Alakazam is one-shot before its draw-on-damage can ever trigger |

Testing surfaced two deckbuilding lessons worth sharing:

**1. Don't cut Enhanced Hammer.** An early version freed slots by cutting Enhanced Hammer down to 1. The mirror went up — but the Crustle matchup *collapsed* (≈ −17 points). The reason: that Crustle build attaches Mist Energy, a special energy that blunts Powerful Hand, and without enough Enhanced Hammer to strip it, the wall never falls and you lose the grind. Keep Hammer at 3.

**2. Cutting a non-combo card actually speeds up setup.** The version that kept Genesect was clearly worse in the mirror. A drawn card that isn't an Alakazam piece is effectively lost tempo — the leaner the deck, the faster you reach what you need. In a finisher-rush deck, single-copy tech quietly drags the whole engine.

## Did it work?

Self-play, 300–600 games per matchup, before vs. after. Weights are a rough estimate from the recent live matchup distribution.

| Matchup | Weight | Before | After | Δ |
|---|---:|---:|---:|---:|
| Alakazam mirror | 24% | 55.0% | **60.5%** | **+5.5** |
| Crustle | 18% | 92.4% | 93.5% | +1.1 |
| Hop | 12% | 75.8% | 79.8% | +4.0 |
| Lucario | 18% | 51.9% | 57.4% | +5.5 |
| Iono | 6% | 38.6% | 46.8% | +8.2 |
| Dragapult | 12% | 45.2% | 44.4% | −0.8 |
| **Meta-weighted** | | **62.2%** | **66.0%** | **+3.8** |

The target — the mirror — moved, and nothing else regressed (Dragapult is within noise). Speeding up setup lifts the whole deck, not just the mirror.

(One aside: an intermediate 200-game read showed "Lucario −8," which briefly looked like a real regression. Re-run at 500 games it was **+5.5** — the −8 was noise. Small samples lie; don't trust a matchup swing until you've put a few hundred games behind it.)

## 34 live games: the mirror improved, and the meta moved under my feet

On the ladder, the first 34 PUBLIC games came out 22–12 (ladder rating 940.5 — higher is better). Archetypes reconstructed from the Pokémon revealed each game:

| Matchup | Record | Win rate | Share |
|---|---:|---:|---:|
| Mega Lucario / Hariyama | 8-5 | 62% | 38% |
| Alakazam mirror | 4-3 | 57% | 21% |
| Water ex (Mega Starmie / Mega Froslass) | 4-2 | 67% | 18% |
| Hop mixed | 1-1 | 50% | 6% |
| Dragapult ex | 2-0 | 100% | 6% |
| Greninja ex | 1-0 | 100% | 3% |
| Kyogre / Mega Abomasnow ex | 1-0 | 100% | 3% |
| Walrein (non-ex water) | 0-1 | 0% | 3% |

Two things.

**The fix worked.** The mirror is 4-3 (57%), up from an even 2-2 before — right in line with the local read. More tellingly, **only 1 of 34 games had Alakazam stall to turn 8+**, and that one game was the only lopsided mirror loss. Two cards visibly cut down the "slow start" disasters.

**But the meta shifted while I was tuning for it.** I deliberately kept Enhanced Hammer at 3 to strip Crustle's Mist Energy. Then — **Crustle didn't show up once in 34 games.** The field had moved to Mega Lucario / Hariyama as the top deck (38%), with water-ex (Mega Starmie ex, Mega Froslass ex) emerging as a new cluster (18%). The deck I built insurance against was gone by the time the build went live.

It worked out — the same change also lifts Lucario and the mirror — but half the justification for keeping Enhanced Hammer had quietly expired.

## Still open

- The mirror may drift back toward 50% once opponents adopt their own consistency builds.
- With Crustle gone, Enhanced Hammer at 3 may now be over-investment; those slots might be better as more draw/setup.
- Water-ex (Mega Starmie ex) is now ~18% of the field — is the deck really favored there at scale?
- The one ugly loss was Walrein, a non-ex water wall that blanked Powerful Hand for 0 damage. Rare, but the "neutralize instead of race" archetype is structurally hard.

## Takeaway

In a deck whose attack scales with hand size and whose mirror reduces to a one-shot trade, the highest-leverage improvement isn't smarter play — it's **drawing your finisher one turn earlier.** Two swapped cards moved the most common matchup by a measurable amount.

And the humbling half: **reading the meta is only half the job; the other half is noticing when the reason behind a card choice has expired.** The Crustle I armored up against simply wasn't there anymore.

## Decklist

Core line Abra / Kadabra / Alakazam, winning with Powerful Hand. Draw engine in Dunsparce / Dudunsparce and Fezandipiti ex; search and setup from Buddy-Buddy Poffin / Poké Pad / Rare Candy; supporters Hilda / Dawn / Boss's Orders; energy is Telepath Psychic / Basic Psychic / Enriching.

<!-- notebook cell 2 -->

## Code & deck

The two cells below are the exact submitted files. `cg/` is Competition Use Only — place the competition-provided `cg/` alongside them to run locally.
