# What actually wins on the ladder, read from the battle logs

> Extracted from `busyaprime__what-actually-wins-on-the-ladder.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# What actually wins on the ladder, read from the battle logs

Most meta reads on this competition hand you a table of numbers and ask you to trust them. This one
recomputes the whole thing in front of you from the raw episode logs, so every archetype share,
matchup, and win rate below comes from parsing the actual games, not from a pasted spreadsheet. Fork
it, point it at a different day, and it recomputes.

The plan is simple. Each episode is one ranked battle between two submitted agents. From its log I
read what each side actually played, label each side by its ace ex-Pokemon, and read the winner from
the final rewards. Aggregate that over a day of ladder games and you get the real archetype tier
list, the matchup grid, which decks end games fast, a check of whether the crowd is actually playing
the decks that win, and a single answer to the only question that matters at submission time: which
deck to bring into this field.

<!-- notebook cell 5 -->

## 1. Who is actually being played

Every battle has two sides; here is how often each ace shows up across all of them. This is raw
presence on the ladder, the denominator for everything that follows.

<!-- notebook cell 7 -->

## 2. The tier list, by win rate with honest error bars

Usage is popularity, not strength. Here is each archetype's overall win rate (a side counts once per
battle it is in), with a Wilson interval so you can see which gaps are real and which are noise.

<!-- notebook cell 9 -->

## 3. The matchup grid

Overall win rate blends easy and hard matchups. This grid is the real structure: row archetype's win
rate against column archetype. Cells with too few games are left blank so you are not misled by a
single lucky pairing.

<!-- notebook cell 11 -->

## 4. Which decks end games fast

Game length matters here for a mundane reason: the harness runs on a clock, and an agent that thinks
long in a deck that grinds long games is the one that times out. Step count in the log is a rough but
consistent proxy for game length, so here is how fast each archetype's games end, split by win and loss.

<!-- notebook cell 13 -->

## 5. Does popularity track strength?

If everyone were rational the most-played decks would be the strongest. The chart below shows how
true that is on this day. Decks in the lower right are over-played for their results (crowd
favourites that underperform); the upper left is where the quiet value sits, strong decks that are
still under-played, and the printout underneath names any that qualify. That corner is exactly where
a submission can steal rating.

<!-- notebook cell 15 -->

## 6. So which deck should you actually submit

The tier list and the matchup grid answer different questions, and neither is the one you care about
when you pick a deck. What you want is the expected win rate against the field you will actually face,
which is each deck's matchup results weighted by how often each opponent shows up. That collapses
everything above into one number per deck, and it is computed here from this day's meta, so it moves
when the meta moves. Alongside it is the sharpest answer to whatever deck is currently over-played,
since punishing the crowd's favourite is the cheapest rating on the ladder.

<!-- notebook cell 17 -->

## Honest scope

This is one day of ladder battles, so treat it as a snapshot, not a law; fork it onto another day to
see what moves. On a busy day I read a random sample of at most 4000 episode files (fixed seed), not
necessarily the full dump; the parse cell prints exactly how many games went in. The archetype label
is a heuristic, a side's highest-HP ex-Pokemon that it actually played; a deck built around a non-ex
attacker lands in a catch-all bucket that the usage chart reports but the rankings exclude, and in a
small share of games the highest-HP ex is a tech card rather than the deck's true engine. Ties,
crashed games and malformed logs are dropped. Step count is a rough but consistent proxy for game
length, not a turn counter. Everything here is recomputed from the raw logs when you run the
notebook, with no pasted numbers and no leaderboard claim, so you can trust it exactly as far as the
parse, which is all shown above.

<!-- notebook cell 18 -->

## Take the tables with you

The cell below writes the computed meta out as tidy CSVs, so you can fork this notebook, or attach its
output as a dataset, and load the tier list, the matchup grid and the deck recommendation without parsing
750MB of logs again. Every file is stamped with the day it was computed from. These same tables are also
kept as a small maintained dataset if you would rather just download them:
[pokemon-tcg-ai-battle-live-meta](https://www.kaggle.com/datasets/busyaprime/pokemon-tcg-ai-battle-live-meta).
