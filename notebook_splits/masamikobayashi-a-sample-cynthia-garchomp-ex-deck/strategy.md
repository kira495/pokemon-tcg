# A Sample Cynthia's Garchomp ex

> Extracted from `masamikobayashi__a-sample-cynthia-garchomp-ex-deck.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# A Sample Cynthia's Garchomp ex

I'm sharing a simple Cynthia's Garchomp ex rule-based agent for the Pokemon
TCG AI Battle competition.

I noticed not many people on the leaderboard seem to be using Cynthia's Garchomp, so
I built a basic version as a starting point. The deck is surprisingly fun and
has some unique tricks.

The deck list was inspired by Neddy Kosek, who finished 3rd at Regional Prague
2026-04-25:

https://labs.limitlesstcg.com/0062/player/0243/decklist

## Local Win Rates vs Official Samples (N=500)

| Opponent | Win Rate |
|----------|---------|
| Iono Sample | 81.2% |
| Lucario Sample | 66.2% |
| Dragapult Sample | 57.2% |
| Abomasnow Sample | 49.8% |

Average around 60% against the official sample agents. Not amazing,
but it works as a starting point. Plenty of room for improvement!

## What This Agent Does NOT Do

* No machine learning or forward search
* No prize card tracking or side-based decision making
* No complex multi-turn planning
* Crustle matchup is basically unwinnable lol

This is a minimal, readable, rule-based baseline (~700 lines). It should be
a good starting point if you want to try a different deck archetype.
Have fun improving it!
