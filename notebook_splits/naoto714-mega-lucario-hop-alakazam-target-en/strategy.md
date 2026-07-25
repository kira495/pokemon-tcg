# Mega Lucario ex Targeting Hop and Alakazam: A Public Result Submission Note

> Extracted from `naoto714__mega-lucario-hop-alakazam-target-en.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Lucario ex Targeting Hop and Alakazam: A Public Result Submission Note

<!-- notebook cell 2 -->

## TL;DR

- I submitted a Mega Lucario ex rule-based agent that keeps the same deck, but changes which opposing Pokemon it tries to knock out first.
- The goal was to keep the Lucario/Hariyama matchup playable while improving the two matchups that hurt the previous submission: Hop mixed and Alakazam/Psychic.
- Local validation suggested a meta-weighted improvement from 59.8% to 63.4%, with errors, timeouts, and fallback rate at 0.
- Public result snapshot: submission `53936323`, observed publicScore `921.8`; at 17:54 JST the leaderboard view showed rank 300. These numbers move over time, so I treat them as a snapshot rather than a final result.
- In the 40 PUBLIC games I analyzed, the submission went 29-11. The most important signal was that Hop mixed and Alakazam/Psychic looked much better than in the previous submission.

<!-- notebook cell 3 -->

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Mega Lucario ex with Riolu, Makuhita/Hariyama, Solrock, and Lunatone support |
| Key tools | Boss's Orders, Switch, Gravity Mountain, Poké Pad, Fighting Gong, Lillie's Determination |
| Agent style | Lightweight crash-safe rule-based agent |
| Main change | Target scoring for Alakazam line and Hop's key attackers |
| Target matchups | Lucario/Hariyama, Hop mixed, Alakazam/Psychic |
| Accepted risks | Hop proxy is only an approximation; Alakazam sample size is still small; leaderboard score is noisy |

This build is not a new deck axis. It is a small targeting update on top of the Mega Lucario ex plan.
The deck still tries to build Mega Lucario ex quickly, use high damage to win the prize race, and avoid losing stability by overfitting the list.

<!-- notebook cell 4 -->

## Why I Built This

The previous public submission, `meta lucario boss switch round` (`53910065`), had a clear story.
It was built around a Mega Lucario ex deck that kept Boss's Orders and Switch as flexible tools.
The idea was to stay solid into the popular Lucario/Hariyama family while giving the agent more ways to interact with Alakazam lines and awkward Active spots.

After more PUBLIC games arrived, the result became more mixed:

| Matchup label | Previous public record | What it suggested |
|---|---:|---|
| Lucario/Hariyama | 17-12 | The main Lucario plan was still reasonable |
| Alakazam/Psychic | 8-9 | Boss/Switch alone was not enough |
| Hop mixed | 3-7 | This was the largest miss in my local evaluation set |

The next experiment therefore focused on a narrow question:

> Can I improve the Hop and Alakazam matchups without changing the deck list and without giving up the Lucario matchup?

<!-- notebook cell 5 -->

## Deck / Agent Concept

I kept the deck unchanged and changed only target evaluation.

The agent now values these opposing Pokemon more highly:

| Target family | Why it matters |
|---|---|
| Abra / Kadabra / Alakazam | If the Alakazam line stays alive, it can turn the game into an awkward damage-counter race |
| Hop's Cramorant | Bench pressure and tempo can punish the Mega Lucario setup |
| Hop's Trevenant / Hop's Phantump | Non-ex attackers make the prize race uncomfortable |
| Hop's Snorlax | A bulky non-ex body that can buy time |

This is a small change, but it fits the agent's style.
The rule-based pilot does not need a deeper search tree to benefit from better target priorities.
It only needs to stop spending attacks on lower-value Pokemon when a matchup-defining line is available.

<!-- notebook cell 6 -->

## Local Evaluation

I compared the previous competitive agent with the new target-scoring candidate.
All listed candidate runs had errors 0, timeouts 0, and fallback rate 0.0.

| Opponent | Previous agent | New target-scoring agent | Change |
|---|---:|---:|---:|
| Hop public-log proxy | 63.0% over 200 games | 67.8% over 400 games | +4.8 pt |
| Alakazam rule agent | 49.0% over 200 games | 56.0% over 400 games | +7.0 pt |
| Lucario search | 60.8% over 200 games | 60.2% over 399 games | -0.6 pt |
| Strong Start Crustle + Lucario | 65.7% over 100 games | 69.7% over 100 games | +4.0 pt |
| Crustle-aware Lucario | 61.0% over 100 games | 65.0% over 100 games | +4.0 pt |
| Starmie water | 93.0% over 100 games | 98.0% over 100 games | +5.0 pt |

Using a rough public-meta weighting based on the previous submission's logs, the estimate moved from 59.8% to 63.4%.
That was enough to submit.

The important caveat is the Hop opponent.
I did not have a reproducible public Hop agent, so I built a local proxy from Pokemon and cards seen in PUBLIC logs.
That proxy is useful as a stress test, but it is not a perfect reproduction of the public ladder.

<!-- notebook cell 7 -->

## Public Result Snapshot

The submitted version was:

| Field | Value |
|---|---|
| Submission ref | `53936323` |
| Message | `hop-alakazam-target-20260622-db19840` |
| Observed publicScore | `921.8` |
| Observed rank | 300 at 17:54 JST |
| PUBLIC games analyzed | 40 |
| PUBLIC record analyzed | 29-11 |

The score and rank are not final. Kaggle's public score and leaderboard can move as more games arrive, so I treat this as a timestamped snapshot.
A later downloaded leaderboard CSV around 18:00 JST showed a different team-level snapshot, 947.0 and rank 314, which is another reason not to over-interpret a single leaderboard number.

My matchup read from the 40 PUBLIC games:

| Matchup label | Record | Win rate | Read |
|---|---:|---:|---|
| Lucario/Hariyama | 11-6 | 64.7% | The main Lucario plan stayed playable |
| Hop mixed | 5-2 | 71.4% | The target update appears to have helped, though sample size is small |
| Alakazam/Psychic | 3-1 | 75.0% | A good early signal, but not enough games to call it solved |
| Water/Snover | 4-0 | 100.0% | Favorable in this sample |
| Crustle | 1-1 | 50.0% | Still too small to read |
| Iono | 2-0 | 100.0% | Nice result, but only two games |
| Dragapult | 0-1 | 0.0% | Still a matchup to watch |

The main public signal matched the experiment's purpose:
Hop and Alakazam were no longer the obvious holes in the first 40 games.

<!-- notebook cell 8 -->

## What Worked

- The deck did not need a structural change to improve the target matchups.
- The public Hop mixed record moved from a previous 3-7 to 5-2 in this snapshot.
- The public Alakazam/Psychic record moved from a previous 8-9 to 3-1 in this snapshot.
- The agent stayed stable: no stderr in the downloaded agent logs, and local validation had no errors, timeouts, or fallback spikes.

<!-- notebook cell 9 -->

## What Did Not Fully Work

- The submission's publicScore snapshot, 921.8, is not higher than my previous best score. The 40-game record is strong, but the rating signal is noisy.
- The Hop proxy was an approximation. It helped guide the change, but I should not treat it as a solved local benchmark.
- Alakazam is improved in this sample, but four public games are not enough to be confident.
- The Dragapult loss is a reminder that the current local weighting is still incomplete.

<!-- notebook cell 10 -->

## Takeaway

For this competition, I am increasingly treating local evaluation as a moving meta model rather than a fixed benchmark suite.

The useful loop was:

1. Read PUBLIC logs from the previous submission.
2. Identify the matchups that actually hurt the score.
3. Add a local proxy or rule-based opponent for those matchups.
4. Make the smallest change that addresses the miss.
5. Submit and check whether the public distribution supports the local hypothesis.

The most reusable lesson is that a rule-based agent can improve a lot without becoming more complex, if the target evaluation matches the current public meta.

<!-- notebook cell 11 -->

## Next Questions

- Does the Hop mixed record stay positive after more PUBLIC games?
- Does Alakazam/Psychic remain improved, or was 3-1 just early variance?
- Should Dragapult and other tempo decks get more weight in the local evaluation set?
- Is there a better public Hop reproduction than the current local proxy?
- When should I stop patching Mega Lucario ex and move to a genuinely different third axis?

<!-- notebook cell 12 -->

## Code and Deck

The submitted `main.py` and `deck.csv` are safe to share because this version has already been submitted.
In the Kaggle Notebook version, I include them as `%%writefile deck.csv` and `%%writefile main.py` code cells.
I put `deck.csv` first, then the longer Python agent below it, so the deck list does not get buried under the code.
I do not include the `cg/` directory or any official engine assets.

<!-- notebook cell 13 -->

## Reproducible Files

The next two code cells write the submitted files for submission `53936323`.
I put `deck.csv` first, then the longer `main.py`, so the deck list is easy to find.
The official `cg/` engine assets are Competition Use Only, so they are not included here.
To run this locally, place the competition-provided `cg/` directory next to these files.
