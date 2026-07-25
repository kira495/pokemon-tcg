# Meta Lucario Boss/Switch Round: Submission Note

> Extracted from `naoto714__mega-lucario-boss-switch-with-alakazam-resistance.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Meta Lucario Boss/Switch Round: Submission Note

## TL;DR

- I submitted a Mega Lucario ex based rule-based agent, `meta_lucario_v3_boss_switch_round`.
- The hypothesis was that the visible meta had shifted toward Lucario/Hariyama and Alakazam/Psychic, while pure Crustle walls were no longer the center of the field.
- Local validation used a weighted meta set: Lucario v3/search 55%, Alakazam 30%, and a close Lucario-family regression opponent 15%.
- The selected build reached a weighted local win rate of 59.6%, compared with 58.6% for the previous submitted build in the same 200-game comparison.
- The main tradeoff: I accepted a small Lucario-v3 drop to gain a much larger Alakazam improvement.
- Public result: 40 games, 25-15, 62.5% win rate. The latest submission scored 988.5; the observed team leaderboard snapshot was 989.1 / rank 214 because the previous submission's slightly higher score was still retained.
- The hypothesis was mixed: Lucario/Hariyama was common and went well (15-6), but Hop mixed was an unmodeled weak spot (2-6).

Main takeaway: in this competition, I do not think a single "best deck" is enough. A useful submission needs a concrete meta read, a target distribution, and a way to tell after the public run whether that read was right.

## Why I Built This

My previous public submission showed a promising jump in the Kaggle CLI and leaderboard snapshots compared with the older Crustle builds. I also observed a higher temporary UI score at one point, but I treat that as a noisy signal and use the CLI/leaderboard values as the numbers I can anchor this note on. The main read was that the ladder had moved closer to Lucario/Alakazam than to the older Crustle-first field.

The public matchups I reviewed after the previous submission were not evenly distributed. The most important buckets were:

| Archetype | Public record from the previous probe | Read |
|---|---:|---|
| Mega Lucario / Hariyama | 9-6 over 15 games | Most common bucket; I should not break this matchup. |
| Alakazam / Psychic | 3-5 over 8 games | Clear leak; this was the main target for improvement. |
| Hop mixed | 2-1 over 3 games | Monitor, but not enough to build around yet. |
| Crustle | 1-1 over 2 games | No longer the only center of the meta. |
| Iono Lightning | 0-1 over 1 game | Watchlist, but too sparse for this submission. |

So I used the following local evaluation weights:

| Opponent bucket | Weight |
|---|---:|
| Lucario v3/search | 55% |
| Alakazam | 30% |
| Lucario-family regression / multiply | 15% |

This is not meant to be a universal truth about the meta. It is a submission hypothesis: if these buckets remain common, this deck should do better than the previous version.

## Deck / Agent Concept

The deck is still a Mega Lucario ex deck.

The goal is not to build a complicated agent that can play any deck perfectly. My approach is the opposite: keep the agent rule-based and robust, then make deck choices that are forgiving under automated play.

The core idea:

- Mega Lucario ex remains the main attacker.
- Hariyama and the Solrock/Lunatone package remain as supporting pressure and setup pieces.
- Boss's Orders matters because Alakazam lines often need to be attacked before they stabilize.
- Switch matters because Lucario mirrors and nearby decks can create awkward Active spots.
- Poké Pad and Gravity Mountain improve setup and damage pressure, but not so much that the deck loses too much flexibility.

Compared with the previous competitive build, the submitted version is roughly:

| Change | Direction |
|---|---:|
| Poké Pad | +1 |
| Gravity Mountain | +1 |
| Boss's Orders | kept at 3 |
| Switch | kept at 3 |
| Riolu | -1 |
| Basic Fighting Energy | -1 |

This is a small deck change, but it is not meant as a random tweak. It is a correction toward Alakazam resistance while preserving the Lucario-v3 plan.

## What I Tried Before Choosing This

I tested more radical options too.

One option was a Crustle wall deck that could reach around 80% against the Lucario v3/search opponent in local tests. That was attractive because it matched this experiment's goal: targeting one major deck very hard instead of trying to be equally good into everything. But it also collapsed against Alakazam in the same local setup, so it looked too risky for a field where Alakazam had already appeared often in the public logs.

I also tried early Psychic/Dark dual-meta ideas to attack both Lucario and Alakazam by weakness. The idea was theoretically appealing, but the first prototypes were too slow and unstable under the current rule-based pilot. I kept that as future research, not as the next submission.

That left the Mega Lucario family as the best current compromise: not the highest ceiling against one target, but the best weighted expectation against the field I expected to face.

## Local Evaluation

Final 200-game comparison:

| Candidate | Weighted win rate | vs Lucario v3/search | vs Alakazam | vs multiply |
|---|---:|---:|---:|---:|
| `meta_lucario_v3_boss_switch_round` | 59.6% | 62.0% | 58.0% | 53.8% |
| previous `competitive` | 58.6% | 63.0% | 51.5% | 56.6% |
| `meta_lucario_v3_deck_multiply_targets` | 54.4% | 56.5% | 51.5% | 52.3% |

Detailed result for the submitted build:

| Opponent | Games | Wins | Losses | Draws | Win rate | First | Second | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Lucario v3/search | 200 | 124 | 76 | 0 | 62.0% | 68.0% | 56.0% | Main target; still positive. |
| Alakazam | 200 | 116 | 84 | 0 | 58.0% | 58.0% | 58.0% | Main improvement over previous build. |
| multiply | 200 | 107 | 92 | 1 | 53.8% | 56.0% | 51.5% | Regression check; still above 50%. |

Health checks:

| Check | Result |
|---|---:|
| errors | 0 |
| timeouts | 0 |
| fallback_rate | 0.0 |

I also ran structural legality checks and fuzz validation before submission. Those passed with no crash signal.

## What I Expected

This submission is a test of the following read:

1. Lucario/Hariyama remains the largest bucket.
2. Alakazam/Psychic is large enough that a 6.5 point local gain against Alakazam is worth a 1 point local drop against Lucario v3/search.
3. Crustle is important, but not common enough right now to justify a full Crustle-wall submission that loses badly to Alakazam.

The most important public signal will not be the score alone. I want to know whether the matchup mix matches the weighted local evaluation.

If the public logs show many Lucario v3/search and Alakazam games, this was the right kind of submission even if variance moves the score around. If the logs show many Crustle counters, Iono, Hop, or other decks that were not represented in this weighted set, then the local target distribution was wrong.

## Public Result

Submission:

```text
ref: 53910065
message: meta lucario boss switch round
status: COMPLETE
latest submission publicScore: 988.5
observed leaderboard snapshot: 989.1 / rank 214
snapshot time: 2026-06-21 14:28 UTC
```

The leaderboard score and the latest submission score are slightly different. The latest submission itself scored 988.5, while the team leaderboard snapshot showed 989.1, apparently retaining the previous `anti-setup-tempo-probe` score.

Public games analyzed:

| Metric | Result |
|---|---:|
| Games | 40 |
| Record | 25-15 |
| Win rate | 62.5% |
| Errors | 0 |
| Timeout concern | none observed |

Matchup breakdown:

| Archetype | Record | Win rate | Read |
|---|---:|---:|---|
| Lucario/Hariyama | 15-6 | 71.4% | This part of the read worked. It was the largest bucket and the deck beat it clearly. |
| Hop mixed | 2-6 | 25.0% | Biggest miss. This bucket was not in the local weighted set. |
| Alakazam/Psychic | 2-3 | 40.0% | Too small to be final, but the local improvement did not clearly transfer. |
| Crustle | 2-0 | 100.0% | Small sample; no immediate penalty from not over-targeting Crustle. |
| Other / short games | 4-0 | 100.0% | Includes Mega Kangaskhan ex and short games. |

So the result was mixed rather than a clean score upgrade. The Lucario read was correct, but the local target distribution missed Hop mixed.

## What Worked

- The local weighted evaluation gave a clear reason to submit: the selected build improved the weighted score from 58.6% to 59.6%.
- The Alakazam matchup improved from 51.5% to 58.0% in the 200-game comparison.
- The Lucario v3/search matchup stayed positive at 62.0%.
- In public games, Lucario/Hariyama went 15-6.
- The agent remained stable: 0 errors, 0 timeouts, and 0.0 fallback rate in the local sweep; no public error signal was observed.

## What Did Not Work

- A pure Lucario-v3 trap deck looked stronger against one target, but too fragile against Alakazam.
- The first Psychic/Dark dual-meta prototypes did not reach submission quality. Weakness math alone was not enough; the deck still had to set up fast enough under a simple pilot.
- The selected build was only a small weighted improvement.
- The public meta differed from my assumed 55/30/15 split: Hop mixed appeared 8 times and went 2-6.
- Alakazam/Psychic went 2-3, so the local Alakazam improvement did not clearly show up in this public sample.

## Next Step

The next evaluation set should include Hop mixed explicitly:

| Bucket | Old weight | Next candidate weight |
|---|---:|---:|
| Lucario/Hariyama | 55% | 50-55% |
| Alakazam/Psychic | 30% | 15-20% |
| Hop mixed | 0% | 20-25% |
| multiply / close Lucario regression | 15% | 10-15% |
| Crustle | 0% | 0-5% |

I would keep the Mega Lucario shell for now, then inspect the Hop losses before changing the deck axis again.

## Takeaway: A Reusable Method

The reusable part is not the exact card list. It is the submission loop:

1. Use public results to define a small target meta distribution.
2. Build several candidates around that distribution, including one or two radical options.
3. Keep the final selection tied to a weighted matchup table, not a vague feeling.
4. Submit when the hypothesis is clear enough that the next public logs will teach something.

For an AI battle ladder with noisy public evaluation, I think that loop is more valuable than chasing one static "best" deck.

## Code and Deck

This note shares the public-safe parts of the submitted agent:

- the deck concept
- the card-count changes from the previous build
- local Arena aggregates
- Kaggle PUBLIC aggregate results

I intentionally do not link to mutable working-directory submission paths, because those files are reused for future submissions and can drift away from the version discussed here.

If I publish the exact code/deck later, I will pin it to the commit used for this submission rather than to a moving working directory path.

I also do not redistribute `cg/` engine files, official card database files, raw replay JSON, agent logs, or replay images.

## Japanese Version

A Japanese version is planned as a separate Kaggle Notebook.
