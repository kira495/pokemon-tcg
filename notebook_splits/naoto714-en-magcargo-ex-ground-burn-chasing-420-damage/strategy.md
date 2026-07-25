# Magcargo ex Ground Burn: Chasing 420 Damage

> Extracted from `naoto714__en-magcargo-ex-ground-burn-chasing-420-damage.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Magcargo ex Ground Burn: Chasing 420 Damage

<!-- notebook cell 2 -->

## TL;DR

- I submitted a Magcargo ex deck built around `Ground Burn`, trying to turn a 280-to-420 damage ceiling into a real win condition.
- The core idea is to use Academy at Night to prepare the top card of our deck, then use Sparkling Crystal to make Magcargo ex easier to attack with.
- The deck looked rough in the local fast-meta test set: about 19.6% weighted win rate on my six-matchup local evaluation set.
- In PUBLIC games, however, the 24 battles available as of 2026-07-06 were 13-11 with a publicScore of 535.3. The deck still struggles against the fastest meta decks, but it can punish slower or more fragile boards.
- The main lesson is not that Magcargo ex is secretly tier 1. It is that a simple, high-ceiling threat can still be a useful probe in a diverse AI ladder.

<!-- notebook cell 3 -->

## Deck Overview

| Item | Choice |
|---|---|
| Main line | Slugma / Magcargo ex |
| Secondary attackers | Heatmor, Hearthflame Mask Ogerpon |
| Key cards | Academy at Night, Sparkling Crystal, Tera Orb, Ultra Ball, Hilda |
| Goal | Use `Ground Burn` to hit 280 or 420 damage and one-shot the opponent's main attacker |
| Accepted risk | Magcargo ex has 270 HP, which is not enough against fast Mega Lucario ex or Archaludon-style pressure |
| Agent style | Lightweight rule-based agent prioritizing Magcargo ex setup, top-deck preparation, Sparkling Crystal placement, and Boss's Orders targets |

This is not a burn-control deck or a small-damage value deck.
The plan is to skip normal trading: set up Magcargo ex, swing once, and remove the opponent's biggest threat.

<!-- notebook cell 4 -->

## Why Try This Axis?

Magcargo ex's `Ground Burn` becomes scary when the top cards cooperate.
If we can put a Fire Energy on top of our own deck with Academy at Night, we can aim for 280 damage more often.
If the opponent also reveals an Energy from the top of their deck, the attack reaches 420 damage.

By HP, 420 damage is enough to one-shot almost everything in the card pool.
The problem is that the current local meta contains fast, high-pressure decks such as Mega Lucario ex and Archaludon-style attackers.
Magcargo ex's 270 HP is not a safe number against them.

So this submission was not built as a stable all-rounder.
It was a high-roll one-shot experiment: if ordinary trading is too slow, try to skip trading entirely.

<!-- notebook cell 5 -->

## Card Choices

| Card | Count | Role |
|---|---:|---|
| Magcargo ex | 4 | Main attacker. `Ground Burn` is the entire reason to play the deck |
| Slugma | 4 | Evolution base, maxed for consistency |
| Heatmor | 3 | Non-ex bridge attacker and small-board pressure |
| Hearthflame Mask Ogerpon | 3 | Secondary attacker and a Tera target for Tera Orb |
| Basic Fire Energy | 20 | Raises both attack consistency and `Ground Burn` top-deck hits |
| Sparkling Crystal | 1 | ACE SPEC that lowers Magcargo ex's attack requirement |
| Academy at Night | 4 | Puts Fire Energy on top of the deck for `Ground Burn` |
| Tera Orb | 4 | Finds Magcargo ex or Hearthflame Mask Ogerpon |
| Ultra Ball | 4 | General Pokemon search |
| Dusk Ball | 2 | Extra Pokemon access |
| Hilda | 4 | Main supporter for finding the necessary pieces |
| Lillie's Determination / Carmine | 1 / 1 | Extra hand cycling |
| Boss's Orders | 2 | Picks off evolution bases or low-HP key Pokemon |
| Switch | 2 | Reduces Active-lock problems |
| Night Stretcher | 1 | Recovers attackers or evolution pieces |

<!-- notebook cell 6 -->

## Local Evaluation

Before submitting, the deck looked very shaky in local Arena.
The test set included several fast or hostile matchups, and each row below is 50 games.
The win rate shown here excludes draws.

| Opponent | Record | Decisive-game win rate | Read |
|---|---:|---:|---|
| Alakazam / Dunsparce | 7-41-2 | 14.6% | The board often collapses before Magcargo matters |
| Archaludon / Cinderace | 2-48 | 4.0% | Too much tempo and damage pressure |
| Great Tusk / Crustle LO | 11-17-22 | 39.3% | Long games give the deck some room |
| Mega Lucario ex | 4-46 | 8.0% | 270 HP is not enough to survive the tempo race |
| Dragapult | 19-29-2 | 39.6% | Winnable when the opponent stumbles |
| Starmie | 17-24-9 | 41.5% | The one-shot plan can still connect despite Water pressure |

On my weighted local evaluation set, the win rate was about 19.6%.
If this were only a local-meta decision, I would not call it a serious ladder candidate.

The key failure mode was not simply missing the 420-damage roll.
It was that Magcargo ex did not enter play often enough, or did not survive long enough, to present the threat repeatedly.

<!-- notebook cell 7 -->

## PUBLIC Result

The PUBLIC result was more interesting than the local result.
Across the 24 public battles available as of 2026-07-06, the deck went 13-11 and reached a publicScore of 535.3.

| Segment | Record |
|---|---:|
| Overall | 13-11 |
| ex-heavy opponents | 8-7 |
| non-ex opponents | 5-4 |

Wins included games against Mega Gengar ex, Mega Mawile ex, Mega Kangaskhan ex, Dragapult ex, Iron Thorns ex / Iron Crown ex, and Kyogre / Snover-style boards.
Losses included Mega Lucario ex, Mega Starmie ex, Mega Kangaskhan ex, Ceruledge ex, and Kyogre / Snover-style boards.

The interesting part is the gap between local and PUBLIC.
The local set punished this deck very hard.
PUBLIC was more diverse, and in games where the opponent was slower, thinner, or overly dependent on a few large ex attackers, Magcargo ex's one-shot threat actually mattered.

This does not make the deck broadly safe.
Fast Mega Lucario ex-style pressure and early attacks on Slugma remain very bad news.
But the experiment did show that a high-damage, low-complexity plan can steal real games in a varied AI ladder.

<!-- notebook cell 8 -->

## What Worked

- Academy at Night plus 20 Basic Fire Energy made the 280-damage floor feel real enough to build around.
- Prioritizing Sparkling Crystal on Magcargo ex helped the main attacker actually attack in the games where it evolved.
- Heatmor and Hearthflame Mask Ogerpon kept the deck from doing absolutely nothing while waiting for Magcargo ex.
- PUBLIC performed much better than the local fast-meta set, which is a useful reminder that local test suites and live ladder distributions answer different questions.

<!-- notebook cell 9 -->

## What Did Not Work

- 270 HP is not a comfortable number in this meta.
- After the first Magcargo ex is removed, the deck is still poor at presenting a second and third threat.
- The 420-damage ceiling is exciting, but many practical wins only need 280 damage. Depending on the opponent's top deck is not a stable primary plan.
- Against fast decks, the setup pieces are attacked before Academy at Night can turn into damage.
- The deck remains very weak to the strongest local benchmarks, especially Mega Lucario ex and Archaludon-style pressure.

<!-- notebook cell 10 -->

## Takeaways

This is not a victory lap for Magcargo ex.
The local floor is low, and the deck should not be treated as a default ladder deck.

Still, it taught two useful things.

1. Damage ceiling is attractive, but the real question is how many times you can present the threat.
2. A harsh local test set is excellent for rejecting candidates, but PUBLIC submissions are still useful probes for understanding ladder diversity.

If I continue this axis, I would not chase even bigger damage first.
I would look for ways to make the second Magcargo ex easier to establish, or to protect the Slugma turns more reliably.
The dream should stay 420 damage, but the practical goal is to make 280 damage happen more than once.

<!-- notebook cell 11 -->

## Reproducible Files

The next two code cells write the submitted `deck.csv` and `main.py`.
`deck.csv` comes first, followed by the longer `main.py`.
The official `cg/` engine assets are Competition Use Only, so they are not included in this Notebook.
To run locally, place the competition-provided `cg/` directory next to these files.
