# Glaceon ex: The Exact-6 Puzzle Meets the Public Meta

> Extracted from `naoto714__en-glaceon-ex-exact-6-puzzle-vs-fast-meta.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Glaceon ex: The Exact-6 Puzzle Meets the Public Meta

## TL;DR
- I submitted a Glaceon ex deck built around the Exact-6 idea: make an opposing Pokemon land on exactly 6 damage counters, then use Euclase.
- The best local version did not become a pure combo deck. It became a Boss's Orders + Sylveon pivot deck that still uses Glaceon ex as the main attacker.
- Local validation over 1,000 games per matchup reached a 22.4% meta-weighted win rate, with 7.4% into the local Mega Lucario proxy and 59.0% into Starmie water.
- Public result after 33 PUBLIC episodes: 14-19, publicScore 430.8 when checked, with a rough split of 3-14 into ex-heavy decks and 11-5 into mostly non-ex decks.
- Main takeaway: Exact-6 is a beautiful win condition, but in this meta it was too hard to set up on demand. The reusable lesson was the defensive pivot: adding a same-evolution-line Safeguard Pokemon improved the deck more than forcing the combo harder.

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Glaceon ex |
| Key support | Sylveon, Boss's Orders, Pokégear 3.0, Sparkling Crystal |
| Main attack plan | Frost Bullet pressure first; Euclase only when exact 6 damage counters actually appears |
| Target matchups | Starmie-like water tempo, slower non-ex boards, and a small improvement into Mega Lucario |
| Accepted risks | High-HP ex decks, especially Archaludon and Mega Abomasnow, can still run over the board |
| Agent style | Crash-safe rule-based agent with target scoring and fallback legal-action selection |

## Why I Built This

Glaceon ex has one of the cleanest puzzle attacks in the card pool: Euclase can knock out a Pokemon with exactly 6 damage counters.
That suggests a different route from normal damage racing. Instead of trying to hit 270 or 330 damage, the deck tries to create the exact 60-damage state and convert it into a knockout.

The first idea was to pair Glaceon ex with damage-spreading partners such as Vaporeon ex or Glalie-like follow-up attackers. After testing, I found that the pure puzzle version was too slow into fast or high-damage decks.
The best version kept Glaceon ex as the main attacker, but added Sylveon as a defensive pivot and Boss's Orders as a way to punish Riolu, Makuhita, and other small setup Pokemon.

## Deck List

This is the submitted deck list, grouped by card ID count for readability.

| Count | Card | ID |
|---:|---|---:|
| 1 | Fezandipiti ex | 140 |
| 2 | Eevee | 145 |
| 4 | Glaceon ex | 243 |
| 1 | Eevee ex | 249 |
| 2 | Eevee | 317 |
| 2 | Sylveon | 330 |
| 3 | Basic {G} Energy | 1 |
| 6 | Basic {W} Energy | 3 |
| 3 | Basic {D} Energy | 7 |
| 4 | Buddy-Buddy Poffin | 1086 |
| 1 | Night Stretcher | 1097 |
| 4 | Ultra Ball | 1121 |
| 3 | Pokégear 3.0 | 1122 |
| 4 | Switch | 1123 |
| 4 | Tera Orb | 1127 |
| 1 | Sparkling Crystal | 1165 |
| 4 | Boss’s Orders | 1182 |
| 3 | Salvatore | 1189 |
| 4 | Crispin | 1198 |
| 2 | Hilda | 1225 |
| 2 | Lillie's Determination | 1227 |

The exact submitted `deck.csv` appears in the code section at the end.

## Local Evaluation

The most important comparison was between a straightforward Boss's Orders version and the Sylveon pivot version.
Each row below uses 1,000 games per matchup.

| Version | Weighted | Alakazam | Archaludon | Library Out | Lucario | Dragapult | Starmie |
|---|---:|---:|---:|---:|---:|---:|---:|
| Boss 4 + Vaporeon | 17.8% | 15.9% | 4.5% | 29.6% | 4.5% | 32.8% | 56.2% |
| Boss 4 + Sylveon | 22.4% | 18.5% | 15.7% | 30.9% | 7.4% | 37.6% | 59.0% |

Errors, timeouts, and fallback rate were all 0 in these local sweeps.

Several other variants were tested against the local Mega Lucario proxy:

| Variant | Lucario win rate over 1,000 games | Read |
|---|---:|---|
| Speed-focused Eevee/Pokégear version | 5.6% | Slightly faster, but the board collapsed too often |
| Sylveon wall version | 6.8% | Best single-matchup direction before full meta sweep |
| Boosted Eevee 4 + Sylveon | 6.6% | Similar result; not a clear improvement |
| Vaporeon + Sylveon | 6.6% | Restoring the 60-damage route did not help enough |
| Early Euclase energy bias | 5.7% | Pre-charging the combo hurt tempo |

The local result was not strong enough to call this competitive, but it was strong enough to answer the design question: forcing the Exact-6 combo was worse than adding a defensive pivot.

## Public Result

After submission, the score settled at 430.8 when I checked it after 33 PUBLIC episodes.
The PUBLIC record I analyzed was 14 wins and 19 losses.

A rough split from replay analysis:

| Public matchup group | Record | What it means |
|---|---:|---|
| ex-heavy decks | 3-14 | The deck struggled into high-HP ex attackers and fast damage output |
| mostly non-ex decks | 11-5 | Frost Bullet and Boss's Orders were often enough against smaller boards |

The most important detail: Euclase was rare in real games.
Across the 33 PUBLIC replays, my agent used Frost Bullet 243 times, but Euclase only 3 times.
That is the whole story of the deck. The advertised puzzle existed, but the public meta mostly forced the deck into a normal Frost Bullet tempo plan.

## What Worked

Sylveon was the best improvement.
It shares the Eevee line with Glaceon ex, so it did not require a completely separate setup package.
Against some ex attackers, Safeguard bought time or forced awkward lines.
Boss's Orders also mattered: when the deck could pull a small setup Pokemon and immediately knock it out, it could keep up against slower boards.

Stability was not the bottleneck.
The losses came from matchup structure rather than crashes, timeouts, or fallback behavior.

## What Did Not Work

The Exact-6 plan did not fire often enough.
Vaporeon ex looked attractive because Severe Squall can place 60 damage on Pokemon ex, but the deck still needed to switch back into Glaceon ex and have the right energy ready for Euclase.
In observed games, that sequence almost never completed before the opponent took over the game.

High-HP ex decks were the real wall.
Archaludon, Mega Abomasnow, Dragapult-style pressure, and similar decks could either survive Frost Bullet or remove the Glaceon board before the puzzle mattered.
The public result showed the same pattern as the local testing, only more sharply.

## Takeaway

If a deck has a flashy conditional knockout, I should not only ask, "Can I create the condition?"
I also need to ask, "Can I create it before the opponent's normal damage plan wins?"

For this Glaceon ex deck, the answer was mostly no.
The useful idea was not the perfect Euclase combo. It was the deck-building move around it: when a combo shares an evolution line with a defensive pivot, that pivot can be more valuable than another combo piece.

## Next Questions

- Can Glaceon ex be paired with a faster and less color-intensive way to create exactly 6 damage counters?
- Is there a version that keeps Sylveon but adds a real answer to high-HP Steel or Mega Abomasnow boards?
- Should Exact-6 be treated as a secondary threat inside another Eevee-line shell rather than as the main plan?

## Code and Deck

The following cells contain the submitted deck first and the agent second, so the list can be reused without reordering.
