# Alakazam no-tech pivot: testing a Hop and Crustle-heavy meta read

> Extracted from `naoto714__alakazam-no-tech-pivot-en.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Alakazam no-tech pivot: testing a Hop and Crustle-heavy meta read

<!-- notebook cell 2 -->

## TL;DR

- I submitted an Alakazam deck with Abra / Kadabra / Alakazam as the main axis.
- The deck removes the small Psyduck / Shaymin tech package and uses the space for one more Basic Psychic Energy and one more Boss's Orders.
- The concept is not to be the safest deck into every opponent. It is a meta pivot for a field where Hop mixed decks, Crustle variants, and baseline-like Lucario decks are common.
- Local validation looked strong into a local Hop proxy, Day-2 Crustle, baseline_1084, and multiply_agent, but weak into Iono and regular Dragapult.
- Submission `53966602` reached `908.2` publicScore at the 2026-06-23 20:05 JST Kaggle CLI check. Six PUBLIC episodes were available, and replay rewards showed a 5-1 record.

<!-- notebook cell 3 -->

## Deck at a glance

| Item | Summary |
|---|---|
| Main axis | Abra / Kadabra / Alakazam |
| Support line | Dunsparce / Dudunsparce, Fezandipiti ex, Genesect |
| Key trainers | Buddy-Buddy Poffin, Poké Pad, Rare Candy, Hilda, Dawn, Boss's Orders |
| Key energy | Telepath Psychic Energy, Basic Psychic Energy, Enriching Energy |
| Target matchups | Hop mixed, Crustle variants, baseline-like Lucario decks |
| Accepted risks | Iono, regular Dragapult, and some Lucario search-style decks |
| Agent style | Lightweight crash-safe rule-based agent |

This is an Alakazam submission note, but it is also a record of a failed meta read.

The previous Crustle-wall submission was built to punish Mega Lucario ex and other ex-heavy decks. That idea did work in the exact matchups it was meant to hit, but the public games also included Alakazam, Crustle mirrors, and non-ex attackers such as Ethan's Typhlosion. The wall plan did not cover those.

So this submission turns the question around:

> If the field is moving away from pure ex attackers, can Alakazam be the counter-pivot instead?

<!-- notebook cell 4 -->

## Why I built this

The immediate reason was submission `53959774`, a Crustle-wall experiment.

At the 2026-06-23 13:09 JST snapshot, its publicScore had dropped to `558.3`. In the first 7 PUBLIC games I analyzed from that submission, it went 3-4:

| Matchup type | Record | What it suggested |
|---|---:|---|
| ex-heavy decks | 2-1 | The wall concept still works into the intended target. |
| Alakazam / Psychic | 0-2 | Damage-counter and non-ex lines can bypass the wall plan. |
| Crustle mirror | 0-1 | The old 120-damage exchange problem came back. |
| Ethan's Typhlosion-like non-ex | 0-1 | This public-log matchup label showed that non-ex attackers are still a structural problem. |

That made the submission a useful failure. It did not say "Crustle is always bad"; it said "Crustle is a narrow read." If the public field contains many non-ex or wall-bypassing decks, I need a different pivot.

Alakazam had already looked promising in earlier local tests against Crustle-heavy fields. The issue was that older Alakazam variants were too fragile into Iono, Dragapult, and some Lucario-search matchups. This notebook records the best version I found in the latest loop.

<!-- notebook cell 5 -->

## Deck / agent concept

The selected candidate is `alakazam_safe_iono_targets_no_tech`.

Compared with the earlier `alakazam_safe_iono_targets`, it removes:

- Psyduck
- Shaymin

and adds:

- +1 Basic Psychic Energy
- +1 Boss's Orders

The idea is simple:

- Alakazam is the main plan into Crustle and other decks that do not want to race damage counters.
- Boss's Orders gives the agent more chances to punish the important setup Pokemon.
- Extra Basic Psychic Energy makes the deck slightly less brittle.
- The deck gives up some small tech flexibility in exchange for a clearer game plan.

This is why I call it a "no-tech" pivot. It is not a bigger or smarter agent. It is a cleaner Alakazam shell for a specific meta read.

<!-- notebook cell 6 -->

## Local evaluation

I compared the previous Mega Lucario submission `53936323` (`hop-alakazam-target-20260622`) and the Alakazam no-tech candidate against a meta-weighted set of public-notebook-derived opponents and a local Hop proxy.
The Hop proxy is not a redistributed public agent. It is a local stress test built from Pokemon and patterns seen in public game logs, so I use it for direction rather than as an exact win-rate estimate.

The most important 200-game comparison was:

| Opponent | Previous Mega Lucario (`53936323`) | Alakazam no-tech | Read |
|---|---:|---:|---|
| Lucario search | 62.3% | 50.5% | Regression. Alakazam is not the safest Lucario answer. |
| ELO1150 Lucario | 59.8% | 53.5% | Slight regression, still playable. |
| Hop proxy | 62.5% | 84.5% | Major reason to consider the pivot. |
| Alakazam rule | 57.0% | 53.0% | Near even; not a hard mirror breaker. |
| Day-2 Crustle | 63.3% | 93.5% | Major reason to consider the pivot. |
| Iono | 80.5% | 38.0% | The biggest warning sign. |
| Dragapult | 61.0% | 48.0% | Another clear risk. |

I also ran a smaller 100-game guardrail set:

| Opponent | Previous Mega Lucario (`53936323`) | Alakazam no-tech | Read |
|---|---:|---:|---|
| baseline_1084 | 49.0% | 54.0% | Slightly favorable. |
| multiply_agent | 53.0% | 60.0% | Good signal into baseline-like Lucario. |
| Crustle wall | 77.0% | 82.0% | Still strong. |
| Starmie water | 98.0% | 88.0% | Regression, but still strong. |
| Abomasnow | 55.0% | 70.0% | Good signal. |

Safety checks:

| Check | Result |
|---|---|
| Docker legality test | Passed |
| 5000 random fuzz selections | Passed |
| minimal/random smoke | 18-2 over 20 games |
| errors / timeouts / fallback_rate | 0 / 0 / 0.0 |
| validation self mirror | stderr 0 on both sides, max action time around 0.37s |

<!-- notebook cell 7 -->

## What I expected

I do not expect this submission to be the best deck in every public queue.

The hypothesis is narrower:

> If the current matching pool contains many Hop mixed decks, Crustle variants, and baseline-like Lucario decks, Alakazam no-tech should produce more useful PUBLIC data than another small Lucario tweak.

The practical goal is to test whether this deck can become a real pivot card in the submission rotation.

<!-- notebook cell 8 -->

## Public result

Submission:

| Item | Value |
|---|---|
| submission ref | `53966602` |
| message | `alakazam-no-tech-pivot-20260623: targets Hop/Crustle/baseline-like meta, accepts Iono/Dragapult risk` |
| observed status | COMPLETE |
| latest checked publicScore | `908.2` at 2026-06-23 20:05 JST |
| initial publicScore | `600.0` before PUBLIC games appeared |
| PUBLIC episodes checked | 6 |
| replay-reward record | 5-1 |
| latest PUBLIC episode in this check | `81464008`, started 2026-06-23 15:12 JST |

The initial `600.0` was only a transient score before PUBLIC games appeared. The meaningful snapshot is the later `908.2` score with six PUBLIC episodes.

The low sample size is the biggest practical issue. The deck has a good early score, but it has not been matched enough to know whether the read is durable.

The six PUBLIC games I checked were:

| Episode | Opponent | Result | Matchup read |
|---|---|---:|---|
| `81452659` | kabukicho | Win | Crustle mirror / wall-style |
| `81452955` | maniginam | Win | Crustle mirror / wall-style |
| `81453438` | tomworks | Loss | Dragapult ex / Latias ex tempo |
| `81453912` | yuna5577 | Win | Dwebble-only / incomplete Crustle setup |
| `81454225` | Wisdom Dogah | Win | Mega Lucario ex / Hariyama |
| `81464008` | Shanmoshibo Heng | Win | Alakazam / Psychic mirror |

<!-- notebook cell 9 -->

## What worked

- The candidate has a clean target: Hop mixed and Crustle-like opponents.
- It kept strong local results into baseline_1084 and multiply_agent, so it is not only a Crustle-only gimmick.
- It passed the crash-safety gates before submission.
- The change is easy to explain: remove low-impact tech Pokemon, add energy and Boss's Orders.
- In the first six PUBLIC games, it beat two Crustle-style opponents, a Mega Lucario ex opponent, and an Alakazam/Psychic opponent.

<!-- notebook cell 10 -->

## What did not work

- Iono remains a serious bad matchup.
- Regular Dragapult is also below 50% in the current local tests, and the first PUBLIC loss was exactly a Dragapult ex / Latias ex tempo matchup.
- Lucario search-style decks are better handled by the previous Mega Lucario build.
- The Alakazam mirror is not solved; it is roughly even in this local set.
- The deck is not getting many PUBLIC matches yet, so the score is still fragile.

<!-- notebook cell 11 -->

## Next questions

As more PUBLIC games appear, I want to keep checking the matchup distribution before judging the score.

1. Does it keep facing Crustle, Alakazam/Psychic, and baseline-like Lucario decks?
2. How often does it run into Iono or regular Dragapult?
3. If it loses, is the loss due to the accepted risk, or due to Alakazam failing in its intended target matchups?
4. Is the extra Boss's Orders actually helping in PUBLIC games?
5. Should the next pivot improve Iono/Dragapult, or should I keep Alakazam as a narrow meta card?

<!-- notebook cell 12 -->

## Takeaway

The reusable lesson is not "Alakazam is the best deck."

The lesson is that a failed submission can still give a useful direction. The Crustle-wall experiment confirmed that a hard anti-ex wall can miss the public field. Alakazam is my attempt to convert that failure into a different meta read: less walling, more pressure on non-ex and setup-heavy boards.

For this competition, I am increasingly treating each submission as a small public meta probe rather than a final answer.

<!-- notebook cell 13 -->

## Reproducible Files

The next two code cells write the same `deck.csv` and `main.py` as submission `53966602`.
I put `deck.csv` first, then the longer `main.py`, so the deck list is easy to find.
The official `cg/` engine assets are Competition Use Only, so they are not included here.
To run this locally, place the competition-provided `cg/` directory next to these files.
