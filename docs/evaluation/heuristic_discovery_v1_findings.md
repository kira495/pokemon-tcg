# Heuristic discovery v1 findings

This document records the first completed result from the frozen
`heuristic-discovery-v1` schedule. It is an analysis of the `strategic`
heuristic with search disabled. No heuristic behavior was changed during the
campaign.

The machine-readable source is
`outputs/heuristic/discovery-v1/report.json`; the compact report is
`outputs/heuristic/discovery-v1/report.md`. All 1,004 games and all 67,626
selected-attempt decision traces completed and authenticated.

## Verdict

The baseline is operationally robust but not yet strategically strong. It
never made an invalid selection and never entered its runtime fallback, but it
was statistically indistinguishable from random in same-deck mirrors and was
well below the existing generic policy and native specialists.

| policy-quality suite | games | W-L | candidate win rate | 95% Wilson CI |
| --- | ---: | ---: | ---: | --- |
| same-deck random | 160 | 84-76 | 52.5% | [44.8%, 60.1%] |
| same-deck generic | 160 | 44-116 | 27.5% | [21.2%, 34.9%] |
| native-deck specialist | 220 | 51-169 | 23.2% | [18.1%, 29.2%] |

The 16-game `first_floor` result was 7-9 with a wide [23.1%, 66.8%]
interval, so it is only a smoke test. Cross-style and cross-archetype games are
useful stress tests but cannot isolate policy quality because the two players
use different decks.

The overall 297-707 result and 27.7% macro matchup-cell score are descriptive,
not the primary causal comparison. CABT simulator randomness is uncontrolled,
so matching policy seeds and seats does not create common-random-number pairs.
The final CABT observations in this campaign exposed the turn but not a result
reason, so terminal-reason counts are unavailable; legality, reward, outcome,
step count, and final-turn fields remain complete.

## What the traces say

The failure is missing or weak decision evidence rather than illegality:

- 67,626 decisions; zero runtime fallbacks, invalid selections, or callback
  errors.
- 58,597 decisions (86.6%) had multiple legal selections.
- The deterministic generated fallback candidate was selected in 23,778 of
  those multi-choice decisions (40.6%). This is comparator behavior, not a
  runtime error.
- Mean selected-assessment confidence was 0.112; median confidence was 0.097.
- Selected transitions retained unresolved fields in 22,578 decisions
  (33.4%).
- Immediate-prize evidence was available in 7.6% of decisions, prize-route
  progress in 3.0%, and no selected decision exposed a terminal component.
  By comparison, generic information gain was available in 28.9% and resource
  flexibility in 30.7%.

This explains how a sophisticated-looking plan graph can still behave like a
weak policy: many concrete prompts reach the comparator with little
task-relevant separation between candidates.

## Prioritized failure hypotheses

### P0: Primitive option values fall through to stable tie-breaking

Numeric and some yes/no prompts have no dedicated planner signal. In a
Dragapult native-mirror loss, arena job
`1031df08f534540c75567f3e2cef7cfd44dfdda904b9c4d76845a034fd6bbfb3`,
decision 2 offered two `DRAW_COUNT` number options. Both candidates had zero
component coverage and zero confidence, and index 0 won by stable tie-break.
The generic and specialist policies explicitly rank `NumberOption.number`;
the strategic candidate identity currently preserves only the option class
and selected index.

This repeats across decks. A streaming audit of the first 109 games found 19
candidate `DRAW_COUNT` decisions: all 19 selected index 0, the generated
fallback candidate, at zero confidence by stable tie-break. The same sample
contained 51 candidate `IS_FIRST` decisions; all 51 followed that identical
zero-confidence index-0 path.

The same problem affects `IS_FIRST`: without a context-aware value, option
ordering decides whether a deck goes first. That choice is deck-dependent;
for example, the native profiles intentionally disagree about it.

First regressions:

- prefer the larger legal `DRAW_COUNT` value;
- handle mulligan yes/no explicitly;
- choose `IS_FIRST` from an explainable deck/attack-tempo rule rather than
  option order;
- require every primitive selection context to produce a non-tie reason when
  values differ.

### P0: Scaling and effect-derived damage is disconnected from attack value

The role ontology recognizes attack scaling, but attack states, productivity,
prize routes, and tactical probes rely on `base_damage`. Multiplier attacks
therefore look like zero-damage attacks even when their effect is exactly
parsed.

In a Raging Bolt same-deck generic loss, arena job
`1e83d2aa0c78b81d3014e1923600269bd559fd4f4c7efa59ba736b2d27595799`,
decision 18 had Bellowing Thunder legal. It was tagged `attack_scaling` and
`attack_damage` but also `unproductive_attack`, received no component value,
and scored 0. Burst Roar, which does no damage and discards the hand to draw
six, received +0.052 for information gain and was selected. The policy used
Burst Roar seven times in that loss.

This also repeats across games. In one Raging Bolt trace shard, Bellowing
Thunder produced 13 follow-up `DISCARD_ENERGY_CARD` decisions across four
games. Eleven selected the empty set at score 0; non-empty discard candidates
were generally charged a resource penalty without receiving the corresponding
damage or knockout benefit.

This is not isolated to one deck. On the specialist's native deck, strategic
went 1-19 with Mega Abomasnow. Its central Hammer-lanche and Kyogre Riptide
attacks also derive damage from visible deck/discard resources; the specialist
policy has explicit estimators for them.

First regressions:

- represent a conservative damage interval for multiplier, plus, minus, and
  effect-derived attacks;
- make `productive`, immediate-prize pressure, prize routes, and probes consume
  that interval instead of only printed base damage;
- cover Bellowing Thunder, Hammer-lanche, Riptide, and another independent
  scaling mechanic before generalizing the evaluator.

### P0: Root actions do not carry enough intent into follow-up selections

Several important actions split into a root choice and later quantity/target
prompts. Bellowing Thunder must decide how many attached Energy to discard;
Phantom Dive must allocate bench damage counters. A root attack cannot be
valued correctly if its continuation is arbitrary, and the continuation
cannot preserve resources without the root's knockout intent.

The 11-of-13 empty Bellowing Thunder follow-ups above are direct evidence of
this failure, not merely a hypothetical search limitation.

First regressions:

- for a visible knockout, discard the minimum sufficient Energy and preserve
  the rest;
- when no knockout is available, distinguish maximum pressure from deliberate
  resource preservation;
- allocate effect damage to take a knockout first, then maximize the next
  prize route;
- verify the resolution intent survives every prompt in the continuation.

### P1: Energy planning favors the nearest attack, not the best prize route

`EnergyPlanner` chooses the target attack state primarily by the fewest
missing Energy units, then current timing, then base damage. In the Raging
Bolt loss it first advanced the cheap Burst Roar route and attached Grass to
Raging Bolt before finishing the Fighting/Lightning requirement for Bellowing
Thunder. A binary readiness reward makes enabling any attack look better than
progress toward a materially stronger attack.

First regressions:

- value marginal attachment progress by estimated prize-clock improvement;
- retain a reachable primary-attack target across the turn;
- do not let a low-value one-Energy attack eclipse a two-Energy knockout route;
- test typed-Energy allocation when multiple attacks and attackers compete.

### P1: Information gain ignores destructive cost and repetition

`InformationPlanner` assigns a fixed value to draw and look/reorder actions.
It does not scale by cards drawn, current hand quality, cards discarded, or
whether the same reset action was already used repeatedly. That made Burst
Roar's fixed information bonus defeat a legal damage attack.

First regressions:

- score net hand improvement, not the presence of a draw role;
- charge visible discard and action-window opportunity cost;
- add diminishing value for repeated reset/draw actions;
- keep concrete deck-out protection, but make low-deck and valuable-hand costs
  active well before literal deck-out.

### P2: Coverage and comparator degeneracy need their own budget

After the semantic gaps above are fixed, reduce the 33.4% selected-transition
unresolved rate and investigate prompts whose candidates still reach stable
tie-break with zero component coverage. The target is not to eliminate the
generated fallback candidate; it is to ensure that selecting it among real
alternatives is supported by a meaningful reason.

## Evaluation sequence for each improvement batch

1. Turn every accepted trace mistake into a deterministic scenario regression.
   These tests should assert the chosen semantic action and the reason, not a
   fragile physical-card serial.
2. Run a small affected-deck arena: both seats, at least 20 fresh development
   seeds, against random plus the strongest relevant same-deck reference.
3. Compare losses and wins, and require the targeted mistake rate to fall; do
   not promote a change on aggregate win rate alone.
4. After two or three coherent mechanic fixes, rerun the entire frozen
   1,004-game discovery schedule for regression detection.
5. Use reserved policy seeds 100-109 once for confirmation, not during
   iteration.

Useful promotion gates for the next baseline are:

- the same-deck random 95% interval should be wholly above 50%;
- the same-deck generic interval should no longer be wholly below 50%;
- no known P0 scenario may regress;
- runtime fallbacks, invalid selections, and callback errors must remain zero;
- component coverage and comparator diagnostics must improve in the targeted
  contexts without materially increasing decision latency.

Only after these gates should search-on versus search-off be measured. Search
uses the heuristic's candidates and values, so testing it while primitive
prompts and scaling attacks are misvalued would measure how search interacts
with known baseline defects rather than its incremental benefit.
