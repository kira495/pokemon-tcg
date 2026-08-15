# Heuristic Core

## Purpose

The shared agent combines a mechanic-general heuristic baseline with optional
bounded search and learned advisors. This document defines the
deck-independent concepts that the initial implementation exposes and the
quality targets it should continue approaching.

The concrete contracts, package boundaries, deck-conditioning design, native
search lifecycle, and implementation phases are specified in
[heuristic_search_design.md](heuristic_search_design.md).

The `policies/` package still preserves reviewed notebook strategies as
regression opponents. Separately, `StrategicHeuristicPolicy` adapts the shared
mechanic-level baseline to the ordinary policy contract.
`StrategicSearchPolicy` is the runnable bounded-search adapter composed through
`search.run_search_pipeline()`, but its registered runtime search gate is
currently disabled during heuristic-first calibration. Direct search tests and
the pipeline contract remain active; ordinary registered matches delegate to
the heuristic path.

The goal is not to accumulate rules for individual cards. The goal is to build
mechanic-level evaluators that cards can reuse:

- Ultra Ball uses tutor-target, discard-cost, and future-resource evaluation.
- Boss's Orders uses gust-target, prize-map, threat, and Supporter-cost
  evaluation.
- New cards inherit useful behavior when their effects receive the correct
  semantic roles.

Every heuristic should distinguish:

- **Hard facts:** legality, terminal wins, guaranteed lethal, and provable
  catastrophes.
- **Soft preferences:** strong but defeasible strategic judgments.
- **Uncertain decisions:** choices that should remain available to search or a
  learned policy.

Prefer scores, confidence, reason codes, and component breakdowns over
irreversible action priorities.

## Current evidence and ordering model

The implementation now makes the hard/soft/unknown distinction structural.
The detailed post-push history and rationale are recorded in
[changes_since_origin_labs_f02b001.md](changes_since_origin_labs_f02b001.md).
The gate ladder used to change these contracts is documented in
[testing_framework.md](testing_framework.md).

### Current baseline pipeline

`StrategicHeuristicPolicy` runs the versioned v11 baseline and keeps only
public, actor-visible state between real decisions:

```mermaid
flowchart LR
    Observation["ParsedObservation"] --> State["StrategicState v11"]
    Profile["Exact DeckProfile"] --> OwnBelief["ControlledDeckBelief"]
    Public["PublicKnowledgeState"] --> State
    OwnBelief --> State
    Posterior["Aggregate opponent belief"] --> Scenarios["Opponent scenarios + threat/control envelopes"]
    Scenarios --> State
    State --> Surface["TransitionSurface + bound candidate programs"]
    Surface --> Graph["Observer-scoped joint plan graph"]
    Graph --> Planners["Mechanic planners + plan impacts"]
    Planners --> Portfolio["PlanPortfolioVector"]
    Portfolio --> Agenda["Resolution intent + revisable TurnAgenda"]
    Agenda --> Probe["Optional deterministic tactical probes"]
    Probe --> Comparator["Hierarchical comparator"]
    Comparator --> Decision["Legal selection + v2 decision trace"]
```

Candidate generation enumerates every legal tuple when the prompt has at most
256 combinations and uses a reported bounded structural mode above that
threshold; offline audits can request exhaustive enumeration up to their
explicit limit. Role-diverse retention orders candidates and protects emergency,
intent-following, agenda-guided, and categorical-outcome candidates; it does
not grant legality. The final selection is always validated against the
original CABT prompt.

### Controlled-deck and opponent uncertainty

The controlled player gets an exact submitted 60-card multiset, but not an
invented hidden-zone assignment. `ControlledDeckBelief` subtracts uniquely
observed physical cards, retains known deck positions, reconciles anonymous
hand/deck/Prize/attachment occupancy, and reports contradictions instead of
normalizing them away. `probability_by_deadline()` supplies exact
hypergeometric results when the bounded requirement space is fully enumerated
and lower/upper bounds otherwise.

Opponent reasoning stops at weighted exact-list scenarios and structural
capability summaries. It may build threat envelopes and a conservative
control projection across actor-relative turn points, but it never turns a
list hypothesis into an inferred hand, Prize map, deck order, or legal target.
Selected, omitted, materialized, and open-world mass remain separate.

### Transition programs and plan portfolios

`TransitionSurface` is the one boundary between CABT options and strategic
meaning. Static semantic templates compile into typed programs containing
ordering, branching, repeatability, action-window, cost, target, and outcome
nodes. A complete legal candidate then receives one
`BoundStrategicTransition`. Unresolved choice, optional, random, conditional,
loop, target, or opaque program structure remains explicit and cannot be
treated as a deterministic state change.

The plan graph projects goals, complete alternative routes, resource claims,
deadlines, and shared allocations for the current actor. A candidate's
`PlanPortfolioVector` compares only axes with compatible authority, including
urgent goals preserved, current-turn progress, exact Prize progress,
compatible route bundles, control lower bound, alternative routes, deadline
and resource slack, and opportunity cost. Unknown or unlike-authority axes do
not become zeros and do not dominate one another.

### Turn continuity, tactical probes, and traces

`ResolutionIntent` carries one selected effect through dependent CABT prompts.
`TurnAgenda` is broader: it records chosen plans/routes, allocator bindings,
reservations, and remaining semantic steps across decisions in the same turn.
An agenda must rebind to the current graph or invalidate for turn changes,
incompatible public evidence, lost transitions, exhausted reservations,
graph truncation, or a new higher-authority tactical fact.

Tactical probes are deliberately narrow. At most four retained deterministic
attack candidates may be sent through an injected CABT clone/step backend,
with 16 native steps, 30 ms per candidate, and 100 ms for the decision. Hidden
dependencies, unresolved targets, random/branching/opaque programs, incomplete
semantics, and lack of KO/Prize/loss-avoidance pressure make a candidate
ineligible. Only accepted probes with successful cleanup can add an executed
`LineOutcome`; printed pressure by itself remains soft.

Every normal heuristic decision can emit a self-authenticating
`heuristic-decision-trace.v2` record. It commits the strategic-state and prompt
fingerprints, retained candidates, pairwise deciding levels, plan-portfolio
fronts, agenda before/after state, probability estimates, opponent-scenario
evidence, probe dispositions, fallback data, and selected CABT indices. These
traces are the debugging and future distillation boundary; mutable policy
objects are not training evidence.

### Resource existence is not plan reachability

A `Requirement` names both the resource and the transition it must support:
presence, acquisition to hand, attachment to one exact Pokémon, evolution of
one exact Pokémon, or movement of one exact Pokémon to Active. Its
`RequirementReachability` records the deadline, required/guaranteed/possible
quantity, route, exact provider/source-zone dependencies, probability interval
when one exists, confidence, and evidence.

Only current CABT options can prove attachment, tutor, recovery, evolution,
retreat, or switch routes. An exact-profile residual, a face-up Prize card, an
Energy-acceleration role, or an unused quota may show possible supply without
proving that the plan can legally consume it before its deadline. Current-turn
plans also respect the number of attachment/action windows; one manual window
does not satisfy two missing Energy units.

Every actor's plans and obligations are built from that actor's observer view
and ledger. The opponent never receives the root prompt, root hidden identity,
or root exact deck profile as planning agency.

### Policy comparison is hierarchical

Candidate selection uses the first deciding level in this order:

1. hard safety;
2. exact CABT-backed line outcome;
3. hard classification;
4. deterministic milestone Pareto fronts;
5. compatible-authority plan-portfolio Pareto fronts;
6. within-class value under the current risk posture;
7. confidence;
8. catastrophic risk;
9. semantic action count;
10. stable identity tie-breaks.

The ordinary prompt-local baseline normally has no executed `LineOutcome`, so
it uses its transparent planner score inside the unresolved class. Executed
search successors can add exact terminal facts and typed deterministic
milestones. Goal-certificate APIs require CABT terminal/successor/complete-line
authority and are not manufactured from feasible printed plans.

The deterministic vector records more diagnostics than it may use as proof.
Only completed root attacks, a certified Prize-clock lower bound, and exact
catastrophic failure participate in hard Pareto dominance. Next-attacker
readiness, redundancy, backup plans, resource use, and mobility remain soft
features.

### Risk preference cannot cross a tactical class

`RiskPostureDecision` is Conservative, Balanced, or Pressing. It is derived
only from exact Prize clocks and categorical route evidence unless the caller
records an explicit override. The posture chooses how uncertainty inside one
class uses floor/likely/ceiling value; it never reverses an exact terminal or
hard-safety class.

Confidence represents epistemic support. Catastrophic risk is a separate
probability-like input that pulls every posture toward the floor. Automatic
Conservative posture also requires one compatible attack-and-survival route;
separate route witnesses are not assumed to share resources. Until planners
produce that joint certificate, production normally fails closed to Balanced.

## Tier 1: tactical facts

These modules can approach rule-engine quality and should be shared by
heuristics, search, evaluation, and learning.

### Exact damage, knockout, and lethal oracle

Account for:

- attack cost and readiness;
- weakness and resistance;
- immunity, prevention, and other modifiers;
- tools, Stadiums, and damage effects;
- damage-counter placement and multi-Pokémon knockouts;
- Prize cards awarded by each knockout;
- attack side effects;
- whether the action wins the game immediately.

The current implementation of this fact is `heuristics/damage.py`: a
conservative `DamageEstimate` interval (floor/likely/ceiling with confidence
and provenance) resolved from printed damage plus exact Effect IR amounts
against visible state only — attached cards, board counts, discard piles,
prize and hand counts — with own-deck mill expectations drawn from the
controlled deck list and explicitly `chance_driven`.  Weakness (×2) and
resistance (−30) are applied per defender by `apply_defender_modifiers`.
Unresolvable scaling keeps the printed floor and is tagged
`scaling_unresolved` so coverage stays measurable.  Attack states,
productivity, prize routes, END-forfeit signals, energy targeting, and probe
eligibility all consume this interval; estimates remain soft evidence and
never become certificates.

Strong invariants:

- Take a guaranteed game-winning attack.
- Do not use a zero-damage attack unless its secondary effect has real value.
- Prefer a cheaper attack when it produces the same knockout and future state.
- Do not pass with a productive attack available.
- Stop spending resources once lethal is locked unless another action is
  required.

### Terminal-loss and board-survival oracle

Detect:

- losing because no Pokémon remains after the Active is knocked out;
- an opponent's guaranteed game-winning knockout next turn;
- self-deck-out caused by unnecessary draw;
- an empty Bench that creates an immediate no-board loss;
- the absence of a legal or useful promotion;
- complete attack lock from immunity, prevention, or status.

These conditions may justify hard overrides.

### Prize map

Model routes such as `2-2-2`, `3-2-1`, `2-1-3`, and spread-damage multi-KO
lines.

Track:

- attacks remaining for each player to win;
- targets that complete the route;
- our Pokémon that create Prize liability;
- whether a smaller Prize now forces a better finish later;
- whether a gust effect must be preserved for the final turn;
- how single-Prize attackers change the exchange.

### Resource ledger and future obligations

For every important resource, track:

- visible copies in hand, board, and discard;
- estimated copies in deck or Prize cards;
- recoverability and redundancy;
- whether this is the last usable copy;
- the future plans that require it.

The ledger should derive concrete obligations, for example:

```text
Current attacker: complete
Next attacker: missing Basic, evolution, and two Energy
Only remaining evolution search: Ultra Ball
Only recovery card: Night Stretcher
One Energy must remain available for retreat
```

### Attacker continuity

Continuously evaluate:

- whether the current attacker can attack now;
- whether it is likely to survive;
- which Pokémon attacks after it is knocked out;
- components missing from the follow-up attacker;
- turns required before the follow-up becomes ready;
- whether current investments can become useful before the game ends.

## Tier 2: universal action planners

These modules should be strong soft heuristics. Search or RL may override them
when long-horizon interactions matter.

### Attack selection

Rank attack outcomes by:

1. immediate game win;
2. Prize-taking knockout;
3. multi-KO or Prize-map setup;
4. removal of a major threat;
5. lock, status, or disruption value;
6. damage relative to resource cost;
7. post-attack board state;
8. ability to continue attacking next turn.

Penalize:

- discarding Energy needed for the follow-up;
- harmful self-damage;
- exposing an unnecessary multi-Prize Pokémon;
- breaking a useful lock;
- attacking into immunity;
- leaving no viable next attacker.

### Energy attachment

Score attachments by the deadline they satisfy:

- enables lethal this turn;
- enables any productive attack this turn;
- prepares the next attacker;
- pays an important retreat cost;
- protects against expected Energy denial;
- prevents Energy from becoming stranded.

General doctrines:

- Unlock an immediate knockout first.
- Avoid over-attaching to an already complete attacker.
- Invest in the next attacker after the current attacker is sufficiently
  powered.
- Avoid investing in a Pokémon that cannot survive, evolve, or attack in time.
- Reserve Energy required by retreat, discard, search, or attack effects.
- Account for acceleration and recovery.

### Bench management

Treat Bench slots as limited resources. Value:

- avoiding an immediate no-board loss;
- establishing the next attacker;
- evolution redundancy;
- draw and ability engines;
- free pivots and matchup answers;
- Prize liability;
- preserving a slot for a required future Pokémon.

General doctrines:

- Bench a survival body when losing the Active would otherwise end the game.
- Maintain at least one viable follow-up attacker.
- Do not fill the final slot with a low-value Pokémon while a critical target
  remains unplayed.
- Avoid unnecessary multi-Prize liabilities.
- Preserve redundant evolution bases when the only developed one is exposed.

### Evolution planning

Evaluate whether evolution:

- unlocks an attack or ability;
- crosses an important survival threshold;
- is likely to occur before the Pokémon is gusted or knocked out;
- consumes a Rare Candy or evolution piece needed by a more urgent line;
- removes a useful Basic attack, ability, pivot, or Prize profile;
- leaves enough pieces for subsequent attackers.

“Always evolve” is a fallback. “Evolve when it advances a concrete obligation”
is the stronger rule.

### Retreat, switching, and promotion

Retreat or switch when:

- the Active cannot produce meaningful value;
- it is trapped by immunity, status, or an unfavorable lock;
- another Pokémon takes an important knockout;
- saving the Active preserves future attacking capacity;
- a pivot improves the rest of the turn.

Avoid retreating when:

- the Active can take a decisive Prize first;
- retreat spends the only Energy needed by the next plan;
- the replacement is immediately lost;
- remaining Active improves the Prize exchange;
- the move delays loss without improving any route.

Promotion after a knockout should consider attack readiness, retreat freedom,
Prize liability, survivability, and how much information it reveals.

## Tier 3: Trainer and effect-class planners

### Draw and information sequencing

General principle:

> Take safe information-producing actions before irreversible decisions.

Examples:

- Use generic draw before a specific tutor when it preserves both options.
- Delay discard choices until after free draw effects.
- Use abilities before consuming the once-per-turn Supporter when appropriate.
- Resolve random information before committing to a narrow search target.
- Stop drawing once lethal is guaranteed.
- Reduce draw value sharply near deck-out.

Thin before random draw only when:

- the desired hit is known;
- removed cards are not needed;
- thinning materially improves the probability;
- the thinning action does not consume a more valuable resource.

### Tutor target selection

Rank targets by the obligations they satisfy:

1. creates immediate lethal;
2. prevents immediate loss;
3. completes the current attacker;
4. establishes the next attacker;
5. supplies missing evolution or Energy;
6. restores board redundancy;
7. adds a valuable engine;
8. provides general future value.

A modest card that completes an immediate plan can be better than a powerful
card that cannot be used in time.

### Discard-cost selection

Estimate each card's context-sensitive shadow cost:

```text
discard cost =
    scarcity
  + future obligation
  + irreplaceability
  + timing importance
  + combo dependency
  - redundancy
  - recoverability
  - discard synergy
  - probability the card becomes useful in time
```

Protect:

- the only next-attacker component;
- the only attack-enabling Energy;
- the only recovery route;
- a required evolution chain;
- a Supporter required by the Prize route;
- a unique matchup answer.

Prefer discarding:

- surplus duplicates;
- dead search targets;
- genuinely excess Energy;
- cheaply recoverable resources;
- cards whose timing window has passed;
- matchup tech with no plausible use.

Effects such as Ultra Ball must jointly evaluate:

```text
play or hold + search target + discard payment
```

These choices should not be scored independently.

### Gust effects

Classify each possible gust by strategic mode:

- win immediately;
- take a higher-value Prize;
- complete the Prize map;
- remove the next attacker;
- remove an important engine;
- deny invested Energy or Tools;
- bypass a wall or immunity;
- stall a high-retreat target;
- preserve the gust effect for a future forced win.

Subtract:

- the once-per-turn Supporter opportunity cost;
- foregone draw or search;
- retaliation risk;
- damage to an existing lock;
- loss of a better future Prize route.

Boss's Orders is a benchmark for the general gust planner, not a standalone
card rule.

### Recovery

Recover cards because they restore a concrete plan:

- rebuild the next attacker;
- restore the only usable attacker;
- complete the winning Prize route;
- recover necessary Energy;
- restore a critical evolution chain;
- avoid resource exhaustion.

Avoid recovery when the cards cannot be used before the game ends, adequate
redundancy already exists, the Supporter slot has a more urgent use, or the
action creates deck-out risk.

### Tools and Stadiums

Tool value should include:

- survival, damage, attack, or retreat thresholds crossed;
- expected useful turns on the holder;
- Tool-slot opportunity cost;
- removal risk;
- whether another Pokémon benefits more.

Stadium value should include:

- immediate benefit to us;
- denial of opponent value;
- effect of replacing the current Stadium;
- expected future turns of value;
- value of preserving it to counter a later Stadium.

### Hand disruption and control

Disruption becomes more attractive when:

- the opponent has accumulated a large hand;
- the opponent just searched for known pieces;
- the opponent is one component from a powerful turn;
- the opponent's board cannot yet sustain itself;
- disruption delays their next attack;
- our own Supporter slot is not required for setup or lethal.

It becomes less attractive when the opponent's hand is already weak, board
engines refill automatically, taking a Prize is stronger, or disruption breaks
our only attack route.

## Keep these soft

The following signals are valuable, but normally should not become hard rules:

- the exact value of a hand card several turns ahead;
- whether to consume the last gust effect now;
- search-with-discard payment combinations;
- disruption versus board development;
- which of several viable future attackers to build;
- whether to expose a Prize liability;
- assumptions about hidden cards;
- matchup and archetype predictions;
- long control or resource-denial lines.

Use them as policy features, search priors, action-ordering signals, or leaf
evaluation components.

## Implemented dependency order and remaining quality work

Every item below now has a first-pass implementation. The order records the
dependency path that produced the current baseline; it is no longer a pending
checklist. Scenario coverage, exact live tactical proof, candidate recall,
calibration, and held-out match evidence remain quality targets.

1. Card and effect semantic ontology.
2. Exact controlled-deck profile, controlled-deck belief, and bounded
   deadline probability.
3. Typed transition templates/programs bound to current legal options.
4. Observer-scoped ledgers, relative turn points, and future obligations.
5. Current/next-attacker, survival, Prize-route, and tactical oracles.
6. Joint plan graphs with complete alternative routes, shared allocation,
   compatibility certificates, and opportunity costs.
7. Attack, Energy, bench, evolution, movement, information, tutor, discard,
   gust, recovery, Tool, Stadium, disruption, primitive-prompt,
   damage-allocation, and joint planners.
8. Opponent exact-list scenarios, threat envelopes, and conservative control
   projection without hidden-zone materialization.
9. Masked plan-portfolio comparison and proof-gated risk posture.
10. Dependent-prompt resolution intent plus revisable whole-turn agendas.
11. Bounded deterministic CABT tactical probes for high-pressure attacks.
12. Authenticated v2 decision traces and a frozen heuristic-only grind
    manifest.

## Shared evaluation model

A general state evaluation can begin with:

```text
terminal outcome
+ Prize-route progress
+ current attack readiness
+ next-attacker readiness
+ board survival
+ resource sufficiency
+ mobility
+ opponent threat denial
- Prize liability
- stranded investment
- resource exhaustion
- deck-out risk
```

This is a conceptual decomposition, not a fixed linear formula. Interaction
terms, state-dependent weights, search, and learned value models will still
matter.

The production contract therefore exposes three different evaluation shapes:

- prompt-local `HeuristicAssessment` uses transparent planner components as a
  fallback inside its tactical class; and
- prompt-local `PlanPortfolioVector` compares compatible-authority strategic
  progress before scalar within-class value; and
- an executed successor may expose a `LineOutcome` with exact categorical
  result, deterministic milestones, and a floor/likely/ceiling
  `WithinClassEvaluation`.

Do not copy the leaf feature sum into an outer outcome class. Do not use an
exact observation of a heuristic quantity to promote it automatically into a
hard milestone. The comparator—not the raw score—owns the policy hierarchy.

For every action, ask:

> What concrete plan does this action complete, preserve, accelerate, or
> destroy?

The same concepts should serve all three parts of the final system:

- **Heuristics** handle clear tactical decisions and provide safe fallbacks.
- **Search** uses them for ordering, pruning, gating, and leaf evaluation.
- **RL** uses them as features, auxiliary labels, teacher signals, and
  diagnostics.

## Division of labor across layers

Each layer answers a different question and is held to a different quality
bar. A pruner is not a weaker decision-maker; it has a different job.

| Layer | Job | Quality bar |
| --- | --- | --- |
| Heuristics / priors | Generate and order candidates per decision class | High **recall**: never lose the true best action |
| Search | Compare the few surviving lines deeply | **Precision**: pick the winner among candidates |
| Leaf evaluator / value model | Judge end-of-turn boards search reaches | **Calibration** by phase and matchup |
| RL / learning | Improve the priors and the leaf evaluator from data | Held-out, seat-balanced win rate |

Consequences for pruning, so quality is not silently lost:

- **Prune by role diversity, not top-k on one scalar.** For a hard choice such
  as promotion after a knockout, keep the champion of each role — best
  attacker-ready, best wall, best cheap pivot, plus any lethal line — rather
  than the top two by a single readiness score. The true optimum is almost
  always the best member of some role; it is almost never the second-best
  member of one.
- **Soft-prune: order, do not drop.** Expand role champions first and widen to
  later candidates when budget remains. Hard-drop only what is provably
  dominated (identical Energy cards, transposed boards, candidates worse on
  every axis).
- **Measure prune recall offline.** Small decisions can be searched
  exhaustively with no time limit; record how often the optimal action fell
  outside the kept set, per decision class. Recall near 1.0 justifies pruning
  harder; low recall identifies which feature the candidate generator is
  missing. Prune width is a measured setting, not a guess.

Deep multi-turn interactions — for example "promote the wall so my attackers
can get ready" — are not resolved by the candidate generator. It is
resolved by search reaching the board two turns later and the leaf evaluator
scoring it. The heuristic layer only has to make sure the wall was in the
candidate set.
