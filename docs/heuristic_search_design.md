# Heuristic and Search Design

## Status and purpose

This document is the implementation design and contract record for the shared
strategic layer above `ParsedObservation` and below optional learned advisors.

The intended agent is:

- **mechanic-general**: planners reason about tutor, gust, recovery, Energy,
  evolution, Prize routes, and similar reusable concepts rather than card
  names;
- **deck-conditioned**: the exact controlled deck changes which plans and
  resources exist, but does not select a different handwritten policy;
- **search-augmented**: CABT's native forward model resolves rules and compares
  lines that a static heuristic cannot settle reliably;
- **learning-ready**: the same features, candidates, plans, and traces can later
  train shared policy-prior and value models;
- **safe by construction**: representation faults, search faults, timeouts, or
  uncertain semantics fall back to a validated deterministic policy.

Phases 1–7 now have an initial implementation under `heuristics/`, `search/`,
`learning/`, `policies/strategic.py`, and `policies/strategic_search.py`.
Phase 7 includes frozen datasets, shared reference models, artifact
compatibility, held-out splits/metrics/gates, and self-play contracts. No
learned artifact is promoted yet: the empirical,
seat-balanced held-out improvement criterion remains deliberately unmet until
real evaluation evidence passes the gate.

The search implementation and direct test surface remain intact, but the
registered `StrategicSearchPolicy` currently sets `search_enabled = False`.
Production-style arena/grind matches therefore use the heuristic path while
the baseline is calibrated; a policy label of `strategic_search` is not current
evidence that native search executed.

The post-`f02b001` hardening work is fully cataloged in
[changes_since_origin_labs_f02b001.md](changes_since_origin_labs_f02b001.md).
The live design now treats evidence authority as a first-class dimension:
observer perspective, transition reachability, categorical versus soft value,
native chance control, opponent-dependency class, and posterior-mass semantics
must agree before search may change the heuristic baseline.

The current heuristic-first extension adds exact controlled-deck belief and
deadline probabilities, actor-relative multi-turn goals, structural opponent
scenarios and control envelopes, typed transition programs, masked plan
portfolios, a revisable whole-turn agenda, narrow CABT tactical probes, and
self-authenticating v2 heuristic decision traces. The complete validation and
evaluation ladder is now centralized in
[testing_framework.md](testing_framework.md).

## Decisions made here

1. There is one shared agent, not one policy implementation per deck.
2. "General" means deck-conditioned, not deck-blind.
3. The exact deck list is compiled into an immutable `DeckProfile`.
4. Runtime reasoning derives plans and resource obligations from the profile
   plus the observation; a profile does not contain a fixed deck script.
5. Hard facts, soft preferences, and uncertainty use different fields. Large
   scalar bonuses do not pretend that one is another.
6. A candidate is a complete legal selection tuple for one CABT prompt. It may
   contain several option positions.
7. A search macro is a contingent continuation policy over CABT prompts, not a
   pre-recorded list of choices.
8. Search horizons use semantic boundaries such as completed effect, completed
   turn, or opponent reply, not raw prompt count.
9. The first search algorithm is bounded, policy-guided, and
   determinization-based. Generic deep MCTS is not the starting point.
10. Search compares root candidates on the same sampled hidden worlds and uses
    paired differences when deciding whether to override the heuristic
    baseline.
11. Effect IR supplies roles, features, and confidence. It never executes a
    state transition.
12. CABT remains the only authority for legality and state transitions.
13. Learned models will condition on deck content and mechanic semantics. A
    deck ID may be diagnostic metadata but must not be the only conditioning
    input.
14. Hard tactical invariants and the legal fallback remain outside learning.
15. A resource count does not prove a transition; exact source, target, CABT
    option, action window, quantity, and deadline belong to requirement
    reachability.
16. The opponent-list catalog is not closed-world. A fixed out-of-catalog
    component remains explicit, and rejected catalog mass is never donated to
    it.
17. Sample weight, represented mass, completed mass, validated mass,
    paired-validated mass, and agreement mass have different meanings.
18. A non-root actor observation is not a root leaf. Nonterminal evaluation
    requires root-safe projection; terminal results are decoded directly.
19. Native chance evidence and analytic candidate-chance diagnostics are
    separate. The latter do not reorder, aggregate, or authorize overrides.
20. Override authority is typed as visible tactical proof, paired categorical,
    paired deterministic milestone, or paired utility evidence.
21. A whole-turn agenda is distinct from dependent-prompt intent and must
    rebind or invalidate against each new public observation.
22. Plan portfolios compare only axes with compatible authority; missing axes
    and unlike evidence never become comparable zeroes.
23. A printed attack can nominate a tactical probe, but only an executed CABT
    successor with successful cleanup may add a categorical line outcome.
24. Controlled-deck probability is exact only when its bounded outcome space
    is fully enumerated; otherwise the contract returns explicit bounds.
25. Heuristic decisions are exported through authenticated immutable traces,
    not by serializing mutable policy objects.

## Fallback terminology

The design uses two different fallbacks:

- **heuristic baseline**: the best valid candidate selected by the new shared
  heuristic layer. Search must justify overriding this choice.
- **emergency legal fallback**: the existing deterministic selection returned
  by `legal_fallback()` when strategic construction, scoring, or search cannot
  produce a trustworthy decision.

A search timeout or native fault returns the already validated heuristic
baseline when one exists. It reaches the emergency legal fallback only if the
heuristic layer itself failed or its output no longer validates.

## System boundary

```mermaid
flowchart LR
    subgraph Existing["Existing trusted substrate"]
        Cards["Card definitions + Effect IR"]
        Obs["ParsedObservation"]
        CABT["CABT native forward model"]
    end

    subgraph Static["Once per controlled deck"]
        Ontology["Mechanic-role ontology"]
        Profile["DeckProfile"]
    end

    subgraph Runtime["Every real decision"]
        Knowledge["PublicKnowledgeState"]
        Strategic["StrategicState"]
        Plans["Plans + obligations"]
        Candidates["Legal candidate selections"]
        Heuristics["Heuristic assessments"]
        Search["Bounded search"]
        Decision["Decision"]
    end

    subgraph Optional["Optional shared learning"]
        Prior["Policy prior"]
        Value["Leaf value model"]
    end

    Cards --> Ontology
    Cards --> Profile
    Ontology --> Profile
    Obs --> Knowledge
    Obs --> Strategic
    Knowledge --> Strategic
    Profile --> Strategic
    Strategic --> Plans
    Obs --> Candidates
    Plans --> Heuristics
    Candidates --> Heuristics
    Heuristics --> Search
    Search <--> CABT
    Search --> Decision
    Heuristics --> Decision
    Prior -.-> Candidates
    Prior -.-> Search
    Value -.-> Search
```

### Existing layer responsibilities

The representation continues to own:

- lossless wire decoding;
- immutable card definitions;
- static/runtime identity links;
- descriptive Effect IR and its confidence;
- visible/redacted event evidence;
- explicit issues and unknown values.

### New layer responsibilities

The strategic layer owns:

- mechanic roles derived from definitions and Effect IR;
- exact-deck capability and resource profiling;
- public knowledge accumulated across observations;
- plan hypotheses and future-resource obligations;
- option/subset candidate generation;
- heuristic feature extraction and scoring;
- belief sampling;
- native search lifecycle;
- leaf evaluation, aggregation, and traces.

### Explicit non-responsibilities

The strategic layer does not:

- decide that an unoffered action is legal;
- mutate `GameSnapshot` to predict a successor;
- execute Effect IR;
- guess an exact hidden identity and label it observed;
- repair an invalid policy selection;
- hard-code a named deck's preferred sequence;
- treat search output as trustworthy when its world, node, or parse failed.

## Package boundaries

The implemented package layout is:

```text
src/pokemon_tcg_ai/
├── heuristics/
│   ├── contracts.py          mechanic evidence and exact-deck profile schema
│   ├── roles.py              mechanic-role ontology and extraction
│   ├── role_manifest.py      checked corpus role counts and fingerprint
│   ├── deck_profile.py       exact-deck static analysis
│   ├── deck_probability.py   controlled-deck reconciliation + deadlines
│   ├── knowledge.py          persistent public evidence and resource ledger
│   ├── redaction.py          opponent view + root-safe successor projection
│   ├── facts.py              belief-independent observation facts
│   ├── damage.py             effective-damage intervals from exact Effect IR
│   ├── strategic_state.py    per-observation derived strategic view
│   ├── plans.py              plans + deadline/transition reachability
│   ├── plan_graphs.py        alternative routes + shared resource allocation
│   ├── transitions.py        typed semantic templates/programs and bindings
│   ├── opponent.py           exact-list scenarios, threats, control horizon
│   ├── oracles.py            proven tactical facts and explicit unknowns
│   ├── candidates.py         legal tuple generation and role diversity
│   ├── evaluator.py          hierarchical policy + leaf/milestone evaluation
│   ├── intent.py             dependent-prompt semantic continuity
│   ├── agenda.py             revisable whole-turn plan/reservation continuity
│   ├── probes.py             bounded deterministic CABT tactical probes
│   ├── trace.py              authenticated v2 heuristic decision records
│   ├── baseline.py           complete reusable heuristic composition
│   └── planners/
│       ├── base.py           planner protocol and annotation composition
│       ├── allocation.py     damage-counter allocation (knockout first)
│       ├── turn.py           END-of-turn planner
│       ├── attack.py
│       ├── energy.py
│       ├── bench.py
│       ├── evolution.py
│       ├── movement.py
│       ├── information.py    draw/information sequencing
│       ├── primitive.py      numeric/yes-no/setup-tempo prompt values
│       ├── tutor.py
│       ├── discard.py
│       ├── gust.py
│       ├── recovery.py
│       ├── tool.py
│       ├── stadium.py
│       └── disruption.py
├── search/
│   ├── native.py             typed CABT search adapter and arena lifecycle
│   ├── belief.py             hidden-zone constraints and joint allocation
│   ├── deck_profiles.py      lightweight opponent hierarchy/capabilities
│   ├── posterior.py          hierarchical exact-list/open-world conditioning
│   ├── worlds.py             contextual strata + exact SearchBegin worlds
│   ├── boundaries.py         effect/turn/reply stopping conditions
│   ├── rollout.py            contingent continuation policies
│   ├── chance.py             exact scoped chance primitives/certificates
│   ├── engine.py             routed, projection-safe search orchestration
│   ├── aggregate.py          paired typed evidence and override policy
│   ├── trace.py              authenticated v10 search evidence
│   └── pipeline.py           knowledge→belief→baseline→chance/worlds→search
├── learning/
│   ├── contracts.py          examples, sparse features, and model schemas
│   ├── dataset.py            frozen grouped datasets and manifests
│   ├── trace_dataset.py      search-trace distillation bridge
│   ├── prior.py              shared candidate-prior training/inference
│   ├── value.py              shared leaf value and calibration
│   ├── artifacts.py          content-addressed compatibility boundary
│   ├── splits.py             held-out deck/card/mechanic partitions
│   ├── metrics.py            paired seat-balanced evaluation
│   ├── gates.py              strict promotion evidence
│   ├── advisors.py           prior/value advisor adapters over frozen models
│   ├── encoding.py           shared structural feature encoding
│   └── self_play.py          diverse resumable self-play manifests/results
└── policies/
    ├── strategic.py          deterministic heuristic runtime adapter
    ├── strategic_search.py   belief/search adapter with heuristic fallback
    ├── profile_synthesis.py  static per-deck reviewed-policy artifacts
    └── profiled.py           runtime artifact lookup by deck fingerprint
```

`heuristics` may import canonical representation modules. `search` may import
both representation and heuristics. `learning` may consume their frozen
contracts and traces.
Representation modules must not import any of these packages.

The existing `policies.base.ActionView` is useful evidence for the consumer
shape, but the shared layer should not depend permanently on a retained-policy
package. A neutral action/candidate view belongs in `heuristics.contracts`.
Retained policies can later adapt to it without forcing a migration in the
first implementation.

## Identity and perspective rules

Strategic code must retain the identity distinctions already established by
the representation:

- `card_id` identifies a printed definition;
- `serial` plus player identity distinguishes a physical runtime copy;
- `(zone, position)` is a current location, not a stable physical identity;
- `attack_id` identifies an exact attack;
- Effect IR and component references identify static mechanics;
- `choice_index` identifies only a position in one specific prompt;
- native `search_id` identifies only a live state in one native search arena;
- a sampled `world_id` identifies one determinization, not an observable fact.

All values and evaluations carry a perspective. The real root perspective is
the controlled seat. A simulated opponent policy evaluates from the simulated
opponent's perspective, but the final leaf value is converted back to the root
perspective.

Knowledge accumulators are also observer-scoped. Search keeps one
`PublicKnowledgeState` per simulated observer: the root accumulator is updated
only from root-view observations, and an opponent accumulator is created and
updated only from that opponent's views. These accumulators are never merged.
This prevents an identified card visible in a simulated opponent hand from
becoming evidence available to a later root continuation (and prevents the
inverse leak of the real root's private hand).

CABT's native `SearchBegin` names its hidden-zone arguments `my` and `enemy`,
but those names are relative to `selectPlayer` at that search root. The wrapper
must map fixed player seats to this native orientation explicitly. It must
never assume that native `my` means policy seat 0, the match's original root
seat, or the current turn player.

## Static mechanic-role ontology

### Why a role layer is required

Effect IR describes what an effect does. Strategic planners need a smaller,
stable vocabulary describing why the effect may matter. For example,
`MOVE_CARDS` can mean tutor, recovery, discard cost, gust, return-to-hand
denial, or deck recycling depending on source, destination, chooser, target,
and activation.

The role layer is therefore a derived, versioned interpretation of Effect IR.
It is not additional card text parsing and it is not executable.

### Implemented roles

The checked `mechanic-role.v3` ontology covers:

```text
attack_damage
spread_damage
damage_counter_placement
attack_scaling
direct_knockout
draw
tutor
look_or_reorder
discard_cost
discard_effect
energy_acceleration
energy_recovery
pokemon_recovery
general_recovery
gust
switch_self
retreat_support
heal
status
status_recovery
evolution_support
devolution
bench_development
hand_disruption
deck_disruption
tool_support
stadium_support
damage_modification
damage_prevention
attack_lock
ability_lock
movement_lock
resource_denial
prize_modification
alternate_win
unknown_effect
```

This list grows only when a mechanic-level planner or feature needs a new
distinction. It must not grow merely to give every named card a unique tag.

Broad roles carry typed parameters when their strategic target matters. In
particular, `resource_denial` identifies the denied resource as Energy, Tool,
hand, deck, Bench capacity, or an action window. It must not become a
catch-all tag whose meaning each planner interprets differently.

### Role evidence

Each role assertion records:

```text
MechanicRoleEvidence
  role
  source_component
  effect_ids[]
  semantic_status          exact / partial / opaque / schema_error
  confidence               [0, 1]
  polarity                 beneficial / opponent pressure / self cost / ...
  parameters               quantities, zones, targets, timing when provable
  unresolved_parameters[]
  ontology_version
```

Rules:

- Exact IR can create high-confidence roles.
- Partial IR can create only the roles supported by the understood fragment.
- Opaque effects receive `unknown_effect`; their legal options are not
  hard-pruned merely because no known role was extracted.
- A role assertion never claims that its effect is currently legal or that its
  printed outcome will occur in a proposed future state.
- Role extraction is deterministic and corpus-audited.
- The checked role manifest records per-role counts and a per-component role
  fingerprint; extraction changes require an ontology-version bump and a
  deliberate manifest update.

### Confidence convention

Confidence values are diagnostic support levels, not calibrated probabilities.
They are never multiplied as if the inputs were statistically independent and
never silently renormalized.

The initial combination policy is:

- a conjunctive claim is no more confident than its least-supported required
  input;
- one of several independently sufficient alternatives may use the
  highest-confidence supported alternative;
- weighted world aggregation reports sample, represented, completed,
  validated, and paired mass plus sampling uncertainty separately from
  semantic confidence;
- a hard proof requires every required premise to be exact and carries its
  premises explicitly;
- missing inputs remain masked and lower downstream confidence.

Every downstream object retains the component confidences used to produce its
summary. The combination policy is versioned so a later calibrated model
cannot silently change the meaning of existing traces.

## `DeckProfile`

### Purpose

`DeckProfile` is the bridge between a general agent and a particular deck. It
compiles the exact 60-card multiset into strategic capabilities and possible
resource relationships. It is immutable and reusable for every match with
that list.

It answers:

- What attacks and evolution lines could this deck construct?
- Which Energy types and acceleration methods can satisfy those attacks?
- Which cards can provide tutor, recovery, switching, gust, draw, or control?
- How many printed copies of each resource exist?
- Which effects are incompletely understood?

It does not answer:

- Which attacker is always primary?
- Which fixed opening sequence should be followed?
- Which plan is best in the current matchup?
- Which cards are in hidden zones now?

Those are runtime questions.

### Contract

The initial conceptual schema is:

```text
DeckProfile
  deck_fingerprint
  definition_fingerprint
  ontology_version
  card_counts                     card_id -> printed count
  cards[]                         referenced definitions
  evolution_graph
  attack_blueprints[]
  capability_sources[]            role -> source components/cards
  action_templates[]              versioned strategic-transition semantics
  energy_supply
  search_access
  recovery_access
  prize_liabilities
  unknown_capabilities[]
  diagnostics[]
```

#### `AttackBlueprint`

```text
AttackBlueprint
  source_card_id
  attack_id
  evolution_path_options[]
  printed_energy_cost
  printed_damage
  mechanic_roles[]
  setup_requirements[]
  self_costs[]
  prize_worth_when_exposed
  semantic_confidence
  has_unknown_semantics
```

An attack blueprint describes a possible construction target, not a runtime
claim that the attack is ready or produces exact damage.

#### `CapabilitySource`

```text
CapabilitySource
  role
  source_component
  card_id
  printed_copies
  activation_windows[]
  usage_scopes[]
  inferred_costs[]
  target_constraints[]
  role_confidence
```

#### `EvolutionGraph`

The graph contains definition-level evolution edges and all compatible paths
present in the deck. Alternate prints of the same evolution name remain
distinct card definitions while sharing compatible path edges.

It must diagnose:

- an evolution with no compatible lower stage in the list;
- a Basic with no included higher stage;
- ambiguous name-based evolution edges;
- Effect-IR evolution shortcuts such as evolution search or direct evolution;
- unknown or partial evolution effects.

These are facts and capabilities, not judgments that a line is bad.

### Fingerprinting and caching

The profile cache key is:

```text
sorted(card_id, count)
+ full definition-content fingerprint
+ mechanic ontology version
+ DeckProfile schema version
```

Deck order is deliberately absent because the submitted deck is a multiset.
The profile must be rebuilt when card semantics or role extraction changes.

### Generalization rule

No planner may dispatch on a deck fingerprint, archetype label, or named deck.
An archetype prediction may be an explanatory feature or opponent-belief
component, but behavior must be expressible through profile capabilities,
runtime state, and learned shared parameters.

### Lightweight opponent catalog profiles

The opponent library uses a second, cheaper static shape in
`search/deck_profiles.py`. `DeckVariantProfile` does not replace the rich
runtime `DeckProfile`; it makes a large list catalog cheap enough to organize
before a concrete world needs full compilation.

It records family/archetype IDs, strategic-core and backup attackers,
committed evolution lines, support packages, Energy supply, Prize structure,
setup floor, damage band, and bounded capability strengths. Families follow a
supported attack plan rather than every one-copy tech. Archetypes are more
specific, while package IDs preserve decision-relevant response engines.

Catalog Energy acceleration uses a stricter semantic filter than the general
runtime role ontology. Ordinary Energy supply, attack-cost reduction,
ambiguous attachment movement, and opponent-owned movement do not become an
acceleration package. Catalog profiles make structural grouping claims only;
they never claim a capability is currently legal or reachable.

## Persistent public knowledge and beliefs

### Separate three kinds of state

The agent must not collapse:

1. **Observed runtime state** from the current `ParsedObservation`.
2. **Public knowledge** accumulated from visible and redacted events.
3. **Belief** over hidden worlds consistent with that evidence.

```text
observed: opponent has 5 cards in hand
known:    one searched card was revealed as card X and has not left the hand
belief:   probability distribution over the identities of the other 4 cards
```

### `PublicKnowledgeState`

This is persistent per match and observer and updated only from observations
that observer legitimately receives. The historical type name is retained
even though the current object also caches identities visible only to its
observer; it must therefore never be shared across player perspectives.

```text
PublicKnowledgeState
  match_identity
  processed_observation_fingerprints[]
  processed_event_fingerprints[]
  known_card_locations[]
  visible_copy_counts
  known_search_results[]
  shuffle_epochs[2]
  redacted_zone_movements
  contradictions[]
  unsupported_evidence[]
  update_fingerprint
  version
```

Important behaviors:

- Search maintains distinct root and opponent instances and never merges them.
- A shuffle destroys order knowledge but not multiset knowledge.
- Returning a known card to a hidden zone changes its location distribution; it
  does not make the card cease to exist.
- A revealed search can create correlations between hand slots and deck
  contents. Do not reduce every hidden slot to an independent marginal.
- A redacted event adjusts counts without inventing identity.
- Contradictory evidence lowers belief confidence and disables aggressive
  pruning; it is never silently reconciled by fabricating a card.

`PublicKnowledgeState` contains evidence and constraints, not deck hypotheses
or posterior probabilities. The belief layer may reject a hypothesis when it
is logically inconsistent with these constraints; "currently unlikely"
remains a separate belief-layer judgment.

`redact_observation_for_opponent()` is the explicit adapter used when the only
available input is a root-observer view. It preserves public board evidence
and anonymous hidden-zone occupancy while removing the root prompt, derived
facts, links, raw payloads, looked-at identities, root hidden-zone identities,
and raw diagnostic values. Unparsed events are dropped and identity-bearing
hidden-destination events are downgraded. The adapter is conservative by
design: hiding ambiguous evidence weakens a simulated opponent, while passing
it through could create a perspective leak.

### `BeliefState`

The belief layer consumes public knowledge plus versioned priors:

```text
BeliefState
  evidence_fingerprint
  prior_version
  opponent_list_hypotheses[]
  rejected_hypotheses[]
  posterior_weights[]
  own_hidden_zone_constraints
  opponent_hidden_zone_constraints
  unsupported_evidence[]
  materialized_effective_hypothesis_count
  total_component_effective_sample_size
  hierarchy + capability profiles
  likelihood factors and terms
  unresolved_open_world_probability
  repair_assessments[]
  sampler_version
  diagnostics[]
```

The posterior is reproducible from the evidence fingerprint, priors, and belief
version. Heuristics receive only an immutable `BeliefSummary`; search owns
concrete particles and hidden allocations. The summary keeps materialized and
total-component ESS, entropy, exact-list/family/archetype concentration,
capability probability intervals, belief health, total open-world probability,
and unresolved open-world probability separate.

The prior reserves 10% for compatible out-of-catalog decks. Exact catalog
lists and that component are conditioned separately. Contradicted catalog
atoms receive zero likelihood and disappear during normalization; their mass
is not transferred to the open-world reserve. Common reveals use catalog
document frequency and are approximately neutral, while signature and setup
evidence is tempered and recorded as named likelihood terms.

### Own deck versus opponent deck

For the controlled player:

- the original list and visible zones determine the remaining hidden multiset;
- deck order and Prize allocation remain uncertain;
- an exposed search/look list is taken from the observation rather than
  reconstructed.

For the opponent:

- the prior is a distribution over complete validated catalog decklists plus
  a separately weighted open-world component;
- revealed cards update that distribution;
- each sampled list must allocate cards consistently to visible zones, hand,
  deck, and Prizes.

The open-world component may stay unresolved. Only after all exact catalog
lists are contradicted can it fund a bounded set of repaired 60-card witness
decks. Each repair records edit count, core/Energy/evolution damage,
materialization quality, and unresolved remainder. A witness cap never makes
omitted reserve mass disappear.

If no materialized hypothesis can safely explain the observations, the belief
records unsupported or unresolved evidence and native search that requires
those hidden arrays is reduced or skipped. A richer generative
deck-completion model is possible, but it must still emit validated lists and
disclose its mass semantics. Search must not invent an invalid or
strategically incoherent opponent list merely to satisfy the native API's
array lengths.

## Runtime `StrategicState`

### Purpose

`StrategicState` is a pure derived view for one decision. It combines:

- current `ParsedObservation`;
- exact controlled `DeckProfile`;
- optional sampled opponent profile, retained independently of which player is
  currently selecting;
- persistent public knowledge;
- resource ledger;
- both-player plans and obligations;
- conservative tactical oracles;
- feature confidence and diagnostics.

It is never written back into the canonical observation.

### Contract

```text
StrategicState
  observation
  root_player
  decision_player
  controlled_deck_profile
  actor_deck_profile
  opponent_deck_profile
  public_knowledge
  belief_summary
  resource_ledgers[2]
  attack_states[]
  prize_routes[2]
  survival_states[2]
  plans[]
  obligations[]
  oracles[]
  uncertainty[]
  fingerprint
```

The real agent knows its exact profile. In a determinized world, the simulated
opponent policy may use the opponent profile associated with that world,
because a real opponent knows its own list. The real root decision must still
aggregate before choosing and cannot condition its root action on which world
was sampled.

### Observer-scoped ledger slots

`resource_ledgers[i]` is player `i`'s own evidence perspective, not two copies
of the root view. The root slot is built over the full root observation plus
the root's exact `DeckProfile`. The opponent slot is built over an
opponent-perspective redaction of the same observation: root-private
hand/deck/Prize identities are hidden (anonymous occupancy counts survive),
identity-bearing hidden-zone events are downgraded to their redacted wire
forms, and the root's exact-deck residual is withheld by never supplying the
root profile to that build. The opponent's own profile, when known, remains
legitimate self-knowledge inside its slot. `StrategicState.resource_ledger`
routes by `decision_player`, so a simulated opponent actor consulting it can
never read a root-private identity at confidence 1.0; unknown is still never
converted to zero. Full actor-perspective reasoning continues to rebuild the
state from that actor's own observation (the search engine's continuation
path is unchanged).

## Resource ledger

### Resource identity

A resource may be:

- a specific `card_id`;
- any provider of a mechanic role;
- a compatible evolution component;
- an Energy unit or physical Energy card;
- a Bench slot;
- an attachment or retreat opportunity;
- the Supporter, manual Energy attachment, Stadium, retreat, or ability window
  for the turn;
- a Prize target or remaining attack opportunity;
- cards remaining before deck-out.

The ledger therefore cannot be only `card_id -> count`.

### Typed resource queries

`Requirement.resource_query` is a tagged union rather than an open string or
arbitrary predicate. The initial query forms are:

```text
CardSetQuery
  card_ids[]
  owner
  allowed_zones[]

MechanicRoleQuery
  role
  required_parameters
  owner
  allowed_zones[]

EvolutionPathQuery
  target_card_ids[]
  compatible_stage
  owner
  allowed_zones[]

EnergyResourceQuery
  energy_types[]
  quantity_basis          physical_cards / effective_units
  owner
  allowed_zones[]

ZoneCapacityQuery
  zone
  owner

ActionWindowQuery
  supporter / attachment / evolution / retreat / stadium / ability
  owner

BoardPresenceQuery
  owner
  allowed_zones[]        active / bench

PrizeTargetQuery
  target_constraints
  prizes_required
  owner
```

The query selects possible satisfiers; the requirement separately states
quantity, deadline, consumption, and alternatives. Every Energy query must
declare `quantity_basis`. Converting physical cards to effective units requires
explicit evidence from the relevant attachment definition or runtime state.
Board presence counts occupied slots even when identity is redacted. Prize
target counts use printed Prize worth and therefore remain uncertain in the
presence of live modifiers. An observed effective Energy unit with an unknown
type is retained once as a possible typed satisfier; it is never discarded or
multiplied across requested Energy types.

### Count representation

```text
ResourceCount
  visible_now
  known_hidden
  possible_hidden
  expected_hidden
  unavailable
  recoverable
  committed
  confidence
  evidence[]
```

Unknown is not zero. Expected counts are belief estimates and must not be used
as hard availability.

Turn-usage flags and legal action windows are also different facts. Supporter
and Stadium flags can prove a quota used/unused when CABT supplies them.
Attachment, evolution, and retreat are proven available only when the current
decisive CABT `MAIN` prompt offers the corresponding option. A known-unused
quota outside that prompt remains possible availability because the exact
target or legality may still be absent.

### Physical cards versus effective units

Energy planners preserve the representation distinction:

- physical Energy cards matter for attachment, discard, recovery, and removal;
- effective Energy units matter for satisfying attack and retreat costs.

A multi-unit Special Energy may be one physical resource and several effective
units. No ledger operation may substitute one count for the other.

## Plans and obligations

### Plan principle

A plan is an inspectable strategic hypothesis:

> achieve a goal by satisfying these requirements before these deadlines.

The plan builder does not execute handwritten transitions, but it now records
which transition would satisfy every requirement and whether that transition
is reachable from the current CABT option surface. Search remains the authority
for executing concrete lines.

### Initial plan kinds

```text
win_now
take_prizes
attack_this_turn
prepare_next_attacker
preserve_attacker
survive_opponent_reply
escape_lock
deny_opponent_attack
avoid_deck_out
resource_exhaustion
```

The implemented first-pass plan builder concentrates on:

- `win_now`;
- `attack_this_turn`;
- `prepare_next_attacker`;
- `survive_opponent_reply`;
- the shortest feasible Prize routes.

Control and resource-exhaustion plans remain representable but should not drive
hard decisions until their evaluator is tested.

### Semantic deadlines

```text
now
before_current_attack
by_end_of_current_turn
before_opponent_attack
by_start_of_our_next_turn
before_plan_terminal
```

Raw prompt depth is not a deadline.

### `Plan`

```text
Plan
  plan_id
  kind
  actor
  target_entities[]
  goal_predicate
  deadline
  requirements[]
  alternative_groups[]
  expected_prizes
  failure_consequence
  confidence
  evidence[]
  status
```

### `Requirement`

```text
Requirement
  requirement_id
  resource_query
  quantity
  location_or_state_constraint
  deadline
  alternatives[]
  reusable_or_consumed
  use                    present / acquire / attach / evolve / move-active
  target                 exact CardReference when the transition needs one
  reachability
  confidence
```

Requirements describe needed strategic facts such as:

- one compatible Basic must be in play;
- the evolution must be accessible by next turn;
- two Fire units must be attached before attacking;
- one Bench slot must remain open;
- the only gust provider must remain unspent for the final Prize target.

`RequirementReachability` keeps existence separate from a usable route:

```text
RequirementReachability
  status                 available_now / guaranteed_by_deadline /
                         probabilistic_by_deadline / possibly_exists /
                         exists_without_route / unreachable / unknown
  deadline
  required_quantity
  guaranteed_quantity
  possible_quantity
  routes[]               current / attach / tutor / recovery / evolve /
                         retreat / switch
  route_dependencies[]   provider identity + source zone + quantities
  probability            optional lower/upper bound
  confidence
  evidence[]
```

Only an exact current CABT option can prove a transition route. A profile
residual, printed role, hidden-zone count, or look prompt may support
`possibly_exists` or `unknown`, but cannot become guaranteed acquisition,
attachment, evolution, or movement. Alternative selection may prefer unknown
over a resource proven to have no route; goal-transition proof keeps unknown
incomparable rather than assigning it a categorical numeric rank.

### `Obligation`

An obligation is a requirement whose loss materially damages an active plan.

```text
Obligation
  obligation_id
  plan_id
  requirement_id
  status                 satisfied / missing / at_risk / impossible / unknown
  urgency
  completion_value
  failure_cost
  satisfying_resources[]
  competing_plans[]
  evidence[]
  confidence
```

Obligations are computed, not manually attached to named cards. A card's
discard shadow cost is partly the set of obligations for which it is the only
or cheapest remaining satisfier.

### Alternative plans

The strategic state retains several feasible plans instead of committing
immediately to one "main attacker." For example:

```text
Plan A: attack this turn with the Active
Plan B: retreat into a cheap attacker and preserve the Active
Plan C: promote a wall and prepare a two-turn attacker
```

Heuristics generate role-diverse candidates that preserve these alternatives.
Search decides which concrete line performs best.

### Executed goal certificates

`GoalCertificate` is a stronger, optional layer over a plan and its
obligations. It requires explicit CABT terminal, successor, or complete-line
authority and can bind consumed requirements to exact reserved physical
providers. A feasible plan or satisfied obligation cannot issue a certificate
by itself.

Certificates are scoped to one goal. They do not prove global
irreplaceability, and a sampled-world certificate is categorical only when it
declares complete represented mass. Production prompt-local baseline
construction intentionally does not create certificates; the APIs remain for
executed-line evaluation and tests.

## Candidate contract

### Candidate is a legal selection tuple

CABT prompts may require zero, one, or several choice positions. Therefore:

```text
CandidateSelection
  selected_indices[]       complete tuple for the current prompt
  prompt_fingerprint
  candidate_id
  role_tags[]
  subject_references[]
  target_references[]
  semantic_effect_ids[]
  generation_reasons[]
  generation_confidence
  unknown_semantics
```

`selected_indices` must pass
`SelectionPrompt.validate_selection()` before scoring or search.

Candidate IDs are stable trace identities built from the prompt fingerprint
and selection tuple. They do not survive into a different prompt.

The tuple's order is preserved. Some prompts represent an unordered subset;
others can use selection order semantically, such as effect ordering. A
prompt-specific generator may canonicalize permutations only when their
equivalence has been established. The generic generator must not sort a
selection and silently convert an ordered choice into a set.

### Candidate generation

The candidate generator operates in this order:

1. Enumerate all legal selections when the combinatorics are below a configured
   exhaustive threshold.
2. Otherwise use prompt-specific subset proposal functions.
3. Always include:
   - terminal-winning candidates;
   - forced-survival candidates;
   - the emergency legal fallback;
   - the best candidate from each recognized strategic role;
   - candidates with unknown semantics that are not provably dominated.
4. Order remaining candidates using heuristic priors.
5. Hard-drop only proven equivalence or dominance.
6. Record every dropped candidate and reason in offline exhaustive mode.

For a multi-select discard prompt, candidates are complete discard sets. It is
incorrect to score every discarded card independently and then blindly take
the lowest two because pairs can jointly destroy an evolution line or preserve
redundant copies.

### Role-diverse retention

Examples:

- promotion: attack-ready, survivor/wall, free pivot, low Prize liability;
- attachment: lethal-now, productive-now, next attacker, retreat payment;
- gust: immediate win, Prize route, threat removal, Energy denial, stall;
- tutor: lethal piece, current attacker, next attacker, recovery, engine;
- discard set: redundant cards, recoverable cards, expired tech, lowest
  obligation loss.

Candidate generation is judged by recall, not by how often its first candidate
is optimal.

## Heuristic assessment contract

### Do not encode logic as giant bonuses

Hard facts and soft scores are separate. `+1_000_000` is not a substitute for
"this line is a proven win," and `-1_000_000` is not a substitute for a
validated dominance proof.

### Assessment

```text
HeuristicAssessment
  candidate
  hard_classification       forced / forbidden / dominated / none / unknown
  total_score
  score_scale
  components[]
  confidence
  reason_codes[]
  role_tags[]
  obligations_completed[]
  obligations_preserved[]
  obligations_damaged[]
  plans_enabled[]
  plans_disabled[]
  diagnostics[]
  line_outcome              optional executed-line evidence
  line_outcome_availability evaluated / not_evaluated
```

`forbidden` here means strategically forbidden by a proven invariant, not
illegal. CABT already removed illegal choices.

### Score component

```text
ScoreComponent
  code
  value
  normalized_value
  weight
  contribution
  confidence
  evidence[]
  missing_inputs[]
```

Initial component families:

```text
terminal
immediate_prizes
prize_route_progress
current_attack_readiness
next_attack_readiness
survival
board_redundancy
resource_sufficiency
resource_flexibility
mobility
information_gain
opponent_threat_denial
prize_liability
stranded_investment
resource_exhaustion
deck_out_risk
action_window_cost
primitive_preference
```

Scores are comparable among candidates for the same prompt and evaluation
version. Until calibrated, they are not probabilities and must not be compared
across evaluator versions as if units were stable.

### Hierarchical policy order

A collection is not sorted by `total_score` alone. The current comparator
applies hard safety, exact line outcome, hard classification, deterministic
milestone nondominated fronts, risk-adjusted within-class value, confidence,
catastrophic risk, semantic line length, and stable identity in that order.
`PolicyDecisionLevel` records the first tier that decided a comparison.

`LineOutcome` supplies a narrow categorical class plus
`WithinClassEvaluation(floor, likely, ceiling, confidence,
catastrophic_risk)`. Exact terminal win/loss and proven avoidable immediate
loss form the narrow outer hierarchy. A draw, generic goal survival, board
strength, flexibility, and Prize tempo remain within class unless an executed
CABT proof supplies stronger authority.

`DeterministicMilestoneVector` records terminal and strategic diagnostics, but
only completed root attacks, certified Prize-clock lower bound, and exact
catastrophic failure participate in Pareto dominance. Nondominated fronts are
extracted deterministically because a partial Pareto relation cannot be safely
encoded by a pairwise scalar comparator.

`RiskPostureDecision` changes only within-class uncertainty. Automatic
Conservative/Pressing posture requires exact Prize clocks and categorical
route evidence; otherwise it remains Balanced. Confidence and catastrophic
risk stay separate.

### Confidence

Confidence falls when:

- required state values are missing;
- a definition link is ambiguous or unresolved;
- relevant Effect IR is partial or opaque;
- hidden-card assumptions dominate the result;
- a plan relies on a poorly supported opponent archetype;
- a leaf lies outside tested scenario coverage.

Missing inputs contribute an explicit mask and confidence reduction. They do
not silently become zero-valued favorable facts.

### Dominance

A candidate is hard-dominated only with a proof record. Safe initial cases:

- duplicate selections over definition-equivalent interchangeable copies whose
  physical identities have no future distinction;
- same observed successor under CABT with equal or strictly better retained
  resources;
- an action that immediately loses when another legal action provably wins;
- strictly redundant subset selections under a complete resource/identity
  proof.

If proof depends on hidden cards, incomplete Effect IR, or an unsearched future
interaction, it is not dominance. It is a soft preference.

## Tactical oracles

The oracle interface returns:

```text
OracleResult
  status             proven_true / proven_false / unknown
  fact
  evidence[]
  assumptions[]
  confidence
  diagnostics[]
```

The initial oracles are:

- terminal result;
- immediate legal winning line;
- immediate own no-board loss;
- self-deck-out caused by a concrete action;
- current attack cost readiness;
- printed Prize worth as uncertain evidence, with an exact Prize award only
  from an executed CABT successor or a complete installed-effect proof;
- exact resource-count invariants.

An "exact damage oracle" should use CABT probing/search when static semantics do
not completely establish modifiers. The project must not recreate an
independent damage/rules engine merely to label an oracle exact.

## Leaf evaluation

### Two outputs, not one

The evaluator returns both:

1. an inspectable feature vector; and
2. a scalar root-perspective utility used by the current search version.

```text
LeafEvaluation
  root_player
  boundary
  terminal_result
  feature_values[]
  feature_mask[]
  feature_confidence[]
  heuristic_utility
  learned_utility          optional
  selected_utility_source
  overall_confidence
  evaluator_version
  diagnostics[]
```

### Terminal utility

From the root player's perspective:

```text
win  = +1
draw =  0
loss = -1
```

Known terminal values always override nonterminal estimates.

### Nonterminal features

The initial transparent evaluator uses:

```text
Prize-route distance difference
current productive-attack readiness difference
next-attacker deadline/readiness difference
board survival and redundancy difference
resource-obligation coverage difference
mobility difference
opponent threat denial
Prize liability difference
stranded investment difference
resource exhaustion difference
deck-out risk difference
```

Printed attack-readiness features are capped at confidence `0.5`: printed
costs and observed energy do not prove that runtime modifiers, locks, or CABT
currently permit the attack.

Features should prefer thresholds and deadlines over raw material:

- remaining HP relative to relevant attacks, not HP alone;
- Energy relative to a feasible attack cost and deadline, not Energy count
  alone;
- hand capability and obligations, not hand size alone;
- feasible attacks to win, not Prize difference alone.

The initial scalar may be linear for transparency, but the contract assumes
interactions and phase-dependent weighting will eventually replace one fixed
global vector.

## Native search wrapper

### Required API

The wrapper provides typed operations equivalent to:

```text
begin(observation, determinized_world, manual_coin) -> NativeSearchNode
step(parent_node, selected_indices)                 -> NativeSearchNode
release(node)
close_arena()
```

The opaque `search_begin_input` is consumed only when constructing native
roots. Descendants advance through their returned native IDs; they do not
attempt to reconstruct a new root token from a search observation.

`NativeSearchNode` contains:

```text
search_id
parsed_observation
world_id
parent_trace_id
incoming_selection
arena_generation
released
```

### Lifecycle invariants

- A search arena is scoped to one real decision.
- Every successful `begin` or `step` ID is registered immediately.
- `step` uses the parent ID and stores the new child ID returned by CABT.
- The parent remains reusable until explicitly released.
- A released ID is never passed to CABT again.
- Wrapper cleanup releases registered live nodes and then clears the arena.
- Cleanup runs on success, timeout, parse failure, policy failure, and
  cancellation.
- Native IDs are never serialized as reusable cache keys.
- A search result never returns a live native node to the policy layer.
- One native API-data/search arena is used serially. Parallel world evaluation
  requires separate native API-data instances; threads must not concurrently
  mutate one arena.
- Time budgets are checked between native calls. A native call is not assumed
  to be safely preemptible.

The wrapper validates a selection against the node's current prompt before
calling CABT, but it does not replace CABT's own validation.

### Error model

Errors are typed at least as:

```text
invalid_arena
unknown_or_released_parent
terminal_parent
invalid_selection
world_shape_mismatch
native_error
native_exception
malformed_search_observation
definition_or_protocol_drift
timeout
```

A candidate/world failure is recorded and excluded or conservatively
penalized according to the configured failure policy. A systemic wrapper fault
aborts search and selects the validated heuristic baseline.

## Determinized worlds

### Contract

```text
DeterminizedWorld
  world_id
  sample_weight                 quadrature weight, not coverage
  represented_mass
  validation_mass
  atomic_hypothesis_mass
  own_deck_order[]
  own_prize_assignment[]
  opponent_deck_profile
  opponent_deck_fingerprint
  opponent_deck_order[]
  opponent_prize_assignment[]
  opponent_hand[]
  opponent_hidden_active[]
  evidence_fingerprint
  sampler_version
  evaluation_schedule_group
  capability_stratum
  archetype_id
  stratum_id + stratum_members[]
  selection_kind + selection_reason
  open_world_witness
  stress_tail
  representation_is_certified
  diagnostics[]
```

Every list length must exactly match the hidden zone size required by
`SearchBegin`. Every visible card and known-location constraint must be
satisfied. Lists that CABT does not request for a particular root, such as the
selecting player's deck while exposed deck candidates are already materialized,
are marked not applicable rather than populated speculatively.

`sample_weight` is an estimator weight. `represented_mass` is the posterior
region assigned to this representative. `validation_mass` is the portion
directly validated by the exact evaluated list. A shared archetype/capability
signature can justify representative quadrature, but not exact-list
validation.

### Sampling principles

- Sample without replacement from a complete candidate multiset.
- Reject worlds inconsistent with public evidence.
- Preserve known correlations when possible.
- Use weighted particles when opponent list hypotheses have unequal posterior
  probability.
- Compare every root candidate over the same accepted world batch.
- Group exact catalog atoms by exact-list identity, archetype, capability,
  structural response key, and decision context without merging open-world
  witnesses into exact-list strata.
- Reserve major archetypes, a materializable open-world witness, and a
  decision-relevant capability stress tail before weighted farthest-first
  diverse fill.
- Repeat a selected stratum for hidden allocation variance only when the
  current decision actually depends on a hidden zone.
- Keep unresolved open-world mass unrepresented instead of relabeling it as a
  sampled catalog world.
- Use a separate batch for evaluation experiments when tuning the sampler.
- Store only hashes or redacted summaries in traces intended for public use.

### Strategy fusion guard

For each world, continuation may react to observations that would actually be
available after the root action. The root selection is aggregated across
worlds before being chosen. The agent must never select:

```text
action A if sampled hidden hand contains X,
otherwise action B
```

because the real agent does not observe which sampled world is real.

## Search units and boundaries

### Three levels

1. **Native node**: one actionable CABT prompt.
2. **Resolution segment**: prompts required to complete the currently chosen
   effect or action.
3. **Strategic horizon**: completed own turn, completed opponent reply, or
   another configured semantic boundary.

Search statistics record all three. "Depth 8" without specifying which unit is
not a meaningful experiment description.

### Macro-actions are contingent

An Ultra Ball macro is not necessarily:

```text
play -> discard cards 2 and 5 -> take card 7
```

The tutor choices can change after information-producing substeps or between
determinizations. The macro is better represented as:

```text
force the root play
then resolve dependent prompts with the discard/tutor continuation policy
until the effect boundary is complete
```

This preserves legal prompt-by-prompt execution and allows later choices to
condition only on information actually revealed by CABT.

### Boundary detection

The boundary detector uses observation evidence:

- terminal result;
- turn player and turn number;
- turn-start events;
- prompt context and effect/context identities;
- transition from dependent resolution back to `MAIN`;
- attack/turn-end events;
- root and current action counts.

When evidence is insufficient, it returns `unknown` and the search uses a
conservative node/prompt cap rather than inventing completion.

### Supported first horizons

The engine supports several horizons behind one interface:

```text
complete_current_effect
complete_own_turn
complete_one_opponent_reply
complete_next_forced_tactical_response
```

The production default is `complete_current_effect`. `complete_own_turn` is
available only for a well-formed root turn and uses the root-safe projection
at a non-root handoff. A bounded opponent reply is evidence-gated by belief
health, capability concentration, completed/validated mass, open-world mass,
and decision impact; it is a policy rollout, not minimax proof.

## Continuation policies

A continuation policy resolves prompts after the forced root candidate.

Initial policies:

- `forced`: return the only legal selection;
- `tactical`: use hard oracles for lethal, survival, and terminal avoidance;
- `heuristic`: use the shared heuristic assessment;
- `opponent_mixture`: tactical best response plus a controlled mixture of
  plausible heuristic alternatives;
- `budget_fallback`: emergency legal fallback.

The root candidate is forced exactly once. Later prompts are re-evaluated from
their new observations. A continuation policy must not use the root world's
hidden data except through the actor-private deck profile and information the
simulated actor legitimately observes.

Hard-oracle forced lines are selected directly. Otherwise the top
actor-visible line represents both the tactical best response and best
heuristic line, so it receives the sum of those configured mixture masses;
the alternative mass is divided across the remaining retained lines.

Pure minimax and a single weak greedy opponent are both postponed. The former
can be unrealistically pessimistic in stochastic hidden-information play; the
latter rewards brittle lines.

### Continuity across real dependent prompts

When the selected root action is executed in the real match, CABT may return a
sequence of dependent prompts. Treating every prompt as an unrelated new
decision can waste the search budget and contradict the plan that justified
the root action.

The real policy therefore carries a short-lived `ResolutionIntent`:

```text
ResolutionIntent
  segment_id
  source_component
  root_trace_id
  chosen_plan_ids[]
  obligations_to_complete[]
  obligations_to_preserve[]
  role_targets[]
  contingent_recommendations[]
  expires_at_boundary
  confidence
```

The intent stores stable component, subject, target, plan, and obligation
references. It never stores a future prompt's raw `choice_index` as a reusable
identity.

When the root action is an attack, `role_targets` additionally carries a
semantic attack-resolution payload (`attack_intent:*` entries): the damage
still required against the visible defender, the per-discarded-card damage
for self-scaling formulas, and whether the continuation should minimize its
discard (`minimize_discard`, a knockout is reachable at the estimate ceiling)
or press maximum damage (`max_pressure`).  The discard planner consumes this
payload during `DISCARD_ENERGY*` continuations so the minimum sufficient set
beats both the empty set and wasteful over-discards; counts and principles
only, never option indices.

At each subsequent real prompt:

1. The boundary detector verifies that the prompt still belongs to the same
   resolution segment.
2. Stable references are resolved against the new legal options.
3. The prior search recommendation is replayable only if all sampled branches
   compatible with the actor-visible realized observation agreed on the same
   semantic selection and that selection still validates.
4. Otherwise, the intent seeds the new heuristic baseline through its plans,
   obligations, and target roles; it does not force an exact continuation.
5. Newly revealed information, disagreement among compatible worlds, low
   confidence, or a changed candidate set may trigger fresh bounded search.
6. The trace records `continuation_followed`, `continuation_replanned`, or
   `continuation_abandoned` and the evidence responsible.
7. The intent is cleared at its semantic boundary, on a conflicting source
   effect, or on any integrity fault.

This continuity cannot consult which hidden determinization happened to win
the root search. Recommendations are indexed only by observations and private
deck information legitimately available to the actor. This preserves the
strategy-fusion guard while avoiding blind re-search and incoherent
sub-decisions.

### Chance prompts

The default first search uses CABT's normal random stream with
`manual_coin=False`. `manual_coin=True` is rejected by `SearchEngineConfig`:
explicit native chance-node branching is not implemented, and accepting the
flag would turn every reached coin prompt into a silent all-world failure.

The current native search states share the search agent's RNG rather than
cloning an independent random stream into every branch. Consequently, using
the same determinized world does **not** guarantee common future randomness:
branch execution order and different numbers of random operations can change
which outcomes a candidate receives. World pairing controls hidden allocation,
not all chance noise.

Every rollout records typed chance status, observed random-event counts,
coverage, method, sample count, and uncertainty. Candidate order is
counterbalanced across worlds rather than always giving one candidate the
first portion of the shared stream. A draw/coin/shuffle without exhaustive
control is `uncontrolled`; missing proof is `unknown`. Neither may authorize
an override. Any future native change that supplies per-branch controllable
RNG state requires its own semantic and reproducibility audit.

Pure-Python analytic chance is a separate diagnostic path. The pipeline can
prove exact hypergeometric success for a fixed unconditional self-draw from an
exact exchangeable controlled-deck belief and one fully decomposed urgent
plan. Each certificate binds the candidate, state, belief, plan,
requirements, deadline, draw count, population, and exact method. Optional or
conditional effects, fixed deck positions, ambiguous plans, overlapping
consumed requirements, and reused attachment windows fail closed.

These candidate-local certificates can be compared only within an identical
question scope and tactical class. They currently do not reorder candidates,
change native leaf chance, enter aggregation, or authorize an override because
equivalent implicit action-cost/window footprints have not been proved.
Finite weighted enumeration exists as a pure exact primitive, not as a claim
that CABT runtime coin branching is complete.

## First search algorithm

For one real actionable prompt:

1. Validate representation health and compute the emergency legal fallback.
2. Build `StrategicState`.
3. Run candidate-independent tactical oracles. Terminal facts are hard;
   printed damage, readiness, and Prize worth remain explicitly uncertain
   evidence and cannot synthesize `WIN_NOW`.
4. Generate complete legal candidate selections.
5. Assess and role-order the candidates, producing the validated heuristic
   baseline.
6. Decide whether the position deserves search based on impact, uncertainty,
   branching, and remaining budget.
7. Build a decision-specific world-selection context, sample one shared batch
   of representative strata, and keep sample/represented/validated mass
   separate.
8. Build optional analytic candidate-chance diagnostics over only the retained
   and search-capped candidates.
9. Route to the deepest evidence-supported semantic horizon.
10. Evaluate world-major. For each world, evaluate every currently surviving
   root candidate, including the heuristic baseline, before advancing to the
   next world:
   - create a native root;
   - force the candidate;
   - run the immediate-successor oracle on the executed CABT child;
   - resolve the effect contingently;
   - continue to the configured strategic boundary;
   - decode terminal CABT results directly or project a non-root nonterminal
     boundary into a conservative root-safe evaluator view;
   - type chance, opponent dependency, categorical outcome, milestone, and
     mass evidence;
   - release all nodes as soon as they are no longer needed.
11. Aggregate paired candidate results over complete common-world rounds.
12. Override the heuristic baseline only when one typed evidence path passes
    override gate.
13. Return only the selected root tuple and a complete trace summary.
14. Close the native arena in all cases.

This is a root-batched bounded search. Beam widening or a deeper internal tree
can be added behind the same contracts after the first experiment identifies
where depth helps.

If time expires partway through a world, exclude that entire incomplete round
from override statistics for all candidates and retain its partial work only
as diagnostics. Candidate-specific faults in otherwise completed rounds are
handled by the paired intersections described below. Candidate execution order
is rotated or otherwise counterbalanced by world because CABT's current native
search shares an RNG stream across branches. When progressive widening
introduces a new candidate, evaluate it over prior retained worlds before
comparing it with incumbents, budget permitting.

## Aggregation and override

### Candidate statistics

```text
CandidateEstimate
  candidate_id
  intended_worlds
  completed_worlds
  failed_worlds
  sample_mass
  represented_mass
  completed_mass
  validated_mass
  paired_validated_mass
  agreement_mass
  paired_worlds
  paired_effective_sample_size
  weighted_mean
  weighted_variance
  lower_quantile
  worst_case
  terminal_win_rate
  terminal_loss_rate
  leaf_confidence
  paired_terminal_loss_rate
  paired_baseline_terminal_loss_rate
  paired_leaf_confidence
  paired_delta
  paired_root_outcomes + rank deltas
  paired_chance_status/methods/coverage/uncertainty
  paired_dependency + evidence class
  required/completed/paired/missing/losing strata
  paired deterministic milestones + certificate
  random_event_counts
  latency

PairedDeltaEstimate
  weighted_mean
  weighted_variance
  lower_quantile
  uncertainty_lower_bound
```

Search utility is an evaluator score, not automatically a calibrated win
probability. Fields named win/loss rate refer only to terminal search leaves
unless a learned value model has been calibrated explicitly.

### Paired override gate

For each world \(i\), compare candidate \(a\) with the heuristic baseline
\(b\):

\[
\Delta_i(a) = V_i(a) - V_i(b)
\]

The override decision uses the weighted paired deltas rather than comparing
two independently noisy means.

Paired statistics use only the intersection of worlds in which both the
candidate and heuristic baseline produced valid leaf evaluations. Failure
penalty constants are never inserted into \(\Delta_i\): doing so would invent
observations and corrupt the paired variance and quantiles. Candidate and
baseline failure rates remain separate gate inputs and diagnostics.
Terminal-loss and confidence gates use that same paired intersection: loss
rates compare identical common worlds, and each world's confidence is
`min(candidate, baseline)` before weighted aggregation. Candidate-only
successes therefore cannot dilute a risky or low-confidence paired
comparison.

For paired world weights \(w_i\), effective sample size is:

\[
\operatorname{ESS} =
\frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}
\]

The utility gate uses paired **validated** mass and paired ESS, not raw
completed-world count, quadrature sample weight, or represented region. A
large number of negligible-weight particles is not strong evidence, and an
archetype representative is not direct validation of a different exact list.

The initial gate requires:

- sufficient paired posterior weight and minimum paired ESS;
- no representation or systemic native fault;
- a positive paired improvement above a configured practical margin;
- a conservative uncertainty bound above the override threshold;
- no materially higher terminal-loss rate on the paired worlds;
- adequate paired candidate-and-baseline leaf confidence.

Those conditions describe the paired soft-utility path. The complete gate has
four typed override bases:

1. `visible_tactical_proof`: a root-visible deterministic terminal win may
   bypass opponent-list coverage because the action is certified independent
   of hidden opponent information;
2. `paired_categorical`: consistent categorical improvement across every
   required scheduled stratum;
3. `paired_milestone`: typed deterministic Pareto improvement with a resolved
   opponent-dependency class and no missing/losing required stratum; and
4. `paired_utility`: the validated-mass/ESS/margin/uncertainty/loss/confidence
   path above, restricted to exact-list-dependent soft evidence.

Every leaf separately records native chance status and opponent dependency.
Unknown or uncontrolled chance cannot drive an override. Profile-dependent
categorical or milestone evidence must cover the complete common stratum
schedule; it cannot cherry-pick favorable worlds. Open-world witnesses cannot
claim profile/exact-list authority. Analytic candidate-draw vectors are
post-chance diagnostics and never enter the deterministic-milestone path.

If the heuristic baseline fails to produce valid leaves above its required
coverage/ESS threshold, search is inconclusive and cannot override it. The real
root selection may still be perfectly valid; in that case keep the heuristic
baseline and record a baseline-evaluation failure. If the real heuristic
selection itself is invalid, use the emergency legal fallback.

If no candidate passes, keep the heuristic baseline. Search is an
evidence-requiring override, not an authority that must always change the
answer.

The uncertainty-bound method, confidence level, practical margin, failure
thresholds, posterior-coverage threshold, and ESS threshold form a versioned
`OverrideGateConfig`. The trace records the complete configuration; the design
does not imply that one statistical interval is correct for every evaluator.

## Search gating and budget

Search is most valuable when at least one applies:

- multiple candidates have similar heuristic scores;
- heuristic confidence is low;
- the prompt spends a scarce once-per-turn or last-copy resource;
- the decision changes immediate Prize or terminal outcomes;
- a gust, discard+tutor, retreat, promotion, or attack line has coupled
  consequences;
- plausible hidden worlds disagree about the best action;
- the state is tactically volatile.

Search can be skipped when:

- an oracle proves a forced action;
- there is only one legal candidate;
- all non-fallback candidates are proven dominated;
- representation health is below the search threshold;
- the heuristic margin is wide and the decision is neither irreversible,
  Prize-relevant, nor opponent-dependent;
- remaining match time is below the protected fallback reserve.

Search applicability and horizon routing are independent. Once search is
applicable, an opponent-reply horizon still requires belief health,
capability concentration, completed/validatable/profile-backed mass, bounded
open-world probability, and an impactful opponent-dependent decision. Failed
reply gates deterministically downgrade to current-effect/tactical search
instead of aborting the safe local search.

Budget records:

```text
wall_time
native_steps
worlds_started/completed
candidates_started/completed
peak_live_nodes
prompt_depth
resolution_segments
strategic_boundaries
```

Progressive widening order:

1. role champions on a small shared world batch;
2. more worlds for close candidates;
3. more candidates;
4. one deeper horizon for unresolved top candidates.

This ordering is an experimental default, not a permanent theorem.

## Caching and transpositions

### Safe initial caches

- immutable `DeckProfile` by its full cache key;
- mechanic-role extraction by definition/ontology fingerprints;
- pure feature extraction from a canonical observed-state fingerprint;
- candidate generation for an identical prompt and strategic-state
  fingerprint within one decision;
- leaf evaluation for an identical fully specified world-state fingerprint and
  evaluator version, if such a fingerprint is proven complete.

### Unsafe initial caches

- native `search_id` across arena generations;
- public observations that omit hidden allocation, deck order, RNG, or
  persistent rules;
- state keys based only on visible board and hand sizes;
- action values across different deck profiles or evaluator versions.

General transposition tables are postponed. Before enabling them, tests must
prove the key includes every future-relevant native state component, including
hidden order/allocation, turn flags, installed effects, history, player to
select, and random state when relevant.

## Trace contract

Every searched decision produces a serializable trace:

```text
SearchTrace
  trace_version
  root_observation_fingerprint
  representation_fingerprints
  deck_profile_fingerprint
  strategic_state_fingerprint
  public_knowledge_fingerprint
  evaluator_and_ontology_versions
  budget_config
  aggregation_config
  override_gate_config
  confidence_policy_version
  requested/effective horizon + route reasons
  evaluation_schedule + stratum identity
  heuristic_baseline
  emergency_legal_fallback
  incoming_resolution_intent
  candidates[] + retention/search-cap stages
  candidate_chance_analysis
  sampled_world_summaries[]       selection kind + explicit masses
  native_failures[]
  random_event_summaries[]
  leaf_evaluations[]              chance/dependency/outcome/milestones
  candidate_estimates[]           paired masses/strata/evidence
  chosen_candidate
  outgoing_resolution_intent
  continuation_status
  override_basis + evidence_class + reason
  structured fallback reasons + dispositions
  elapsed
```

Reason codes are stable machine-readable identifiers; explanatory text is
derived for humans. Each leaf record also carries any tactical fact proved by
the immediately executed CABT successor; printed-only guesses never occupy
that field. Traces must distinguish:

- heuristic choice retained after search;
- search override;
- oracle-forced choice;
- search skipped by gate;
- search timeout;
- search aborted by fault;
- fallback after policy/search failure.

These traces are the source evidence for supervised examples, debugging
artifacts, and promotion evidence.

The current writer is `search-trace.v12`. The reader keeps frozen v6-v11
payloads loadable, but legacy data cannot acquire new authority by omission:
missing joint-plan, transition, chance, milestone, mass, or dependency fields remain unresolved, and
forged types are rejected rather than coerced. The content fingerprint excludes
observed wall-clock duration but binds the semantic evidence, state/profile
identity, schedule, and gate versions.

## Learning interface

### Shared conditional models

The implemented sparse reference models and future higher-capacity models
share the targets:

\[
\pi_\theta(a \mid o, D_{\text{self}}, b(D_{\text{opponent}}))
\]

\[
V_\theta(o, D_{\text{self}}, b(D_{\text{opponent}}))
\]

where the parameters \(\theta\) are shared across decks.

The frozen feature vocabulary contains:

- card structural and semantic features;
- the exact own-deck multiset or `DeckProfile` encoding;
- current public state;
- public history/belief features;
- candidate option features and roles;
- missingness and semantic-confidence masks.

Card IDs and archetype labels may supplement these inputs for familiar-card
efficiency. They must not be the only representation, or unseen cards/decks
cannot generalize.

### Trace-to-dataset and serving boundary

`search_trace_to_shard()` does not trust a serialized trace by itself. It also
requires the exact root `StrategicState`, recomputes the prompt, deck-profile,
public-knowledge, and strategic-state fingerprints, and verifies the complete
representation/evaluator version tuple. Only successful common-world traces
with complete candidate/leaf bindings and configured paired coverage become
teacher examples.

The bridge derives context again with the online
`SharedCandidatePriorAdvisor` encoder and validates a closed serving
vocabulary. Teacher utilities, chosen outcomes, raw card/deck IDs, deck names,
fingerprints, and sampled hidden-world information are forbidden behavioral
features. Missing opponent belief/profile/history inputs use explicit masks.
`merge_trace_shards()` accepts only identical compatibility fingerprints and
rejects duplicate source traces.

The current trace schema does not serialize the complete nonterminal leaf
feature vector, so this bridge deliberately emits policy-distillation examples
and no value examples. Value training uses separately constructed,
authenticated `ValueExample` datasets until a future trace schema can prove
offline/online leaf-feature parity.

`SharedCandidatePriorAdvisor` and `SharedLeafValueAdvisor` are optional runtime
adapters over compatible frozen models. Both encode the root-observable state;
the value adapter never turns a sampled opponent profile into a behavioral
encoding of the root's belief.

### What learning may replace

Learning may improve:

- candidate priors and ordering;
- context-dependent component weights;
- nonterminal leaf value;
- opponent continuation mixture;
- search gate and budget allocation;
- belief/posterior parameters.

Learning may not replace:

- CABT legality;
- selection validation;
- terminal result decoding;
- proven tactical invariants;
- search cleanup;
- deterministic emergency fallback.

### Training progression

1. Produce heuristic and scenario traces.
2. Run bounded search over varied decks and save candidate values.
3. Distill search rankings into a shared policy prior.
4. Train a value model on search leaves and final outcomes.
5. Evaluate on held-out decks, opponents, seeds, and later card pools.
6. Add self-play against a population of current, older, heuristic, and
   varied-strength policies.
7. Use RL only after the supervised/search-distilled system is stable.

Training against only one current opponent or only mirror self-play is
insufficient. It encourages exploitable policies and hides matchup failure.

### New-deck behavior

A new deck should:

1. compile a new `DeckProfile`;
2. use the same planners, search, and model parameters;
3. work zero-shot when its mechanics are represented;
4. expose lower confidence for novel or opaque mechanics;
5. optionally receive fine-tuning only when held-out evaluation demonstrates a
   material out-of-distribution failure.

Per-deck retraining is an optimization option, not a runtime requirement.

## Testing and evaluation

This section records the design-specific assertions. The runnable suite map,
commands, arena/replay framework, promotion order, and evidence rules are in
[testing_framework.md](testing_framework.md); do not duplicate those operational
instructions here.

### Contract tests

- Every generated candidate validates against its prompt.
- Every assessment refers to a candidate in the same prompt.
- Unknown values remain unknown through features and ledgers.
- Deck profiling is deterministic and fingerprinted.
- No profile/planner dispatches on a named deck.
- Role extraction respects Effect IR confidence.
- Physical Energy and effective units never share a count field.
- A current action window is proven by CABT legality, not merely by an unused
  quota flag.
- Requirement reachability preserves exact target, source zone, quantity,
  deadline, and provider identity.
- Controlled-deck reconciliation conserves the exact submitted multiset and
  refuses exact probability when anonymous-zone counts disagree.
- Actor-relative deadlines remain chronologically ordered across the current
  turn, opponent reply, and following turns.
- Transition programs preserve branching, randomness, ordering, action-window,
  repeatability, target-binding, and unresolved structure.
- Plans and obligations for each actor use only that actor's observer ledger.
- Joint allocations never double-spend physical cards, typed capacity, Bench
  slots, Supporter windows, or manual-attachment windows.
- Deterministic milestone dominance uses only its certified axes and is stable
  under candidate/input permutation.
- Plan-portfolio dominance compares only equal-authority axes and treats
  unknown/missing axes as non-comparable.
- Turn agendas rebind only within one turn/actor and invalidate on lost routes,
  exhausted reservations, affected graph truncation, or stronger tactical
  evidence.
- Tactical probes enforce candidate, step, per-candidate, and aggregate
  budgets; timeout, malformed output, or cleanup failure cannot add a line
  outcome.
- Heuristic decision traces authenticate their complete payload and retain
  legacy v1 only as a read-only compatibility wrapper.
- Root action selection does not depend on sampled world identity.
- Confidence composition follows the recorded policy version.
- A dependent-prompt recommendation is reused only from actor-visible branch
  consensus and never from one hidden world.
- Evaluating a symmetric fully known state from opposite root seats negates
  the value within the evaluator's documented symmetry tolerance.

### Search-wrapper tests

- Parent nodes remain branchable after creating a child.
- Child steps use child IDs, never an ancestor by accident.
- Released nodes cannot be reused.
- All success and failure paths close the arena.
- Malformed native output triggers fallback.
- Repeated fixed inputs are deterministic where CABT is deterministic.
- Live-node count returns to zero after each searched decision.
- Fixed-seat hidden zones round-trip correctly through CABT's
  decision-player-relative `my`/`enemy` arguments for both seats.
- Simulated observations that change selecting player are evaluated from the
  correct actor perspective and converted back to the root perspective.
- A mid-world timeout excludes the incomplete round from every candidate's
  override statistics.
- Candidate-order counterbalancing prevents a permanent first/last execution
  position under the shared native RNG.
- Non-root nonterminal boundaries are either root-safely projected or fail as
  candidate-scoped evidence gaps; actor-private mutations cannot perturb the
  projected root view.
- Public event replays across independent actor/root cursors are counted once,
  while genuinely repeated identical chance events remain distinct.
- Sample, represented, completed, validated, paired, and agreement masses
  never substitute for one another.
- Unknown/uncontrolled chance and incomplete profile-stratum schedules cannot
  authorize an override.

### Scenario suites

The initial decision lab contains 23 hand-audited semantic cases across 15
design anchors, including:

- guaranteed lethal versus additional setup;
- productive attack versus `END`;
- immediate no-board survival;
- zero-damage or immunity lock requiring movement;
- current-attacker versus next-attacker Energy;
- promotion as attacker, wall, pivot, or low-Prize body;
- gust for lethal, Prize route, threat denial, Energy denial, or stall;
- tutor target plus joint discard payment;
- draw-before-search versus search-before-draw;
- Bench slot preservation;
- evolve now versus preserve a scarce evolution route;
- recovery that cannot become useful before game end;
- self-deck-out avoidance;
- robust versus brittle choices across hidden worlds;
- opaque-effect candidate retention.

Cases state acceptable and forbidden semantic actions, partial pairwise
preferences, and must-retain candidates rather than freezing transient prompt
indices. Generic metamorphic transforms permute prompt options, swap seats,
renumber physical serials, change irrelevant opponent hidden identity, insert
an irrelevant legal action, and re-evaluate identical input. Search
differentials report rescue, preservation, harmful override, fallback, and
the closed failure stages `candidate_retention`, `root_projection`,
`chance_certificate`, `native`, and `aggregation`.

### Metrics

Heuristics:

- forced-win accuracy;
- catastrophic-action rate;
- candidate recall under exhaustive offline search;
- rank/regret of the best candidate;
- explanation and confidence coverage.

Search:

- paired value improvement over the heuristic baseline;
- decision changes that improve/worsen exhaustive scenario value;
- rescue rate per searched incorrect baseline, preservation rate per searched
  correct baseline, and harmful-override rate per override;
- sample/represented/completed/validated/paired/agreement mass separately;
- native chance status/method/coverage and diagnostic analytic-certificate
  acceptance/rejection separately;
- determinization sensitivity;
- wrapper/fallback failure rate;
- nodes and latency by prompt class;
- peak live native nodes;
- override precision.

Learning:

- critical-state regret;
- calibration by phase and matchup;
- held-out deck and opponent win rate;
- unseen-card/mechanic degradation;
- search nodes saved at equal decision quality.

Match win rate remains necessary but is too noisy and indirect to replace these
diagnostics. `scripts/development/run_paired_battles.py` runs baseline and
search candidate arms over seat-swapped, policy-label-matched schedules and
records legality, fallback, latency, search, world, and chance telemetry. CABT
does not expose a simulator seed through the battle ABI, so the harness
explicitly reports no common-random-number control; cross-arm win
differentials are diagnostic rather than causal paired estimates.

## Implementation sequence

### Phase 1: contracts and deck conditioning (implemented)

1. Add `heuristics/contracts.py`.
2. Add versioned mechanic roles and extraction.
3. Build and fingerprint `DeckProfile`.
4. Test several structurally different tournament decks.
5. Confirm opaque effects remain represented and prevent unsafe pruning.

Exit criterion: an arbitrary validated deck produces an inspectable profile
without named-deck code paths.

### Phase 2: strategic facts (implemented)

1. Add current public resource ledger.
2. Add attack readiness from printed costs and current effective units.
3. Add current/next attacker plan candidates.
4. Add shortest Prize-route representation.
5. Add immediate terminal, no-board, and deck-out oracles.

Exit criterion: scenario tests expose obligations and oracle evidence without
search.

### Phase 3: first heuristic baseline (implemented)

1. Generate complete candidates for small prompts.
2. Implement attack, Energy, promotion, and `END` planners.
3. Add transparent leaf features and scores.
4. Add role-diverse retention and exhaustive recall measurement.
5. Add short-lived `ResolutionIntent` support for dependent real prompts.
6. Convert the chosen candidate to the existing `Decision` contract.

Exit criterion: deterministic, legal, explainable decisions on all routine
prompts with a measured scenario baseline.

### Phase 4: native vertical slice (implemented)

1. Implement the typed native wrapper and strict arena lifecycle.
2. Begin with known-deck/perfect-information test worlds.
3. Force root candidates and resolve to the current effect by default, with
   evidence-gated own-turn/reply horizons and root-safe non-root projection.
4. Evaluate world-major with paired intersections, explicit mass/chance/
   dependency evidence, ESS, and a versioned override gate.
5. Populate strategy-fusion-safe continuation recommendations.
6. Add fault injection and memory-lifecycle tests.
7. Expose the search-advised `strategic_search` policy with full heuristic
   fallback.

Exit criterion: bounded search can safely improve or retain the heuristic on a
small deterministic scenario suite and always cleans up.

### Phase 5: imperfect information (implemented)

1. Persist public event knowledge.
2. Build own hidden-zone sampling.
3. Add an exact-list catalog hierarchy, a separate 10% open-world component,
   bounded repair witnesses, and constrained hidden allocation.
4. Compare candidates over decision-conditioned common representative strata.
5. Keep sample/represented/validated mass, posterior entropy/ESS, risk, and
   uncertainty separate.

Exit criterion: hidden-world scenario results are reproducible, evidence
consistent, and free of root strategy fusion.

### Phase 6: widen planners and horizons (implemented)

1. Tutor plus joint discard planning.
2. Gust and Prize routes.
3. Bench/evolution/movement.
4. Recovery, Tools, Stadiums, and disruption.
5. Optional one-opponent-reply horizon and opponent mixtures.

Exit criterion: every new planner improves its scenario family without
regressing the held-out suite or candidate recall.

### Phase 7: shared learning (infrastructure implemented; promotion pending)

1. Freeze trace schemas and datasets.
2. Distill candidate priors.
3. Train and calibrate a leaf value model.
4. Add held-out-deck generalization gates.
5. Add diverse self-play and later RL.

Exit criterion: learning improves held-out, seat-balanced results while
preserving legal fallback and hard-oracle behavior.

The implementation supplies the data/model/evaluation machinery needed to
measure this criterion, including leakage-aware provenance and strict
promotion failure. It does not record a pass without real held-out games, and
no candidate artifact is currently promoted.

## Questions deliberately left experimental

The contracts support these choices, but evidence should decide them:

- complete-effect versus end-of-turn versus opponent-reply leaf boundaries;
- number and allocation of determinizations;
- mean, lower-quantile, or other risk-sensitive aggregation;
- linear, tree-based, or neural nonterminal evaluator;
- heuristic versus stochastic opponent continuation;
- prompt classes worth searching;
- candidate widths by decision class;
- whether any state fingerprint is complete enough for transpositions;
- when deck-specific optional fine-tuning pays for its maintenance cost.

Each experiment must record its boundary, world model, candidate policy,
evaluator version, opponent policy, budget, and held-out scenario results.
Changing several of these at once makes the result uninterpretable.

## Original vertical slice (implemented)

The first implemented vertical slice was intentionally small:

```text
arbitrary DeckProfile
+ attack/resource obligations
+ attack / attach / promote / END candidates
+ transparent end-of-turn evaluator
+ typed native search wrapper
+ shared deterministic worlds in known-deck tests
+ paired heuristic-override gate
+ complete trace and safe fallback
```

This slice tests the core thesis:

> A reusable, deck-conditioned heuristic can provide high-recall plans and a
> stable fallback, while bounded CABT search resolves the choices whose value
> depends on future state.

If the slice does not outperform the heuristic on targeted scenarios under the
available budget, deeper search or RL should not be added until the failing
candidate, belief, horizon, or evaluator assumption is identified.
