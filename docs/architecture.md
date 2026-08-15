# System architecture

This document explains the live system at a high level: where data comes from,
which layer owns each decision, how policies are evaluated, and how the schema
classes fit together. The field-by-field reference is in
[schema.md](schema.md), the test and evidence gates are in
[testing_framework.md](testing_framework.md), and the detailed delta from the
last pushed `origin/labs` commit is in
[changes_since_origin_labs_f02b001.md](changes_since_origin_labs_f02b001.md).

## System goal

The repository contains a trustworthy representation substrate plus initial
heuristic, bounded-search, and shared-learning consumer layers. It is not
building a second Pokémon rules engine.

CABT remains responsible for:

- evolving the authoritative game state;
- enforcing rules and card interactions;
- producing legal choices;
- executing selected choice indices;
- emitting public/redacted observations and event logs.

The Python representation is responsible for:

- decoding CABT without shifting or dropping information;
- binding CSV card definitions to CABT's exact attack identities;
- compiling printed effect language into inspectable semantic IR;
- connecting runtime identities to definitions and effects;
- surfacing uncertainty, provenance, and invariant failures before search uses
  the data.

The small Python policy layer is responsible for:

- consuming only actionable `ParsedObservation` values;
- joining legal options to runtime cards, definitions, and Effect IR IDs;
- ranking or selecting CABT choice positions without claiming legality; and
- preserving decision reasons and diagnostics for inspection.

The shared consumer stack is responsible for:

- compiling any validated controlled deck into structural capabilities;
- deriving strategic facts, plans, obligations, and transparent scores;
- maintaining public evidence and sampling only evidence-consistent hidden
  worlds;
- asking CABT to execute simulated branches through a lifecycle-safe wrapper;
- overriding the legal heuristic baseline only behind paired evidence gates;
- training optional structural priors/value advisors without replacing CABT
  legality, terminal decoding, or deterministic fallback.

The evaluation stack is responsible for:

- synthesizing reviewable, content-fingerprinted policy artifacts for every
  validated tournament deck;
- running identity-pinned, seat-balanced arena schedules with strict resume
  and append-only results;
- extracting replay decisions with explicit `t -> t+1` action alignment; and
- preserving checked reports separately from raw, reproducible run data.

## Evidence-authority hardening

The current consumer stack is organized around the strength and perspective of
evidence, not merely around which module computed a number.

```mermaid
flowchart LR
    Prompt["Legal CABT prompt"] --> Transition["Typed transition surface"]
    Profile["Exact controlled DeckProfile"] --> Beliefs["Controlled-deck belief + opponent scenarios"]
    Public["Observer-scoped public evidence"] --> Beliefs
    Beliefs --> Plans["Joint plan graph + deadline reachability"]
    Transition --> Plans
    Plans --> Portfolio["Plan portfolio + mechanic planners"]
    Portfolio --> Agenda["Revisable turn agenda + dependent-prompt intent"]
    Agenda --> Probe["Narrow deterministic tactical probes"]
    Probe --> Rank["Hierarchical heuristic ordering"]
    Rank --> Search["Optional common-world bounded search"]
    Search --> Evidence["Typed chance, dependency, milestone, and mass evidence"]
    Evidence --> Gate["Evidence-specific override gate"]
    Gate --> Decision["Decision + authenticated trace, or legal fallback"]
```

Several distinctions are architectural invariants:

| Distinction | Consequence |
| --- | --- |
| Resource existence vs. transition reachability | A card count cannot prove that the exact target can be attached, evolved, moved, tutored, or recovered before a deadline. |
| Prompt-local value vs. exact line outcome | Soft score magnitude cannot cross terminal/safety classes. |
| Deterministic observation vs. deterministic strategic proof | Only executed attacks, certified Prize-clock progress, and catastrophic failure currently participate in hard milestone dominance. |
| Sample weight vs. evidence coverage | Represented, completed, validated, paired-validated, and agreement mass remain separate. |
| Catalog support vs. opponent universe | A 10% out-of-catalog component remains explicit and may remain unresolved. |
| Actor observation vs. root-observable leaf | Non-root leaves require the root-successor projection; actor-private terminal results are read directly without entering root features. |
| Native chance vs. analytic candidate probability | Native leaf chance controls override authority; exact self-draw certificates are separately scoped diagnostics only. |
| Effect intent vs. whole-turn agenda | A dependent prompt can continue one chosen effect; a turn agenda may reserve resources across multiple real decisions and must rebind or invalidate explicitly. |
| Printed plausibility vs. executed tactical fact | Printed damage and role pressure can nominate a probe, but only a successfully executed, cleaned-up CABT probe may add a categorical `LineOutcome`. |

The purpose of these seams is not to make every estimate pessimistic. It is to
ensure that only a fact with the right source, observer, scope, and coverage can
exercise the corresponding decision authority.

## System context

```mermaid
flowchart LR
    subgraph Sources["Authoritative and evidentiary inputs"]
        Engine["CABT native engine"]
        Identity["Compact CABT identity JSON"]
        CSV["Printed card CSV"]
        Decks["Deck ID lists"]
    end

    subgraph Representation["pokemon_tcg_ai representation"]
        Protocol["Wire protocol"]
        Definitions["Static definitions"]
        StaticIndex["CardDefinitionIndex"]
        Effects["Effect IR"]
        Vocabulary["Query-token resolvers"]
        Runtime["Runtime snapshot + prompt + events"]
        Linker["Definition links"]
        Observation["ParsedObservation"]
    end

    subgraph Consumers["Consumer layers"]
        Validation["Audits, fixtures, smoke tests"]
        Policies["Reviewed policies + baselines"]
        Heuristics["Shared heuristic core"]
        Search["Search"]
        Learning["Learning"]
        Synthesis["Per-deck policy synthesis"]
        Arena["Arena tournament runner"]
        Replays["Replay extraction + ladder analysis"]
    end

    Engine -->|"observation JSON + legal options"| Protocol
    Identity --> Definitions
    CSV --> Definitions
    CSV --> Effects
    Definitions --> Effects
    Definitions --> StaticIndex
    Effects --> Vocabulary
    StaticIndex --> Linker
    Protocol --> Runtime
    Effects --> Linker
    Runtime --> Linker
    Runtime --> Observation
    Linker --> Observation
    Decks --> Validation
    Observation --> Validation
    Observation --> Policies
    Policies -->|"selected choice indices"| Engine
    Observation --> Heuristics
    Heuristics --> Search
    Search --> Learning
    Heuristics --> Learning
    Search -->|"selected choice indices"| Engine
    Definitions --> Synthesis
    Decks --> Synthesis
    Synthesis --> Policies
    Policies --> Arena
    Engine --> Arena
    Engine --> Replays
    Arena --> Validation
    Replays --> Validation
```

These consumer edges exist today. The learned advisors remain optional and no
learned artifact is considered promoted until its held-out, seat-balanced gate
passes. Generated deck-policy artifacts are static reviewed inputs, not learned
models, and are resolved at runtime by exact deck-content fingerprint.

## The two construction pipelines

The system has one mostly-static pipeline and one per-observation runtime
pipeline. They meet only at the link layer.

```mermaid
flowchart TB
    subgraph Static["Startup / catalog construction"]
        CI["load_cabt_identity"] --> IDs["CABT compact identities"]
        PCSV["Printed CSV"] --> Merge["load_card_db"]
        IDs --> Merge
        Merge --> CD["Mapping: card_id → CardDefinition"]
        Merge --> EIR["Embedded SemanticEffect values"]
        CD --> CDI["build_card_definition_index"]
        CDI --> DLI["build_definition_link_index"]
        EIR --> DLI
        EIR --> QV["QUERY_VOCABULARY coverage"]
    end

    subgraph Runtime["Every CABT observation"]
        JSON["Raw observation"] --> A["parse_selection_prompt"]
        JSON --> S["parse_snapshot"]
        JSON --> E["parse_events"]
        A --> PO["parse_observation"]
        S --> PO
        E --> PO
    end

    DLI --> PO
    PO --> Result["ParsedObservation"]
```

The static objects should be loaded once and reused:

```python
cards = load_card_db("data/EN_Card_Data.csv")
definition_index = build_definition_link_index(cards)

parsed = parse_observation(
    raw_observation,
    definition_index=definition_index,
)
```

Passing a prebuilt `DefinitionLinkIndex` avoids rebuilding a 1,267-card catalog
for every game step and guarantees every observation uses the same definition
and link fingerprints.

## Module dependency map

```mermaid
flowchart TD
    CP["cabt_protocol.py"]
    EI["effects/ir.py"]
    CI["cabt_identity.py"]
    ES["effects/schema.py"]
    EA["effects/audit.py"]
    EG["effects/grammar/"]
    M["models.py"]
    CDB["card_db.py"]
    A["actions.py"]
    S["state.py"]
    EV["events.py"]
    L["links.py"]
    O["observation.py"]
    D["decks.py"]
    PB["policies/base.py"]
    PR["policies/registry.py"]
    PP["policy implementations"]
    H["heuristics/"]
    RDX["heuristics/redaction.py"]
    SR["search/"]
    LN["learning/"]
    SP["strategic policy adapters"]
    PS["policies/profile_synthesis.py"]
    PF["policies/profiled.py"]
    AR["arena/"]
    RP["replays/"]
    GM["grind_manifest.py"]

    CP --> A
    CP --> EV
    CP --> M
    EI --> M
    EI --> ES
    EG --> ES
    ES --> CDB
    ES --> EA
    CDB --> EA
    CI --> CDB
    M --> CDB
    M --> S
    M --> L
    A --> L
    EV --> L
    A --> O
    S --> O
    EV --> O
    L --> O
    M --> D
    A --> PB
    M --> PB
    L --> PB
    O --> PB
    PB --> PP
    PR --> PP
    O --> H
    D --> H
    RDX --> H
    H --> SR
    O --> SR
    SR --> LN
    H --> LN
    H --> SP
    SR --> SP
    LN -.->|optional advisors| SP
    PB --> SP
    D --> PS
    H --> PS
    PS --> PF
    PB --> PF
    PR --> PF
    PP --> AR
    PF --> AR
    D --> AR
    O --> RP
    D --> GM
```

`effects.schema` is the runtime compiler and has no corpus I/O/reporting
implementation. `card_db` constructs definitions and embeds each compiled
effect once. `effects.audit` is a downstream adapter: it loads printed rows,
consumes the retained production compilation results, and writes reports.
This direction removes the former compiler/audit responsibility cycle.

The consumer side follows the same one-way rule. `heuristics` may import the
canonical representation; `search` may import representation and heuristics;
`learning` consumes frozen structures and traces from both. Representation
never imports those packages. `heuristics/redaction.py` is the explicit seam
that derives an opponent-observer view without changing the root
`ParsedObservation`. `policies/profile_synthesis.py` is a policies-layer
consumer of static deck and heuristic-profile data; it does not add named-deck
branches to the mechanic-general heuristic core. `arena` and `replays` are
evaluation consumers. Neither may become an alternate rules engine or feed
private replay information into live policy features.

## Authority boundaries

| Question | Authority | Representation class |
| --- | --- | --- |
| Is an action legal now? | CABT prompt | `SelectionPrompt.options` |
| Which option is selected? | Agent returns CABT list position | `ActionOption.choice_index` |
| What is the exact wire code? | CABT public protocol | `SelectType`, `OptionType`, `LogType`, etc. |
| What cards/attacks/skills exist? | Canonical printed CSV | `CardDefinition`, `AttackDefinition`, `SkillDefinition` |
| Who owns an attack and in what order? | Compact identity derived from `AllCard.attack_ids` | `AttackDefinition.card_id/component_index` |
| What are attack costs and numeric damage baselines? | Printed CSV | `cost_types`, `base_damage` |
| What was printed, including multiplier coefficients and `+`/`×` notation? | Printed CSV | `PrintedDamage` and canonical string fields |
| What does effect text mean? | Compiled descriptive IR with explicit confidence | `SemanticEffect` |
| What happened in this observation delta? | CABT logs | `ObservedEvent` |
| Which definition produced a runtime action/event? | Validated identity evidence | `DefinitionLink` |
| What is hidden? | CABT redaction/absence | `None`, redacted event types, unresolved links |
| Which legal option did a retained policy choose, and why? | Policy consumer | `Decision`, `RankedOption` |
| Is that choice legal? | CABT prompt, checked through representation | `SelectionPrompt.validate_selection()` |
| What is the current reusable baseline move? | Shared planners and transparent evaluator | `HeuristicBaselineResult` |
| Which whole-turn reservations remain active? | Rebound or explicitly invalidated heuristic agenda | `TurnAgenda`, `AgendaResolution` |
| May a short tactical fact outrank the soft baseline? | Successfully executed and cleaned-up deterministic CABT probe | `TacticalProbeResult`, `LineOutcome` |
| Does bounded CABT search justify changing it? | Common-world paired search and override gate | `SearchResult` |
| May a learned artifact influence ranking/value? | Compatible optional advisor plus held-out promotion evidence | Learning artifact and gate contracts |
| Which generated deck policy applies? | Exact deck-content fingerprint, never display archetype name | `ProfiledArchetypePolicy` and policy manifest |
| Which games belong to one tournament result? | Self-fingerprinting immutable schedule plus validated result rows | `ArenaManifest`, `MatchJob` |
| What action was taken in a replay? | The next recorded step aligned to the current prompt | `RecordedDecision` |

This table is the quickest way to decide where new data belongs.

## Static-definition architecture

### Source construction

```mermaid
sequenceDiagram
    participant CSV as Printed CSV
    participant Identity as CABT identity mapping
    participant Merge as card_db
    participant Grammar as Effect compiler
    participant Output as CardDefinition map

    Merge->>CSV: Group rows by card_id
    Merge->>Identity: Load fingerprinted attack and sparse static identities
    Merge->>Merge: Validate attacks, traits, owners, and Energy kinds
    Merge->>CSV: Parse canonical fields and component order
    Merge->>Grammar: Compile canonical CSV component text
    Grammar-->>Merge: SemanticEffect + source identity
    Merge-->>Output: Frozen definitions with reconciled CABT identities
```

The CSV is the single runtime source for card content. The identity file owns
global attack IDs and their per-card order plus sparse engine-backed sets used
to reconcile rules-critical traits, owner-group Pokémon, and Basic/Special
Energy. It is generated from the full native `AllCard`/`AllAttack` payload,
records that payload's fingerprint, and fails loading if its compact content
is altered. Three reviewed English text overrides cover untranslated BLK rows
before Effect IR compilation.

The migration from the full Engine catalog was audited field by field across
the current 1,267 cards and 1,556 attacks. CSV `n/a` retreat values on 35
Pokémon correspond to CABT retreat cost `0`, so the loader normalizes those
Pokémon to free retreat; blank retreat values on non-Pokémon stay `None`.
Printed `{A}` Special Energy types remain `ANY`, and CSV component text avoids
known malformed or shifted native text.

This simplification intentionally removes runtime double-entry bookkeeping.
The compact and source-catalog fingerprints prove which attack mapping and
native snapshot produced the identity file, but they do not compare every CSV
field with the native catalog. When the CSV or native catalog changes, the
corpus tests must be rerun and a field-level native-vs-CSV audit should be
performed deliberately if content equivalence is required.

### Definition object graph

```mermaid
flowchart LR
    Card["CardDefinition"]
    Attack["AttackDefinition"]
    Skill["SkillDefinition"]
    Rule["Card-level SemanticEffect"]
    Effect["SemanticEffect"]
    Source["EffectSource"]
    Ref["ComponentReference"]

    Card --> Attack
    Card --> Skill
    Card --> Rule
    Attack --> Effect
    Skill --> Effect
    Rule --> Source
    Effect --> Source
    Attack --> Ref
    Skill --> Ref
    Source -.->|"same stable identity"| Ref
```

Card-level effects currently cover rules such as Tera. Attack effects stay
inside `AttackDefinition.semantic_effects`; abilities/play/attach effects stay
inside `SkillDefinition.semantic_effects`. This keeps semantic ownership
explicit.

## Effect-semantic architecture

Effect IR separates activation from behavior:

```mermaid
flowchart LR
    Source["EffectSource"] --> Effect["SemanticEffect"]
    Activation["ActivationSpec"] --> Effect
    Body["EffectNode tree"] --> Effect
    Activation --> Trigger["Trigger + prerequisite + usage + costs"]
    Body --> Control["Sequence / choice / conditional / random / foreach"]
    Body --> Operations["Perform Operation"]
    Body --> Persistent["Install Rule / Trigger"]
    Body --> Opaque["Typed opaque fragments"]
```

Why this split matters:

- “Once during your turn” is usage/activation, not an operation.
- “When this Pokémon is damaged” is an event trigger, not a condition buried
  in a damage node.
- “Until the end of your opponent's next turn” is a lifetime, not prose on an
  operation.
- Unparsed fragments can coexist with exact neighboring nodes without claiming
  full semantic coverage.

### Compiler quality contract

```mermaid
stateDiagram-v2
    [*] --> ExactGrammar
    ExactGrammar --> EXACT: complete typed match + valid bindings
    ExactGrammar --> ClauseGrammar: no whole-effect match
    ClauseGrammar --> EXACT: every clause typed
    ClauseGrammar --> PARTIAL: typed and opaque clauses
    ClauseGrammar --> OPAQUE: no clause typed
    EXACT --> SCHEMA_ERROR: validation failure
    PARTIAL --> SCHEMA_ERROR: validation failure
    OPAQUE --> [*]
    EXACT --> [*]
    PARTIAL --> [*]
    SCHEMA_ERROR --> [*]
```

Lexical semantic families are coverage evidence only. They never move an
effect into `EXACT`.

## Runtime-observation architecture

### One observation, five coordinated views

```mermaid
flowchart TD
    Raw["Raw CABT observation"]
    Raw --> Current["current"]
    Raw --> Select["select"]
    Raw --> Logs["logs"]
    Raw --> Token["search_begin_input"]

    Current --> Snapshot["GameSnapshot"]
    Select --> Prompt["SelectionPrompt (raw-preserving)"]
    Logs --> Events["tuple[ObservedEvent]"]
    Token --> Opaque["Opaque token"]

    Snapshot --> Compose["ParsedObservation"]
    Prompt --> Compose
    Events --> Compose
    Opaque --> Compose
    Links["ObservationLinks"] --> Compose
```

The five views are complementary:

- `GameSnapshot` is the latest materialized public/private state visible to
  this player. Missing or malformed critical values remain nullable and
  diagnosed; they are never replaced with player 0, zero, or `False`.
- `SelectionPrompt` preserves CABT's exact selection payload and explicitly
  distinguishes `ACTIVE`, structurally `INVALID`, and `GAME_FINISHED`. Search
  consumes `ParsedObservation.actionable_prompt`, so the terminal wire-0
  sentinel is never mistaken for a legal decision surface, and malformed
  prompts are not actionable either.
- `events` describe the delta/history CABT exposed in this observation.
- `search_begin_input` is engine-owned continuation state.
- `ObservationLinks` joins runtime identities to static meaning.

None can safely replace the others.

### Positional integrity

CABT options refer to array positions. Therefore:

```text
[visible card, null hidden card, visible card]
```

must remain a tuple of length three. Filtering it to two elements would make
every later index wrong. This invariant applies to Active, Bench, hand, Prize,
deck, attachments, and exposed search-deck lists.

Convenience views such as `visible_bench` are safe only when the caller no
longer needs CABT positions.

### Player identities

```mermaid
flowchart LR
    Fixed["players[0] / players[1]"]
    Decision["decision_player_index"]
    View["view_player_index"]
    Turn["turn_player_index"]

    Fixed --> Decision
    Fixed --> View
    Fixed --> Turn
    Decision -. "whose prompt this is" .-> Prompt["SelectionPrompt"]
    View -. "us/opponent accessors" .-> UI["View-relative code"]
    Turn -. "whose turn it actually is" .-> Timing["Timing/effect logic"]
```

The three indices may coincide, but their meanings are not interchangeable.
During setup (`turn == 0`), setup state wins over a stale `TurnStartEvent`.
After setup, `TurnStartEvent` is preferred evidence for turn ownership; one
shared `firstPlayer + turn` implementation supplies the explicitly derived
fallback and reports disagreements without silently choosing parity.

## Identity-link architecture

The link layer is the seam that makes static semantics usable by runtime
consumers without pretending CABT exposed more identity than it did.

```mermaid
flowchart LR
    Runtime["Runtime identity evidence"]
    Index["DefinitionLinkIndex"]
    Result["Role-specific DefinitionLinks"]

    Runtime --> AID["attackId"]
    Runtime --> CID["cardId + serial"]
    Runtime --> Pos["area + index"]
    Runtime --> Ctx["contextCard / effect"]
    Runtime --> Event["event source / target / before / after"]
    Runtime --> Units["effective energy unit"]

    AID --> Index
    CID --> Index
    Pos --> Index
    Ctx --> Index
    Event --> Index
    Units --> Result
    Index --> Result

    Result --> Exact["EXACT: one component"]
    Result --> Amb["AMBIGUOUS: same-card candidates"]
    Result --> CardOnly["CARD_ONLY: card known, component not implied"]
    Result --> Unresolved["UNRESOLVED: hidden/unknown identity"]
    Result --> NA["NOT_APPLICABLE"]
```

### Why ambiguity is sometimes correct

An `AttackOption` supplies `attackId`, so its component can be exact.

A `SkillOption` supplies only `cardId` and `serial`. If that card has several
canonical skill components, the component cannot be proven from the option
alone. Returning all compatible components on that one card is a more useful
and truthful representation than either:

- guessing from a name; or
- discarding the exact card-level identity.

### Why targets are card-only

Selecting a Pokémon as an effect target says nothing about which effect on that
target card is active. A target `CardOption` therefore resolves to the exact
card definition but not to one of its attacks/abilities. This prevents false
semantic edges from entering search.

### Fingerprints

Independent fingerprints travel through the system:

| Fingerprint | Covers |
| --- | --- |
| Wire-contract fingerprint | Exact CABT enum values, offsets, and required option fields. |
| Advisory fingerprint | Local validation/classification tables, independently versioned from the wire. |
| CABT identity fingerprint | Compact attack ownership/order and sparse static identity sets. |
| Source catalog fingerprint | Native `AllCard`/`AllAttack` version used to generate that mapping. |
| Definition-link fingerprint | Canonical component/effect identity topology. |
| Definition-content fingerprint | Complete static definition and Effect IR semantics, including schema/compiler versions. |
| Effect-semantics manifest fingerprint | Per-effect activation/body semantics used to report exact grammar-drift card IDs. |
| Deck-profile fingerprint | Exact controlled 60-card multiset plus the static structural profile derived from it. |
| Strategic-state fingerprint | Root observation, observer-scoped evidence, controlled-deck belief, plans, transitions, and versioned strategic contracts for one decision. |
| Heuristic-decision-trace fingerprint | Canonical v2 record of candidates, planner evidence, plan-portfolio fronts, probabilities, agenda/intent state, and the final comparator decision. |
| Policy-artifact fingerprint | Generated policy profile, plan graph, analysis, and source deck/definition provenance. |
| Arena-manifest fingerprint | Participants, exact decks, both-seat jobs, policy seeds, match conditions, and scheduling contract for one tournament. |

A recorded trace or report can therefore prove which wire protocol, attack
identity mapping, definition topology, exact definition content, deck
structure, strategic contract, and evaluation schedule were used.

## Composed class relationships

This diagram shows the main public classes together. Details and fields are in
[schema.md](schema.md).

```mermaid
classDiagram
    class ParsedObservation
    class GameSnapshot
    class PlayerSnapshot
    class PokemonInPlay
    class CardInstance
    class SelectionPrompt
    class ActionOption
    class RuntimeEvent
    class ObservationLinks
    class DefinitionLink
    class OptionDefinitionLink
    class EventDefinitionLink
    class EnergyUnitSelection
    class CardReference

    class DefinitionLinkIndex
    class CardDefinition
    class AttackDefinition
    class SkillDefinition
    class ComponentReference
    class SemanticEffect
    class ActivationSpec
    class EffectNode

    ParsedObservation *-- GameSnapshot
    ParsedObservation *-- SelectionPrompt
    ParsedObservation *-- RuntimeEvent
    ParsedObservation *-- ObservationLinks

    GameSnapshot *-- PlayerSnapshot
    PlayerSnapshot *-- PokemonInPlay
    PlayerSnapshot *-- CardInstance
    SelectionPrompt *-- ActionOption
    RuntimeEvent --> CardReference
    DefinitionLink --> CardReference
    ObservationLinks *-- DefinitionLink
    ObservationLinks *-- OptionDefinitionLink
    ObservationLinks *-- EventDefinitionLink
    OptionDefinitionLink *-- DefinitionLink
    EventDefinitionLink *-- DefinitionLink
    OptionDefinitionLink *-- EnergyUnitSelection

    DefinitionLinkIndex o-- CardDefinition
    DefinitionLinkIndex o-- ComponentReference
    DefinitionLink --> ComponentReference
    CardDefinition *-- AttackDefinition
    CardDefinition *-- SkillDefinition
    AttackDefinition *-- SemanticEffect
    SkillDefinition *-- SemanticEffect
    SemanticEffect *-- ActivationSpec
    SemanticEffect *-- EffectNode
```

## Error and uncertainty architecture

There are three separate conditions that should not be collapsed:

1. **Unknown but valid future protocol value** — preserved as an integer.
2. **Hidden information** — represented as `None`, a redacted event, or an
   unresolved link without inventing identity.
3. **Malformed or contradictory data** — represented by an issue and, for
   strict static construction, potentially a fatal exception.

Known terminal results are separate from unknown future result integers:
`GameSnapshot.result_state` is `IN_PROGRESS`, `FINISHED`, or `UNKNOWN`.
Likewise, observation issues carry `INFO`, `WARNING`, or `ERROR` severity so
expected terminal protocol artifacts remain inspectable without failing live
representation smoke checks.

Runtime `ERROR` severity is search-specific and narrow: player shape/index,
turn orientation, root token, unparseable current state, and result
contradictions can make native search unsafe. Other malformed, unknown, or
semantically incomplete values remain warnings/unknowns and do not disable the
already legal heuristic fallback globally.

```mermaid
flowchart TD
    Input["Input value"] --> Known{"Known and well-formed?"}
    Known -->|yes| Typed["Typed enum/dataclass"]
    Known -->|future integer| Future["Preserve raw integer"]
    Known -->|hidden/redacted| Hidden["Preserve slot/event; no identity guess"]
    Known -->|malformed/conflicting| Issue["Retain raw value + issue"]
    Issue --> Static{"Static strict load?"}
    Static -->|yes, error| Fail["Fail catalog construction"]
    Static -->|no| Continue["Return inspectable runtime value"]
```

This design lets runtime parsing be lossless and inspectable while keeping the
static catalog fail-fast.

## Data made available to search

The consumer-layer contracts and native-search lifecycle are specified in
[heuristic_search_design.md](heuristic_search_design.md).

Search consumes the following representation input:

```text
ParsedObservation
├── GameSnapshot                 current materialized state
├── SelectionPrompt              raw-preserved prompt; actionable only when valid and active
├── tuple[ObservedEvent]         visible/redacted event evidence
├── ObservationLinks             definitions and semantic effects
├── derived_facts                explicitly labeled conservative inference
├── issues                       representation health
└── search_begin_input           opaque engine continuation token
```

Search should not:

- recompute legal actions from `CardDefinition`;
- replace choice indices with invented strategic action enums;
- infer hidden identities from deck lists;
- treat every semantic effect as executable Python;
- ignore ambiguous or unresolved definition links;
- mutate a `GameSnapshot` and assume CABT will match it.

Heuristics may derive compact features and reason codes from these values, but
those outputs belong above the representation boundary.

`run_search_pipeline()` is the integration seam. It updates
`PublicKnowledgeState`, conditions an `OpponentPrior`, builds the heuristic
baseline with only an aggregate `BeliefSummary`, derives a
`WorldSelectionContext`, samples one common `WorldBatch`, builds optional
diagnostic candidate-chance certificates, and calls `SearchEngine`. Concrete
particles never flow back into root heuristic features.

Opponent conditioning is hierarchical rather than closed-world. Exact-list
atoms, family/archetype groups, capability intervals, materialized repair
witnesses, and unresolved open-world probability are reported separately.
The world sampler reserves major archetypes, a materializable open-world
witness, and decision-relevant capability tails before filling by structural
distance. Its `sample_weight`, `represented_mass`, `completed_mass`, and
direct `validation_mass` are different quantities; none is an alias for all
the others.

`StrategicSearchPolicy` retains the runnable adapter, but its registered
runtime gate currently sets `search_enabled = False` for heuristic-first
calibration and therefore delegates ordinary matches to the heuristic path.
When enabled or invoked through `run_search_pipeline()` directly, it preserves
public knowledge and resolution intent, caches full opponent `DeckProfile`
builds by exact deck fingerprint, validates the selected CABT tuple, exposes
route/belief/world/chance diagnostics, and falls back to the complete heuristic
policy if the pipeline itself fails.

Inside a simulated rollout, the engine keeps separate knowledge accumulators
for each observing player and never merges them. CABT observations are actor
scoped. When a nonterminal semantic boundary is reached in the non-root
actor's view, `project_successor_for_root()` retains only public successor
facts and root hidden identities whose zones are proven unchanged. The
projection is unbeginable and exists only for heuristic evaluation; it is
never sent to CABT. A terminal result is public and exact, so an actor-view
terminal leaf is decoded directly without ingesting actor-private state into
root knowledge or features.

`StrategicState.resource_ledgers` applies the same boundary before a rollout:
the root slot uses the real root observation and exact controlled profile,
while the opponent slot is built from `redact_observation_for_opponent()`.
That redaction preserves public board state and anonymous hidden-zone
occupancy, but removes the root prompt, derived facts, definition links, raw
payloads, looked-at identities, root hidden-zone identities, and diagnostic
raw values. Identity-bearing hidden-zone events are downgraded to redacted
forms. The root's exact profile is never supplied to the opponent slot.

Plans and obligations follow the same observer boundary. Each actor now owns
one canonical `JointPlanGraph`, built from that actor's redacted/real
observation and ledger. Goals retain complete ordered routes; every route
claims physical cards, typed capacity, Bench space, and turn-scoped action
windows from one shared allocator. Exact exhaustive allocations may issue
compatibility or mutual-exclusion evidence. Possible supply, symbolic steps,
or any exhausted route/allocation bound stays `UNKNOWN`. The legacy `Plan`
and `Obligation` tuples are deterministic projections of this graph. A
`RequirementReachability` may claim a guaranteed route only when the current
CABT `TransitionSurface` proves the source, target, action window, quantity, and
deadline. Profile residuals and mechanic roles remain possible/unknown
evidence until a concrete transition route exists.

`heuristics/transitions.py` is the single semantic transition boundary.
Printed definitions and Effect IR compile into immutable
`SemanticActionTemplate` records in `DeckProfile`; every current CABT option
then receives one typed binding, and every complete candidate receives one
`BoundStrategicTransition`. Planners query these transitions instead of
redispatching on raw option classes or prompt contexts. Targets, outcome
nature, timing, and unresolved knowledge are typed explicitly, while state
changes remain descriptive until a CABT successor supplies executed evidence.

Search aggregation then distinguishes public, profile-dependent,
exact-list-dependent, and unresolved leaf evidence, together with
deterministic, uncontrolled, unknown, or exhaustively covered native chance.
The four override bases—visible tactical proof, paired categorical, paired
milestone, and paired utility—apply evidence appropriate to their authority.
The narrow analytic fixed-draw certificates in `search/chance.py` remain
diagnostic-only and cannot reorder candidates or authorize an override. They
also require one allocation-fixed urgent graph route; alternatives,
overlapping claims, unresolved bindings, and truncated allocation fail closed.

Training data cannot bypass this perspective boundary. The trace-to-dataset
bridge requires the exact root `StrategicState`, recomputes its prompt,
profile, public-knowledge, and state fingerprints, accepts only complete
common-world evidence, and validates the frozen serving feature vocabulary.
Shards with incompatible representation/evaluator/gate versions cannot be
merged. Optional learned advisors use those same online encoders and never
receive a sampled opponent profile as root-observable belief.

## Policy synthesis and evaluation evidence

The runtime agent and the evaluation machinery share definitions and policy
contracts, but they have different authority:

```mermaid
flowchart LR
    DeckCorpus["Validated tournament decks"] --> Synthesis["Static policy synthesis"]
    Definitions["Definitions + DeckProfile"] --> Synthesis
    Synthesis --> Artifacts["Fingerprint-keyed policy + plan artifacts"]
    Artifacts --> Profiled["ProfiledArchetypePolicy"]
    Registry["Pinned policy registry/preset"] --> Schedule["ArenaManifest"]
    Profiled --> Schedule
    Schedule --> Jobs["Both-seat MatchJob schedule"]
    Jobs --> Results["Append-only validated JSONL"]
    Results --> Reports["Health, matchup, seat, telemetry, and strength reports"]
    Kaggle["Recorded CABT episodes"] --> Extract["t → t+1 replay extraction"]
    Extract --> Ladder["Partitioned episode/decision tables + ladder report"]
    Reports --> Evidence["Checked evaluation evidence"]
    Ladder --> Evidence
```

`policies/profile_synthesis.py` compiles a validated deck into a reviewable
`deck-policy.v1` payload, a static plan graph, and a human-readable plan. The
runtime `ProfiledArchetypePolicy` selects that payload by deck-content
fingerprint. Archetype names are display provenance only; this system is a
policies-layer way to scale reviewed opponents, not a named-deck branch in the
shared heuristic core.

`arena/` owns deterministic schedule construction, process execution,
watchdog/retry behavior, append-only result validation, and reports. A resume
loads the stored manifest and schedules only jobs without an authoritative
terminal attempt. It never rebuilds a schedule from current registry state.
Result reconciliation tolerates only the documented watchdog race and one torn
final JSONL line; other duplicates, foreign fingerprints, or corrupt rows are
errors.

`replays/` owns external episode acquisition, storage provenance, the recorded
decision alignment, partitioned extracts, archetype labels, and ladder
analysis. Replay results are observational evidence; they do not establish
counterfactual action quality and do not become live hidden-state inputs.

The frozen heuristic grind manifest is a separate evaluation contract. It
pins the `strategic` policy, eight decks, ten policy seeds, both seats, 520
games, exclusion of `strategic_search`, and the v2 NDJSON trace format. As in
the arena, policy RNG labels are reproducible but CABT match RNG is not
controlled.

## Validation architecture

```mermaid
flowchart TB
    Static["Default pytest: unit, effects, audits, heuristics, policies, search, learning, scenarios, arena, replays"]
    Drift["Domain/effect/policy-artifact drift checks"]
    Smoke["Live CABT smoke match"]
    Decision["Semantic decision lab + metamorphic/search differentials"]
    Legality["Small seat-swapped legality/telemetry matrix"]
    Grind["Frozen heuristic grind"]
    Arena["Identity-pinned tournament"]
    Replay["Replay/ladder analysis"]

    Static --> Drift --> Smoke --> Decision --> Legality
    Legality --> Grind
    Legality --> Arena
    Arena --> Evidence["Versioned checked evidence"]
    Replay --> Evidence
    Grind --> Evidence
```

Each catches a different failure class:

| Check | Primary protection |
| --- | --- |
| Unit/adversarial tests | Parser, schema, binding, heuristic, perspective-redaction, search, learning, and corpus invariants, including free-retreat normalization. |
| Recorded fixtures | Historical platform compatibility and index preservation. |
| Domain validation | Identity/CSV coverage, component/effect counts, and deck references. |
| Effect audit | Semantic coverage, opaque fragments, duplicate/conflicting parses. |
| Live smoke match | Installed engine drift and end-to-end observation/link behavior. |
| Semantic decision lab | Acceptable/forbidden semantic actions, candidate retention, metamorphic invariance, rescue/preservation, and zero harmful overrides. |
| Paired battle harness | Legal completion, seat balance, fallback causes, search/chance telemetry, latency, and policy callback integrity. CABT RNG remains explicitly uncontrolled. |
| Policy artifact check | Deterministic synthesis, plan-graph validity, exact deck binding, and checked manifest drift. |
| Arena suite/run | Schedule identity, strict resume, worker/watchdog behavior, append-only result integrity, health, matchup, seat, telemetry, and Bradley–Terry summaries. |
| Replay suite/pipeline | Rate limiting/retry contracts, `t -> t+1` action alignment, incremental deduplication, provenance, and ladder aggregation. |
| Heuristic grind | Baseline-only cross-style coverage plus v2 decision traces under one frozen 520-game schedule. |

Commands, ownership, promotion order, and evidence-interpretation rules are in
[testing_framework.md](testing_framework.md).

The contracts that carry a replay observation through to a promoted change --
the evidence ladder, the per-evidence-kind authority map, the case lifecycle,
and the precommitted promotion charter -- are in
[evidence_improvement_loop.md](evidence_improvement_loop.md). They enforce the
rule stated above: replay results are observational and cannot establish
counterfactual action quality.

## Extension points

### Adding a new CABT wire value

1. Confirm the public JSON value against engine source or paired web/API
   output.
2. Extend `cabt_protocol.py`.
3. Add or update the typed parser variant.
4. Regenerate the protocol fingerprint.
5. Add a recorded fixture and live coverage counter.

### Adding definition metadata

1. Decide whether the field is printed content owned by CSV or identity owned
   by CABT.
2. Add the field to the existing owning definition class.
3. Add an explicit normalization or narrow reviewed override when the printed
   encoding is incomplete, such as `n/a` meaning free retreat.
4. Add corpus-wide validation for the invariant rather than restoring a
   duplicate runtime catalog.
5. Include identity-affecting changes in link validation/fingerprinting.

### Adding Effect IR expressiveness

1. Add the smallest compositional value/node/rule extension that generalizes
   beyond one card.
2. Extend validation and canonical serialization.
3. Teach exact grammar rules to emit it.
4. Keep unmatched source spans opaque until complete.
5. Add goldens and corpus-wide metamorphic/adversarial checks.

### Adding a reviewed policy

Keep legality and policy failure separate:

1. Implement the `Policy` contract against `ParsedObservation`.
2. Use `ActionView` when runtime/definition/effect context is needed.
3. Return only CABT list positions in `Decision.selected_indices`.
4. Record scores, reasons, and diagnostics instead of mutating observations.
5. Add an explicit `PolicyRegistration`; notebook presence alone is not trust.
6. Test selection counts and registry/deck consistency under `tests/policies/`.

### Adding shared heuristics, search, or learning

Keep new structures in a consumer layer. They may reference:

- `choice_index` for actions;
- `ComponentReference`/effect IDs for semantics;
- `CardReference` for runtime instances;
- snapshot/event facts with explicit visibility/evidence.

They should not be added to `models.py` merely because they mention cards.
Training conversion must additionally authenticate its source trace/state and
keep teacher targets, card IDs, deck labels, fingerprints, and sampled hidden
worlds out of serving features.

## Architecture invariants

The short list worth memorizing:

1. CABT is the rules and legality authority.
2. `card_id` identifies a definition; `serial` distinguishes runtime copies.
3. Option/event array positions are never compacted.
4. Unknown future integers are preserved.
5. Definitions are strict; runtime parsing is lossless and diagnostic.
6. Attack identity uses `attack_id`; skill order is canonical and deterministic.
7. Ambiguous component links never cross card boundaries.
8. Effect IR describes semantics but does not execute them.
9. Derived facts never masquerade as observed events.
10. Consumers receive `ParsedObservation`; representation does not choose
    moves or repair invalid policy output.
11. Policy rankings are inspectable advice, never a replacement for CABT
    legality.
12. Knowledge, ledgers, rollout policies, and learned features are
    observer-scoped; private evidence is never merged across perspectives.
13. Search training examples authenticate the exact root strategic state and
    share the same feature vocabulary as online advisors.
14. Resource presence and deadline reachability are different facts; only the
    current CABT option surface can prove a present legal transition route.
15. Sample weight, represented mass, completed mass, validated mass, and
    paired agreement are never interchangeable coverage claims.
16. The opponent-list catalog is not closed-world; unresolved out-of-catalog
    probability stays explicit and cannot inherit rejected catalog mass.
17. Non-root native observations cannot become root feature input without a
    successful root-safe projection; synthetic projected observations are
    never submitted back to CABT.
18. Missing or uncontrolled native chance cannot justify an override, and
    analytic candidate-chance certificates have diagnostic authority only.
19. A whole-turn agenda is revisable state, not authority: it must rebind to
    current public evidence and legal transitions or invalidate explicitly.
20. Printed semantics can nominate a tactical probe, but only executed CABT
    evidence with successful cleanup may create a categorical line outcome.
21. Generated per-deck policies resolve by exact deck-content fingerprint;
    archetype display names never select runtime behavior.
22. Arena reports count only rows authenticated to the stored immutable
    manifest, and resume never derives a new schedule from registry state.
23. Policy seeds and schedule identities are reproducible; CABT battle RNG is
    uncontrolled and matched labels are not common-random-number evidence.
