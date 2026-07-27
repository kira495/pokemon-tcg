# Representation architecture

This document explains the system at a high level: where data comes from, which
layer owns each decision, and how the schema classes fit together. The
field-by-field reference is in [schema.md](schema.md).

## System goal

The repository is building a trustworthy representation substrate for
heuristics, search, and learning. It is not building a second Pokémon rules
engine.

CABT remains responsible for:

- evolving the authoritative game state;
- enforcing rules and card interactions;
- producing legal choices;
- executing selected choice indices;
- emitting public/redacted observations and event logs.

The Python representation is responsible for:

- decoding CABT without shifting or dropping information;
- reconciling static card definitions with the exact engine catalog;
- compiling printed effect language into inspectable semantic IR;
- connecting runtime identities to definitions and effects;
- surfacing uncertainty, provenance, and invariant failures before search uses
  the data.

## System context

```mermaid
flowchart LR
    subgraph Sources["Authoritative and evidentiary inputs"]
        Engine["CABT native engine"]
        Snapshot["Checked engine catalog JSON"]
        CSV["Printed card CSV"]
        Decks["Deck ID lists"]
    end

    subgraph Representation["pokemon_tcg_ai representation"]
        Protocol["Wire protocol"]
        Definitions["Static definitions"]
        Effects["Effect IR"]
        Runtime["Runtime snapshot + prompt + events"]
        Linker["Definition links"]
        Observation["ParsedObservation"]
    end

    subgraph Consumers["Current and future consumers"]
        Validation["Audits, fixtures, smoke tests"]
        Heuristics["Heuristic evaluators"]
        Search["Search"]
        Learning["Learning / policy"]
    end

    Engine -->|"observation JSON + legal options"| Protocol
    Snapshot --> Definitions
    CSV --> Definitions
    CSV --> Effects
    Definitions --> Effects
    Protocol --> Runtime
    Definitions --> Linker
    Effects --> Linker
    Runtime --> Linker
    Runtime --> Observation
    Linker --> Observation
    Decks --> Validation
    Observation --> Validation
    Observation -.-> Heuristics
    Observation -.-> Search
    Observation -.-> Learning
    Search -->|"selected choice indices"| Engine
```

Dashed consumer edges are architectural intent. The current branch contains
the representation and validation foundation, not the full search/learning
stack.

## The two construction pipelines

The system has one mostly-static pipeline and one per-observation runtime
pipeline. They meet only at the link layer.

```mermaid
flowchart TB
    subgraph Static["Startup / catalog construction"]
        EC["load_engine_catalog"] --> ER["EngineCatalog"]
        PCSV["Printed CSV"] --> Merge["load_card_db"]
        ER --> Merge
        Merge --> CD["Mapping: card_id → CardDefinition"]
        Merge --> EIR["Embedded SemanticEffect values"]
        CD --> DLI["build_definition_link_index"]
        EIR --> DLI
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
    EI["effect_ir.py"]
    EC["engine_catalog.py"]
    ES["effect_schema.py"]
    EG["effect_grammar/"]
    M["models.py"]
    CDB["card_db.py"]
    A["actions.py"]
    S["state.py"]
    EV["events.py"]
    L["links.py"]
    O["observation.py"]
    D["decks.py"]

    CP --> A
    CP --> EV
    CP --> M
    EI --> M
    EI --> ES
    EG --> ES
    ES --> CDB
    EC --> CDB
    M --> EC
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
```

There is a deliberate circular conceptual relationship between definitions and
Effect IR—definitions contain semantic effects, while the compiler needs
definition identity—but imports remain workable because `card_db` is the
construction layer and `effect_schema.load_raw_effect_records()` imports it
locally only for corpus audits.

## Authority boundaries

| Question | Authority | Representation class |
| --- | --- | --- |
| Is an action legal now? | CABT prompt | `SelectionPrompt.options` |
| Which option is selected? | Agent returns CABT list position | `ActionOption.choice_index` |
| What is the exact wire code? | CABT public protocol | `SelectType`, `OptionType`, `LogType`, etc. |
| What cards/attacks/skills exist? | Engine catalog reconciled with printed CSV | `CardDefinition`, `AttackDefinition`, `SkillDefinition` |
| Who owns an attack and in what order? | Engine `AllCard.attack_ids` | `AttackDefinition.card_id/component_index` |
| What are executable attack cost/base damage values? | Engine `AllAttack` | `cost_types`, `base_damage` |
| What was printed, including `+`/`×` notation? | Printed CSV | `PrintedDamage`, printed evidence fields |
| What does effect text mean? | Compiled descriptive IR with explicit confidence | `SemanticEffect` |
| What happened in this observation delta? | CABT logs | `ObservedEvent` |
| Which definition produced a runtime action/event? | Validated identity evidence | `DefinitionLink` |
| What is hidden? | CABT redaction/absence | `None`, redacted event types, unresolved links |
| What should the agent do? | Future heuristic/search/learning layers | Not represented here |

This table is the quickest way to decide where new data belongs.

## Static-definition architecture

### Source reconciliation

```mermaid
sequenceDiagram
    participant CSV as Printed CSV
    participant Catalog as EngineCatalog
    participant Merge as card_db
    participant Grammar as Effect compiler
    participant Output as CardDefinition map

    Merge->>CSV: Group rows by card_id
    Merge->>Catalog: Load fingerprinted cards/attacks
    Merge->>Merge: Compare card kind, HP, retreat, typing, traits
    Merge->>Catalog: Resolve attack ownership/order from card.attack_ids
    Merge->>Catalog: Resolve attack mechanics from global attacks
    Merge->>Merge: Match printed components to engine skills[] order
    Merge->>Grammar: Compile canonical component text
    Grammar-->>Merge: SemanticEffect + source identity
    Merge-->>Output: Frozen definitions + provenance + issues
```

Source choice is field-specific:

- Engine catalog owns executable mechanics and component order.
- Printed CSV owns printed notation and metadata the engine cannot express.
- Known source anomalies use narrow explicit overrides.
- Unacknowledged disagreement is a strict load error.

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
    Select --> Prompt["SelectionPrompt"]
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
  this player.
- `SelectionPrompt` is the exact legal decision surface.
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
`TurnStartEvent` is preferred evidence for turn ownership; the
`firstPlayer + turn` formula is retained as an explicitly derived fallback.

## Identity-link architecture

The link layer is the seam that makes static semantics usable by runtime
consumers without pretending CABT exposed more identity than it did.

```mermaid
flowchart LR
    Runtime["Runtime identity evidence"]
    Index["DefinitionLinkIndex"]
    Result["DefinitionLink"]

    Runtime --> AID["attackId"]
    Runtime --> CID["cardId + serial"]
    Runtime --> Pos["area + index"]
    Runtime --> Ctx["contextCard / effect"]
    Runtime --> Event["event source"]

    AID --> Index
    CID --> Index
    Pos --> Index
    Ctx --> Index
    Event --> Index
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
entries in engine `skills[]`, the component cannot be proven from the option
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

Two fingerprints travel through the system:

| Fingerprint | Covers |
| --- | --- |
| Engine catalog fingerprint | Static `AllCard`/`AllAttack` snapshot and source version. |
| Definition-link fingerprint | Canonical component identities and embedded Effect IR IDs. |

A recorded trace can therefore prove which wire protocol, static catalog, and
link mapping were used.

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

When search is implemented, its representation input should be:

```text
ParsedObservation
├── GameSnapshot                 current materialized state
├── SelectionPrompt              exact legal choices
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

## Validation architecture

```mermaid
flowchart LR
    Unit["Unit + adversarial tests"]
    Fixtures["Recorded Linux fixtures"]
    Domain["validate_domain.py"]
    EffectAudit["audit_effect_schema.py"]
    Smoke["Live CABT smoke match"]

    Unit --> Gate["Representation confidence"]
    Fixtures --> Gate
    Domain --> Gate
    EffectAudit --> Gate
    Smoke --> Gate
```

Each catches a different failure class:

| Check | Primary protection |
| --- | --- |
| Unit/adversarial tests | Local parser, schema, binding, and invariant regressions. |
| Recorded fixtures | Historical platform compatibility and index preservation. |
| Domain validation | Catalog/CSV reconciliation, component/effect identity counts, deck references. |
| Effect audit | Semantic coverage, opaque fragments, duplicate/conflicting parses. |
| Live smoke match | Installed engine drift and end-to-end observation/link behavior. |

## Extension points

### Adding a new CABT wire value

1. Confirm the public JSON value against engine source or paired web/API
   output.
2. Extend `cabt_protocol.py`.
3. Add or update the typed parser variant.
4. Regenerate the protocol fingerprint.
5. Add a recorded fixture and live coverage counter.

### Adding definition metadata

1. Decide whether CSV or engine is authoritative.
2. Add the field to the existing owning definition class.
3. Preserve both source values if disagreement is meaningful.
4. Add strict merge validation and a narrow acknowledged override if required.
5. Include identity-affecting changes in link validation/fingerprinting.

### Adding Effect IR expressiveness

1. Add the smallest compositional value/node/rule extension that generalizes
   beyond one card.
2. Extend validation and canonical serialization.
3. Teach exact grammar rules to emit it.
4. Keep unmatched source spans opaque until complete.
5. Add goldens and corpus-wide metamorphic/adversarial checks.

### Adding heuristics or search

Keep new structures in a consumer layer. They may reference:

- `choice_index` for actions;
- `ComponentReference`/effect IDs for semantics;
- `CardReference` for runtime instances;
- snapshot/event facts with explicit visibility/evidence.

They should not be added to `models.py` merely because they mention cards.

## Architecture invariants

The short list worth memorizing:

1. CABT is the rules and legality authority.
2. `card_id` identifies a definition; `serial` distinguishes runtime copies.
3. Option/event array positions are never compacted.
4. Unknown future integers are preserved.
5. Definitions are strict; runtime parsing is lossless and diagnostic.
6. Attack identity uses `attack_id`; skill order uses exact engine `skills[]`.
7. Ambiguous component links never cross card boundaries.
8. Effect IR describes semantics but does not execute them.
9. Derived facts never masquerade as observed events.
10. Search consumes `ParsedObservation`; representation does not choose moves.
