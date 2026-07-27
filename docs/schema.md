# Representation schema reference

This document is the detailed map of the data structures in
`src/pokemon_tcg_ai`. It describes the implementation that exists today, not a
future search or policy design. For the system-level view, read
[architecture.md](architecture.md).

The representation has four major families:

1. **Static definitions** — immutable facts about cards, attacks, skills, and
   compiled effects.
2. **Runtime observations** — one CABT state snapshot, its legal prompt, and
   its event delta.
3. **Identity links** — the bridge from runtime card/attack identities to
   static definition components and Effect IR.
4. **Diagnostics and provenance** — explicit issues, source authority,
   confidence, raw payloads, and fingerprints.

## Schema principles

These rules are as important as any individual field:

- **CABT owns legality and game execution.** These models describe what CABT
  exposed; they do not reimplement legal-action generation.
- **Printed data and engine data are reconciled, not silently blended.**
  Source authority and known mismatches remain visible.
- **Definitions and instances are different things.** `CardDefinition`
  describes a card ID; `CardInstance` and `PokemonInPlay` describe runtime
  objects with serials and locations.
- **Unknown wire values survive parsing.** A known numeric value becomes an
  enum; a future integer remains an integer instead of being coerced into a
  wrong member.
- **Hidden slots retain their positions.** A hidden card is represented by
  `None` inside the tuple, not removed from it.
- **Observed and derived facts remain distinguishable.**
- **Ambiguity is data.** A link with several plausible components remains
  `AMBIGUOUS`; it is never resolved by a display-name guess.
- **Semantic effects are descriptive and non-executable.** Effect IR describes
  meaning, activation, choices, operations, rules, and timing. CABT still
  executes the rules.
- **Raw input is retained near typed data.** Most runtime structures carry the
  original payload for debugging and forward compatibility.

All public schema dataclasses are frozen. A parsed observation is therefore a
value object: create a new value rather than mutating one in place.

## Identity model

Four identities coexist because they answer different questions:

| Identity | Shape | Meaning |
| --- | --- | --- |
| Card definition | `card_id` | Which printed/engine card is this? |
| Runtime card | `CardReference(card_id, serial, player_index)` | Which physical card instance in this match is this? |
| Definition component | `ComponentReference(card_id, kind, component_index, attack_id)` | Which attack, ability, play effect, attach effect, or rule on the card is this? |
| Legal choice/event position | `choice_index` / `sequence_index` | Where did this item occur in the current CABT payload? |

```mermaid
classDiagram
    class CardDefinition {
        int card_id
        tuple attacks
        tuple skills
        tuple semantic_effects
    }
    class AttackDefinition {
        int attack_id
        int component_index
        ComponentReference component_reference
    }
    class SkillDefinition {
        ComponentKind kind
        int component_index
        ComponentReference component_reference
    }
    class SemanticEffect {
        EffectSource source
        ActivationSpec activation
        EffectNode body
        str effect_id
    }
    class ComponentReference {
        int card_id
        ComponentKind kind
        int component_index
        int attack_id
        str stable_id
    }
    class CardReference {
        int card_id
        int serial
        int player_index
    }

    CardDefinition "1" *-- "*" AttackDefinition
    CardDefinition "1" *-- "*" SkillDefinition
    CardDefinition "1" *-- "*" SemanticEffect : card rules
    AttackDefinition "1" *-- "0..1" SemanticEffect
    SkillDefinition "1" *-- "0..1" SemanticEffect
    AttackDefinition --> ComponentReference
    SkillDefinition --> ComponentReference
    SemanticEffect --> ComponentReference : same stable identity
```

### Stable component IDs

- Attack: `card:{card_id}:attack-id:{attack_id}`
- Non-attack component:
  `card:{card_id}:{component_kind}:{component_index}`

Display names are intentionally absent. Renaming or localization must not
change identity.

For attacks, `attack_id` is the strongest identity. Attack ownership and order
come from the engine card catalog. For skills, CABT exposes only the owning
card and the order of `skills[]`; it does not expose a skill ID or `SkillType`.
Consequently, `component_index` means the exact engine `skills[]` position,
not printed CSV order and not per-kind order.

## CABT wire vocabulary

Source: `cabt_protocol.py`

The wire vocabulary is the lossless boundary around CABT JSON. It deliberately
does not assign strategy labels such as “good attack” or “setup action.”

### Protocol enums

| Enum | Values represented | Notes |
| --- | --- | --- |
| `SelectType` | 11 prompt shapes | Main, card, attached-card, energy, skill, attack, evolve, count, yes/no, and special-condition selections. |
| `SelectContext` | 49 contexts | Describes why CABT is asking for a selection. |
| `OptionType` | 17 option payload shapes | Drives which option dataclass parses the payload. |
| `AreaType` | 12 CABT areas | Wire locations such as deck, hand, active, bench, energy attachment, tool attachment, and looking. |
| `SpecialConditionType` | 5 selection values | CABT ordering for poison, burn, sleep, paralysis, and confusion. |
| `LogType` | 24 event kinds | Exact values emitted in `observation.logs`. |
| `GameResult` | `-1`, `0`, `1`, `2` | In progress, player 0 win, player 1 win, draw. |
| `FinishReason` | stable non-contiguous values | Prize completion, empty deck, no Active, card effect, or other. |

The exact member/value mapping is generated by
`cabt_protocol_manifest()`. `CABT_PROTOCOL_FINGERPRINT` hashes that manifest so
recorded fixtures and a running engine can prove they use the same contract.

For quick reference, the current public JSON values are:

```text
SelectType
  0 MAIN                   1 CARD
  2 ATTACHED_CARD          3 CARD_OR_ATTACHED_CARD
  4 ENERGY                 5 SKILL
  6 ATTACK                 7 EVOLVE
  8 COUNT                  9 YES_NO
 10 SPECIAL_CONDITION

OptionType
  0 NUMBER                 1 YES                     2 NO
  3 CARD                   4 TOOL_CARD               5 ENERGY_CARD
  6 ENERGY                 7 PLAY                    8 ATTACH
  9 EVOLVE                10 ABILITY                11 DISCARD
 12 RETREAT               13 ATTACK                 14 END
 15 SKILL                 16 SPECIAL_CONDITION

AreaType
  1 DECK                   2 HAND                    3 DISCARD
  4 ACTIVE                 5 BENCH                   6 PRIZE
  7 STADIUM                8 ENERGY                  9 TOOL
 10 PRE_EVOLUTION         11 PLAYER                 12 LOOKING

SpecialConditionType
  0 POISON                 1 BURN                    2 SLEEP
  3 PARALYZE               4 CONFUSE

GameResult
 -1 IN_PROGRESS            0 PLAYER_0_WIN            1 PLAYER_1_WIN
  2 DRAW

FinishReason
  0 NONE                   1 PRIZES_TAKEN            2 EMPTY_DECK
  3 NO_ACTIVE_POKEMON      4 CARD_EFFECT             9 OTHER

LogType
  0 SHUFFLE                1 HAS_BASIC_POKEMON       2 TURN_START
  3 TURN_END               4 DRAW                    5 DRAW_REVERSE
  6 MOVE_CARD              7 MOVE_CARD_REVERSE       8 SWITCH
  9 CHANGE                10 PLAY                   11 ATTACH
 12 EVOLVE                13 DEVOLVE                14 MOVE_ATTACHED
 15 ATTACK                16 HP_CHANGE              17 POISONED
 18 BURNED                19 ASLEEP                 20 PARALYZED
 21 CONFUSED              22 COIN                   23 RESULT
```

`SelectContext` is the larger “why is CABT asking?” vocabulary:

```text
 0 MAIN                         1 SETUP_ACTIVE_POKEMON
 2 SETUP_BENCH_POKEMON          3 SWITCH
 4 TO_ACTIVE                    5 TO_BENCH
 6 TO_FIELD                     7 TO_HAND
 8 DISCARD                      9 TO_DECK
10 TO_DECK_BOTTOM              11 TO_PRIZE
12 NOT_MOVE                    13 DAMAGE_COUNTER
14 DAMAGE_COUNTER_ANY          15 DAMAGE
16 REMOVE_DAMAGE_COUNTER       17 HEAL
18 EVOLVES_FROM                19 EVOLVES_TO
20 DEVOLVE                     21 ATTACH_FROM
22 ATTACH_TO                   23 DETACH_FROM
24 LOOK                        25 EFFECT_TARGET
26 DISCARD_ENERGY_CARD         27 DISCARD_TOOL_CARD
28 SWITCH_ENERGY_CARD          29 DISCARD_CARD_OR_ATTACHED_CARD
30 DISCARD_ENERGY              31 TO_HAND_ENERGY
32 TO_DECK_ENERGY              33 SWITCH_ENERGY
34 SKILL_ORDER                 35 ATTACK
36 DISABLE_ATTACK              37 EVOLVE
38 DRAW_COUNT                  39 DAMAGE_COUNTER_COUNT
40 REMOVE_DAMAGE_COUNTER_COUNT 41 IS_FIRST
42 MULLIGAN                    43 ACTIVATE
44 FIRST_EFFECT                45 MORE_DEVOLVE
46 COIN_HEAD                   47 AFFECT_SPECIAL_CONDITION
48 RECOVER_SPECIAL_CONDITION
```

Important encoding rule:

- `SelectType` and `SelectContext` are shifted when CABT serializes API JSON
  because the engine enums contain a `None` sentinel.
- `OptionType`, `AreaType`, `SpecialConditionType`, `LogType`, and
  `FinishReason` are emitted without that offset.
- The Python enum values are already the public JSON values. Callers should not
  add or subtract offsets.

### Forward-compatible wire aliases

The aliases `WirePlayerIndex`, `WireEnergyType`, `WireSelectType`,
`WireSelectContext`, `WireOptionType`, `WireAreaType`, `WireLogType`, and
similar aliases mean:

```text
known enum member | unknown integer | sometimes None
```

`decode_wire_enum()` and the domain-specific decode helpers return the enum
for known values and preserve a future integer unchanged. This is deliberate;
unknown does not mean invalid.

### Wire and domain location types are not interchangeable

`AreaType` is CABT's numeric selection/event vocabulary. `Zone` is the
runtime card-location vocabulary used by snapshots.

`Zone` contains physical or observation-scoped locations:

```text
active, bench, hand, deck, discard, prize, stadium,
energy, tool, pre_evolution, looking, unknown
```

It does not contain strategic aggregates such as “in play,” and it does not
contain engine-internal resolution pseudo-areas.

## Engine catalog snapshot

Source: `engine_catalog.py`

The checked-in JSON snapshot is a reproducible, license-safe copy of CABT's
static `AllCard` and `AllAttack` output.

### Catalog enums

| Class | Purpose |
| --- | --- |
| `EngineCardType` | Exact engine card category: Pokémon, Item, Tool, Supporter, Stadium, Basic Energy, or Special Energy. |
| `EnginePokemonType` | Non-Pokémon, ordinary Pokémon, Pokémon Item/fossil, ex, or Mega ex. |
| `EngineEvolutionType` | Non-Pokémon, Basic, Stage 1, or Stage 2. |

```text
EngineCardType
  POKEMON, ITEM, TOOL, SUPPORTER, STADIUM, BASIC_ENERGY, SPECIAL_ENERGY

EnginePokemonType
  NOT_POKEMON, NORMAL, POKEMON_ITEM, EX, MEGA_EX

EngineEvolutionType
  NOT_POKEMON, BASIC, STAGE_1, STAGE_2
```

### Catalog records

| Class | Fields | Role |
| --- | --- | --- |
| `EngineSkillRecord` | `name`, `text` | One entry in engine `skills[]`. There is no ID or skill type. |
| `EngineAttackRecord` | `attack_id`, `name`, `text`, `damage`, `energies`, `raw_energy_indices` | Executable attack mechanics keyed by globally stable attack ID. |
| `EngineCardRecord` | `card_id`, `name`, `card_type`, `pokemon_type`, `evolution_type`, `retreat_cost`, `hp`, `weakness`, `resistance`, `energy_type`, stage/trait booleans, `evolves_from`, `skills`, `attack_ids` | Card ownership and component ordering. `attack_ids` links into `EngineCatalog.attacks`. |
| `EngineCatalog` | `schema_version`, `fingerprint`, `source`, `cards`, `attacks` | Immutable validated catalog with source/header hashes and lookup maps. |

`EngineCatalogError` is fatal: malformed catalog data should not enter the
merged definition layer.

## Static card-definition schema

Sources: `models.py`, `card_db.py`

The production card database is:

```python
dict[int, CardDefinition]  # key equals CardDefinition.card_id
```

It is built by strictly reconciling `data/EN_Card_Data.csv` with the checked
engine catalog.

```mermaid
flowchart LR
    CSV["Printed CSV rows"] --> Merge["load_card_db_with_audit"]
    Catalog["EngineCatalog snapshot"] --> Merge
    Grammar["Effect compiler"] --> Merge
    Merge --> Cards["Mapping: card_id → CardDefinition"]
    Merge --> Audit["CardDatabaseAudit"]
    Cards --> Evolution["EvolutionGraph"]
    Cards --> Links["DefinitionLinkIndex"]
```

### Definition vocabulary

| Class | Meaning |
| --- | --- |
| `CardKind` | Pokémon, Energy, Trainer, or unknown. |
| `PlayerIndex` | Fixed absolute CABT player identity: player 0 or player 1. |
| `PokemonStage` | Basic, Stage 1, Stage 2, or not a Pokémon. `level` maps the three stages to `0/1/2`. |
| `TrainerKind` | Item, Supporter, Stadium, Tool, or not a Trainer. Tool is not treated as Item. |
| `EnergyType` | Canonical energy identity shared across CSV symbols, engine masks, and dense observation indices. |
| `CardTrait` | ex, Mega ex, Tera, Ace Spec, or Pokémon Item/fossil. |
| `ComponentKind` | Attack, ability, play effect, attach effect, Tera rule, card rule, or unknown. |
| `StatusCondition` | Compatibility vocabulary for asleep, burned, confused, paralyzed, and poisoned. |
| `BadStatus` | The mutually exclusive CABT subset: asleep, paralyzed, or confused. |
| `TurnPlayerSource` | Provenance for turn ownership: TurnStart log, parity formula, setup, or unknown. |
| `PrintedDamageKind` | None, fixed, multiplier, plus, minus, or unknown notation. |
| `DefinitionSource` | Which authority supplied a reconciled field: CSV, engine catalog, or an explicit override. |
| `DefinitionIssueSeverity` | Warning or error. |

Current members:

```text
CardKind
  POKEMON, ENERGY, TRAINER, UNKNOWN

PlayerIndex
  PLAYER_0, PLAYER_1

PokemonStage
  BASIC, STAGE_1, STAGE_2, NOT_POKEMON

TrainerKind
  ITEM, SUPPORTER, STADIUM, TOOL, NOT_TRAINER

EnergyType
  COLORLESS, GRASS, FIRE, WATER, LIGHTNING, PSYCHIC, FIGHTING,
  DARKNESS, METAL, DRAGON, ANY, PSYCHIC_DARKNESS, UNKNOWN

Zone
  ACTIVE, BENCH, HAND, DECK, DISCARD, PRIZE, STADIUM, ENERGY,
  TOOL, PRE_EVOLUTION, LOOKING, UNKNOWN

StatusCondition
  ASLEEP, BURNED, CONFUSED, PARALYZED, POISONED

BadStatus
  ASLEEP, PARALYZED, CONFUSED

TurnPlayerSource
  TURN_START_LOG, TURN_FORMULA, SETUP, UNKNOWN

ComponentKind
  ATTACK, ABILITY, PLAY_EFFECT, ATTACH_EFFECT, TERA_RULE,
  CARD_RULE, UNKNOWN

CardTrait
  EX, MEGA_EX, TERA, ACE_SPEC, POKEMON_ITEM

PrintedDamageKind
  NONE, FIXED, MULTIPLIER, PLUS, MINUS, UNKNOWN

DefinitionSource
  PRINTED_CSV, ENGINE_CATALOG, PRINTED_CSV_OVERRIDE,
  ENGINE_SOURCE_OVERRIDE
```

### Energy representations

There are three input encodings and one canonical identity:

| Source | Example | Conversion |
| --- | --- | --- |
| Printed CSV | `{R}`, `{P}`, `●` | `EnergyType.from_symbol()` |
| Engine source | bit mask | `EnergyType.from_engine_mask()` |
| CABT JSON | dense integer index | `EnergyType.from_dense_index()` / `decode_dense_energy()` |
| Canonical domain | `EnergyType.FIRE`, etc. | Used in definitions and snapshots |

`WireEnergyType = EnergyType | int` retains future dense indices. The known
lossy engine case `Psychic|Darkness → Colorless` is handled as an explicit
source override, not silently accepted.

### `ComponentReference`

Fields:

| Field | Meaning |
| --- | --- |
| `card_id` | Owning definition. |
| `kind` | Semantic component family. |
| `component_index` | Exact position in the appropriate engine-backed component sequence. |
| `attack_id` | Present for attacks; absent otherwise. |

`stable_id` generates the identity format described above.

### `PrintedDamage`

| Field | Meaning |
| --- | --- |
| `raw` | Original printed notation such as `30×` or `120+`. |
| `amount` | Printed numeric coefficient/base when recoverable. |
| `kind` | How the printed amount is modified. |

This remains separate from `AttackDefinition.base_damage`. CABT's executable
integer damage cannot represent the printed `+`, `-`, or `×` marker.

### `EnergyCost`

`units` is the ordered tuple of required energy units. Derived accessors expose
`total`, non-Colorless `typed` units, `colorless_count`, and printable
`symbols`.

### `AttackDefinition`

One attack belonging to one `CardDefinition`.

| Field group | Fields | Meaning |
| --- | --- | --- |
| Identity/order | `attack_id`, `card_id`, `component_index` | Global engine attack ID, owning card, and order within that card. |
| Compatibility/printed form | `name`, `cost`, `damage`, `effect` | Convenient canonical/legacy string fields. |
| Structured mechanics | `cost_types`, `printed_damage`, `base_damage` | Canonical cost, printed notation, and CABT executable base damage. |
| Source copies | `printed_effect`, `engine_name`, `engine_effect` | Evidence retained from both authorities. |
| Provenance | `name_source`, `mechanics_source`, `effect_source` | Selected authority per field family. |
| Semantics | `semantic_effects` | Usually zero or one compiled `SemanticEffect`. |
| Diagnostics | `issues` | Component-local reconciliation findings. |

Useful properties include `energy_cost`, `cost_symbols`, `clean_name`, and
`component_reference`.

### `SkillDefinition`

One exact engine `skills[]` entry. It represents abilities, Trainer play
effects, and Special Energy attach effects without inventing a new parallel
schema.

| Field group | Fields | Meaning |
| --- | --- | --- |
| Identity/order | `card_id`, `component_index`, `kind` | Owning card, exact engine `skills[]` index, and reconciled semantic kind. |
| Engine form | `name`, `text` | Canonical engine-facing skill content. |
| Printed evidence | `printed_name`, `printed_text`, `printed_component_index` | Original CSV component and its printed ordering. |
| Provenance | `kind_source`, `mechanics_source`, `text_source` | Authority selected for each concern. |
| Semantics | `semantic_effects` | Compiled Effect IR for the component. |
| Diagnostics | `issues` | Component-local merge findings. |

`component_reference` returns the stable definition identity when `card_id` is
available.

### `CardDefinition`

The complete immutable definition for a card ID.

| Field group | Fields |
| --- | --- |
| Printed identity | `card_id`, `name`, `stage_label`, `rule`, `category`, `previous_stage`, `expansion`, `collection_no` |
| Printed/mechanical stats | `hp`, `card_type`, `weakness`, `resistance`, `retreat` |
| Components | `attacks`, `skills`, card-level `semantic_effects` |
| Canonical classification | `card_kind`, `pokemon_stage_value`, `trainer_kind_value`, `traits` |
| Energy typing | `energy_type_value`, `engine_energy_type_value`, `energy_type_source`, `printed_energy_types` |
| Evolution/combat typing | `evolves_from`, `weakness_type`, `resistance_type` |
| Provenance/diagnostics | `catalog_issues`, `engine_catalog_fingerprint`, `mechanics_source` |

Derived properties provide the common query surface:

- `kind`, `pokemon_stage`, `stage_level`, `trainer_kind`, `energy_type`
- `is_pokemon`, `is_basic_pokemon`, `is_stage1`, `is_stage2`
- `is_energy`, `is_basic_energy`, `is_special_energy`
- `is_trainer`, `is_item`, `is_supporter`, `is_stadium`, `is_tool`
- `is_ex`, `is_mega_ex`, `is_tera`, `is_ace_spec`
- `can_be_pokemon_in_play`, `prize_worth`, `has_ability`
- `all_effect_text` for broad text inspection, not semantic reasoning

### Definition diagnostics and audits

`DefinitionIssue` contains:

```text
code, message, path, severity, csv_value, engine_value, acknowledged
```

An acknowledged warning is a known source anomaly; it is not silently erased.
An unacknowledged error makes strict loading fail with
`CardDatabaseMergeError`.

`CardDatabaseAudit` contains `csv_cards`, `engine_cards`, `merged_cards`,
`attacks`, `skills`, `semantic_effects`, `engine_catalog_fingerprint`, and
`issues`. Its `errors` and `warnings` properties partition the findings.

### Evolution schema

| Class | Meaning |
| --- | --- |
| `EvolutionLink` | `parent_name`, `child_card_id`, `child_name`, `child_stage`, and every resolved `parent_card_ids` entry sharing that name. |
| `EvolutionGraph` | Immutable `children_by_parent_name` and `children_by_parent_card_id` indexes. |

The graph is definition metadata. It does not decide whether an evolution is
currently legal; CABT's prompt does that.

## Runtime snapshot schema

Sources: `models.py`, `state.py`

```mermaid
classDiagram
    class GameSnapshot {
        int turn
        tuple players
        PlayerIndex decision_player_index
        PlayerIndex view_player_index
        PlayerIndex turn_player_index
        TurnUsageSnapshot turn_usage
        tuple stadium
        GameResult result
    }
    class PlayerSnapshot {
        PlayerIndex index
        tuple active_slots
        tuple bench
        tuple hand
        tuple prize
        tuple discard
        int hand_count
        int deck_count
    }
    class PokemonInPlay {
        int card_id
        int serial
        int hp
        int max_hp
        tuple energies
        tuple energy_cards
        tuple tools
        tuple evolution_stack
        SpecialConditions special_conditions
    }
    class CardInstance {
        int card_id
        int serial
        Zone zone
        int zone_index
        CardReference attached_to
    }
    class SpecialConditions {
        BadStatus bad_status
        bool poisoned
        bool burned
    }

    GameSnapshot "1" *-- "2" PlayerSnapshot
    GameSnapshot "1" *-- "0..1" TurnUsageSnapshot
    GameSnapshot "1" *-- "*" CardInstance : stadium/looking
    PlayerSnapshot "1" *-- "0..1" PokemonInPlay : Active slot
    PlayerSnapshot "1" *-- "*" PokemonInPlay : Bench slots
    PlayerSnapshot "1" *-- "*" CardInstance : zones
    PokemonInPlay "1" *-- "*" CardInstance : attachments/evolution
    PokemonInPlay "1" *-- "1" SpecialConditions
```

### `CardReference`

Minimal runtime identity:

| Field | Meaning |
| --- | --- |
| `card_id` | Definition ID when visible. |
| `serial` | Match-local physical-card identity when exposed. |
| `player_index` | CABT player identity when exposed. |

A reference intentionally does not include a zone. Events may refer to the same
physical card while it moves.

### `CardInstance`

One visible runtime card in a zone or attachment array.

| Field group | Fields | Meaning |
| --- | --- | --- |
| Identity | `card_id`, `serial`, `player_index` | Runtime card identity. |
| Location | `zone`, `zone_index` | Exact outer array and position. |
| Attachment host | `attached_to`, `host_zone`, `host_index` | Present for Energy, Tool, and pre-evolution attachments. |
| Evidence | `raw` | Original CABT object. |

`reference` projects to `CardReference`; `id` is a compatibility alias for
`card_id`.

### `SpecialConditions`

CABT's legal status product is not a free-form set:

- `bad_status`: at most one of `ASLEEP`, `PARALYZED`, or `CONFUSED`
- `poisoned`: independent boolean
- `burned`: independent boolean

`all` returns the compatibility `frozenset[StatusCondition]`. Parsing reports a
snapshot issue if CABT ever exposes multiple mutually exclusive bad statuses.

### `PokemonInPlay`

| Field group | Fields |
| --- | --- |
| Identity/location | `card_id`, `name`, `serial`, `player_index`, `zone`, `index` |
| Combat state | `hp`, `max_hp`, `appeared_this_turn`, `special_conditions` |
| Effective energy | `energies` |
| Physical attachments | `energy_cards`, `tools`, `evolution_stack` |
| Evidence | `raw` |

Important distinction: `energies` are effective energy units after CABT's
effects; `energy_cards` are physical attached cards. A single special Energy
card can therefore contribute multiple entries to `energies`.

Derived properties expose damage, effective energy counts/indices, visible
attachments, statuses, and Active/Bench predicates.

### `PlayerSnapshot`

| Field | Meaning |
| --- | --- |
| `index` | Fixed absolute player identity, never “us” or “opponent.” |
| `active_slots` | Zero/one positional Active slot; a hidden occupied slot can be `None`. |
| `bench` | Positional tuple preserving hidden entries. |
| `bench_max` | Current CABT Bench capacity. |
| `hand` | Positional cards, or `None` when the entire hand is hidden. |
| `hand_count` | Public count even if `hand` is hidden. |
| `deck_count` | Public remaining deck count. |
| `prizes_left` | Count derived from the positional Prize array. |
| `discard`, `prize`, `deck` | Zone arrays; hidden elements remain `None`, and a fully unavailable deck is `None`. |
| `active_special_conditions` | CABT reports status at player level; the parser also attaches it to the visible Active Pokémon. |
| `raw` | Original player object. |

Accessors such as `hand_cards`, `prize_cards`, and `visible_bench` filter
hidden values only for convenience. Index-sensitive code must use the original
tuples.

### `TurnUsageSnapshot`

Captures turn-scoped engine flags:

```text
first_player, supporter_played, stadium_played,
energy_attached, retreated, turn_action_count
```

It is observed usage state, not a policy ledger.

### `GameSnapshot`

| Field | Meaning |
| --- | --- |
| `turn` | CABT turn number. |
| `players` | Exactly two fixed-index `PlayerSnapshot` values. |
| `decision_player_index` | Player CABT is currently asking to act. |
| `view_player_index` | Perspective used for `us`/`opponent`; currently the decision player. |
| `first_player_index` | Setup result when known. |
| `turn_player_index` | Actual current turn owner from `TurnStart`, or checked parity fallback. |
| `turn_player_source` | `TURN_START_LOG`, `TURN_FORMULA`, `SETUP`, or `UNKNOWN`. |
| `turn_usage` | Current once-per-turn usage flags. |
| `stadium`, `looking` | Observation-level positional card zones. |
| `result` | Typed known `GameResult`, future integer, or absent. |
| `issues` | Non-destructive parsing/invariant findings. |
| `raw` | Original `current` object. |

`decision_player_index`, `view_player_index`, and `turn_player_index` answer
different questions and must not be collapsed. During effect resolution, the
decision player may differ from the player whose turn it is.

## Legal prompt and option schema

Source: `actions.py`

```mermaid
classDiagram
    class SelectionPrompt {
        SelectType select_type
        SelectContext context
        tuple options
        int min_count
        int max_count
        mapping context_card
        mapping effect
        tuple deck
        str protocol_fingerprint
    }
    class ActionOption {
        int choice_index
        OptionType option_type
        tuple issues
        any raw
    }
    SelectionPrompt "1" *-- "*" ActionOption
    ActionOption <|-- CardOption
    ActionOption <|-- PlayOption
    ActionOption <|-- AttachOption
    ActionOption <|-- EvolveOption
    ActionOption <|-- AbilityOption
    ActionOption <|-- AttackOption
    ActionOption <|-- SkillOption
    ActionOption <|-- UnknownOption
```

### `ProtocolIssue`

Non-destructive diagnostic with `code`, `message`, structural `path`, and
`raw_value`.

### `ActionOption`

Every option inherits:

```text
choice_index, option_type, raw, issues
```

`choice_index` is the only value sent back to CABT as a selection. `raw_type`
returns the original numeric value, while `is_known_type` distinguishes enum
members from preserved future integers.

### Option variants

| Class | Additional payload | Meaning |
| --- | --- | --- |
| `NumberOption` | `number` | Choose a count. |
| `YesOption` | none | Choose yes. |
| `NoOption` | none | Choose no. |
| `CardOption` | `area`, `area_index`, `player_index` | Choose a positional card. |
| `ToolCardOption` | card location plus `tool_index` | Choose one attached Tool card. |
| `EnergyCardOption` | card location plus `energy_index` | Choose one physical attached Energy card. |
| `EnergyOption` | location, `energy_index`, `count` | Choose effective energy units, not cards. |
| `PlayOption` | `hand_index` | Play the card at an exact hand position. |
| `AttachOption` | source `card_area/card_index`, target `in_play_area/in_play_index` | Attach a card to a Pokémon. |
| `EvolveOption` | source `evolution_area/evolution_index`, target `in_play_area/in_play_index` | Evolve a Pokémon. |
| `AbilityOption` | `area`, `area_index` | Activate a component on an in-play card. |
| `DiscardOption` | `area`, `area_index` | Discard a positional card. |
| `RetreatOption` | none | Perform CABT's legal retreat action. |
| `AttackOption` | `attack_id` | Use the globally identified attack. |
| `EndOption` | none | End the current main action phase/turn as CABT defines it. |
| `SkillOption` | `card_id`, `serial` | Choose a skill-order source card; CABT exposes no component ID. |
| `SpecialConditionOption` | `special_condition_type` | Choose a special condition. |
| `UnknownOption` | `reason` | Preserve an unknown type or malformed outer shape. |

`LegalActionOption` is the union of all variants.

### `SelectionPrompt`

| Field | Meaning |
| --- | --- |
| `select_type` | Shape of the requested selection. |
| `context` | Why CABT requests it. |
| `min_count`, `max_count` | Selection cardinality contract. |
| `remain_damage_counter`, `remain_energy_cost` | CABT resolution counters. |
| `context_card` | Source card object when CABT supplies one, notably activation contexts. |
| `effect` | Card whose effect is currently resolving. |
| `deck` | Exposed deck/search candidates, preserving positions. |
| `options` | Position-stable typed legal choices. |
| `protocol_schema_version`, `protocol_fingerprint` | Contract provenance. |
| `issues`, `raw` | Diagnostics and original prompt. |

`validate_selection()` checks a proposed list of choice indices against bounds,
uniqueness, and prompt cardinality. It does not independently decide game
legality.

## Runtime event schema

Source: `events.py`

Every CABT log entry becomes exactly one `ObservedEvent` variant. Unknown log
types become `UnknownEvent`; redacted event forms remain explicit.

### Shared event fields

`RuntimeEvent` contains:

```text
sequence_index, log_type, raw, issues, evidence, visibility
```

- `sequence_index` preserves order within the observation delta.
- `evidence` is `OBSERVED` or `DERIVED`.
- `visibility` is `VISIBLE`, `REDACTED`, or `UNKNOWN`.
- `raw_type` returns the original numeric log type.

`EvidenceKind` distinguishes directly `OBSERVED` events/facts from conservative
`DERIVED` facts. `EventVisibility` records whether the event identity is
`VISIBLE`, `REDACTED`, or not understood.

### Event variants

| Class | Payload | Meaning |
| --- | --- | --- |
| `ShuffleEvent` | `player_index` | CABT reports a shuffle; it does not report a zone. |
| `HasBasicPokemonEvent` | `player_index`, `has_basic_pokemon` | Setup/mulligan evidence. |
| `TurnStartEvent`, `TurnEndEvent` | player | Turn boundary. |
| `DrawEvent` | player, `card` | Visible draw. |
| `DrawRedactedEvent` | player | Draw whose identity is hidden. |
| `MoveCardEvent` | player, `card`, `from_area`, `to_area` | Visible zone movement. |
| `MoveCardRedactedEvent` | player, areas | Movement with hidden card identity. |
| `SwitchEvent` | player, `active_card`, `bench_card` | Active/Bench swap. |
| `ChangeEvent` | player, `before`, `after` | CABT change event. |
| `PlayEvent` | player, `card` | Card played. |
| `AttachEvent` | player, `card`, `target` | Card attached to target. |
| `EvolveEvent` | player, `card`, `target` | Evolution placed on target. |
| `DevolveEvent` | player, `card`, `target` | Devolution event. |
| `MoveAttachedEvent` | player, `card`, `before`, `after` | Attachment changes host. |
| `AttackEvent` | player, `card`, `attack_id` | Attack use with exact definition identity. |
| `HpChangeEvent` | player, `card`, `value`, `put_damage_counter` | HP/damage-counter change. |
| `SpecialConditionEvent` | `player_index`, `card`, `is_recover`, `condition` | Shared base schema for all five condition events. |
| `PoisonedEvent`, `BurnedEvent`, `AsleepEvent`, `ParalyzedEvent`, `ConfusedEvent` | inherited fields including `is_recover`; each fixes its condition | Apply or recover a condition. |
| `CoinEvent` | player, `head` | Coin result. |
| `ResultEvent` | `result`, `reason` | Terminal result plus finish reason; `winner_index` is derived. |
| `UnknownEvent` | `reason` | Lossless fallback for unknown/malformed events. |

`ObservedEvent` is the union of these variants. There is intentionally no
invented observed knockout or prize-taken event; such facts would need an
explicit derived layer with evidence.

## Composed observation schema

Source: `observation.py`

`parse_observation()` is the public composition point.

```mermaid
classDiagram
    class ParsedObservation {
        GameSnapshot snapshot
        SelectionPrompt prompt
        tuple events
        str search_begin_input
        ObservationLinks definition_links
        tuple derived_facts
        tuple issues
        mapping raw
    }
    class ObservationIssue {
        str layer
        str code
        tuple path
        any raw_value
    }
    class DerivedFact {
        str kind
        any value
        str source
        EvidenceKind evidence
    }
    ParsedObservation "1" *-- "0..1" GameSnapshot
    ParsedObservation "1" *-- "0..1" SelectionPrompt
    ParsedObservation "1" *-- "*" RuntimeEvent
    ParsedObservation "1" *-- "1" ObservationLinks
    ParsedObservation "1" *-- "*" ObservationIssue
    ParsedObservation "1" *-- "*" DerivedFact
```

### `ParsedObservation`

| Field | Meaning |
| --- | --- |
| `snapshot` | Parsed `current`, or `None` if absent/unparseable. |
| `prompt` | Parsed `select`, or `None`. |
| `events` | Typed event delta from `logs`. |
| `search_begin_input` | Opaque engine token. It must be passed through, never interpreted by the representation layer. |
| `definition_links` | Runtime-to-definition and Effect IR links. |
| `raw` | Entire input observation. |
| `derived_facts` | Conservative facts explicitly marked derived. |
| `issues` | Diagnostics lifted from prompt, state, events, links, and cross-layer checks. |

Convenience accessors partition `visible_events` and `redacted_events`.

### `ObservationIssue`

Normalizes diagnostics across representation layers:

```text
layer, code, message, path, raw_value
```

The `layer` tells consumers whether the issue came from `prompt`, `snapshot`,
`event`, `link`, or cross-layer `observation` validation.

### `DerivedFact`

Contains `kind`, `value`, human-readable `source`, and
`EvidenceKind.DERIVED`. Currently the parity-derived turn player is the main
example. Derived facts are not appended to the observed event tuple.

## Runtime-to-definition link schema

Source: `links.py`

The link layer does not duplicate card definitions or Effect IR. It indexes
existing objects and records what a runtime identity proves.

```mermaid
classDiagram
    class DefinitionLinkIndex {
        mapping cards
        mapping components_by_card
        mapping attacks_by_id
        str catalog_fingerprint
        str link_fingerprint
        int effect_count
    }
    class ComponentCandidate {
        ComponentReference reference
        str name
        tuple effect_ids
    }
    class DefinitionLink {
        LinkRole role
        LinkStatus status
        CardReference runtime_card
        int definition_card_id
        tuple candidates
        tuple evidence
        tuple issues
    }
    class ObservationLinks {
        str catalog_fingerprint
        str link_fingerprint
        DefinitionLink prompt_context
        DefinitionLink prompt_effect
        tuple options
        tuple events
    }
    DefinitionLinkIndex "1" *-- "*" ComponentCandidate
    DefinitionLink "*" --> "*" ComponentCandidate
    ObservationLinks "1" *-- "*" DefinitionLink
    ComponentCandidate --> ComponentReference
    DefinitionLink --> CardReference
```

### Link enums

| Enum | Members | Meaning |
| --- | --- | --- |
| `LinkStatus` | `EXACT`, `AMBIGUOUS`, `CARD_ONLY`, `UNRESOLVED`, `NOT_APPLICABLE` | Resolution strength. |
| `LinkRole` | prompt context/effect, option subject/target, event source | Why this runtime identity is being linked. |
| `LinkEvidence` | attack ID, card ID/serial, area index, context/effect card, engine order, event card/attack ID | Evidence used; useful for debugging and confidence logic. |

```text
LinkStatus
  EXACT, AMBIGUOUS, CARD_ONLY, UNRESOLVED, NOT_APPLICABLE

LinkRole
  PROMPT_CONTEXT, PROMPT_EFFECT, OPTION_SUBJECT, OPTION_TARGET, EVENT_SOURCE

LinkEvidence
  ATTACK_ID, CARD_ID, CARD_SERIAL, AREA_INDEX, CONTEXT_CARD, EFFECT_CARD,
  ENGINE_COMPONENT_ORDER, EVENT_ATTACK_ID, EVENT_CARD
```

### `ComponentCandidate`

Pairs a stable `ComponentReference` with its display `name` and zero or more
semantic `effect_ids`. `name` is for inspection, never identity.

### `DefinitionLink`

| Field | Meaning |
| --- | --- |
| `role`, `path` | Semantic role and exact location in the observation. |
| `status` | Resolution strength. |
| `runtime_card` | Runtime identity when available. |
| `definition_card_id` | Exact owning card definition when known. |
| `candidates` | Compatible definition components. |
| `evidence` | Facts supporting the result. |
| `issues` | Link-specific diagnostics. |

Hard invariants enforced in `__post_init__`:

- one candidate implies `EXACT`;
- more than one candidate implies `AMBIGUOUS`;
- every candidate belongs to `definition_card_id`;
- an ambiguous candidate set can never span cards.

`exact_component` returns the sole candidate only for an exact link.

### Position wrappers

| Class | Meaning |
| --- | --- |
| `OptionDefinitionLink` | Wraps `choice_index` and its `DefinitionLink`, preserving legal-option order. |
| `EventDefinitionLink` | Wraps `sequence_index` and its `DefinitionLink`, preserving event order. |

### `ObservationLinks`

Contains links for:

- `prompt_context`
- `prompt_effect`
- every legal option
- every event

It also carries the engine `catalog_fingerprint` and deterministic
`link_fingerprint`, making trace-to-definition compatibility inspectable.

### `DefinitionLinkIndex`

Immutable indexes:

| Field | Meaning |
| --- | --- |
| `cards` | Exact static catalog used to build the index. |
| `components_by_card` | Every `ComponentCandidate` grouped by owner. |
| `attacks_by_id` | Exact attack lookup, including copied-attack cases. |
| `catalog_fingerprint` | Engine catalog identity. |
| `link_fingerprint` | Hash of canonical component/effect identities. |
| `effect_count` | Number of validated embedded semantic effects. |

`build_definition_link_index()` rejects:

- card mapping-key/owner mismatches;
- attack ID or order drift;
- skill owner, kind, or engine-order drift;
- Effect IR sources that do not identify their containing component;
- duplicate component references, attack IDs, or effect IDs;
- mixed engine catalog fingerprints.

`DefinitionLinkIndexError` carries all link issues instead of failing at only
the first mismatch.

### Resolution behavior

| Runtime evidence | Result |
| --- | --- |
| `AttackOption.attack_id` or `AttackEvent.attack_id` | Exact attack, even if a different Pokémon copied it. |
| `AbilityOption(area, index)` | Exact card; exact ability when the card has one compatible component. Stadium activation also permits its play-effect component. |
| `SkillOption(card_id, serial)` | Exact card, but potentially several same-card skill candidates because CABT exposes no skill ID/type. |
| `PlayOption` / `PlayEvent` | Compatible play-effect component when one exists; otherwise card-only. |
| `AttachEvent` for Special Energy | Compatible attach-effect component when one exists. |
| Target selections | Card-only; a target card is not evidence that one of its effects activated. |
| Hidden/redacted identity | Unresolved without guessing. |

## Effect IR schema

Sources: `effect_ir.py`, `effect_schema.py`, `effect_grammar/`

Effect IR is the canonical non-executable meaning representation for printed
card effects.

```mermaid
classDiagram
    class SemanticEffect {
        EffectSource source
        ActivationSpec activation
        EffectNode body
        str raw_text
        str schema_version
    }
    class ActivationSpec {
        TriggerKind trigger
        EventPattern event_pattern
        Predicate prerequisites
        tuple activation_costs
        UsageLimit usage_limit
        tuple trigger_bindings
    }
    class EffectNode {
        union
    }
    class SemanticValue {
        union
    }
    class ExtractionReport {
        str effect_id
        Confidence overall_confidence
        tuple provenance
        tuple unmatched_spans
    }

    SemanticEffect "1" *-- "1" EffectSource
    SemanticEffect "1" *-- "1" ActivationSpec
    SemanticEffect "1" *-- "1" EffectNode
    ActivationSpec --> EventPattern
    ActivationSpec --> UsageLimit
    EffectNode --> SemanticValue
    ExtractionReport --> SemanticEffect : describes compilation
```

### IR vocabulary enums

| Enum | Purpose |
| --- | --- |
| `Confidence` | Exact template, reviewed exact override, partial, or unknown extraction confidence. |
| `Severity` | Error, warning, or informational schema finding. |
| `ValueType` | Static types for values/bindings: scalar, entity, set, event, assignment, or structured result. |
| `EntityKind` | Card, Pokémon, player, attack, effect, or attachment. |
| `Chooser` | Self, opponent, system, or random. |
| `TriggerKind` | Immediate, attack resolution, activated ability, play/attach/damage/KO/checkup/turn-end, static, or general event. |
| `UsageScope` | Source instance, card name, player, or game. |
| `ResetWindow` | Turn, game, or never. |
| `LifetimeAnchor` | Source, target, game state, or attachment. |
| `TemporalWindow` | Immediate through rest-of-game lifetimes, including next-turn windows. |
| `EventKind` | Semantic event vocabulary used inside effects; distinct from CABT `LogType`. |
| `OperationKind` | Atomic semantic operations such as damage, movement, draw, attach, switch, evolve, status, Prize, or win. |
| `RuleKind` | Persistent rule forms: property modification, restriction, prevention/replacement, capability, or override. |
| `NodeKind` | Discriminant for every `EffectNode` variant. |

`EventKind` and `LogType` are intentionally separate: one is language-level
semantics, the other is an observed engine wire event.

Current Effect IR enum members:

```text
Confidence
  EXACT_TEMPLATE, EXACT_OVERRIDE, PARTIAL, UNKNOWN

Severity
  ERROR, WARNING, INFO

ValueType
  ANY, INT, BOOL, STRING, CARD, POKEMON, PLAYER, ATTACK, EFFECT,
  EVENT, ENTITY_SET, ASSIGNMENT_SET, STRUCTURED_RESULT

EntityKind
  CARD, POKEMON, PLAYER, ATTACK, EFFECT, ATTACHMENT

Chooser
  SELF, OPPONENT, SYSTEM, RANDOM

TriggerKind
  IMMEDIATE, ATTACK_RESOLUTION, ACTIVATED_DURING_OWN_TURN, ON_PLAY,
  ON_ATTACH, ON_DAMAGE, ON_KNOCKOUT, CHECKUP, TURN_END, STATIC, EVENT

UsageScope
  SOURCE_INSTANCE, CARD_NAME, PLAYER, GAME

ResetWindow
  TURN, GAME, NEVER

LifetimeAnchor
  SOURCE, TARGET, GAME_STATE, ATTACHMENT

TemporalWindow
  IMMEDIATE, CURRENT_TURN, YOUR_NEXT_TURN, OPPONENT_NEXT_TURN,
  THROUGH_OPPONENT_NEXT_TURN, WHILE_CONDITION_HOLDS,
  WHILE_SOURCE_IN_PLAY, REST_OF_GAME

EventKind
  ATTACK_RESOLUTION, DAMAGE, KNOCK_OUT, CARD_PLAYED, CARD_MOVED,
  TURN_END, CHECKUP, COIN_FLIPPED, CUSTOM

OperationKind
  DEAL_PRIMARY_ATTACK_DAMAGE, DEAL_EFFECT_DAMAGE, PLACE_DAMAGE_COUNTERS,
  MOVE_DAMAGE_COUNTERS, HEAL, KNOCK_OUT, MOVE_CARDS, DRAW_CARDS,
  REVEAL_CARDS, LOOK_AT_CARDS, SHUFFLE_ZONE, REORDER_ZONE, ATTACH_CARD,
  MOVE_ATTACHMENT, REMOVE_ATTACHMENT, SWITCH, EVOLVE, DEVOLVE,
  APPLY_STATUS, REMOVE_STATUS, TAKE_PRIZE_CARDS, SET_PRIZE_CARDS,
  END_TURN, WIN_GAME, RECORD_PAYMENT_SUCCESS

RuleKind
  MODIFY_PROPERTY, RESTRICT_ACTION, PREVENT_EVENT, REPLACE_EVENT,
  GRANT_CAPABILITY, REMOVE_CAPABILITY, CONTEXTUAL_OVERRIDE

NodeKind
  NO_OP, SEQUENCE, SIMULTANEOUS, PERFORM, CHOOSE, CONDITIONAL,
  OPTIONAL, CHOICE, SAMPLE_RANDOM, FOR_EACH, ASSIGN, COST_GATE,
  INSTALL_RULE, INSTALL_TRIGGER, INVOKE_REFERENCED_EFFECT, OPAQUE
```

### Source and provenance classes

| Class | Fields | Meaning |
| --- | --- | --- |
| `SourceLocation` | `field`, `start`, `end` | Character span in source text. |
| `EffectSource` | `card_id`, `card_name`, `component_kind`, `component_name`, `component_index`, `attack_id`, `source_row` | Stable origin of one `SemanticEffect`. |
| `NodeProvenance` | `node_path`, `source`, `confidence`, `parser_rule`, `warnings` | How one subtree was extracted. |
| `ExtractionReport` | `effect_id`, `parser_version`, `overall_confidence`, `provenance`, `unmatched_spans`, `warnings`, `schema_version` | Complete compiler evidence. |
| `SchemaIssue` | severity, code, path, message | Effect IR validation result. |

`EffectSource.stable_id` and `SemanticEffect.effect_id` use the same identity
as the definition component link layer.

### Typed values and queries

| Class | Core fields | Meaning |
| --- | --- | --- |
| `Binding` | `name`, `value_type`, `may_be_empty` | Declares a named typed value produced by a choice, random sample, operation, or trigger. |
| `VarRef` | `binding`, `value_type`, optional `field` | Typed reference to a binding, optionally projecting a field. |
| `Literal` | `value`, `value_type` | Typed integer, boolean, or string. |
| `ValueExpr` | `operator`, `value_type`, `args` | Small typed expression tree for quantities and scalar values. |
| `Predicate` | `operator`, `args` | Structured boolean operator with semantic arguments. |
| `OpaquePredicate` | `raw_text`, `source` | Preserved predicate text the compiler cannot structure yet. |
| `OpaqueValueExpr` | `raw_text`, `source`, `value_type` | Preserved typed value expression. |
| `OpaqueQueryConstraint` | `raw_text`, `source` | Preserved constraint inside a structured query. |
| `EntityQuery` | `entity_kind`, `owner`, `zones`, `traits`, `constraints` | Structured set of candidate entities. |
| `TargetSpec` | `chooser`, `min_count`, `max_count`, `query`, `distinct`, `ordered` | Who selects how many entities from which query. |
| `EventPattern` | `kind`, `actor`, `subject`, `object`, `source`, `cause`, `filters` | Structured semantic event pattern. |
| `HistoryQuery` | `pattern`, `window`, `aggregation` | Query over prior semantic events. |

`SemanticValue` is the union of these structured values plus primitive
`str`, `int`, and `bool`.

Opaque fragments are typed escape hatches, not success claims. They keep the
known surrounding structure usable while preserving the exact unresolved text.

### Activation, usage, and lifetime

| Class | Core fields | Meaning |
| --- | --- | --- |
| `UsageLimit` | `count`, `reset_window`, `scope` | Bounded uses and their reset/ownership scope. |
| `Lifetime` | `temporal_window`, `anchor`, `termination_condition` | Duration and the object/state that keeps an effect alive. |
| `ActivationSpec` | `trigger`, `event_pattern`, `prerequisites`, `activation_costs`, `usage_limit`, `trigger_bindings` | Complete activation contract. |

Activation is outside the effect body so “when/how can this effect happen?” is
not confused with “what does it do?”

### Atomic semantic payloads

| Class | Core fields | Meaning |
| --- | --- | --- |
| `Operation` | `kind`, `target`, `amount`, `source`, `destination`, `parameters` | One atomic semantic operation. |
| `RuleSpec` | `kind`, `subject`, `event_pattern`, `property_name`, `value`, `parameters` | One structured persistent rule. |
| `OpaqueRule` | `raw_text`, `source` | Preserved persistent-rule text not yet structurally represented. |

Current `OperationKind` members cover:

```text
primary/effect damage, place/move damage counters, heal, knock out,
move/draw/reveal/look/shuffle/reorder cards, attach/move/remove attachments,
switch, evolve/devolve, apply/remove status, take/set Prize cards,
end turn, win game, and record successful payment
```

### Effect-node variants

`EffectNode` is the union of all classes below.

| Node | Core fields | Semantics |
| --- | --- | --- |
| `NoOpNode` | `reason` | Explicitly no runtime operation; often records that information lives in `ActivationSpec`. |
| `SequenceNode` | `children` | Ordered child effects. |
| `SimultaneousNode` | `children` | Child effects intended to occur together. |
| `PerformNode` | `operation`, optional `bind` | Execute one semantic `Operation`; may bind its result. |
| `ChooseNode` | `bind`, `target` | Bind entities selected using a `TargetSpec`. |
| `ConditionalNode` | `predicate`, `then_effect`, `else_effect` | Predicate with then/optional else branches. |
| `OptionalNode` | `chooser`, `effect`, optional `bind` | Chooser may perform an effect and optionally bind the decision/result. |
| `ChoiceOption` | `option_id`, `effect` | Named branch inside a `ChoiceNode`. |
| `ChoiceNode` | `chooser`, `min_count`, `max_count`, `options`, optional `bind` | Choose a bounded number of effect branches. |
| `SampleRandomNode` | `experiment`, `bind`, `parameters` | Model a coin flip or other random experiment and bind its result. |
| `ForEachNode` | `collection`, `bind`, `effect`, `simultaneous` | Apply an effect for each item in a collection. |
| `AssignNode` | `items`, `destinations`, `bind`, `chooser` | Assign selected items to destination entities. |
| `CostGateNode` | `costs`, `effect`, optional `bind` | Perform costs, then the guarded effect if payment semantics succeed. |
| `InstallRuleNode` | `rule`, `lifetime` | Install a structured or opaque persistent rule. |
| `InstallTriggerNode` | `pattern`, `effect`, `lifetime`, `occurrence`, `captured_bindings`, `trigger_bindings` | Install a future event-triggered effect. |
| `InvokeReferencedEffectNode` | `reference`, `mode`, `cost_policy`, `source_context_policy` | Invoke another effect/attack by reference. |
| `OpaqueEffectNode` | `raw_text`, `source`, `reason`, `hints` | Preserve an unresolved effect clause. |

All concrete nodes carry a fixed `NodeKind` discriminator.

### `SemanticEffect`

| Field | Meaning |
| --- | --- |
| `source` | Stable definition component origin. |
| `activation` | Trigger, prerequisites, costs, and usage. |
| `body` | Root `EffectNode`. |
| `raw_text` | Canonical source text retained verbatim. |
| `schema_version` | Currently `effect-ir.v1`. |

The IR is serializable with `to_data()` and canonicalized with
`canonical_json()`, `canonical_body_json()`, and
`canonical_semantics_json()`. Canonical forms support goldens, collision
checks, and regression tests.

`validate_effect()` checks binding scope/type compatibility and structural
invariants. An exact parser match is not accepted as healthy if schema
validation fails.

## Effect compilation and audit records

Source: `effect_schema.py`

### `RawEffectRecord`

The compiler input retains two views of origin:

- printed/reporting origin: `row_number`, `card_id`, `card_name`,
  `source_kind`, `component_name`, `component_index`, `raw_text`,
  `raw_damage`, `raw_cost`, and `card_type_label`;
- canonical definition identity: `definition_component_kind`,
  `definition_component_name`, `definition_component_index`, and `attack_id`.

This lets reports speak in printed order while `source` produces an
`EffectSource` aligned with the strict engine-backed definition.

### `CompilationStatus`

| Status | Meaning |
| --- | --- |
| `EXACT` | Fully structured, no unresolved semantic fragments. |
| `PARTIAL` | Useful structure exists but one or more fragments remain opaque. |
| `OPAQUE` | No exact semantic grammar covered the effect. |
| `SCHEMA_ERROR` | Produced IR violates validation invariants. |

### `CompilationResult`

Contains the `RawEffectRecord`, compiled `SemanticEffect`,
`ExtractionReport`, `status`, `matched_rules`, and `schema_issues`.

### Grammar internals

`ExactParse` (`effect_grammar.ExactParse(rule, body)`) is the internal success value from the
exact clause grammar. The grammar is split by concern:

| Module | Responsibility |
| --- | --- |
| `shared.py` | IR builders, lexical resolvers, counts, entity filters. |
| `atomic.py` | Atomic damage, draw, heal, search, attach, movement, status, and Prize clauses. |
| `conditions.py` | Structured predicates and condition subjects. |
| `relational.py` | Cross-clause bindings, event payloads, random/failure, and temporal relationships. |
| `reviewed.py` | Explicitly reviewed card-specific structures where general grammar is insufficient. |
| `parser.py` | Full-clause orchestration and recursion. |

`source_semantic_families()` in `effect_source.py` is a high-recall,
multi-label lexical detector used for auditing. It is not evidence that a
clause parsed exactly.

### Compiler flow

```mermaid
flowchart TD
    Record["RawEffectRecord"] --> Normalize["Normalize source text"]
    Normalize --> Full["Try exact full-clause grammar"]
    Full -->|match| IR["Build typed EffectNode"]
    Full -->|no match| Split["Split into source spans"]
    Split --> Clauses["Parse each complete clause"]
    Clauses --> Opaque["Preserve unmatched clauses as typed opaque nodes"]
    IR --> Activation["Build ActivationSpec"]
    Opaque --> Activation
    Activation --> Validate["validate_effect"]
    Validate --> Result["CompilationResult + ExtractionReport"]
```

The compiler never upgrades lexical hints to exact semantics. Unsupported
meaning remains visible in opaque fragments and coverage counts.

### Corpus audit

`audit_effect_corpus()` compiles every effect row and reports:

- exact/partial/opaque/schema-error counts;
- unresolved fragments by type and field;
- parser-rule and semantic-family coverage;
- duplicate text with conflicting semantics;
- different text with identical canonical bodies;
- duplicate effect IDs;
- language/translation gaps;
- deck-card coverage and issue details.

`write_audit_report()` writes the JSON report.

## Diagnostic class hierarchy

Diagnostics are intentionally local at parse time and normalized only at the
observation boundary.

| Layer | Native diagnostic |
| --- | --- |
| Protocol/prompt | `ProtocolIssue` |
| Snapshot | `SnapshotIssue` |
| Event | `EventIssue` |
| Definition merge | `DefinitionIssue` |
| Effect schema | `SchemaIssue` |
| Runtime-definition links | `LinkIssue` |
| Composed observation | `ObservationIssue` |

No issue type changes the raw payload. Consumers decide whether a given issue
is fatal for their use case. Static catalog construction is intentionally
stricter than runtime parsing.

## Lightweight deck representation

Source: `decks.py`

A deck is currently `list[int]`, where each integer is a `CardDefinition`
identity. This is deliberately not a second card schema.

- `load_deck()` reads one card ID per non-empty line.
- `validate_deck()` checks 60 cards, definition coverage, four-copy limits, and
  Basic Energy exemptions.
- `summarize_deck()` joins IDs back to `CardDefinition`.

## Structures that do not exist yet

To avoid confusing plans with implementation:

- There is no `MoveDefinition`; attacks and skills remain components of
  `CardDefinition`.
- There is no second executable effect engine.
- There is no `PublicKnowledgeState` or belief-state schema yet.
- There is no heuristic score/action-ranking schema yet.
- There is no search tree/node schema yet.
- `search_begin_input` is an opaque CABT token, not a serialized Python search
  state.

Those systems should consume this representation rather than changing the
meaning of its observed/static fields.

## Module-to-schema index

| Module | Public schema/data structures |
| --- | --- |
| `cabt_protocol.py` | Exact CABT wire enums, validation maps, protocol fingerprint |
| `engine_catalog.py` | Engine catalog enums and immutable records |
| `models.py` | Shared vocabulary, static definitions, runtime instances/snapshots |
| `card_db.py` | Strict merge, definition diagnostics/audit, evolution graph construction |
| `effect_ir.py` | Canonical semantic value, activation, rule, and node schema |
| `effect_schema.py` | Compiler input/result and exhaustive corpus audit |
| `effect_grammar/` | Exact source-to-IR parser internals |
| `effect_source.py` | High-recall lexical family evidence |
| `actions.py` | Legal prompt and option variants |
| `state.py` | Snapshot parser and positional resolution helpers |
| `events.py` | All observed/redacted event variants |
| `links.py` | Definition-link index and runtime link results |
| `observation.py` | Composed observation, derived facts, unified diagnostics |
| `decks.py` | Card-ID deck lists and validation |

## Main construction and parsing entry points

| Function | Input | Output / responsibility |
| --- | --- | --- |
| `load_engine_catalog()` | Fingerprinted catalog JSON | Strict `EngineCatalog`. |
| `load_card_db_with_audit()` | Printed CSV and engine catalog | Card-definition mapping plus `CardDatabaseAudit`. |
| `load_card_db()` | Same sources | Strict card-definition mapping. |
| `build_evolution_graph()` | Definition mapping | `EvolutionGraph`. |
| `compile_effect()` | `RawEffectRecord` | `CompilationResult`. |
| `audit_effect_corpus()` | Card CSV and optional deck paths | Exhaustive JSON-ready semantic coverage report. |
| `parse_selection_prompt()` | Raw observation | `SelectionPrompt` or `None`. |
| `parse_snapshot()` | Raw observation and optional definitions | `GameSnapshot` or `None`. |
| `parse_events()` | Raw logs | Position-stable `tuple[ObservedEvent, ...]`. |
| `build_definition_link_index()` | Definition mapping | Strict immutable `DefinitionLinkIndex`. |
| `resolve_observation_links()` | Snapshot, prompt, events, link index | `ObservationLinks`. |
| `parse_observation()` | Complete raw observation and definition index | Composed `ParsedObservation`. |

## Schema-change checklist

When adding or changing representation:

1. Identify whether the value is static definition data, runtime observation,
   semantic meaning, derived knowledge, or policy/search output.
2. Reuse an existing owner class when the concept already belongs there.
3. Preserve the original wire value and positional index.
4. Add provenance/evidence when two sources can disagree.
5. Keep future enum integers lossless.
6. Do not infer a component from a display name.
7. Update protocol/catalog/link fingerprints when their canonical payload
   changes.
8. Add recorded-fixture coverage and a live smoke path where applicable.
9. Update this file and [architecture.md](architecture.md) if relationships
   change.
