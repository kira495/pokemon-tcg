# Representation schema reference

This document is the detailed map of the data structures in
`src/pokemon_tcg_ai`. It describes the implementation that exists today, not a
future search or policy design. For the system-level view, read
[architecture.md](architecture.md). For the detailed implementation delta from
the last pushed `origin/labs` commit, read
[changes_since_origin_labs_f02b001.md](changes_since_origin_labs_f02b001.md).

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
- **Printed content and CABT identity have separate authority.** The CSV owns
card content and supplies independently classified traits. The compact CABT
mapping owns global attack IDs/order and the sparse engine identities used
to reconcile rules-critical traits, owner-group Pokémon, and Energy kinds.
Strict loading rejects disagreement. Reviewed normalizations and overrides
remain narrow and tested.
- **Definitions and instances are different things.** `CardDefinition`
  describes a card ID; `CardInstance` and `PokemonInPlay` describe runtime
  objects with serials and locations.
- **Unknown wire values survive parsing.** A known numeric value becomes an
  enum; a future integer remains an integer instead of being coerced into a
  wrong member.
- **Missing or malformed state is not invented.** Critical snapshot values
  remain `None` and carry diagnostics; the parser never substitutes player 0,
  turn 0, zero cards, zero HP, or `False` merely to satisfy a field type.
- **Hidden slots retain their positions.** A hidden card is represented by
  `None` inside the tuple, not removed from it.
- **Observed and derived facts remain distinguishable.**
- **Ambiguity is data.** A link with several plausible components remains
  `AMBIGUOUS`; it is never resolved by a display-name guess.
- **Semantic effects are descriptive and non-executable.** Effect IR describes
  meaning, activation, choices, operations, rules, and timing. CABT still
  executes the rules.
- **Raw input is retained near typed data.** Most runtime structures carry the
  recursively frozen original payload for debugging and forward
  compatibility. Nested mappings, sequences, and sets cannot mutate through
  an otherwise frozen dataclass.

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
come from the compact CABT identity mapping. CABT does not expose a skill ID or
`SkillType`, so skills use a deterministic canonical order: abilities first,
then play/attach effects in source order.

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
| `AreaType` | all 25 engine values | Physical/wire locations plus engine-internal resolution areas. Internal or previously unobserved values remain typed and produce an advisory diagnostic if seen on the wire. |
| `SpecialConditionType` | 5 selection values | CABT ordering for poison, burn, sleep, paralysis, and confusion. |
| `LogType` | 24 event kinds | Exact values emitted in `observation.logs`. |
| `GameResult` | `-1`, `0`, `1`, `2` | In progress, player 0 win, player 1 win, draw. |
| `FinishReason` | stable non-contiguous values | Prize completion, empty deck, no Active, card effect, or other. |

The exact member/value mapping is generated by `cabt_wire_manifest()`.
`CABT_WIRE_FINGERPRINT` (also exposed through the compatibility name
`CABT_PROTOCOL_FINGERPRINT`) hashes only the wire contract. Local
classifications and validation tables live in `cabt_advisory_manifest()` and
have their own `CABT_ADVISORY_FINGERPRINT`, so an advisory refinement cannot
falsely claim that CABT's numeric protocol changed. Tests independently parse
the vendored C++ enum declarations as the protocol oracle.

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
  0 ALL                    1 DECK                    2 HAND
  3 DISCARD
  4 ACTIVE                 5 BENCH                   6 PRIZE
  7 STADIUM                8 ENERGY                  9 TOOL
 10 PRE_EVOLUTION         11 PLAYER                 12 LOOKING
 13 PLAYING               14 DECK_BOTTOM            15 ME
 16 EFFECTED              17 EFFECTED_PRE_TARGET    18 SELECTED_LIST
 19 TRIGGER_SUBJECT       20 TRIGGER_OBJECT         21 ATTACH
 22 TURN_PLAY             23 ATTACK_PRE_MY_TURN     24 TEMPORARY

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
mirror engine-internal resolution pseudo-areas. Those are retained only in the
wire-facing `AreaType`.

## CABT identity mapping

Source: `cabt_identity.py`

The checked-in JSON stores CABT's card-to-attack-ID relationship plus sparse
card-ID sets for rules-critical traits, owner-group Pokémon, and Basic/Special
Energy. It does not duplicate card content.
`scripts/maintenance/snapshot_cabt_identity.py`
derives it from the native `AllCard` and `AllAttack` payloads.

| Class | Fields | Role |
| --- | --- | --- |
| `AttackOwner` | `card_id`, `component_index` | Owning canonical card and attack position for one global attack ID. |
| `CabtIdentity` | `schema_version`, `fingerprint`, `source_catalog_fingerprint`, `source`, `attack_ids_by_card`, `attack_owners`, `trait_card_ids`, `energy_kind_card_ids`, `owner_group_card_ids` | Validated immutable attack, trait, owner-group, and Energy-kind identity indexes. |

`CabtIdentityError` is fatal. The `identity_fingerprint` authenticates the
compact mapping. `source_catalog_fingerprint` binds it to the complete native
catalog used during regeneration; source hashes bind that catalog to the
library and API headers. These hashes detect identity/source changes, but do
not provide a continuous field-by-field comparison between CSV content and
the native catalog.

## Static card-definition schema

Sources: `models.py`, `card_db.py`

The production card database is:

```python
dict[int, CardDefinition]  # key equals CardDefinition.card_id
```

It is built from `data/EN_Card_Data.csv` and the checked CABT identity mapping.
Three reviewed component-level English translations override non-English BLK
effect rows. For Pokémon only, blank/`n/a` retreat is normalized to the
semantically distinct value `0` (free retreat); blank non-Pokémon retreat
remains `None`.

```mermaid
flowchart LR
    CSV["Printed CSV rows"] --> Merge["load_card_db_with_audit"]
    Identity["CABT compact identities"] --> Merge
    Grammar["Effect compiler"] --> Merge
    Merge --> Cards["Mapping: card_id → CardDefinition"]
    Merge --> Audit["CardDatabaseAudit"]
    Cards --> Index["CardDefinitionIndex"]
    Index --> Evolution["EvolutionGraph"]
    Index --> Links["DefinitionLinkIndex"]
    Grammar --> Vocabulary["QUERY_VOCABULARY coverage"]
```

### Definition vocabulary

| Class | Meaning |
| --- | --- |
| `CardKind` | Pokémon, Energy, Trainer, or unknown. |
| `PlayerIndex` | Fixed absolute CABT player identity: player 0 or player 1. |
| `PokemonStage` | Basic, Stage 1, Stage 2, or not a Pokémon. `level` maps the three stages to `0/1/2`. |
| `TrainerKind` | Item, Supporter, Stadium, Tool, or not a Trainer. Tool is not treated as Item. |
| `EnergyKind` | Basic Energy, Special Energy, or not Energy. |
| `OwnerGroup` | Canonical owner slug for the 13 explicitly supported printed-name groups. |
| `EnergyType` | Canonical energy identity shared across CSV symbols and dense observation indices. |
| `CardTrait` | ex, Mega ex, Tera, Ace Spec, or Pokémon Item/fossil. |
| `ComponentKind` | Attack, ability, play effect, attach effect, Tera rule, card rule, or unknown. |
| `StatusCondition` | Compatibility vocabulary for asleep, burned, confused, paralyzed, and poisoned. |
| `BadStatus` | The mutually exclusive CABT subset: asleep, paralyzed, or confused. |
| `TurnPlayerSource` | Provenance for turn ownership: TurnStart log, parity formula, setup, or unknown. |
| `PrintedDamageKind` | None, fixed, multiplier, plus, minus, or unknown notation. |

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

EnergyKind
  BASIC, SPECIAL, NOT_ENERGY

OwnerGroup
  HOP, LILLIE, IONO, N, ETHAN, CYNTHIA, MISTY, ARVEN, STEVEN,
  MARNIE, ERIKA, LARRY, TEAM_ROCKET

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
  EX, MEGA_EX, TERA, ACE_SPEC, POKEMON_ITEM, ANCIENT, FUTURE

PrintedDamageKind
  NONE, FIXED, MULTIPLIER, PLUS, MINUS, UNKNOWN

```

### Energy representations

There are three input encodings and one canonical identity:

| Source | Example | Conversion |
| --- | --- | --- |
| Printed CSV | `{R}`, `{P}`, `●` | `EnergyType.from_symbol()` |
| CABT JSON | dense integer index | `EnergyType.from_dense_index()` / `decode_dense_energy()` |
| Canonical domain | `EnergyType.FIRE`, etc. | Used in definitions and snapshots |

`WireEnergyType = EnergyType | int` retains future dense indices. Named Special
Energy whose printed type is not a basic symbol uses a narrow canonical
definition override.

### `ComponentReference`

Fields:

| Field | Meaning |
| --- | --- |
| `card_id` | Owning definition. |
| `kind` | Semantic component family. |
| `component_index` | Exact position in the canonical component sequence. |
| `attack_id` | Present for attacks; absent otherwise. |

`stable_id` generates the identity format described above.

### `PrintedDamage`

| Field | Meaning |
| --- | --- |
| `raw` | Original printed notation such as `30×` or `120+`. |
| `amount` | Printed numeric coefficient/base when recoverable. |
| `kind` | How the printed amount is modified. |

This remains separate from `AttackDefinition.base_damage`, which is the
numeric baseline used by simple consumers. Multiplier attacks keep their
coefficient in `PrintedDamage.amount` while `base_damage` remains `0`.

### `EnergyCost`

`units` is the ordered tuple of required energy units. Derived accessors expose
`total`, non-Colorless `typed` units, `colorless_count`, and printable
`symbols`.

### `AttackDefinition`

One attack belonging to one `CardDefinition`.

| Field group | Fields | Meaning |
| --- | --- | --- |
| Identity/order | `attack_id`, `card_id`, `component_index` | Global CABT attack ID, owning card, and order within that card. |
| Canonical form | `name`, `cost`, `damage`, `effect` | CSV-backed string fields. |
| Structured mechanics | `cost_types`, `printed_damage`, `base_damage` | Parsed cost and printed numeric notation. |
| Semantics | `semantic_effects` | Usually zero or one compiled `SemanticEffect`. |

Useful properties include `energy_cost`, `cost_symbols`, `clean_name`, and
`component_reference`.

### `SkillDefinition`

One canonical ability, Trainer play effect, or Special Energy attach effect.
Abilities sort before play/attach effects, matching CABT component order.

| Field group | Fields | Meaning |
| --- | --- | --- |
| Identity/order | `card_id`, `component_index`, `kind` | Owning card, canonical component index, and semantic kind. |
| Canonical form | `name`, `text` | CSV-backed content. |
| Semantics | `semantic_effects` | Compiled Effect IR for the component. |

`component_reference` returns the stable definition identity when `card_id` is
available.

### `CardDefinition`

The complete immutable definition for a card ID.

| Field group | Fields |
| --- | --- |
| Printed identity | `card_id`, `name`, `stage_label`, `rule`, `category`, `previous_stage`, `expansion`, `collection_no` |
| Printed/mechanical stats | `hp`, `card_type`, `weakness`, `resistance`, `retreat` |
| Components | `attacks`, `skills`, card-level `semantic_effects` |
| Canonical classification | `card_kind`, `pokemon_stage_value`, `trainer_kind_value`, `energy_kind_value`, `traits`, `owner_group` |
| Energy typing | `energy_type_value` |
| Evolution/combat typing | `evolves_from`, `weakness_type`, `resistance_type` |
| Identity binding | `cabt_identity_fingerprint` |

`retreat` is `int | None`: Pokémon have an explicit non-negative cost,
including `0` for free retreat, while `None` is reserved for non-Pokémon or
truly unavailable data. The current corpus contains 35 free-retreat Pokémon.
`owner_group` is populated for every exactly whitelisted printed-name prefix,
including Trainer and Energy cards. Engine owner flags cover only the Pokémon
subset and are reconciled against that subset during strict loading.

`card_kind`, `pokemon_stage_value`, `trainer_kind_value`, `energy_kind_value`,
and `energy_type_value` are canonicalized once in `__post_init__`. `None`
means “derive from the printed labels”; after construction the derived
properties read only those canonical fields. Contradictory cross-family
classifications (for example a Trainer with a Pokémon stage or a non-Energy
with a Basic/Special Energy kind) are rejected instead of allowing two
classification sources to disagree.

Derived properties provide the common query surface:

- `kind`, `pokemon_stage`, `stage_level`, `trainer_kind`, `energy_type`
- `is_pokemon`, `is_basic_pokemon`, `is_stage1`, `is_stage2`
- `is_energy`, `is_basic_energy`, `is_special_energy`
- `is_trainer`, `is_item`, `is_supporter`, `is_stadium`, `is_tool`
- `is_ex`, `is_mega_ex`, `is_tera`, `is_ace_spec`
- `can_be_pokemon_in_play`, `prize_worth`, `has_ability`

### Definition diagnostics and audits

`CardDatabaseIssue` contains:

```text
code, message, path
```

Any issue makes strict loading fail with `CardDatabaseMergeError`.

`CardDatabaseAudit` contains `csv_cards`, `identity_cards`, `merged_cards`,
`attacks`, `skills`, `semantic_effects`, `compilation_results`,
`cabt_identity_fingerprint`, `source_catalog_fingerprint`, and `issues`.
`compilation_results` is an immutable, effect-ID-keyed map retaining each full
`CompilationResult`; its `effect` is the same object embedded in the owning
definition. `errors` exposes the strict identity/coverage findings.

### Evolution schema

| Class | Meaning |
| --- | --- |
| `EvolutionLink` | `parent_name`, `child_card_id`, `child_name`, `child_stage`, and every resolved `parent_card_ids` entry sharing that name. |
| `EvolutionGraph` | Immutable `children_by_parent_name` and `children_by_parent_card_id` indexes. |
| `CardDefinitionIndex` | One immutable card-level index containing `cards`, `cards_by_name`, `cards_by_trait`, `cards_by_owner_group`, and the `evolution_graph`. |

The graph is definition metadata. It does not decide whether an evolution is
currently legal; CABT's prompt does that.

`build_card_definition_index()` validates that every mapping key equals its
definition's card ID. Name, trait, and printed owner-group indexes point to the
same frozen `CardDefinition` objects. Attack-ID lookup remains solely in the
component-oriented `DefinitionLinkIndex`.

## Query-token vocabulary

Source: `query_vocabulary.py`

`QUERY_VOCABULARY` is an immutable token-level registry for query operands
emitted by Effect IR. Each `QueryTokenResolver` contains `token`, `scope`,
`resolver`, `wildcard`, and `historical`. `QueryTokenScope` has `STATIC` and
`RUNTIME` members. Static resolvers answer against `CardDefinition`; runtime
entries deliberately use `resolver=None` until a runtime evaluator consumes
them.

Derived resolvers encode unions and aliases rather than pretending every token
is an enum member: `stage:evolution`, `category:trainer`,
`category:any_card`, `rule_box:any`, and `trait:mega_evolution` are examples.
Historical `rule_box:v` is valid with an empty current domain. Owner-group
query tokens answer only owner-group Pokémon, while `CardDefinitionIndex`
retains every whitelisted printed-name card. `collect_query_tokens()` walks
activation and body query operands but excludes printed text and source
metadata.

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
        GameResultState result_state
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
        bool bad_status_known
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
- `bad_status_known`: whether CABT supplied a valid mutually-exclusive status
- `poisoned`: independent `bool | None`
- `burned`: independent `bool | None`

`all` returns the compatibility `frozenset[StatusCondition]`. Parsing reports a
snapshot issue if CABT ever exposes multiple mutually exclusive bad statuses.
Unknown flags are not silently interpreted as absent conditions.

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

State-derived quantities such as `hp`, `max_hp`, damage, card counts, bench
capacity, turn number, player indices, and turn-usage flags are nullable when
CABT omits or malforms their source values. Convenience accessors (`us`,
`opponent`, `decision_player`, damage, and available bench slots) propagate
that unknown state rather than selecting a player or manufacturing zero.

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

`GameResultState` separates `IN_PROGRESS`, `FINISHED`, and `UNKNOWN` instead
of treating every non-`-1` integer as a known terminal result.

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
| `result_state` | `IN_PROGRESS`, `FINISHED`, or `UNKNOWN`; future/absent values are never assumed terminal. |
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
        PromptState state
        str protocol_fingerprint
        str protocol_advisory_fingerprint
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
| `EnergyOption` | location, physical-card `energy_index`, effective `count` | Choose one attached Energy card's effective contribution. |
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

`PromptState` has three values: `ACTIVE`, `INVALID`, and `GAME_FINISHED`.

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
| `state` | `ACTIVE`, `INVALID`, or `GAME_FINISHED`. CABT's final wire-0 select sentinel is preserved but explicitly non-actionable; malformed prompt contracts are `INVALID`. |
| `protocol_schema_version`, `protocol_fingerprint`, `protocol_advisory_fingerprint` | Wire and local-advisory provenance. |
| `issues`, `raw` | Diagnostics and original prompt. |

`is_actionable` is true only for a structurally valid `ACTIVE` prompt.
`validate_selection()` checks a
proposed list of choice indices against bounds, uniqueness, and prompt
cardinality, and rejects every selection attempt against an `INVALID` or
`GAME_FINISHED` prompt.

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
        ObservationIssueSeverity severity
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

`actionable_prompt` returns the prompt only while it is active, preventing a
finished-game sentinel from becoming a fake legal surface for search.
Convenience accessors also partition `visible_events` and `redacted_events`.
`ObservationIssueSeverity` distinguishes expected `INFO` evidence (such as the
wire-0 terminal sentinel or an observed engine-internal area) from `WARNING`
and `ERROR` findings.

### `ObservationIssue`

Normalizes diagnostics across representation layers:

```text
layer, code, message, path, raw_value, severity
```

The `layer` tells consumers whether the issue came from `prompt`, `snapshot`,
`event`, `link`, or cross-layer `observation` validation.

`ERROR` is deliberately restricted to structural conditions that make search
orientation or native continuation unsafe: invalid player count/index/shape,
invalid Active-slot shape, turn-player conflicts/overrides, an unparseable
`current`, an invalid `search_begin_input`, or a contradictory result. Unknown
semantics and ordinary forward-compatibility diagnostics remain `WARNING` so
the legal heuristic fallback can still operate.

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
        str definition_fingerprint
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
        str definition_fingerprint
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
| `LinkRole` | prompt context/effect, option subject/target, event source/target/before/after | Why this runtime identity is being linked. |
| `LinkEvidence` | attack ID, card ID/serial, area index, context/effect card, canonical component order, event identities, energy-unit index/count | Evidence used; useful for debugging and confidence logic. |

```text
LinkStatus
  EXACT, AMBIGUOUS, CARD_ONLY, UNRESOLVED, NOT_APPLICABLE

LinkRole
  PROMPT_CONTEXT, PROMPT_EFFECT, OPTION_SUBJECT, OPTION_TARGET,
  EVENT_SOURCE, EVENT_TARGET, EVENT_BEFORE, EVENT_AFTER

LinkEvidence
  ATTACK_ID, CARD_ID, CARD_SERIAL, AREA_INDEX, CONTEXT_CARD, EFFECT_CARD,
  COMPONENT_ORDER, EVENT_ATTACK_ID, EVENT_CARD, EVENT_TARGET,
  EVENT_BEFORE, EVENT_AFTER,
  ENERGY_UNIT_INDEX, ENERGY_UNIT_COUNT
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
| `OptionDefinitionLink` | Wraps `choice_index`, every role-specific link in `links`, and an optional `energy_selection`; `subject`/`target` accessors preserve the common roles. |
| `EventDefinitionLink` | Wraps `sequence_index` and every role-specific `DefinitionLink`; `source`/`target`/`before`/`after` accessors preserve event relationships. |
| `EnergyUnitSelection` | Effective contribution metadata: `host`, physical-card `energy_index`, `count`, conservatively decoded `effective_type`, `evidence`, and `issues`. The selected physical Energy card is the option target. |

### `ObservationLinks`

Contains links for:

- `prompt_context`
- `prompt_effect`
- every legal option
- every event

It also carries the CABT identity `catalog_fingerprint`, deterministic
topology `link_fingerprint`, and full-content `definition_fingerprint`, making
trace-to-definition compatibility inspectable.

### `DefinitionLinkIndex`

Immutable indexes:

| Field | Meaning |
| --- | --- |
| `definition_index` | Shared `CardDefinitionIndex`; `cards` exposes its exact static catalog. |
| `components_by_card` | Every `ComponentCandidate` grouped by owner. |
| `attacks_by_id` | Exact attack lookup, including copied-attack cases. |
| `catalog_fingerprint` | CABT attack-identity mapping. |
| `link_fingerprint` | Hash of canonical component/effect identity topology. |
| `definition_fingerprint` | Hash of the complete canonical static definitions, including printed fields, attack/skill content, Effect IR semantics, and schema/compiler versions. |
| `effect_count` | Number of validated embedded semantic effects. |

`build_definition_link_index()` rejects:

- card mapping-key/owner mismatches;
- attack ID or order drift;
- skill owner, kind, or canonical component-order drift;
- Effect IR sources that do not identify their containing component;
- duplicate component references, attack IDs, or effect IDs;
- mixed CABT identity fingerprints.

`DefinitionLinkIndexError` carries all link issues instead of failing at only
the first mismatch.

### Resolution behavior

| Runtime evidence | Result |
| --- | --- |
| `AttackOption.attack_id` or `AttackEvent.attack_id` | Exact attack, even if a different Pokémon copied it. |
| `AbilityOption(area, index)` | Exact card; exact ability when the card has one compatible component. Stadium activation also permits its play-effect component. |
| `SkillOption(card_id, serial)` | Exact card, but potentially several same-card skill candidates because CABT exposes no skill ID/type. |
| `PlayOption` / `PlayEvent` | Compatible play-effect component when one exists; otherwise card-only. |
| `AttachEvent` for Special Energy | Compatible attach-effect component when one exists, plus an independent target-card link. |
| `EvolveEvent` / `DevolveEvent` | Independent source and target card links. |
| `MoveAttachedEvent` | Source attachment plus independent before/after host links. |
| Target selections | Card-only; a target card is not evidence that one of its effects activated. |
| Hidden/redacted identity | Unresolved without guessing. |

## Effect IR schema

Sources: `effects/ir.py`, `effects/schema.py`, `effects/grammar/`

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
        str compiler_version
        EffectQuality quality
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

`EffectQuality` is the compact evaluation-time view of compilation support:
`status` plus `has_opaque_fragments`.

| Field | Meaning |
| --- | --- |
| `source` | Stable definition component origin. |
| `activation` | Trigger, prerequisites, costs, and usage. |
| `body` | Root `EffectNode`. |
| `raw_text` | Canonical source text retained verbatim. |
| `schema_version` | Currently `effect-ir.v2`. |
| `compiler_version` | Exact grammar/compiler release that produced the IR. |
| `quality` | Compact `CompilationStatus` plus `has_opaque_fragments`, excluded from semantic equality and canonical semantic hashes. |

The IR is serializable with `to_data()` and canonicalized with
`canonical_json()`, `canonical_body_json()`, and
`canonical_semantics_json()`. Canonical forms support goldens, collision
checks, and regression tests. The checked
`catalogs/effect_semantics_v1.json` manifest stores activation, body, and
combined hashes for every compiled effect. The
`scripts/maintenance/snapshot_effect_semantics.py --check` reports exact added, removed,
and changed effect identities together with their affected card IDs.

`validate_effect()` checks binding scope/type compatibility, literal runtime
types, the closed and partly argument-typed `ValueExpr`/`Predicate` operator
signatures, query owner/zone/history vocabularies, positive usage limits,
target and choice cardinality, unique named parameters/options, non-empty
effect sequences, source spans, and branch binding consistency. An exact
parser match is not accepted as healthy if schema validation fails.

## Effect compilation and audit records

Sources: `effects/schema.py`, `effects/audit.py`

### `RawEffectRecord`

The compiler input retains two views of origin:

- printed/reporting origin: `row_number`, `card_id`, `card_name`,
  `source_kind`, `component_name`, `component_index`, `raw_text`,
  `raw_damage`, `raw_cost`, and `card_type_label`;
- canonical definition identity: `definition_component_kind`,
  `definition_component_name`, `definition_component_index`, and `attack_id`.

This lets reports speak in printed order while `source` produces an
`EffectSource` aligned with the canonical definition.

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
The card database compiles each source exactly once, embeds that same effect
object in the definition, and retains this full result in
`CardDatabaseAudit.compilation_results`. `audit_effect_corpus()` consumes the
retained results rather than compiling the corpus a second time.

### Grammar internals

`ExactParse` (`effects.grammar.ExactParse(rule, body)`) is the internal success value from the
exact clause grammar. The grammar is split by concern:

| Module | Responsibility |
| --- | --- |
| `shared.py` | IR builders, lexical resolvers, counts, entity filters. |
| `atomic.py` | Atomic damage, draw, heal, search, attach, movement, status, and Prize clauses. |
| `conditions.py` | Structured predicates and condition subjects. |
| `relational.py` | Cross-clause bindings, event payloads, random/failure, and temporal relationships. |
| `reviewed.py` | Explicitly reviewed card-specific structures where general grammar is insufficient. |
| `registry.py` | Validated precedence manifests and deterministic registry fingerprints. |
| `parser.py` | Full-clause orchestration and recursion through the explicit 92-stage registry. |

`reviewed.py` exposes its 44 independent reviewed template parsers through a
second ordered, fingerprinted registry. Both registries reject empty or
duplicate names. Their order is part of the tested parser contract; there is
no anonymous first-match tuple or legacy regex fallback competing with the
exact grammar.

`source_semantic_families()` in `effects/source.py` is a high-recall,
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

Corpus loading and reporting live in `effects/audit.py`; the runtime compiler
in `effects/schema.py` has no audit or file-reporting implementation. Legacy
audit imports from `effects.schema` are lazy compatibility exports only.

`audit_effect_corpus()` consumes the effects compiled once during strict card
database construction and reports:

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
| Card database | `CardDatabaseIssue` |
| Effect schema | `SchemaIssue` |
| Runtime-definition links | `LinkIssue` |
| Composed observation | `ObservationIssue` |

No issue type changes the raw payload. Consumers decide whether a given issue
is fatal for their use case. Static identity construction is intentionally
stricter than runtime parsing.

## Lightweight deck representation

Source: `decks.py`

A deck is currently `list[int]`, where each integer is a `CardDefinition`
identity. This is deliberately not a second card schema.

- `load_deck()` reads one card ID per non-empty line.
- `validate_deck()` checks 60 cards, definition coverage, four-copy limits, and
  Basic Energy exemptions derived from `CardDefinition.is_basic_energy`
  (never a hardcoded card-ID list).
- `summarize_deck()` joins IDs back to `CardDefinition`.

## Policy consumer contract

Sources: `policies/base.py`, `policies/registry.py`

Policies sit above the representation. They do not extend the observed game
schema and do not execute card effects. One fresh `Policy` instance owns the
deck, definition mapping, seed, seat, and random generator for one seat in one
match. Its `decide()` method consumes an actionable `ParsedObservation` and
returns a `Decision`.

| Structure | Fields | Meaning |
| --- | --- | --- |
| `RankedOption` | `choice_index`, `score`, `reason` | Inspectable ranking for one CABT list position. |
| `Decision` | `selected_indices`, `ranked_options`, `diagnostics` | Selected CABT positions plus optional explanation and frozen JSON diagnostics. |
| `ActionView` | `option`, `links`, `subject`, `target`, `subject_definition`, `target_definition`, `subject_effect_ids`, `target_effect_ids` | A legal option joined to runtime cards, static definitions, and semantic effect identities. |
| `PolicyRegistration` | `key`, `policy_type`, `status`, `fidelity`, `source`, `default_deck`, `strategic_role` | Reviewed registry metadata and provenance for a runnable policy. |

`build_action_views()` requires prompt/link positional agreement and raises
`PolicyError` when the consumer contract is broken. `legal_fallback()` is an
explicit deterministic baseline that obeys prompt selection counts; callers
must not silently use it to repair an invalid policy decision.

`POLICY_REGISTRY` is the trust boundary for retained agents. It contains five
project-native baselines (`first`, `random`, `strategic`, `strategic_search`,
and fingerprint-resolved `profiled`) and twelve explicitly reviewed notebook
policy ports.
The four Kiyotah strategies are ordinary canonical ports, not a second teacher
runtime. Registry membership documents provenance and a valid default deck
where one exists; it does not establish competitive strength.

## Static mechanic roles and deck profiles

Sources: `heuristics/contracts.py`, `heuristics/roles.py`,
`heuristics/role_manifest.py`, `heuristics/deck_profile.py`,
`heuristics/transitions.py`, `search/deck_profiles.py`

The Phase 1 strategic schema is static and immutable. It interprets
definitions but does not execute Effect IR, establish runtime legality, choose
a preferred line, or infer hidden-zone contents.

| Structure | Important fields | Meaning |
| --- | --- | --- |
| `MechanicRoleEvidence` | `role`, `source_component`, `effect_ids`, `semantic_status`, `confidence`, `polarity`, `parameters`, `unresolved_parameters`, `ontology_version` | Inspectable structural support for one mechanic interpretation. |
| `DeckEvolutionGraph` | `edges`, `paths_by_target` | Compatible in-deck definition edges and complete included paths. |
| `AttackBlueprint` | source identity, copies, paths, printed cost/damage, roles, setup requirements, self-costs, Prize worth, confidence, unknown-semantics flag | A possible attack construction target, not a readiness claim. |
| `CapabilitySource` | role/component/card, copies, activation windows, usage scopes, costs, targets, confidence, polarity, unknown flag | One deck resource that may supply a mechanic role. |
| `SemanticActionTemplate` | stable source/effect identity, action kind, prerequisites, target spec/status, costs, state changes, windows, ordering, repeatability, outcome, timing, support, confidence, provenance, unresolved fields | Reusable definition-level semantics. It describes intent and never claims execution. |
| `DeckProfile` | fingerprints, card counts, definitions, evolution graph, attacks, capabilities, action templates, Energy, access summaries, liabilities, unknowns, diagnostics | Exact-deck static conditioning shared by later heuristics, search, and learning. |
| `DeckVariantProfile` | family/archetype IDs, strategic-core/backup attackers, committed evolution lines, support packages, Energy/Prize/setup/damage structure, capability strengths | Cheap catalog-level opponent hierarchy. It is not a runtime reachability or legality claim. |
| `CatalogProfileIndex` | unique profiles, family/archetype membership, per-card document frequency, catalog fingerprint | Deterministic index used by likelihood conditioning and world stratification. |

`RolePolarity` separates beneficial and opponent-pressure capabilities from
self-costs, symmetric effects, and unknown meaning. This prevents a
self-restriction from being mislabeled as an opponent-facing lock.

`DeckProfile.component_semantics_complete(reference)` is deliberately
one-sided: `False` forbids later code from pruning the component on the
assumption that no useful mechanic exists. Partial, opaque, schema-error,
unassessed, and exact-but-unclassified semantic components all remain in
`unknown_capabilities`.

The profile fingerprint is derived from the order-independent `(card_id,
count)` multiset, the full definition-content fingerprint, mechanic-ontology
version, and profile schema version. A renamed archetype or deck label is not
an input.

`heuristics/role_manifest.py` binds the mechanic-ontology version to
corpus-wide role counts and a deterministic per-component evidence
fingerprint. The checked catalog makes extractor drift explicit instead of
silently changing later planner inputs.

## Runtime strategic and heuristic structures

Sources: `heuristics/knowledge.py`, `heuristics/plans.py`,
`heuristics/plan_graphs.py`, `heuristics/deck_probability.py`,
`heuristics/oracles.py`, `heuristics/strategic_state.py`,
`heuristics/candidates.py`, `heuristics/planners/`, `heuristics/evaluator.py`,
`heuristics/intent.py`, `heuristics/agenda.py`, `heuristics/opponent.py`,
`heuristics/probes.py`, `heuristics/trace.py`, `heuristics/transitions.py`,
`heuristics/redaction.py`, `heuristics/baseline.py`

| Structure | Meaning |
| --- | --- |
| `PublicKnowledgeState` | Per-observer visible event/snapshot evidence (public plus that observer's legitimate private identities), exact known locations, shuffle epochs, redacted movements, contradictions, and a deterministic update fingerprint. It contains no posterior probabilities, and instances from different player perspectives must never be shared or merged. |
| `ResourceLedger` / `ResourceCount` | Typed card, mechanic-role, evolution, Energy, board-presence, capacity, action-window, and printed Prize-target counts with visible/known/possible distinctions and evidence. Physical Energy cards and effective units use different query bases; observed but untyped effective units remain possible rather than becoming false zeroes. Exact board occupancy does not depend on visible identity, while printed Prize worth is not treated as an exact live award. |
| `ControlledDeckBelief` / `DeadlineProbabilityEstimate` | Exact submitted multiset reconciled with uniquely observed physical cards, known deck positions, anonymous hidden-zone occupancy, and contradiction diagnostics; bounded multi-requirement draw probability is exact only after complete enumeration. |
| `RelativeTurnPoint` | Actor-relative `(actor/opponent, turn_offset, phase)` point used to order current-turn, reply, and following-turn deadlines without relying on absolute CABT turn orientation. |
| `RequirementUse`, `RequirementReachability`, `ReachabilityDependency` | Required state transition plus deadline, required/guaranteed/possible quantity, exact CABT-backed route, provider/source-zone dependency, probability interval, confidence, and evidence. Resource existence alone does not prove reachability. |
| `TransitionProgram`, `TransitionProgramNode`, `TransitionProgramBranch` | Immutable typed action structure preserving sequence, parallelism, choice, optional, conditional, random, repeated, and opaque nodes with exactness and unresolved fields. It describes semantics but does not execute them. |
| `TransitionSurface`, `OptionTransitionBinding` | Prompt fingerprint plus one typed semantic binding for every CABT choice index. CABT presence proves current usability only. |
| `BoundStrategicTransition` | Candidate/selection identity, bound transition program, and fully materialized template/binding fields, including exact/deferred targets, consumed versus closed windows, ordered timepoints, outcome nature, authority, confidence, and unresolved fields. |
| `AttackState`, `PrizeRoute`, `Plan`, `Requirement`, `Obligation` | Inspectable strategic hypotheses, transition-aware resource deadlines, alternatives, status, confidence, and failure consequences. Plans and obligations are built separately for each actor from that actor's observer ledger. |
| `PlanGoal`, `PlanStep`, `PlanRoute`, `ResourcePool`, `ResourceClaim` | The observer-scoped route DAG and its exact/guaranteed/possible resource vocabulary. Steps carry timing and authority; claims carry consumption, scope, provider alternatives, and deadlines. |
| `JointPlanGraph`, `JointAllocation`, `AllocationConflict` | Canonical planning state, bounded shared allocations, exact conflicts, mutual exclusions, route/resource slack, and explicit truncation diagnostics. Bounds are 16 routes per goal, 4,096 allocator states, and 64 retained allocations. |
| `CandidatePlanImpact`, `OpportunityCost`, `PlanCompatibilityCertificate` | Candidate precommit/reallocation result, lost alternatives and obligation attribution, and exact compatibility-only proof. Compatibility is not goal achievement; `GoalCertificate` remains the CABT-backed achievement contract. |
| `GoalCertificate` | A scoped plan proof with CABT terminal/successor/complete-line authority, semantic actions remaining, requirement slack, invalidation conditions, represented world mass, and exact reservation bindings. Ordinary feasible plans do not issue certificates. |
| `OpponentScenarioSet`, `ThreatEnvelope`, `ControlProjection` | Bounded weighted exact-list hypotheses, structural threats across actor-relative horizons, and conservative control lower bounds. These never materialize inferred opponent hidden zones. |
| `OracleResult` | A conservative fact labeled `proven_true`, `proven_false`, or `unknown`, including evidence and assumptions. |
| `StrategicState` | Pure per-decision composition of observation, fixed root/actor perspectives, controlled-deck belief, controlled and sampled-opponent profiles, opponent scenarios/control, knowledge, transition surface, one ledger and canonical graph per actor/observer, legacy plan/obligation projections, oracles, belief summary, and uncertainty. Those structures participate in state authentication. |
| `CandidateSelection` | One complete ordered legal CABT selection tuple tied to one prompt fingerprint, stable entity/component references, role tags, and semantic confidence. |
| `PlannerAnnotation` / `HeuristicAssessment` | Mechanic-general role annotations and transparent normalized score components, obligation/plan impact, hard classification, confidence, reasons, and optional executed `LineOutcome`. |
| `DeterministicMilestoneVector` | Root-relative exact terminal class plus attack, Prize-clock, catastrophe, readiness, redundancy, plan, resource, and mobility fields. Only the certified subset participates in hard Pareto dominance. |
| `PlanPortfolioVector` / `PlanPortfolioAxis` | Positive-direction strategic axes with per-axis authority, confidence, and evidence. Pareto comparison uses only compatible known authority and leaves missing/unlike axes incomparable. |
| `WithinClassEvaluation`, `RiskPostureDecision`, `PolicyDecisionLevel` | Floor/likely/ceiling value, proof-gated uncertainty posture, and the first hierarchical tier that decided a policy comparison. |
| `ResolutionIntent` | Short-lived semantic continuity across dependent real prompts; it stores stable goal, route, allocation, reservation, entity, and component references plus branch-consensus advice, never a future raw choice index. |
| `TurnAgenda` / `AgendaResolution` | Revisable whole-turn selected plans/routes, allocator reservations, and remaining semantic steps plus explicit rebind/advance/complete/invalidation status. This is separate from one-effect `ResolutionIntent`. |
| `TacticalProbeRequest` / `TacticalProbeResult` | Strictly bounded deterministic one-action CABT probe contract with typed eligibility, timeout/error/cleanup disposition, and optional executed line outcome. |
| `HeuristicDecisionTrace` | Self-authenticating v2 decision record containing state/prompt fingerprints, retained candidates, comparisons, portfolio fronts, agenda/probability/opponent/probe evidence, fallback, and selected indices. V1 is read-only compatibility data. |
| `HeuristicBaselineResult` | Generated/retained candidates, annotations, transitions, assessments, legal baseline/fallback selections, intent/agenda resolution, tactical probes, proof-gated risk posture, first deciding level, reports, and optional authenticated trace. |

`redact_observation_for_opponent()` constructs the non-root observer view used
for the opponent ledger. It preserves public board state and anonymous
hand/deck/Prize occupancy, but removes the root selection prompt, derived
facts, definition links, raw payloads, looked-at identities, root hidden-zone
identities, and raw diagnostic values. Hidden-destination identity events are
downgraded to redacted event variants. `resource_ledgers[i]` therefore means
player `i`'s own observer evidence, not two player summaries computed from the
root's private view.

`project_successor_for_root()` is a separate non-root leaf adapter. It retains
public successor state, removes actor-private identity/raw payloads, and
restores root hand/deck/Prize identities only for zones proven stable by
counts, events, and public serials. The result is marked unbeginable and may be
used only for root heuristic evaluation; it is never a native search state.

## Belief and bounded-search structures

Sources: `search/belief.py`, `search/deck_profiles.py`,
`search/posterior.py`, `search/worlds.py`,
`search/native.py`, `search/boundaries.py`, `search/rollout.py`,
`search/chance.py`, `search/aggregate.py`, `search/trace.py`, `search/engine.py`,
`search/pipeline.py`

| Structure | Meaning |
| --- | --- |
| `HiddenZoneBelief` / `HiddenWorld` | Joint without-replacement hidden-zone constraints and sampled allocations under an explicit exchangeability assumption. |
| `OpponentPrior`, `DeckHypothesis`, `BeliefState` | Versioned exact-list mixture plus separate open-world mass, named likelihood terms, bounded repair witnesses, hierarchy/capability profiles, materialized and total-component ESS, own/opponent hidden constraints, unresolved mass, and unsupported evidence. |
| `BeliefSummary`, `CapabilityProbability` | Root-safe aggregate belief health: entropy, exact-list/family/archetype concentration, capability intervals, materialized/total ESS, and total/unresolved open-world probability. |
| `WorldSelectionContext`, `DeterminizedWorld`, `WorldBatch` | Decision-conditioned representative strata and exact native hidden arrays. Sample weight, represented/completed/validation/atomic mass, selection kind, certification, and capability coverage remain separate. |
| `NativeSearchNode` / `NativeSearchArena` | Typed CABT `SearchBegin`/`SearchStep` boundary with strict shape, root-token, parent, generation, release, and arena-lifecycle validation. |
| `BoundaryTracker`, `SearchRouteDecision`, `ContinuationDecision` | Semantic horizon detection, evidence-gated requested/effective routing, and actor-visible prompt-by-prompt rollout policy. |
| `ProbabilityBound`, `CardRequirement`, `ExactRequirementAnalysis`, `CandidateChanceCertificate`, `StochasticMilestoneVector` | Narrow exact analytic chance evidence bound to one state/belief/plan/question scope. Runtime candidate certificates are diagnostic-only. |
| `CandidateWorldResult`, `WorldEvaluationRound` | One typed leaf/round with chance status/method, opponent dependency, categorical outcome, root-safe milestone certificate, event fingerprint, and explicit mass fields. |
| `CandidateEstimate`, `PairedDeltaEstimate`, `OverrideDecision` | Common-world paired intersections, validated mass/ESS/uncertainty, required-stratum agreement, typed evidence class, and an override basis of visible proof, paired categorical, paired milestone, or paired utility. |
| `SearchTrace` / `SearchResult` | Trace v10 authenticated operational evidence, including retention/cap stages, route, world masses/strata, chance analysis, leaf certificates, estimates, and the selected root tuple; no live native node or hidden identities escape. |
| `SearchPipelineResult` | End-to-end public-knowledge, hierarchical belief, decision-conditioned common worlds, analytic diagnostics, heuristic fallback, and bounded-search composition. |

`search_begin_input` remains an opaque CABT root token. It is validated and
passed only to native `SearchBegin`; it is never treated as a Python search
state or reusable descendant token.

The compatibility properties `posterior_weight` and
`posterior_weight_covered` retain older call sites but have conservative,
documented meanings. New code should use `sample_weight`, `represented_mass`,
`completed_mass`, `validation_mass`, `paired_validated_mass`, and
`agreement_mass` directly. Native chance authority is similarly independent
of analytic fixed-draw certificates: the latter cannot alter leaf chance,
candidate order, aggregation, or override decisions.

## Shared-learning structures

Sources: `learning/contracts.py`, `learning/encoding.py`,
`learning/dataset.py`, `learning/trace_dataset.py`, `learning/prior.py`,
`learning/value.py`, `learning/artifacts.py`, `learning/splits.py`,
`learning/metrics.py`, `learning/gates.py`, `learning/advisors.py`,
`learning/self_play.py`

| Structure | Meaning |
| --- | --- |
| `SparseFeatures`, `PolicyExample`, `ValueExample`, `LearningDataset` | Versioned structural features with explicit missingness, grouped examples, and frozen dataset provenance. Deck fingerprints are split metadata, not behavioral inputs. |
| `SparseLinearPolicyPrior` | Deterministic shared candidate scorer with candidate-context interactions distilled from complete search rankings. |
| `SparseLinearLeafValue` / `IsotonicCalibration` | Shared nonterminal utility model with disjoint-group terminal calibration; exact terminal utility always takes precedence. |
| Model artifact contracts | Content-addressed weights, model/feature versions, training configuration, and training-dataset fingerprint with strict compatibility checks. |
| Held-out split and gate contracts | Leakage-aware deck/card/mechanic partitions, artifact provenance, seat-balanced paired metrics, legality/fallback/oracle checks, and a promotion report. |
| Self-play contracts | Diverse policy/deck population, deterministic seat-balanced jobs, replay-linked results, and resumable pending-job calculation. |
| `TraceDatasetConfig`, `TraceCompatibility`, `TraceDatasetShard` | Complete common-world search evidence, evaluator/representation/gate compatibility, authenticated source-trace identities, and merge-safe frozen dataset shards. |
| `SharedCandidatePriorAdvisor`, `SharedLeafValueAdvisor` | Optional online adapters that use the exact frozen structural feature vocabulary used during training. |

There is still no second executable effect engine or `MoveDefinition`.
Learned artifacts are optional advisors, and no artifact is promoted until
real held-out evidence passes the generalization gate.

`search_trace_to_shard()` requires both a `SearchTrace` and the exact root
`StrategicState`. It recomputes the prompt, deck-profile, public-knowledge, and
strategic-state fingerprints; rejects incomplete, failed, or low-coverage
traces; and forbids teacher targets, raw card/deck identity, fingerprints,
outcomes, and sampled hidden-world information from serving features. Only
shards with the same complete compatibility fingerprint may be merged. The
current bridge emits policy examples only because traces do not authenticate
the complete nonterminal leaf feature vector. The candidate-prior advisor runs
the same serving-context validator; the leaf advisor uses the frozen leaf
encoder and never substitutes a sampled opponent profile for the root's
aggregate opponent-belief encoding.

## Policy synthesis, arena, and replay structures

Sources: `policies/profile_synthesis.py`, `policies/profiled.py`,
`grind_manifest.py`, `arena/`, `replays/`

| Structure | Meaning |
| --- | --- |
| `DeckPolicyArtifact`, `DeckPlanGraph`, `DeckPlanPath` | Deterministically synthesized policies-layer analysis, static strategy routes, and `ArchetypeProfile` payload for one exact validated deck. Artifacts include definition/deck provenance and never execute a plan graph as game rules. |
| `ProfiledArchetypePolicy` | Reviewed-policy adapter that resolves an artifact by deck-content fingerprint, validates every referenced card/attack against the controlled deck, and then reuses the canonical reviewed-policy scoring engine. |
| `HeuristicGrindManifest`, `HeuristicGrindJob` | Frozen baseline-only 520-game schedule over eight decks, ten policy seeds, both seats, and four suite kinds. The manifest authenticates the v2 NDJSON trace contract and explicitly excludes search. |
| `ArenaPolicy`, `MatchJob`, `ArenaManifest` | Registered participant plus exact deck, one both-seat scheduled game, and the immutable self-fingerprinting tournament schedule. Resume uses the stored manifest rather than current registry state. |
| Arena result row / tournament report | Append-only `arena-match-result.v1` attempts authenticated to one manifest and reconciled to one authoritative row per job; `arena-tournament-report.v1` summarizes health, standings, intervals, matchup/seat effects, telemetry, and Bradley–Terry strength. |
| `RecordedDecision` | One replay prompt at step `t` aligned with selected CABT indices from the same seat at step `t+1`, including range validity and prompt metadata. |
| Replay episode/decision extracts | `replay-extract.v1` Parquet tables partitioned by date with episode provenance, decks, outcomes, first player, archetype labels, and aligned decision rows. |

Generated policy names and replay archetype labels are descriptive provenance.
Only exact deck fingerprints select a generated runtime policy, and replay
labels never become live hidden-state evidence.

## Module-to-schema index

| Module | Public schema/data structures |
| --- | --- |
| `cabt_protocol.py` | Exact CABT wire enums, validation maps, protocol fingerprint |
| `cabt_identity.py` | Compact attack ownership/order and sparse static identity mapping |
| `models.py` | Shared vocabulary, static definitions, runtime instances/snapshots |
| `card_db.py` | Canonical definition construction, audit, and evolution graph |
| `query_vocabulary.py` | Static/runtime query-token registry and corpus token collector |
| `effects/ir.py` | Canonical semantic value, activation, rule, and node schema |
| `effects/schema.py` | Compiler input/result |
| `effects/grammar/` | Exact source-to-IR parser internals |
| `effects/source.py` | High-recall lexical family evidence |
| `effects/audit.py` | Exhaustive corpus loading and reporting |
| `effects/semantics_manifest.py` | Frozen corpus semantic hashes and drift reports |
| `actions.py` | Legal prompt and option variants |
| `state.py` | Snapshot parser and positional resolution helpers |
| `events.py` | All observed/redacted event variants |
| `links.py` | Definition-link index and runtime link results |
| `observation.py` | Composed observation, derived facts, unified diagnostics |
| `decks.py` | Card-ID deck lists and validation |
| `heuristics/contracts.py` | Phase 1 mechanic evidence, deck-profile, attack, capability, Energy, access, and diagnostic contracts |
| `heuristics/roles.py` | Versioned structural mechanic-role extraction |
| `heuristics/role_manifest.py` | Checked corpus role counts and per-component evidence fingerprint |
| `heuristics/deck_profile.py` | Validated exact-deck static analysis and fingerprints |
| `heuristics/deck_probability.py` | Controlled-deck reconciliation and bounded deadline probability |
| `heuristics/knowledge.py` | Observer-scoped visible evidence and typed runtime resource ledger |
| `heuristics/redaction.py` | Conservative opponent-observer view and root-private identity scrubbing |
| `heuristics/plans.py` | Relative turn points, attack readiness, Prize routes, plans, requirements, and obligations |
| `heuristics/plan_graphs.py` | Alternative routes, shared allocations, plan impacts, and compatibility certificates |
| `heuristics/transitions.py` | Typed semantic transition programs, current option surface, and candidate bindings |
| `heuristics/opponent.py` | Exact-list scenarios, structural threats, and conservative control projection |
| `heuristics/oracles.py` | Explicit proof-status tactical facts |
| `heuristics/strategic_state.py` | Pure per-decision strategic composition |
| `heuristics/candidates.py` | Complete/bounded legal candidate tuples, retention, and recall reports |
| `heuristics/planners/` | Mechanic-general attack, Energy, information, tutor/discard, board, recovery, Tool, Stadium, and disruption annotations |
| `heuristics/evaluator.py` | Hierarchical candidate, plan-portfolio, milestone, and root-perspective leaf evaluation |
| `heuristics/intent.py` | Stable dependent-prompt continuity |
| `heuristics/agenda.py` | Revisable whole-turn plan and reservation continuity |
| `heuristics/probes.py` | Bounded deterministic CABT tactical-probe contracts |
| `heuristics/trace.py` | Authenticated v2 heuristic decision traces |
| `heuristics/baseline.py` | Reusable deterministic v11 heuristic pipeline |
| `search/belief.py` | Hidden multiset constraints and joint sampling primitives |
| `search/posterior.py` | Validated-list priors and hard evidence conditioning |
| `search/worlds.py` | Exact weighted `SearchBegin` world materialization |
| `search/native.py` | Typed CABT native wrapper and arena lifecycle |
| `search/engine.py` | World-major bounded search and safe override |
| `search/pipeline.py` | End-to-end baseline/belief/world/search composition |
| `learning/` | Structural datasets, authenticated trace bridge, shared models/advisors, artifacts, splits, metrics, gates, and self-play contracts |
| `policies/base.py` | Policy lifecycle, action views, decisions, and explicit fallback |
| `policies/registry.py` | Reviewed runnable-policy provenance and default decks |
| `policies/profile_synthesis.py` | Static per-deck policy analysis, plan graph, artifact, and manifest construction |
| `policies/profiled.py` | Runtime policy-artifact resolution and exact-deck validation |
| `grind_manifest.py` | Frozen heuristic-only grind schedule and fingerprint validation |
| `arena/` | Tournament manifests/jobs, execution, result reconciliation, reports, and statistics |
| `replays/` | Replay access/provenance, aligned decisions, extraction, archetype labels, and ladder reports |

## Main construction and parsing entry points

| Function | Input | Output / responsibility |
| --- | --- | --- |
| `load_cabt_identity()` | Fingerprinted compact JSON | Strict `CabtIdentity`. |
| `load_card_db_with_audit()` | Printed CSV and CABT identities | Card-definition mapping plus `CardDatabaseAudit`. |
| `load_card_db()` | Same sources | Strict card-definition mapping. |
| `build_evolution_graph()` | Definition mapping | `EvolutionGraph`. |
| `build_card_definition_index()` | Definition mapping | Immutable `CardDefinitionIndex`. |
| `collect_query_tokens()` | Compiled semantic effects | Every query operand token emitted by the corpus. |
| `compile_effect()` | `RawEffectRecord` | `CompilationResult`. |
| `audit_effect_corpus()` | Card CSV and optional deck paths | Exhaustive JSON-ready semantic coverage report. |
| `parse_selection_prompt()` | Raw observation | `SelectionPrompt` or `None`. |
| `parse_snapshot()` | Raw observation and optional definitions | `GameSnapshot` or `None`. |
| `parse_events()` | Raw logs | Position-stable `tuple[ObservedEvent, ...]`. |
| `build_definition_link_index()` | Definition mapping | Strict immutable `DefinitionLinkIndex`. |
| `resolve_observation_links()` | Snapshot, prompt, events, link index | `ObservationLinks`. |
| `parse_observation()` | Complete raw observation and definition index | Composed `ParsedObservation`. |
| `build_action_views()` | Parsed observation and definitions | Legal options joined to runtime/static/effect context. |
| `Policy.decide()` | Actionable `ParsedObservation` | Inspectable `Decision` containing CABT list positions. |
| `build_deck_profile()` | Validated deck plus definitions | Immutable exact-deck structural profile. |
| `build_controlled_deck_belief()` | Observation, controlled profile, and player | Reconciled exact own-deck belief without invented hidden positions. |
| `redact_observation_for_opponent()` | Root-observer `ParsedObservation` and root seat | Conservative opponent-observer view. |
| `build_strategic_state()` | Observation, controlled profile, observer knowledge, and optional belief/profile inputs | Fingerprinted observer-scoped strategic view. |
| `run_heuristic_baseline()` | Strategic inputs and legal prompt | Candidates, transitions, assessments, selected baseline, intent/agenda, probes, and optional trace. |
| `run_search_pipeline()` | Baseline inputs, opponent prior, native arena, and budgets | Belief/world/search result with validated fallback. |
| `synthesize_deck_policy()` | Validated deck, definitions, meta benchmarks, and provenance | Fingerprinted policy profile, static plan graph, and analysis artifact. |
| `build_round_robin_manifest()` | Arena participants and schedule settings | Immutable both-seat tournament manifest and jobs. |
| `iter_recorded_decisions()` | Recorded episode | Seat-correct `t -> t+1` replay decisions. |
| `search_trace_to_shard()` | Search trace plus its exact root strategic state | Authenticated distillation dataset shard. |
| `merge_trace_shards()` | Compatibility-identical shards | One deduplicated frozen training shard. |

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
   change; update [testing_framework.md](testing_framework.md) when the owning
   gate, evidence format, or promotion order changes.
10. For strategic/search/learning changes, update the owning version tuple and
    prove observer scoping plus offline/online feature parity.
