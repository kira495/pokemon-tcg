# Pokemon TCG AI Architecture

> **2026-07 update.** This document describes the v1 foundation; it remains
> accurate for the core parsing/feature/lexicographic layers, but the system
> has since grown a learned-policy stack (frozen-v1 adapter, hybrid context
> dispatch, feature-set manifests, dataset export, training, unified
> promotion gate, experiment records). The 'What Is Not Here Yet' roadmap at
> the bottom is now largely implemented. Current architecture:
> [learned-policy-architecture.md](learned-policy-architecture.md); decisions:
> [adr/](adr/) 0002-0012.

This branch is a from-zero foundation. It keeps card data, runtime game state,
deck validation, effect taxonomy, feature schemas, baseline policy logic, and
local evaluation tooling separate. The core package owns the reusable agent
brain: domain models, feature vectors, deck validation, and policy scoring.
The `research/` layer is the lab around that brain: schedules, arena runs,
trace normalization, loss mining, reports, gates, and leaderboards. Copied
Kaggle rule-based agents still live in an isolated eval-only folder and are
referenced by research configs rather than imported by core.

## Current Shape

```mermaid
flowchart TD
    CSV["data/EN_Card_Data.csv"] --> CardDB["card_db.py"]
    CardDB --> CardDefs["CardDefinition objects"]
    CardDB --> Evolution["EvolutionGraph"]

    CardDefs --> Effects["effects.py"]
    Effects --> EffectDefs["EffectDefinition catalog"]

    Obs["CABT observation"] --> State["state.py"]
    State --> Snapshot["GameSnapshot"]

    Actions["CABT legal options"] --> ActionAdapter["actions.py"]
    ActionAdapter --> ActionOptions["ActionOption objects"]
    Snapshot --> Features["features.py"]
    ActionOptions --> Features
    CardDefs --> Features
    FeatureRegistry["features_registry.py"] --> Features
    Features --> Policy["policy.py"]

    DeckCSV["configs/decks/*.csv"] --> Decks["decks.py"]
    DeckGen["scripts/generate_research_decks.py"] --> ResearchDecks["research/configs/decks/*"]
    CardDefs --> DeckGen
    ResearchDecks --> Decks
    KaggleDecks["kaggle_agents/*/deck.csv"] --> Decks

    RunBattles["scripts/run_battles.py"] --> Docker["Docker CABT runtime"]
    RunBattles --> Decks
    RunBattles --> Policy
    RunBattles --> KaggleAgents["kaggle_agents/*/agent.py"]
    KaggleAgents --> CGShim["cg/api.py compatibility shim"]
    CGShim --> CardDB
    Docker --> CABTReplay["replay.json + visualize.json"]
    CABTReplay --> RenderBattle["scripts/render_battle.py"]
    RenderBattle --> Viewer["viewer.html"]
    RunBattles --> EvalSummary["summary.json + summary.csv + run.log"]

    ResearchLoop["scripts/run_research_loop.py"] --> Matchmaker["research/runners/matchmaker.py"]
    ResearchLoop --> Arena["research/runners/arena.py"]
    Arena --> RunBattles
    Matchmaker --> ResearchConfigs["research/configs/*"]
    EvalSummary --> TraceStore["research/stores/trace_store.py"]
    TraceStore --> Analysis["research/analysis/*"]
    Analysis --> ResearchOut["outputs/research/*"]
    ResearchLoop --> Leaderboard["research/stores/leaderboard_store.py"]
    Leaderboard --> ResearchOut

    AnalyzeLosses["scripts/analyze_losses.py"] --> TraceStore
    AnalyzeLosses --> Analysis
    MineUnknown["scripts/mine_unknown_actions.py"] --> ActionAdapter
    MineUnknown --> CABTReplay
    MineUnknown --> ResearchOut

    CardDefs --> ValidateDomain["scripts/validate_domain.py"]
    EffectDefs --> ValidateDomain
    Evolution --> ValidateDomain
    Decks --> ValidateDomain
    Decks --> ValidateDeck["scripts/validate_deck.py"]
```

## Source Map

| Path | Responsibility |
| --- | --- |
| `src/pokemon_tcg_ai/models.py` | Domain objects and enums shared by the rest of the foundation. |
| `src/pokemon_tcg_ai/card_db.py` | Load CSV rows into immutable card definitions and evolution links. |
| `src/pokemon_tcg_ai/effects.py` | Classify raw effect text into effect kind, timing, tags, and review confidence. |
| `src/pokemon_tcg_ai/state.py` | Parse CABT observations into runtime snapshots. |
| `src/pokemon_tcg_ai/actions.py` | Preserve CABT legal options and map known raw action codes to stable action kinds. |
| `src/pokemon_tcg_ai/features_registry.py` | Define the broad feature schema and vector ordering used by heuristic and future ML policies. |
| `src/pokemon_tcg_ai/features.py` | Compute the selected v1 state and action feature values from snapshots, legal actions, and card definitions. |
| `src/pokemon_tcg_ai/policy.py` | Score legal actions with the modular v1 lexicographic baseline policy. |
| `src/pokemon_tcg_ai/decks.py` | Load, write, summarize, and validate deck CSVs. |
| `cg/api.py` | Minimal compatibility shim for copied Kaggle sample agents that expect `cg.api`. |
| `kaggle_agents/` | Isolated copied Kaggle rule-based agents and their deck CSVs for eval only. |
| `scripts/run_battles.py` | Run one or many CABT battles, save replay artifacts, deck copies, logs, and summaries. |
| `scripts/analyze_losses.py` | Analyze legacy or research runs and write versioned metrics, labels, traces, and reports. |
| `scripts/generate_research_decks.py` | Deterministically generate the static research deck corpus and coverage reports. |
| `scripts/mine_unknown_actions.py` | Mine unresolved CABT action triples from policy traces and render compact debug replay sets. |
| `scripts/run_research_loop.py` | Run a configured research schedule through the arena, analyzer, gate, and leaderboard. |
| `scripts/render_battle.py` | Build a HEROZ replay viewer HTML file from `replay.json` or `visualize.json`. |
| `scripts/validate_domain.py` | Validate the card DB, effect catalog, evolution graph, decks, and optional saved observations. |
| `scripts/validate_deck.py` | Validate one 60-card deck against the card DB. |
| `research/configs/` | Experiment, opponent, gate, and future search-space configs for research runs. |
| `research/configs/decks/` | Generated quality and coverage deck corpus plus deck index and card coverage report. |
| `research/runners/` | Research schedule expansion and arena wrappers around the low-level evaluator. |
| `research/stores/` | Normalized game/decision trace loading, JSONL writing, and leaderboard records. |
| `research/analysis/` | Metrics, matchup reports, heuristic loss labels, suspicious-decision mining, and regression helpers. |
| `outputs/evals/` | Historical and low-level evaluator outputs. Treat as source data, not as research reports. |
| `outputs/research/` | Versioned research analysis outputs, run manifests, metrics, gates, reports, and leaderboard records. |

## Data Boundaries

The most important rule is that card definitions and runtime state are separate.

```mermaid
flowchart LR
    subgraph Immutable["Immutable card data"]
        CSVRows["CSV rows"] --> CardDefinitions["CardDefinition"]
        CardDefinitions --> PokemonCard["PokemonCardDefinition"]
        CardDefinitions --> TrainerCard["TrainerCardDefinition"]
        CardDefinitions --> EnergyCard["EnergyCardDefinition"]
        PokemonCard --> Attacks["AttackDefinition"]
        Attacks --> AttackEffects["EffectDefinition"]
        TrainerCard --> CardEffects["EffectDefinition"]
        EnergyCard --> EnergyEffects["EffectDefinition"]
    end

    subgraph Runtime["Runtime game state"]
        RawObs["CABT observation"] --> CardInstances["CardInstance"]
        RawObs --> PokemonInPlay["PokemonInPlay"]
        PokemonInPlay --> EnergyCards["energy_cards"]
        PokemonInPlay --> ToolCards["tools"]
        PokemonInPlay --> EvolutionStack["evolution_stack"]
        PokemonInPlay --> CardInstances
    end
```

## Runtime Identity

Runtime objects use a few identifiers for different jobs:

- `CardDefinition` is immutable card metadata from the CSV, keyed by `card_id`.
  Trainer cards keep their subtype through `TrainerKind`: `item`, `supporter`,
  `stadium`, and `tool`. Pokemon Tool cards are Tools, not Items.
- `CardInstance` is a physical observed card in a match. It keeps the shared
  `card_id`, plus runtime identity such as `serial`, `player_index`, `zone`,
  and the original CABT payload.
- `PokemonInPlay` is a board object built from a card instance plus changing
  battle state such as HP, attachments, evolution stack, and whether it appeared
  this turn. Attached Pokemon Tool cards live in the `tools` tuple.
- `TurnUsageSnapshot` records turn-scoped limits that affect legal actions,
  such as whether the player has already played a Supporter, attached energy,
  played a Stadium, or retreated this turn.

## Domain Model

```mermaid
classDiagram
    class CardDefinition {
        int card_id
        str name
        str stage_label
        str rule
        str category
        str previous_stage
        int hp
        str card_type
        str weakness
        str resistance
        int retreat
        tuple attacks
        tuple effects
    }

    class PokemonCardDefinition
    class TrainerCardDefinition
    class EnergyCardDefinition

    class TrainerKind {
        item
        supporter
        stadium
        tool
    }

    class AttackDefinition {
        str name
        str cost
        str damage
        str effect
        tuple cost_symbols
        tuple effects
    }

    class EffectDefinition {
        int source_card_id
        str source_name
        str source_kind
        str raw_text
        EffectKind kind
        EffectTiming timing
        tuple tags
        str confidence
    }

    class EvolutionGraph {
        children_by_parent_name
        children_by_parent_card_id
    }

    CardDefinition <|-- PokemonCardDefinition
    CardDefinition <|-- TrainerCardDefinition
    CardDefinition <|-- EnergyCardDefinition
    CardDefinition --> TrainerKind
    PokemonCardDefinition --> AttackDefinition
    AttackDefinition --> EffectDefinition
    TrainerCardDefinition --> EffectDefinition
    EnergyCardDefinition --> EffectDefinition
    EvolutionGraph --> CardDefinition
```

## Runtime Snapshot Model

```mermaid
classDiagram
    class GameSnapshot {
        int active_player
        int turn
        PlayerSnapshot us
        PlayerSnapshot opponent
        TurnUsageSnapshot turn_usage
        tuple stadium
        raw
    }

    class PlayerSnapshot {
        int index
        PokemonInPlay active
        tuple bench
        int bench_max
        tuple hand_cards
        int hand_count
        bool hand_visible
        int deck_count
        int prizes_left
        tuple discard
        tuple prize_cards
        frozenset statuses
    }

    class PokemonInPlay {
        int card_id
        str name
        int hp
        int max_hp
        tuple energies
        Zone zone
        int serial
        int player_index
        bool appeared_this_turn
        tuple energy_cards
        tuple tools
        tuple evolution_stack
    }

    class CardInstance {
        int card_id
        int serial
        int player_index
        Zone zone
        raw
    }

    class TurnUsageSnapshot {
        int first_player
        bool supporter_played
        bool stadium_played
        bool energy_attached
        bool retreated
        int turn_action_count
    }

    GameSnapshot --> PlayerSnapshot
    GameSnapshot --> TurnUsageSnapshot
    PlayerSnapshot --> PokemonInPlay
    PlayerSnapshot --> CardInstance
    PokemonInPlay --> CardInstance
```

## Load Flow

```mermaid
sequenceDiagram
    participant CSV as EN_Card_Data.csv
    participant DB as card_db.py
    participant FX as effects.py
    participant M as models.py
    participant V as validate_domain.py

    CSV->>DB: read row-per-move CSV
    DB->>DB: group rows by Card ID
    DB->>FX: classify Effect Explanation text
    FX-->>DB: EffectDefinition(kind, timing, tags, confidence)
    DB->>M: create CardDefinition subclasses
    DB->>M: create EvolutionGraph
    M-->>V: definitions, effects, evolution links
    V->>V: check counts and deck references
```

## Snapshot Flow

```mermaid
sequenceDiagram
    participant CABT as CABT observation
    participant State as state.py
    participant M as models.py
    participant Consumer as Future consumer

    CABT->>State: raw obs dict
    State->>M: CardInstance for visible cards
    State->>M: PokemonInPlay for active and bench
    State->>M: PlayerSnapshot for us and opponent
    State->>M: GameSnapshot with turn usage
    M-->>Consumer: typed runtime state
```

## Feature And Policy Flow

The feature registry names the possible vector space; the v1 feature config
chooses a small ordered subset for the current baseline. The computed feature
module fills that subset from visible game state and legal CABT options. Policy
code then scores each legal action; it does not mutate game state or execute
card effects.

For the current lexicographic keys, scoring meanings, and debug workflow, see
[`docs/policy.md`](policy.md).

```mermaid
sequenceDiagram
    participant CABT as CABT observation
    participant State as state.py
    participant Actions as actions.py
    participant Registry as features_registry.py
    participant Features as features.py
    participant Policy as policy.py
    participant Agent as v1 runner agent

    CABT->>State: parse_snapshot(obs, cards)
    CABT->>Actions: parse_action_options(obs)
    Registry->>Features: v1 ordered feature names
    State-->>Features: GameSnapshot
    Actions-->>Features: tuple[ActionOption, ...]
    Features-->>Policy: state/action FeatureVector values
    Policy-->>Agent: ranked ActionScore rows
    Agent-->>CABT: selected legal option indexes
```

Current policy boundaries:

- Prize picks stay blind; hidden prize options receive the same forced-prize
  score and use only stable tie-breaking.
- CABT remains the source of truth for legality. `actions.py` only names known
  raw code triples, including switch/promote selections and confirmed
  card-effect prompts such as discard costs, deck-to-bench choices,
  attach-effect source/target choices, attack targets, damage-counter movement,
  energy movement, fossil play-as-Pokemon actions, attack-disabling prompts,
  prize reset/inspection, Rare Candy evolution, optional yes-no effects, and
  setup number choices.
- The v1 policy is intentionally heuristic and lexicographic. It has separate
  subkeys for main actions, promotion, setup, benching, card picks, discard, and
  energy discard.
- State features now include bench attacker readiness counts. The current policy
  uses those counts to decide when to convert pressure with an attack, when to
  create a backup attacker, and when to guard against immediate board wipe.
- Action features include target Pokemon facts for decisions such as promotion
  and energy attachment: target existence, HP, HP ratio, energy count, best
  attack damage, energy shortfall, and tool presence.

## Evaluation Flow

The evaluation layer is intentionally script-oriented. It can use simple
built-in agents, the core `v1` policy agent, copied Kaggle reference agents,
configured deck files, or experimental generated decks. It runs policy code from
the core package but keeps battle orchestration, generated outputs, and copied
sample agents outside the domain model.

```mermaid
sequenceDiagram
    participant User
    participant Eval as scripts/run_battles.py
    participant Registry as kaggle_agents/registry.py
    participant CorePolicy as pokemon_tcg_ai/policy.py
    participant Shim as cg/api.py
    participant CABT as Docker CABT runtime
    participant Render as scripts/render_battle.py
    participant Out as outputs/evals/*

    User->>Eval: count, agents, decks, seed, output dir
    Eval->>CorePolicy: resolve v1 built-in agent
    Eval->>Registry: resolve named Kaggle agents
    Registry->>Shim: import compatibility API for sample agents
    Eval->>CABT: run battle with selected agents and decks
    CABT-->>Eval: env.toJSON and visualize payload
    Eval->>Out: replay.json, visualize.json, meta.json, deck copies
    Eval->>Out: optional p0_policy.jsonl / p1_policy.jsonl
    Eval->>Render: create viewer.html
    Eval->>Out: summary.json, summary.csv, run.log
```

`scripts/run_battles.py` remains the stable low-level evaluator. The research
layer wraps it instead of replacing it, so old eval commands and artifacts stay
useful.

## Research Deck Corpus

The low-level deck runtime format remains a simple 60-line card-ID CSV consumed
by `src/pokemon_tcg_ai/decks.py`. Research adds a static generated corpus above
that format:

```text
research/configs/decks/
  index.yaml
  coverage_report.md
  generated/
    quality/   # 30 coherent benchmark decks
    coverage/  # coherent coverage decks; every DB card appears at least once
```

`scripts/generate_research_decks.py` is deterministic. It is used to create or
refresh the corpus, not during normal battle execution. `research/runners`
expands `candidate.deck_manifest` entries into explicit `MatchSpec` rows with
`candidate_deck_id`, `candidate_deck_bucket`, and `candidate_deck_tags` so
analysis never infers candidate deck identity from p0/p1 filenames.

Current generated-deck experiments:

```text
deck_quality_v1.yaml   # 30 quality decks x 4 Kaggle opponents x 2 seats = 240 games
deck_coverage_v1.yaml  # 134 coverage decks x 4 Kaggle opponents x candidate seat 0 = 536 games
```

## Research Flow

The research layer repeatedly asks whether a policy/config/run is actually
better across explicit opponents, seats, decks, and seeds. It can analyze old
`outputs/evals/*` runs or produce new `outputs/research/*` runs. It does not
own game rules or feature computation.

```mermaid
flowchart TD
    Candidate["candidate policy/config"] --> Smoke["smoke checks and small schedule"]
    Smoke --> Matchmaker["research/runners/matchmaker.py"]
    OppConfigs["research/configs/opponents/*.yaml"] --> Matchmaker
    DeckIndex["research/configs/decks/index.yaml"] --> Matchmaker
    GateConfig["research/configs/gates/*.yaml"] --> Gate
    Experiment["research/configs/experiments/*.yaml"] --> Matchmaker

    Matchmaker --> Schedule["MatchSpec list with candidate/opponent seats and candidate deck ids"]
    Schedule --> Arena["research/runners/arena.py"]
    Arena --> RunBattles["scripts/run_battles.py"]
    RunBattles --> LowLevelOut["game summaries, replays, optional policy JSONL"]

    LowLevelOut --> TraceStore["research/stores/trace_store.py"]
    TraceStore --> Normalized["GameRecord + DecisionTrace JSONL"]
    Normalized --> Taxonomy["research/analysis/loss_taxonomy.py"]
    Normalized --> Miner["research/analysis/decision_miner.py"]
    Normalized --> Matchups["research/analysis/matchup_report.py"]

    Taxonomy --> Reports["diagnostic_report.md + loss_taxonomy.json"]
    Miner --> Reports
    Matchups --> Metrics["metrics.json"]
    Metrics --> Gate["basic promotion gate"]
    Gate --> Archive["leaderboard.jsonl"]
    Reports --> ResearchOut["outputs/research/<run_id>/"]
    Metrics --> ResearchOut
    Archive --> ResearchOut

    TraceStore --> UnknownMine["scripts/mine_unknown_actions.py"]
    UnknownMine --> UnknownDebug["unknown triple reports + replay HTML"]
    UnknownDebug --> ResearchOut
```

For a full research-layer reference, see [`docs/research.md`](research.md).

## Agent Boundaries

```mermaid
flowchart LR
    subgraph Core["src/pokemon_tcg_ai"]
        Models["models.py"]
        CardDB["card_db.py"]
        State["state.py"]
        Actions["actions.py"]
        Registry["features_registry.py"]
        Features["features.py"]
        Policy["policy.py"]
        Decks["decks.py"]
        Effects["effects.py"]
    end

    subgraph Eval["Eval-only code"]
        Runner["scripts/run_battles.py"]
        Shim["cg/api.py"]
        Samples["kaggle_agents/*"]
        Outputs["outputs/evals/*"]
    end

    subgraph Research["research"]
        ResearchConfigs["configs/*.yaml"]
        ResearchRunners["runners/*"]
        ResearchStores["stores/*"]
        ResearchAnalysis["analysis/*"]
        ResearchOutputs["outputs/research/*"]
    end

    Samples --> Shim
    Shim --> CardDB
    Runner --> Decks
    Runner --> Policy
    Policy --> Features
    Features --> Registry
    Features --> Actions
    Features --> State
    Features --> CardDB
    Runner --> Samples
    Runner --> Outputs
    ResearchRunners --> Runner
    ResearchConfigs --> ResearchRunners
    Outputs --> ResearchStores
    ResearchStores --> ResearchAnalysis
    ResearchAnalysis --> ResearchOutputs
    ResearchRunners --> ResearchOutputs
    Core -. "no dependency on copied agents" .-> Eval
    Core -. "no dependency on research" .-> Research
```

## Effect Taxonomy

`effects.py` does not execute effects. It only labels text so later code can
reason about what kind of effect a card likely has.

```mermaid
flowchart TD
    Text["Effect Explanation"] --> Kind["EffectKind"]
    Text --> Timing["EffectTiming"]
    Text --> Tags["tags"]
    Text --> Confidence["confidence"]

    Kind --> Examples["draw, search, attach_energy, evolve, heal, discard"]
    Timing --> TimingExamples["immediate, passive, on_play, once_per_turn"]
    Tags --> TagExamples["search_deck, bench_basic, gust_opponent, tool_removal"]
    Confidence --> Review["inferred or needs_review"]
```

Domain validation checks that CSV Trainer labels map to distinct trainer kinds,
including that Pokemon Tool cards classify as `tool` rather than `item`.

## What Is Not Here Yet

```mermaid
flowchart TD
    Foundation["Current foundation"] --> Actions["Known action adapter"]
    Actions --> Features["V1 factual feature vectors"]
    Features --> V1Policy["V1 lexicographic baseline"]
    V1Policy --> FutureEffects["Effect resolution / simulation"]
    FutureEffects --> FutureBelief["Belief features"]
    FutureBelief --> FutureSearch["Search or learned policy"]
    FutureSearch --> FutureSubmission["Submission agent"]

    Foundation --> EvalHarness["Local eval harness"]
    EvalHarness --> ResearchLayer["Research analyzer and arena MVP"]
    ResearchLayer --> FutureGates["Statistical promotion gates"]
    ResearchLayer --> FutureSearchSpace["Configurable policy search spaces"]
```

The next layers should build on the current v1 baseline without turning it into
an unbounded rule dump:

1. Expand known CABT action codes from real battle logs.
2. Add effect-aware feature computation and eventually lightweight state
   transition estimates.
3. Add belief features for hidden information only after factual features are
   reliable.
4. Add submission-oriented policy/search logic or learned scoring on top of the
   stable current policy APIs.
5. Add configurable policy search spaces only after the analyzer and arena
   outputs are reliable.

The local eval harness, v1 policy, and research analyzer/arena MVP now exist.
Copied Kaggle agents remain reference opponents rather than architecture for
our own policy layer.

## Documentation Style

This repo uses lightweight architecture-as-code:

- Mermaid diagrams in Markdown for fast editing and code review.
- C4-inspired zoom levels: system flow, modules, domain model, runtime model.
- ADRs for decisions that future branches should understand before changing.

For bigger systems, teams often move to Structurizr DSL for formal C4 diagrams
or arc42 for full architecture documentation. For this project, Mermaid plus
short ADRs is enough and keeps the docs close to the code.
