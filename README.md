# Pokémon TCG AI Labs

This Python toolkit helps you build Pokémon TCG agents, test them in the local
CABT simulator, and compare their play with games from the Kaggle ladder.

- **Local tournament** — 14 agents played 10,080 games with zero illegal moves.
  Crustle led the field with an 83.4% score rate.
- **Kaggle ladder** — 9,219 replays captured 1.51 million decisions.

**Start with these two docs**
1. [Evaluation findings](docs/insights/arena_stage1_and_ladder_2026-08-15.md) — which strategies performed best and how to interpret the results.
2. [System architecture](docs/architecture.md) — how agents turn game observations into moves.

## Active workspace

`labs` separates game data and the native simulator from the packages for
heuristics, search, learning, tournaments, and replay analysis. No learned
model has been promoted yet.

- `src/pokemon_tcg_ai/` — canonical representation plus reviewed policy
  consumers
- `configs/decks/` — validated fixtures plus the tournament-list reservoir used
  by the default opponent prior
- `scripts/` — repeatable development, validation, and maintenance commands
- `tests/` — routine, scenario, and checked corpus-audit suites
- `simulator/` — local build wrapper around the supplied CABT engine source
- `docs/insights/` — general and Discord-derived research findings
- `docs/study_notes.md` — game-agent machine-learning study notes
- `legacy/research/` — historical corpus-generation programs and evidence
- `notebook_splits/` — the normalized notebook corpus

Within `src/pokemon_tcg_ai/`, representation modules remain shallow while the
larger concerns have explicit packages:

- `effects/` — semantic IR, compiler, grammar, source evidence, audits, and the
  frozen semantic manifest;
- `heuristics/` — versioned mechanic roles, immutable exact-deck profiles,
  observer-scoped knowledge/redaction, strategic facts, mechanic-general
  planners, and an explainable baseline;
- `policies/` — the strict policy contract, deterministic baselines, reviewed
  notebook strategy ports, generated per-deck reviewed artifacts, and their
  registry;
- `search/` — opponent posteriors, determinized worlds, a lifecycle-safe CABT
  wrapper, semantic horizons, and paired bounded search;
- `learning/` — frozen structural datasets, shared policy-prior/value models,
  authenticated search-trace distillation, online advisor adapters, artifact
  checks, held-out gates, and self-play manifests;
- `arena/` — fingerprinted round-robin schedules, multiprocess execution,
  strict resume/result validation, and tournament reports;
- `replays/` — paced acquisition, versioned episode/decision extraction, and
  ladder analysis; and
- `catalogs/` — checked identity, mechanic-role, and semantic snapshots.

Policies consume `ParsedObservation` and return CABT choice positions. The
reviewed notebook ports remain regression/reference agents; the project-native
`strategic` policy is the reusable deck-conditioned heuristic baseline, while
`strategic_search` retains the same adapter and fallback contract. Its runtime
search gate is currently disabled, so registered matches delegate to the
heuristic baseline while the bounded-search pipeline remains available to
direct tests and experiments.

## Documentation map

- [`docs/architecture.md`](docs/architecture.md) — high-level data flow,
  subsystem boundaries, authority, identity linking, policy synthesis, and
  heuristic/search/learning/evaluation consumers.
- [`docs/changes_since_origin_labs_f02b001.md`](docs/changes_since_origin_labs_f02b001.md)
  — implementation-by-implementation account of the heuristic, search,
  evidence, architecture, testing, and evaluation changes since the last
  pushed `origin/labs` commit, including the design reasons behind them.
- [`docs/schema.md`](docs/schema.md) — detailed reference for the wire enums,
  static definitions, runtime snapshots, legal options, events, Effect IR,
  links, diagnostics, policy contracts, and relevant dataclasses.
- [`docs/heuristic_core.md`](docs/heuristic_core.md) — shared strategic
  concepts and the remaining quality targets beyond the initial baseline.
- [`docs/heuristic_search_design.md`](docs/heuristic_search_design.md) —
  implementation design for deck profiling, plans and obligations, heuristic
  assessment, belief sampling, bounded native search, and shared learning.
- [`docs/testing_framework.md`](docs/testing_framework.md) — test-suite
  ownership, validation gates, heuristic grind, arena/replay evaluation, and
  evidence-interpretation rules.
- [`docs/evaluation/heuristic_discovery_v1.md`](docs/evaluation/heuristic_discovery_v1.md)
  — frozen 1,004-game heuristic discovery schedule, resumable execution,
  analysis outputs, holdouts, and human failure-review loop.
- [`docs/strategic_agent_future_path.md`](docs/strategic_agent_future_path.md)
  — recommended benchmark, search, supervised-learning, and RL path after the
  seven implementation phases.
- [`docs/chatgpt_heuristics_search_brief.md`](docs/chatgpt_heuristics_search_brief.md)
  — dated pre-implementation brainstorming snapshot with a current-status
  addendum.
- [`docs/insights/`](docs/insights/) and
  [`docs/study_notes.md`](docs/study_notes.md) — historical research evidence
  and general game-agent learning notes; these are not runtime inventories.
- [`scripts/README.md`](scripts/README.md),
  [`tests/README.md`](tests/README.md), and
  [`simulator/README.md`](simulator/README.md) — command, suite, and local
  engine guides.

## Validate the schemas

The card database is local data and is expected at `data/EN_Card_Data.csv`.

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python scripts/validation/validate_domain.py
PYTHONPATH=src .venv/bin/python scripts/validation/validate_deck.py \
  configs/decks/fire_test.csv
```

The default pytest command runs unit, Effect IR, heuristic, policy, search,
learning, checked audit, scenario, arena, and replay suites. Audits can also be
run directly:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests/audits
```

## CABT protocol contract

`src/pokemon_tcg_ai/cabt_protocol.py` is the single source of truth for the
numeric enums in CABT observation JSON. `actions.py` parses each `select`
payload into a lossless `SelectionPrompt` with typed legal options. It does not
infer strategic action intent from a `(type, context, option type)` triple.
Malformed prompt contracts are retained as explicitly non-actionable
`PromptState.INVALID` values.

`state.py` upgrades CABT `current` into fixed-player, index-stable snapshots:
hidden array slots remain present, attachments retain their physical locations,
effective energy units stay distinct from energy cards, known dense energy
indices are converted to canonical energy identities, and future indices remain
lossless integers. Missing or malformed critical fields remain nullable
rather than being replaced by player 0, zero, or `False`. Active special
conditions use CABT's legal product shape:
one of Asleep/Paralyzed/Confused plus independent Poisoned and Burned flags.
`events.py` represents every one of
CABT's 24 log types, including explicit redacted variants. `observation.py`
composes state, prompt, event delta, and the opaque search token without
turning derived facts into observed events.

The unit suite includes prompts and state from historical Linux CABT runs.
The local simulator smoke test additionally parses every complete observation
from a live match and fails if the installed engine disagrees with any
representation invariant:

```bash
PYTHONPATH=src .venv/bin/python scripts/development/smoke_simulator.py
```

## Canonical card definitions

`card_db.py` builds one runtime database from the printed CSV. The compact CABT
identity mapping contributes global attack IDs and sparse engine-backed
identity sets for rules-critical traits, owner-group Pokémon, and
Basic/Special Energy.
Printed classifications remain independently derived from the CSV and strict
loading fails on any disagreement. Names, effects, costs, damage notation, and
stats come from the CSV.
For Pokémon, a blank/`n/a` printed retreat value means free retreat and is
normalized to `0`; blank retreat values on non-Pokémon remain `None`.

The checked mapping at
`src/pokemon_tcg_ai/catalogs/cabt_identity_v3.json` is fingerprinted and bound
to the source library and headers. Regenerate it from the native engine with:

```bash
PYTHONPATH=src .venv/bin/python scripts/maintenance/snapshot_cabt_identity.py
PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/unit/test_cabt_identity.py \
  tests/unit/test_card_db.py \
  tests/unit/test_vocabulary.py \
  tests/audits/test_cabt_identity_snapshot.py
```

The full `AllCard`/`AllAttack` payload is used only while regenerating the
mapping; it is not duplicated in the runtime database. Three narrow English
text overrides cover untranslated BLK rows while keeping the local CSV
unchanged. The compact fingerprint protects attack ownership/order plus the
sparse trait, owner-group, and Energy-kind sets. Changing either source must
be accompanied by the strict reconciliation tests and a deliberate
native-vs-CSV audit.

## Runtime definition and Effect IR links

`links.py` builds a strict index over the existing `CardDefinition`,
`AttackDefinition`, and `SkillDefinition` objects. The index rejects owner,
component-order, attack-ID, component-kind, or Effect IR source drift before
search sees the data.

`parse_observation(..., definition_index=index)` then links CABT prompts and
events to those components. Attack IDs resolve exactly even when an attack is
copied by a different runtime Pokémon. Ability options resolve through their
index-stable board location. Skill-order options retain an explicit same-card
candidate set because CABT exposes a card ID and serial but no skill ID or
SkillType. Link results distinguish `exact`, `ambiguous`, `card_only`,
`unresolved`, and `not_applicable`; ambiguity is never converted into a name
guess. Each observation also carries the definition-link fingerprint used for
resolution plus a full definition-content fingerprint, so recorded and live
traces can prove they used both the same topology and the same printed/effect
semantics.

The card layer also builds one immutable `CardDefinitionIndex` for exact name,
trait, printed owner-group, and evolution lookups. Effect IR query operands
are covered by the token-level `QUERY_VOCABULARY`: static entries resolve
against definitions, while status/source entries are explicitly runtime-only.

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests/unit/test_links.py
PYTHONPATH=src .venv/bin/python scripts/development/smoke_simulator.py
```

## Mechanic roles and exact-deck profiles

Phase 1 of the shared heuristic design is implemented in `heuristics/`.
`roles.py` deterministically derives a versioned mechanic ontology from
printed attack data and Effect IR. Evidence retains its exact component,
effect IDs, semantic support, polarity, parameters, and unresolved fields.
Partial, opaque, schema-error, unassessed, and strategically unclassified
effects remain explicit `unknown_effect` evidence; they are never silently
treated as irrelevant.

The checked `src/pokemon_tcg_ai/catalogs/mechanic_roles_v3.json` manifest
records corpus role counts and a per-component evidence fingerprint. Any
intentional extraction change must bump the ontology version and refresh that
snapshot.

`build_deck_profile()` accepts any validated 60-card list plus a definition
mapping/index. It produces an immutable, inspectable `DeckProfile` containing
the card multiset, in-deck evolution paths, attack blueprints, capability
sources, Energy supply, search/recovery access, Prize liabilities, and
versioned `SemanticActionTemplate` records. Its cache identity includes the order-independent deck
multiset, full definition content, mechanic-ontology version, and profile
schema version. No archetype or named-deck dispatch is used.

At runtime, `StrategicState` binds every legal CABT option to exactly one
`OptionTransitionBinding`. Complete candidate tuples become immutable
`BoundStrategicTransition` objects carrying prerequisites, exact/deferred
targets, requirements and costs, descriptive state changes, window use,
ordering, repeatability, outcome nature, and timing. CABT remains the sole
legality and execution authority; Effect IR fields never claim that a change
has already happened.

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/unit/test_heuristic_roles.py \
  tests/unit/test_deck_profile.py
```

## Strategic baseline, bounded search, and shared learning

Phases 2–7 of the shared design now have a runnable first implementation.
`StrategicState` composes typed resource ledgers, attack readiness, Prize
routes, plans, obligations, tactical oracles, observer-scoped persistent
visible evidence, an opponent-perspective redaction boundary, and explicit
uncertainty. Complete legal candidate tuples are annotated by mechanic-general
attack, Energy, information/draw, promotion, discard/tutor, gust, evolution,
movement, recovery, Tool, Stadium, and disruption planners. The
`StrategicHeuristicPolicy` converts the resulting deterministic explanation
into the ordinary `Decision` contract. `StrategicSearchPolicy` can advise the
same baseline with bounded search over a broad validated tournament-list prior,
but its registered runtime gate is currently disabled during heuristic-first
calibration.

Candidate ordering is hierarchical rather than one undifferentiated score:
exact CABT terminal/forced outcomes form a narrow outer order; transparent
floor/likely/ceiling value, confidence, catastrophe risk, and line length break
ties inside a class. Scoped goal-certificate APIs remain tested infrastructure,
but the normal production baseline does not construct them; ordinary plans,
obligations, Prize routes, and resources therefore remain within-class values.
Prompt-local heuristics remain the fallback when no executed line has earned
an exact certificate.

The search layer conditions validated opponent-list mixtures on public
evidence without pretending that the library is closed-world. Contradicted
catalog atoms receive zero likelihood and disappear through Bayesian
normalization; they never donate probability to open-world repairs. The
separate 10% out-of-catalog component receives a named document-frequency
likelihood; common staples are neutral rather than repeatedly multiplied as
independent evidence. Only that component can fund low-confidence residual
witnesses, and only after all exact catalog lists have been contradicted. With
ordinary catalog-compatible evidence the reserve stays unresolved instead of
relabeling an unchanged catalog deck as an open-world witness;
belief health, entropy, exact-list/family/archetype concentration, capability
intervals, and unresolved open-world mass remain separate diagnostics. The
default prior reserves 10% for compatible but out-of-catalog decks instead of
waiting for a hard contradiction. Common
weighted worlds reserve major archetypes, materializable open-world witnesses,
and decision-relevant capability tails before filling by capability distance.
The unresolved out-of-catalog reserve remains explicitly unrepresented. A
world's quadrature weight, represented posterior region, completed mass, and
directly validated exact-list mass are reported separately. The production
simulator is treated as an immutable actor-view oracle. Search keeps the latest
trusted root view and may evaluate a non-root handoff through a deterministic,
unbeginable root-safe projection containing only facts the root can know.
Direct actor-private terminal results remain exact; uncontrolled native chance
cannot justify an override.

`run_search_pipeline()` connects that belief state to the validated heuristic
baseline and a world-major bounded search; the registered `strategic_search`
policy is its runtime adapter, with `search_enabled = False` at present. When
enabled or called directly, search can override only on paired validated
mass, effective sample size, confidence, practical margin,
categorical-outcome, and terminal-loss gates. Deterministic milestone
dominance is restricted to certified terminal, completed-attack, Prize-clock,
and catastrophic-failure facts; softer board and backup estimates stay within
class. A narrow exception admits a fully typed, dependency-checked
deterministic proof across the required opponent evidence; soft utility still
requires paired validated exact-list mass. Timeouts, malformed native output,
unsupported evidence, uncontrolled chance, and cleanup faults retain the legal
heuristic baseline. Risk posture is derived only from exact Prize clocks and
categorical route evidence and otherwise remains balanced; it never changes an
outer tactical class. In particular, automatic Conservative posture also
requires one joint attack-and-survival compatibility certificate. The graph
allocator issues that certificate only for an exact, exhaustive shared
allocation; uncertain or truncated alternatives fail closed to Balanced.

Pure-Python chance analysis is deliberately narrower than native search. It
can certify fixed, unconditional self-draw probabilities from an exact
exchangeable controlled-deck belief and an individually accounted urgent plan.
Those candidate-local certificates are recorded in trace v12 as diagnostic
evidence only: implicit action-cost equivalence is not yet proven, so they do
not reorder candidates, alter native leaf chance status, enter aggregation, or
authorize an override. Finite weighted enumeration is available as an exact
primitive, but CABT coin branching and seeded native sampling are not claimed.
These improvements require no model training.

The separate optional learning layer supplies deterministic search-trace
datasets, sparse shared
candidate-prior and calibrated leaf-value training, content-addressed model
artifacts, held-out deck/card/mechanic splits, seat-balanced metrics, strict
promotion gates, and diverse self-play manifests. The trace bridge accepts
only complete common-world search evidence tied to the exact authenticated
`StrategicState`; it recomputes profile, knowledge, prompt, and state
fingerprints and rejects teacher-only or identity-leaking serving features.
It currently emits policy-distillation examples only; value examples remain a
separate authenticated dataset path because search traces do not serialize the
full leaf feature vector. The optional advisor adapters use the same frozen
online encoders as their training paths.
No learned artifact is promoted merely because this infrastructure exists:
the empirical held-out-improvement gate still requires real recorded games.

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/heuristics tests/search tests/learning tests/policies/test_strategic.py
```

## Build and run the simulator on macOS

The competition engine is supplied separately as `ptcg_engine.zip`. Its license
does not permit republishing, so both the archive and extracted source stay
local and are ignored by Git.

The source is currently extracted at `simulator/ptcg_engine/`. Build it and
install the native library into this repo's virtual environment:

```bash
git apply --check simulator/patches/cabt_identity_export_flags.patch
git apply simulator/patches/cabt_identity_export_flags.patch
scripts/development/build_simulator.sh
```

The small tracked patch extends `AllCard` with existing CardMaster identity
flags used by the compact snapshot. The supplied engine source and build
output remain ignored and are not redistributed.

Then run a real local smoke match:

```bash
PYTHONPATH=src .venv/bin/python scripts/development/smoke_simulator.py
```

Docker is not part of the `labs` runtime.

## Effect semantic freeze

The checked
`src/pokemon_tcg_ai/catalogs/effect_semantics_v1.json` manifest records
activation, body, and combined semantic hashes for all 1,481 compiled effects.
It intentionally excludes display names, raw text, and provenance so
non-semantic metadata edits do not create card-level drift.

Check the working compiler against the manifest with:

```bash
PYTHONPATH=src .venv/bin/python scripts/maintenance/snapshot_effect_semantics.py --check
```

On drift, the command reports added, removed, and changed effect IDs plus the
exact union of affected card IDs. After reviewing that list, regenerate with:

```bash
PYTHONPATH=src .venv/bin/python scripts/maintenance/snapshot_effect_semantics.py
```

## Development notes

Any grammar or compiler change that alters compiled Effect IR must land in a
dedicated commit. Its commit message or body must list every affected card ID
from the full-corpus semantic diff; do not hide parse changes inside an
unrelated representation, cleanup, or infrastructure commit.

## Reference corpus

See `RESEARCH_CORPUS.md` for the material moved from `pokemon_dump`. Treat
downloaded notebooks and community exports as evidence and inspiration, not as
trusted code: the corpus scripts parse them but do not execute them.
