# Changes since `origin/labs` at `f02b001`

## Scope and baseline

This document records the implementation delta between the last pushed
`origin/labs` commit and the current working tree as inspected on 2026-08-07.
The remote reference was refreshed before the comparison.

- Baseline: `f02b00126993a8d21312e394e057420b0277a883`
- Baseline subject: `Build shared strategic agent stack`
- Compared branch: `labs`
- Git-history note: `HEAD` and `origin/labs` still point to the same commit.
  The work described here is therefore a large working-tree delta, not a
  sequence of later local commits.
- Pre-documentation implementation inventory: 47 tracked files changed with
  roughly 27,000 additions, plus 17 new implementation/test files containing
  roughly 13,000 lines. Those new files include two production modules, an
  evaluation harness, a frozen legacy trace fixture, and
  corrective/decision/search tests. This report and the edits to existing
  docs are additional to that inventory.

The baseline already had the shared strategic stack: exact-deck profiling,
strategic facts, a legal heuristic baseline, opponent conditioning,
determinized CABT search, trace contracts, and optional learning adapters. The
new work goes deeper by defining exactly which evidence may influence a
decision and by separating facts that had previously shared one convenient
score, confidence, weight, or observation.

## Executive summary

The central change is an **evidence-authority architecture**.

```text
legal CABT prompt
    -> observer-scoped facts and exact action windows
    -> deadline-aware plans with typed transition reachability
    -> hierarchical heuristic ordering
    -> hierarchical opponent posterior with open-world reserve
    -> decision-conditioned representative worlds
    -> root-safe native successor evaluation
    -> typed chance, dependency, and mass evidence
    -> evidence-specific override gate
    -> legal heuristic fallback on every proof gap
```

This replaces several tempting but unsafe equivalences:

| Previous shortcut | Current contract | Why it changed |
| --- | --- | --- |
| A card exists, therefore a plan can use it | A `RequirementReachability` must identify the transition, target, deadline, quantity, and CABT-backed route | Zone counts do not prove attachment, evolution, movement, tutoring, or recovery before a deadline. |
| One scalar decides every candidate | Exact safety/outcome classes, deterministic milestone Pareto fronts, then risk-adjusted within-class value | A large soft bonus must not defeat an exact loss or turn an estimate into a proof. |
| Posterior/sample weight means coverage | Sample, represented, completed, validated, paired-validated, and agreement mass are separate | A representative particle can estimate a region without directly validating every exact list in that region. |
| The deck library is the whole opponent space | A fixed 10% out-of-catalog prior remains explicit and may stay unresolved | Tournament lists are useful evidence, not a closed-world guarantee. |
| Any native successor is a root leaf | Non-root successors require a deterministic root-safe projection; terminal results are read directly | CABT exposes actor-scoped observations, so opponent-private identities cannot enter root evaluation. |
| No observed coin event means deterministic | Every leaf carries typed chance status and method metadata | Missing or replayed randomness must not authorize categorical or utility overrides. |
| More search overrides are better | Overrides are classified as visible proof, paired categorical, paired milestone, or paired utility; harmful overrides are the primary rejection target | Search is an advisor that must earn authority, not a second unconditional policy. |

## 1. Heuristic and planning changes

### 1.1 Observation health is now search-specific

`observation.py` now distinguishes fatal structural search issues from ordinary
forward-compatibility warnings. Invalid player shape/orientation, an invalid
search token, an unparseable current state, and a contradictory terminal
result are errors. Unknown card semantics and non-structural diagnostics remain
warnings.

Why: search needs a strict gate around state orientation and native tokens, but
globally rejecting every imperfect semantic link would disable the already
legal heuristic fallback. The new rule fails closed only where the structure
needed for search is unsafe.

### 1.2 Ledgers and plans are observer-scoped end to end

`StrategicState` now builds each player's plans and obligations from that
player's observer view and that observer's resource ledger. The opponent can no
longer consume the root player's prompt agency or private deck/profile facts.

Action-window accounting was also tightened:

- Supporter and Stadium quotas preserve `True`, `False`, and unknown usage.
- Attachment, evolution, and retreat availability can be proven by the
  current actionable CABT `MAIN` prompt.
- A missing option in a decisive main prompt proves that window unavailable.
- Outside a decisive prompt, an unused quota is only possible availability,
  not proof of legality.
- A contradictory “already used but still offered” state stays unavailable.

Why: a turn-usage flag says whether a quota was spent; it does not prove that a
legal target or action exists. CABT's actual option surface is the legality
authority.

### 1.3 Plans now model state transitions, not just resource possession

`plans.py` moved from a quantity-only requirement model to a transition-aware
model:

- `RequirementUse`: `present`, `acquire_to_hand`, `attach_to_pokemon`,
  `evolve_pokemon`, and `move_to_active`.
- `ReachabilityStatus`: available now, guaranteed/probabilistic by deadline,
  possibly exists, exists without a route, unreachable, or unknown.
- `ReachabilityRoute`: current state, manual attachment, tutor, recovery,
  evolution, retreat, or switch selection.
- `ReachabilityDependency`: exact provider identity, source zone, route, and
  guaranteed/possible quantity.
- `RequirementReachability`: deadline, required/guaranteed/possible quantity,
  probability interval when applicable, confidence, dependencies, and
  evidence.

Only concrete current CABT options create guaranteed routes. Exact-profile
residual counts, a role such as `ENERGY_ACCELERATION`, or a look prompt may
show that a resource possibly exists, but cannot prove the control flow needed
to use it. Current-turn Energy requirements also account for the single manual
attachment window; two missing units cannot be satisfied by one attachment
unless a separately proven route supplies the remainder.

Why: the old model could over-credit “Energy somewhere,” “an evolution in
hand,” or “a switch-like capability” even when the exact target, source zone,
window, or deadline made the plan unusable.

### 1.4 Goal certificates were narrowed to CABT-backed proof

`GoalCertificate` is now explicitly layered over a structural plan. It
requires one of three authorities: CABT terminal, CABT successor, or CABT
complete line. A feasible printed plan cannot create a certificate by itself.

Certificates also carry requirement-specific resource reservations and
bindings. A discard damages an obligation only when it removes the exact
reserved physical provider or destroys a supported reachability dependency;
same-definition cards with different serials, wrong source zones, and unrelated
requirements do not alias.

Production intentionally does not manufacture goal certificates during the
ordinary prompt-local baseline. The API remains tested infrastructure for
executed lines. This keeps plans and obligations valuable as soft evidence
without giving them global absolute priority.

Why: “this line supports one goal” is not proof that the goal is globally
irreplaceable or that every alternative is worse.

### 1.5 Planner obligation accounting became quantity- and route-aware

The discard, tutor, Energy, recovery, and shared planner helpers now evaluate
full requirement quantities, exact providers, source zones, route
dependencies, reservation slack, and actor ownership. Joint discard sets
protect a unique satisfier and do not subtract a hand card from a deck-only
requirement.

The widened planner family remains mechanic-general: attack, attachment,
promotion, information/draw, discard/tutor, gust, evolution, bench,
movement, recovery, Tool, Stadium, and disruption. The difference is that the
signals now cite the plan transition they preserve or damage.

### 1.6 Candidate ordering is hierarchical and explainable

The evaluator changed from a mostly prompt-local linear choice to a layered
comparator:

1. hard safety (`forbidden` cannot be rescued);
2. exact line outcome class;
3. hard classification;
4. deterministic milestone Pareto front;
5. risk-adjusted within-class value;
6. confidence;
7. catastrophic risk;
8. semantic action count;
9. stable option/candidate identity.

`sort_assessments()` extracts deterministic nondominated fronts rather than
forcing a partial Pareto relation into a pairwise scalar comparator. Public
policy diagnostics expose the first `PolicyDecisionLevel` that decided a
choice. Ranked-option scores are explicitly ordinal (`shared_policy_rank.v1`)
instead of being presented as the original heuristic utility.

The narrow outer line hierarchy reserves absolute authority for exact
terminal loss/win and proven avoidable immediate loss. Draws, generic goal
preservation, board strength, flexibility, and Prize tempo stay inside a
strategic class unless stronger CABT evidence exists.

Why: a total scalar was easy to inspect but semantically overloaded. The new
ordering makes it impossible for score magnitude to silently cross an
authority boundary.

### 1.7 Deterministic milestones separate proof axes from estimates

`DeterministicMilestoneVector` records terminal class, executed root attacks,
Prize-clock lower bound, catastrophic failure, next-attacker readiness,
survival redundancy, backup plans, destroyed critical plans, critical resource
use, and mobility.

Only three nonterminal axes currently participate in hard Pareto dominance:

- completed root attacks this turn;
- certified Prize-clock lower bound;
- exact catastrophic failure.

Readiness, redundancy, backup-plan counts, resource use, and mobility remain
diagnostics/soft features even when observed deterministically.

Why: “measured in a deterministic state” does not make a heuristic concept a
rules-level proof.

### 1.8 Risk posture is proof-gated

`RiskPostureDecision` derives Conservative, Balanced, or Pressing behavior
from exact Prize clocks and categorical route evidence. It affects only
within-class uncertainty: Conservative leans toward the floor, Pressing toward
the ceiling, and Balanced toward their midpoint. Confidence and catastrophic
risk remain distinct inputs.

Automatic Conservative posture additionally needs a compatible joint
attack-and-survival route. Separate witnesses are not assumed to share the same
resources. Because current planners do not yet emit that joint certificate,
the runtime normally remains Balanced. Explicit configuration overrides are
recorded as overrides and cannot claim derived proof.

Why: a vague “ahead/behind” mode can create hidden, global behavior changes.
The new contract limits risk preference to comparable lines and records every
proof gap.

## 2. Opponent belief and deck-architecture changes

### 2.1 A lightweight opponent catalog profile was added

`search/deck_profiles.py` introduces `DeckVariantProfile` and
`CatalogProfileIndex`. These are cheaper than compiling a full runtime
`DeckProfile` for every tournament list and capture:

- family and archetype hierarchy;
- primary, backup, and strategic-core attackers;
- committed evolution lines;
- support package IDs;
- Energy supply and primary Energy types;
- Prize structure, setup floor, damage band, and capability strengths;
- catalog document frequency for each card.

Family identity follows the supported strategic attack plan, not every one-copy
tech attacker. Archetype identity is more specific, while package IDs preserve
decision-relevant engines and support. Energy acceleration uses a stricter
semantic filter: ordinary Energy supply, attack-cost reduction, ambiguous
movement, or opponent-owned movement cannot define an acceleration engine.

Why: filename labels and broad card overlap are too brittle for belief
conditioning, but compiling every rich plan/profile at every decision is too
expensive. The catalog profile is a static structural middle layer, not a
runtime legality claim.

### 2.2 The opponent posterior is hierarchical and open-world

The prior now reserves 10% probability for compatible decks outside the
catalog. Catalog exact-list atoms and the open-world component are conditioned
separately:

- impossible exact lists receive zero likelihood;
- rejected catalog mass is normalized among surviving catalog atoms and is
  never transferred to the open-world component;
- named likelihood factors expose how public reveals changed each atom;
- common cards use document-frequency-aware neutral likelihoods;
- signature evidence is tempered instead of multiplied as independent proof;
- setup Active evidence uses starter share;
- residual repair witnesses are materialized only from open-world mass and
  only when catalog lists are contradicted;
- repair quality records edits to core, Energy, and evolution structure;
- witness caps leave omitted mass unresolved rather than hiding it.

`BeliefSummary` now separates materialized support, total component ESS,
posterior entropy, exact-list entropy/concentration, family and archetype
concentration, capability probability intervals, total open-world probability,
and unresolved open-world probability.

Why: “unknown deck” previously risked becoming either a renamed catalog deck
or a sink for rejected catalog weight. Both would overstate what the evidence
actually says.

### 2.3 Posterior metrics no longer mix incompatible denominators

Materialized ESS is conditional on materialized atoms. Total-component ESS
also accounts for unresolved open-world mass. Exact-list metrics aggregate
duplicate list atoms by exact deck fingerprint and ignore source ordering.
Tiny nonzero exact mass is not rounded into an all-open posterior.

Why: one ESS or confidence number could look healthy while most probability
was unresolved. The expanded metrics make belief health inspectable and safe
for horizon routing and learning features.

## 3. World selection and search changes

### 3.1 World sampling is now representative quadrature, not simple top-k

`WorldSelectionContext` describes which capabilities and hidden zones can
change the current decision. The sampler groups posterior atoms into strata
using exact-list identity, archetype, broad capability, structural response
profile, and the decision context.

The world budget reserves, in order:

1. major posterior archetypes;
2. a materializable open-world witness;
3. a decision-relevant capability stress tail;
4. weighted farthest-first capability diversity;
5. repeated hidden-state variants only when the decision depends on hidden
   allocation.

Open-world residuals and unprofiled distinct lists never borrow equivalence
from a nearby catalog profile. Grouped exact-list mass is directly validated
only when the representative has the same exact deck fingerprint.

Why: sampling only the highest-weight near-duplicate lists wastes a small world
budget and hides tail risks. Conversely, treating an archetype representative
as exact validation for its whole region is overconfident.

### 3.2 Mass vocabulary is explicit

Every world and estimate now separates:

- `sample_weight`: quadrature/estimator weight;
- `represented_mass`: posterior region represented by the scheduled world;
- `completed_mass`: represented mass whose all-candidate round completed;
- `validation_mass`: mass directly supported by the evaluated exact-list
  representative;
- `paired_validated_mass`: candidate/baseline valid intersection;
- `agreement_mass`: paired validated mass that locally supports the candidate;
- `atomic_hypothesis_mass`: the representative atom's own posterior mass.

Compatibility properties named `posterior_weight_covered` remain, but map to
the conservative validated/completed meanings. New code and traces use the
explicit names.

Why: a numerical integration weight is not evidence coverage. This distinction
is foundational to the new override gate.

### 3.3 Search gating and horizon routing are independent

The engine now first decides whether search is useful, then decides how far the
evidence supports searching.

Search skips forced/single-candidate, structurally invalid, unusable-world, or
wide-margin low-impact positions. One uncertain alternative no longer vetoes
all search; the chosen baseline and emergency fallback define the minimum safe
representation path, while candidate-specific faults are handled later.

Adaptive routing can use current-effect, tactical current-effect, same-player
chain, or an opponent-reply probe. Opponent reply requires healthy belief,
capability concentration, completed and validatable mass, profile-backed
validation, bounded open-world mass, and an irreversible/prize-relevant,
opponent-dependent decision. Otherwise it deterministically downgrades to the
current effect. `complete_own_turn` is allowed only on a well-formed root turn
and ends at the first opponent prompt.

Why: “should search?” and “is a reply horizon trustworthy?” answer different
questions. Combining them made a global yes/no gate either too permissive or
too conservative.

### 3.4 Non-root successor evaluation is root-safe

CABT remains an immutable actor-view oracle. When a semantic boundary is
reached in the opponent's observation, `project_successor_for_root()` builds an
unbeginable heuristic-only root view:

- public board and public events are retained;
- opponent-private identity and raw payloads are removed;
- root hand/deck/Prize identities are carried forward only if counts, typed
  events, and public serials prove the zone unchanged;
- draws, shuffles, hidden moves, plays, attachments, evolution, or unknown
  events invalidate only the affected cached root zones;
- structural public contradictions fail projection closed;
- the projection marker binds the root observation, candidate, boundary, and
  depth while ignoring irrelevant actor-private/raw differences.

The latest trusted root descendant is used, not always the original root.
Terminal actor-view results bypass projection and are read directly from CABT
because the terminal result is public and exact.

Why: rebuilding a root `StrategicState` from an opponent observation leaks
private identity; refusing every non-root boundary prevents useful own-turn
search. Projection creates a deliberately narrow bridge without pretending to
be native state.

### 3.5 Event ledgers handle independent observer cursors

CABT can replay the same public event once per observer cursor. Search now has
separate candidate-local ledgers for:

- root public-knowledge replay suppression;
- cumulative root-safe line events used only by the evaluator;
- chance-event counting across actor/root replays.

Draw and hidden-move identity are omitted from observer-independent event keys,
while occurrence ordinals distinguish genuinely repeated identical events.
Cumulative synthetic line events never go back into CABT.

Why: double-counting a draw or coin can corrupt hidden-zone identity, chance
status, milestone counts, and fingerprints; dropping a genuinely new event is
equally unsafe.

### 3.6 Candidate budgeting and failure scope were hardened

The search candidate cap respects every baseline retention protection. If the
protected set itself exceeds the hard budget, search fails closed rather than
dropping a tactical/unknown/intent/fallback candidate. Candidate order is
deterministic under input permutations.

Invalid candidate selections and prompt-depth exhaustion are candidate-scoped;
world-shape failures are world-scoped; systemic wrapper/lifecycle faults abort
search. A timeout partway through a world excludes the entire incomplete
round, while already completed rounds remain usable. Candidate schedules are
rotated across worlds and continuation seeds depend on world/actor/depth, not
loop order.

Why: inserting penalty utilities for missing results invents evidence, and
evaluation order must not create a hidden counterfactual advantage.

## 4. Chance modeling changes

### 4.1 Native leaf chance is typed

Each candidate/world result carries:

- `ChanceStatus`: deterministic, unknown, uncontrolled, exhaustively covered,
  or aggregation-only no-paired-evidence;
- `ChanceEvidenceMethod`: analytic exact, enumerated, or bounded sampled;
- coverage, sample count, uncertainty, and random-event count.

Zero observed random events is not automatically a determinism certificate.
Observed native draws, shuffles, or coins without exhaustive control make the
line uncontrolled. `manual_coin=True` is rejected because explicit native
chance-node branching is not implemented.

Why: hidden-world pairing controls initial allocation, not CABT's shared native
random stream. A lucky terminal coin cannot become a categorical proof.

### 4.2 Exact analytic draw certificates were added, but remain diagnostic

`search/chance.py` supplies exact hypergeometric and finite weighted-enumeration
primitives. The runtime pipeline can certify a deliberately narrow case:

- the candidate has exact Effect IR for fixed, unconditional self-draw;
- the controlled hidden deck is exchangeable and exactly conserved;
- one urgent current/next-attacker plan decomposes into disjoint exact card
  requirements;
- already available requirements, target ownership, source zones, attachment
  windows, quantities, and consumption are individually accounted for.

Certificates bind candidate, strategic-state fingerprint, belief fingerprint,
plan, requirement set, deadline, draw count, population, method, and exact
combination weight. Optional/conditional/mixed effects, fixed deck positions,
ambiguous plans, overlapping consumed requirements, or reused attachment
windows fail closed with typed reasons.

The engine compares stochastic vectors only within an identical question
scope and outer tactical class. It records comparable/dominant pairs but does
not reorder candidates. The certificates do not change native leaf chance,
enter aggregation, or authorize an override because equivalent implicit action
cost/window footprints have not yet been proved.

Why: exact probability is still the answer to a scoped question, not proof
that two whole actions are interchangeable except for that probability.

## 5. Override and trace changes

### 5.1 Search evidence is typed by dependency

Leaf evidence distinguishes opponent dependency as public, profile-dependent,
exact-list-dependent, or unresolved. Human-facing evidence classes distinguish
exact terminal, public deterministic, profile, exact list, intrinsic chance,
and unresolved evidence.

There are four explicit override bases:

1. **Visible tactical proof**: a root-visible deterministic terminal win may
   bypass list-coverage thresholds.
2. **Paired categorical**: consistent categorical improvement across the
   required evidence schedule.
3. **Paired milestone**: typed deterministic Pareto improvement with resolved
   dependency and all required non-losing strata.
4. **Paired utility**: soft improvement using paired validated exact-list mass,
   ESS, uncertainty, margin, terminal-loss, and confidence gates.

Profile-dependent categorical/milestone paths require complete scheduled
strata and cannot select only favorable rounds. Open-world witnesses cannot
claim profile or exact-list authority. Analytic post-chance vectors never enter
the deterministic milestone path.

Why: a public terminal fact and a soft matchup utility estimate need different
evidence. One universal coverage threshold either blocks facts or over-trusts
estimates.

### 5.2 Trace v10 is an authenticated evidence record

`SearchTrace` evolved from v4 to v10. It now records:

- candidate retention and search-cap selection stages;
- requested/effective horizon and route reasons;
- world selection kind, stratum, masses, and certification;
- leaf chance, dependency, categorical outcome, root-safe milestone vector,
  and event fingerprint;
- paired estimate mass/chance/stratum/milestone fields;
- override basis and evidence class;
- analytic candidate-chance certificates and rejection barriers;
- structured fallback reasons and dispositions.

The loader keeps frozen v6-v9 fixtures readable but does not coerce forged
types or backfill authority. Fingerprints exclude observed wall-clock time but
bind semantic evidence. The learning bridge re-authenticates the root strategic
state and rejects incompatible evaluator/gate/representation versions.

Why: trace data is now used for evaluation and learning. Backward readability
is useful; silently upgrading old evidence into new proof is not.

## 6. Evaluation and test architecture

### 6.1 Semantic decision lab

The scenario layer now defines `SemanticDecisionCase` in terms of acceptable
semantic actions, forbidden actions, partial pairwise preferences, and
must-retain candidates rather than transient prompt indices. The initial lab
contains 23 hand-audited positions covering 15 design anchors.

Metamorphic transforms cover option permutation, player-seat symmetry,
physical-card serial renumbering, irrelevant opponent hidden identity,
insertion of an irrelevant legal action, and deterministic re-evaluation.
Search differentials classify rescue, preservation, harmful override,
fallback, and the closed failure stages `candidate_retention`,
`root_projection`, `chance_certificate`, `native`, and `aggregation`.

Why: exact-action goldens overfit incidental option order and current
tie-breaks. Semantic partial contracts test what is actually known about a
position and make zero harmful overrides the primary acceptance target.

### 6.2 Paired battle evaluation harness

`scripts/development/run_paired_battles.py` runs baseline `strategic` and search
`strategic_search` arms against the same `strategic` reference over matched
deck, seat, and policy-seed labels. Every arm swaps seats. Reports include
legality/completion, wins, fallback causes, latency, search opportunities,
trace-confirmed overrides, budget use, native/world counts, chance status,
analytic chance diagnostics, and telemetry integrity.

CABT exposes no simulator seed through the battle ABI, so the report states
`simulator_rng_controlled: false` and `common_random_numbers: false`.
Cross-arm win differentials are diagnostic, not paired causal estimates.
Rescue and harmful-override labels remain null in battle reports because CABT
executes only the chosen branch; the semantic decision lab owns those
counterfactual labels.

Why: seat swapping and shared labels reduce obvious evaluation bias, but the
harness must not claim random-number control the simulator does not provide.

### 6.3 Corrective tests target authority boundaries

The added/expanded suites cover:

- deadline reachability, exact target routes, action windows, and reservations;
- deterministic milestones, risk posture, and hierarchical ordering;
- observer-scoped plans and root-successor privacy;
- opponent catalog hierarchy, open-world likelihoods, and posterior metrics;
- contextual world strata and mass semantics;
- chance primitives, runtime certificate rejection, and replay-safe counting;
- candidate/world/systemic failure scope and timeout behavior;
- trace v6-v10 round trips and tamper rejection;
- decision-case metamorphism and harmful-override metrics;
- paired-battle schedule, reward, telemetry, and report contracts.

## 7. Version changes

| Contract | Baseline | Current |
| --- | --- | --- |
| Heuristic baseline | v2 | v6 |
| Transparent evaluator | v3 | v9 |
| Resource ledger | v3 | v5 |
| Strategic plans | v2 | v4 |
| Strategic state | v5 | v7 |
| Planner annotations | v2 | v3 |
| Opponent prior | v1 | v4 |
| Belief state | v1 | v9 |
| Posterior sampler | hard-evidence v1 | hierarchical open-world v8 |
| Determinized worlds | v1 | v12 |
| Search engine | v3 | v15 |
| Search pipeline | v1 | v4 |
| Paired aggregation | v2 | v9 |
| Override gate | v2 | v9 |
| Search trace | v4 | v10 |
| Continuation policy | v2 | v4 |
| New deck catalog profile | absent | variant/catalog v8 |
| New deterministic milestones | absent | v1 |
| New stochastic milestones | absent | v2 |
| New root projection | absent | v1 |
| New paired battle report | absent | v2 |

Version bumps are intentionally broad because fingerprints, trace
compatibility, learned serving context, or decision authority changed. Old
artifacts must not be assumed compatible simply because their Python shape can
still be parsed.

## 8. Architectural consequences

The current packages now have clearer roles:

```text
representation
  parses and links CABT; classifies structural search health

heuristics
  builds observer-scoped ledgers, reachable plans, planner signals,
  hierarchical assessments, deterministic milestones, and safe projections

search/deck_profiles + search/posterior
  build the catalog hierarchy, open-world posterior, and belief health

search/worlds
  selects decision-conditioned representative strata and keeps mass types
  separate

search/engine + search/aggregate
  execute actor-view CABT branches, project root-safe leaves, type evidence,
  and allow only evidence-specific overrides

search/chance + search/trace
  provide narrow exact probability diagnostics and authenticated records

scenarios + paired battle harness
  measure semantic decision harm first and end-to-end battle symptoms second
```

This is a deeper system rather than a wider collection of card-specific rules.
Most new complexity exists to prevent a lower-authority layer from impersonating
a higher-authority one.

## 9. Known limitations and intentionally deferred work

- Production still does not construct ordinary goal certificates or complete
  `line_outcomes` for prompt-local baseline choices.
- Automatic risk posture usually remains Balanced because the joint
  attack-and-survival resource certificate is not yet produced.
- `PROBABILISTIC_BY_DEADLINE` is represented, but production reachability does
  not yet emit it.
- Analytic self-draw certificates are diagnostics only.
- Native CABT chance enumeration and controlled seeded branch sampling are not
  implemented; `manual_coin=True` is rejected.
- Opponent reply is a policy rollout, not minimax proof, and is aggressively
  evidence-gated.
- Some world-selection context labels are defined structurally but not yet
  emitted for ordinary decisions.
- Battle reports cannot calculate counterfactual rescue or harmful-override
  outcomes without an external expected answer.
- Optional learned advisors remain unpromoted pending real held-out evidence.

These are fail-closed boundaries, not implicit claims of completion.

## 10. Validation commands

Run the focused contract suites first:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/heuristics tests/search tests/policies/test_strategic.py \
  tests/scenarios tests/learning/test_advisors.py \
  tests/learning/test_trace_dataset.py tests/unit/test_paired_battle_harness.py
```

Then run the ordinary repository gate:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m pytest -q
```

The small end-to-end legality/telemetry matrix is:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python \
  scripts/development/run_paired_battles.py \
  --pairs 2 \
  --out outputs/paired_battles/final_heuristic_vs_search.json
```

Interpret the last command as an end-to-end diagnostic. It does not replace
the semantic decision lab or claim common-random-number pairing.
