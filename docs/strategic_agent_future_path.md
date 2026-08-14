# Strategic Agent: Recommended Future Path

## Where the project stands

The project now has the complete architecture needed for a general,
deck-conditioned agent:

```text
validated card/effect representation
        ↓
mechanic roles + DeckProfile
        ↓
strategic facts, plans, and obligations
        ↓
legal heuristic baseline
        ↓
belief-aware bounded search
        ↓
optional shared learned prior/value advisors
        ↓
validated Decision with heuristic fallback
```

Phases 1–6 provide a runnable heuristic-and-search policy. Phase 7 provides
the dataset, model, self-play, evaluation, and promotion infrastructure needed
to improve that policy with learning. It intentionally does not claim that a
learned artifact is better until real held-out evaluation proves it.

The latest safety contracts are also in place: opponent reasoning uses an
explicit observer-perspective redaction and separate ledger slots, search
traces bind to the full root strategic-state fingerprint, the trace-to-dataset
bridge re-authenticates that state and rejects identity/teacher leakage, and
optional prior/value advisors share the exact frozen online feature
vocabulary. These are tested contracts, not evidence of playing strength.

The post-`f02b001` hardening work goes further: transition-aware requirement
reachability, hierarchical heuristic ordering, proof-gated risk posture,
catalog-family/open-world belief conditioning, representative capability
strata, explicit sample-versus-validation mass, root-safe non-root leaf
projection, typed native chance/dependency evidence, trace v10, and
evidence-specific override paths are implemented. The semantic decision lab
and a seat-swapped two-arm battle/telemetry harness now provide the scaffolding
for the empirical cycle. See
[changes_since_origin_labs_f02b001.md](changes_since_origin_labs_f02b001.md)
for the complete delta and design rationale.

The best next move is therefore not another architecture phase. It is a
measurement-and-improvement cycle over the architecture that now exists.

## The governing strategy

Use the layers in this order:

1. **Heuristics provide legality, tactical facts, candidate recall, and a
   stable fallback.**
2. **Search resolves choices whose value depends on future states or hidden
   worlds.**
3. **Supervised learning compresses and generalizes what successful search
   discovers.**
4. **RL is added only after the earlier layers produce reliable training
   targets and evaluation signals.**

This order matters. RL cannot repair a missing legal candidate, a perspective
leak, an inconsistent hidden-world sampler, or a misleading evaluation
harness. It will usually learn around those defects and make them harder to
diagnose.

## Do we retrain for every deck?

No. The default target should be one shared model trained across many decks.

The model input already includes deck-conditioned, mechanic-level information:

- the current `DeckProfile`;
- mechanic roles and capabilities;
- attack routes;
- plans and resource obligations;
- prompt and candidate features;
- belief summaries and transparent leaf features.

That lets a new validated deck use the shared policy zero-shot:

```text
new deck list
    → compile DeckProfile
    → derive plans/features at runtime
    → use shared weights
```

The feature vocabulary and model weights should be shared; the feature values
change with the deck and state.

Optional deck- or archetype-specific fine-tuning should be treated as an
experiment, not the normal deployment path. It is justified only if:

- the shared model has a measured, repeatable weakness on that deck;
- enough representative games exist to avoid overfitting;
- fine-tuning improves held-out matchups and seeds;
- general performance, legality, fallback behavior, and calibration do not
  regress;
- maintaining the specialized artifact is worth the operational cost.

In most cases, improving the shared corpus and shared model should be preferred
over maintaining one model per deck.

## Recommended next work

### 1. Establish the empirical baseline

Run a reproducible evaluation matrix for at least:

- `strategic` versus simple and reviewed policies;
- `strategic_search` versus the same opponents;
- both seats for every matchup;
- multiple fixed seeds;
- multiple structurally different decks;
- mirror matches and cross-archetype matches.

Record more than overall win rate:

- win/draw/loss by deck, matchup, and seat;
- legal-fallback and search-failure rates;
- average decision latency and search-node usage;
- heuristic/search disagreement rate;
- override frequency and override success;
- paired value or outcome difference on searched decisions;
- candidate recall on critical decisions;
- leaf confidence and calibration;
- terminal blunders, missed wins, and no-board/deck-out losses.

Freeze the first benchmark manifest before tuning. Otherwise improvements can
be created accidentally by changing opponents, seeds, budgets, or deck mixes.

Use `scripts/development/run_paired_battles.py` for the first legality and
telemetry matrix, but preserve its statistical disclaimer: CABT exposes no
simulator seed through the battle ABI, so seat-swapped and policy-label-matched
legs are not common-random-number pairs. Battle win differentials are
diagnostic. Counterfactual rescue and harmful-override rates belong to the
semantic decision lab, whose acceptance target is zero harmful overrides.

**Exit gate:** a repeatable benchmark report exists for both the heuristic and
search policies, with enough games to expose broad failure categories.

### 2. Build a decision-error corpus

Automatically collect high-value review cases:

- search disagreed with the heuristic;
- a search override changed the game outcome;
- a winning action was available but not selected;
- the selected line caused a near-term terminal loss;
- search timed out or failed to reach its semantic boundary;
- candidate generation omitted the expert/search-preferred line;
- world samples disagreed strongly;
- leaf confidence was low;
- the same state class produces unstable choices across seeds.

Classify each error by the earliest failing layer:

```text
representation
→ candidate generation
→ plan/obligation construction
→ heuristic scoring
→ belief/world sampling
→ continuation policy
→ search horizon/budget
→ leaf evaluation
→ learned advisor
```

Fixing the earliest failing layer is usually more reusable than adding a
downstream score adjustment.

**Exit gate:** the largest failure categories are quantified rather than
inferred from a handful of games.

### 3. Strengthen tactical facts and candidate recall

Before optimizing strategic style, ensure the agent reliably exposes and
protects:

- immediate wins and losses;
- exact live damage/knockout outcomes where CABT evidence proves them;
- attack permission, prevention, immunity, and runtime modifiers;
- Prize awards and multi-knockout consequences;
- board-survival requirements;
- deck-out constraints;
- mandatory costs and irreversible resource losses.

Use CABT search for live rule resolution when static printed information cannot
prove a result. Do not promote printed damage or printed attack readiness into
a hard oracle.

For every critical state, measure whether the eventual best action was present
in the retained candidate set. Search and RL cannot select an action that was
pruned before they saw it.

**Exit gate:** near-perfect critical candidate recall and no known
representation of uncertain tactical facts as proofs.

### 4. Tune search from evidence

Run controlled ablations over one variable at a time:

- complete-effect, complete-turn, and opponent-reply horizons;
- world count and candidate width;
- prompt classes that trigger search;
- adaptive current-effect/own-turn/opponent-reply routing gates;
- heuristic versus mixture opponent continuations;
- mean versus risk-sensitive aggregation;
- representative-stratum allocation and validated-mass thresholds;
- native chance rejection and diagnostic analytic-chance coverage;
- time allocation by decision type;
- learned versus transparent leaf evaluation.

Prefer adaptive search allocation:

- skip forced or obvious decisions;
- spend more on close, high-impact, low-confidence choices;
- retain protected tactical candidates;
- stop when paired evidence is already decisive;
- keep the heuristic on timeout, incomplete horizons, or weak paired coverage.

The objective is decision quality per unit of latency, not maximum tree size.

**Exit gate:** a precommitted search configuration improves the heuristic
baseline on held-out, seat-balanced evaluation within the deployment budget.

### 5. Train shared supervised advisors

Use the strongest validated search configuration as a teacher.

Train:

- a **candidate prior** to rank high-value legal candidates and reduce search
  width;
- a **leaf value model** to estimate longer-horizon value at bounded search
  leaves;
- calibration for value confidence and terminal-risk prediction.

Training data should cover:

- many decks rather than one archetype;
- both player seats;
- routine and critical decisions;
- multiple opponent policies;
- varied search worlds and seeds;
- held-out cards, mechanics, and decks.

Keep hard rules outside the learned model:

- legality remains canonical;
- proven terminal facts remain authoritative;
- the learned model advises rather than bypasses fallback;
- promotion requires the existing provenance and generalization gates.

**Exit gate:** a shared artifact improves held-out decision quality or
seat-balanced match results, remains calibrated, and does not regress safety
or candidate recall.

### 6. Add RL only after supervised learning is stable

Start RL from the shared supervised policy/value models, not from random
weights.

Recommended progression:

1. search distillation and behavioral cloning;
2. value fitting from completed games;
3. self-play against a diverse frozen opponent league;
4. conservative policy improvement;
5. periodic evaluation against fixed baselines and unseen decks;
6. promotion only through the same held-out gates.

The opponent league should include:

- the frozen heuristic baseline;
- the frozen search baseline;
- previous promoted model snapshots;
- simple stochastic policies;
- exploit-focused counter-policies;
- diverse decks and both seats.

RL rewards should remain grounded in game outcome, with any shaping terms
small, inspectable, and tested for reward hacking. Search can continue to act
as a teacher or policy-improvement operator during data generation.

**Exit gate:** RL provides a statistically credible improvement over the
shared supervised/search policy without narrowing deck generalization or
weakening hard safety behavior.

## Suggested milestone sequence

### Milestone A — Benchmark and observability

- Freeze the deck/opponent/policy-seed/seat manifest around the implemented
  two-arm harness.
- Run heuristic and search arms and archive the machine-readable report.
- Produce matchup, latency, route, mass, chance, override, fallback, and
  telemetry-integrity summaries without claiming simulator RNG control.
- Save replayable semantic critical decisions and classify harmful overrides
  through the decision lab.

### Milestone B — Correctness and recall

- Triage the decision-error corpus.
- Close tactical-oracle gaps supported by live evidence.
- Improve candidate recall and planner coverage where measured.
- Re-run the frozen benchmark without changing search tuning.

### Milestone C — Search efficiency

- Ablate horizon, worlds, candidate width, and trigger policy.
- Select one configuration on development data.
- Confirm improvement on untouched held-out evaluation.

### Milestone D — Shared supervised models

- Generate versioned search traces.
- Train prior and value candidates.
- Calibrate and run leakage/generalization gates.
- Promote only if they improve the frozen benchmark.

### Milestone E — Conservative RL

- Build a diverse self-play league.
- Initialize from the promoted shared model.
- Train with reproducible checkpoints and rollback.
- Require improvement over heuristic, search, and prior model snapshots.

## What not to do next

- Do not write deck-name-specific policy branches.
- Do not retrain automatically whenever a new deck is loaded.
- Do not judge progress from a single aggregate win rate.
- Do not deepen search before measuring whether candidates and leaf values are
  the actual bottlenecks.
- Do not let learned scores override legality or proven terminal facts.
- Do not train on test decks, held-out mechanics, or evaluation seeds.
- Do not promote an artifact because training loss improved.
- Do not change belief, horizon, evaluator, opponent policy, and budget in one
  experiment; the result would not identify what helped.

## Immediate recommendation

The next concrete project should be **executing and freezing Milestone A:
Benchmark and Observability**. The decision-case contracts and battle harness
now exist; the missing evidence is the archived, reproducible result set and
its failure taxonomy.

The architecture is sufficiently complete. The highest-value information now
comes from running it systematically and discovering where decision quality is
actually lost. Once that evidence exists, choose the next engineering target
from the measured bottleneck:

```text
missing candidate      → improve planner/generator
bad static preference  → improve heuristic features
hidden-info mistake    → improve belief/world model
shallow line           → improve horizon/continuation
slow search            → train/use candidate prior
weak leaf judgment     → train/use value model
strong supervised cap  → begin conservative RL
```

That path preserves the general reusable architecture while allowing deck
identity to condition decisions naturally through `DeckProfile`, rather than
creating a separate policy or training cycle for every deck.
