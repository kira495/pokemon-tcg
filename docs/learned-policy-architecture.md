# Learned-Policy Architecture

This document describes the system as it exists after the learned-policy
iterations and the remediation pass (R1-R4). It is written to be readable
without prior ML background; jargon is explained on first use.

Every section is marked with one of four statuses:
- **IMPLEMENTED** — code exists, tests pin it.
- **VALIDATED** — implemented AND supported by a real experiment result.
- **INCOMPLETE** — implemented in part; the gap is stated.
- **FUTURE** — not built; deliberately deferred with a trigger condition.

The plain-language version of the whole design in one paragraph: the frozen
hand-written "v1" policy is kept forever as a bit-exact baseline; games are
recorded so thoroughly that training data can be rebuilt from replays and
verified against what the live agent actually computed; a small linear model
learns to rank legal moves from hand-engineered features; a "hybrid" wrapper
lets that model play only the decision types it has earned the right to play
(everything else falls back to v1); and a statistics gate — not enthusiasm —
decides whether any model is ever called better.

## 1. Live runtime flow — IMPLEMENTED (parity VALIDATED)

```mermaid
flowchart LR
    OBS[CABT observation dict] --> PARSE[parse_snapshot + parse_action_options]
    PARSE --> ENC[DecisionEncoder<br/>one factual-computation pass]
    ENC --> ED["EncodedDecision<br/>learned vectors + joint phi<br/>+ v1 fallback view"]
    ED --> POL{AgentPolicy}
    POL -->|ScoredAgentPolicy| SEL1[scorer + selector]
    POL -->|HybridAgentPolicy| SEL2[route by context<br/>two scorer+selector pairs]
    SEL1 --> ACT[ActionSelection<br/>indices + probabilities + annotations]
    SEL2 --> ACT
    ACT --> ENGINE[engine gets option indices]
    ACT -.-> TRACE[TraceV2Writer<br/>immutable decision records]
```

Key rule: the engine's legal-option list is the only legality authority.
Model estimates (like "could this Pokemon pay for its attack?") live in a
separate `modeled_*` namespace and never veto an exposed option.

## 2. Replay -> dataset flow — IMPLEMENTED (verification VALIDATED at 25k decisions)

```mermaid
flowchart LR
    REPLAY[replay.json<br/>both seats' observations + actions] --> EXP[DecisionExporter]
    MAN[feature-set manifest<br/>hashed, immutable] --> EXP
    GAMES[games.jsonl<br/>immutable outcome table] --> EXP
    EXP --> VERIFY{online == offline?<br/>every traced decision}
    VERIFY -->|mismatch| ABORT[export aborts]
    VERIFY -->|match| ROWS[dataset rows<br/>dense features + options + provenance]
    ROWS --> SPLIT[grouped splits by game_id<br/>reserved decks + locked opponent -> test]
    SPLIT --> SHARDS[train / val / test shards<br/>deterministic, hash-manifested]
```

A decision in a replay = an ACTIVE agent on a select-bearing observation;
its answer is recorded at the NEXT step (verified against live traces).

## 3. Training and artifact production — IMPLEMENTED (distillation gate VALIDATED at 96.9%)

```mermaid
flowchart LR
    SHARDS[train shard] --> PAIRS[tie-aware pair construction<br/>ADR-0011]
    PAIRS --> TRAIN[pairwise logistic trainer<br/>per-context weights over phi]
    TRAIN --> ART[immutable .policy.json artifact]
    ART --> ELIG[routing-eligibility evaluation<br/>data sufficiency, NOT strength]
    ELIG --> DEPLOY[.deploy.json<br/>eligible contexts + v1 fingerprint]
    ART --> REC[experiment records<br/>evidence blobs + event log + summary]
```

Why "joint phi"? Inside one decision every option shares the same game
state, so state-only inputs cancel when you compare two options. The model
therefore sees the state only through explicit state-x-action interaction
features (defined as executable expression trees, hashed into the schema).

## 4. Evaluation and promotion — IMPLEMENTED (gate discipline VALIDATED live)

```mermaid
flowchart TD
    RUN[arena run vs baseline] --> SAFE{safety gates}
    SAFE -->|errors| REJ[rejected]
    SAFE --> STRATA[opponent x seat strata<br/>clean games only]
    STRATA --> IUT[intersection-union test<br/>aggregate CI AND per-stratum non-inferiority]
    IUT --> PHASE{phase}
    PHASE -->|interim| INT[continue_positive_signal /<br/>inconclusive / futility_stop<br/>NEVER promoted]
    PHASE -->|confirmation| CONF{calibration current?<br/>compat_hash_v2 match?}
    CONF -->|yes + IUT pass| PROM[promoted]
    CONF -->|else| INC[inconclusive / rejected]
    PROM --> LEDGER[records + status event<br/>with evidence hashes]
```

## 5. Hybrid context dispatch — IMPLEMENTED (fallback parity VALIDATED bit-exact)

```mermaid
flowchart TD
    ED[EncodedDecision] --> R{context routing}
    R -->|eligible context| P[learned scorer<br/>+ stable-digest ties<br/>on learned view]
    R -->|intentional fallback<br/>or not eligible| F[frozen v1 scorer<br/>+ legacy cabt_index ties<br/>on v1 fallback view]
    P --> A[ActionSelection + annotations:<br/>policy_handled_by, route_reason, tie_break]
    F --> A
```

Current honest state: under the v1 eligibility config, the committed
`teacher_lucario` model routes NOTHING (its best context, `main`, sits at
60.7% agreement vs the 0.70 CI-low bar) — the deployed hybrid is pure v1.
The R3 experiment used a clearly-labeled relaxed routing config to measure
the learned head under controlled conditions.

## 6. Artifact / manifest / provenance relationships — IMPLEMENTED

```mermaid
flowchart LR
    FM[feature manifest<br/>feature_set_id = sha256] --> ART[model artifact<br/>immutable, JSON]
    ART -->|sha256| DEP[deploy manifest<br/>routing + v1 fingerprint]
    ART -->|sha256| EV[evidence blobs<br/>content-addressed]
    EV --> LOG[event log<br/>append-only JSONL]
    LOG --> SUM[experiment summary<br/>regenerable derived view]
    DS[dataset manifest<br/>shard hashes + composition] --> EV
    GATE[gate reports<br/>gate_logic_version + calibration_ref] --> EV
    PROV[run provenance<br/>card DB, decks, opponents,<br/>docker image ID -> compat_hash_v2] --> GATE
```

## Current experimental results (what is actually known)

- **VALIDATED**: distillation of v1 reaches 96.9% tie-aware top-set val
  agreement (the >=95% gate passes) — the pipeline can express v1.
- **VALIDATED**: teacher qualification separates teachers honestly —
  mega_lucario_ex admitted (+32.3pts vs v1-on-its-deck, CI [+10.8,+53.8]);
  dragapult_ex NOT admitted at n=50/config (+3.6pts, CI [-10.6,+17.7]).
- **VALIDATED (interim only)**: the hybrid with the learned head on
  main/promote/setup_active beats frozen v1 by +20.9pts aggregate
  (CI [+0.8,+40.9]) under a paired manifest — verdict
  `continue_positive_signal`. **This is NOT a promotion.** The model is an
  experimental Lucario specialist; per-stratum samples are thin (opponent
  scripts crash often), and a confirmation run under matching provenance has
  not been attempted.
- **VALIDATED**: the completed feature audit surfaced two real engine-
  semantics findings ({C}-providing Special Energy pays typed costs), both
  resolved by widening to UNCERTAIN — see
  configs/features/audits/31fad3a81399/SUMMARY.md.
- **INCOMPLETE**: unseen-opponent generalization cells are empty by design
  (the locked iono tier is unconsumed; ledger at research/records/ is empty).
- **INCOMPLETE**: `promote` context agreement plateaus ~89-90% —
  representation-limited; INTERACTION_SPECS v2 is the named follow-up.
- **FUTURE** (falsifier-gated, in order): ~~richer interactions from
  disagreement mining~~ (DONE 2026-07-12: two rounds, INTERACTION_SPECS
  ROUND1/ROUND2 — round 1 moved `main` dev agreement +5.9pt, round 2 did
  not; the linear falsifier FIRED at −0.24pt < 2.0pt on `promote`, recorded
  as a `linear_representation_exhausted` event on
  `teacher_lucario_r5_round2`); ~~small MLP over (state ⊕ action ⊕ phi)~~
  (STAGE SUCCEEDED 2026-07-12, preregistered mlp_stage_v1: capacity proof
  0.9909 ≥ 0.95; `mlp_teacher_lucario` dev main 0.7478 CI [0.7259, 0.7665]
  and promote 0.8288 both CLEAR the 0.70 G3 floor; exposure preflight
  PASSES at 73% decision share routing main+promote+discard; sealed
  holdout `holdout_mlp_v1` consumed 2026-07-12 with G3 PASSED — main
  0.7338 CI [0.7210, 0.7480]; live exposure PASSED at 75.2%; **first
  confirmation attempt of record 2026-07-13: INCONCLUSIVE** (+0.94pt,
  CI [−4.06, +5.94], 1064 games, calibrated gate, matching
  compat_hash_v2, audit clean — see confirmation_attempts.jsonl). Root
  cause (evidence 11b821f5…): the teacher's +32.3pt admission was an
  iut.v1 clean-only artifact — under iut.v2 Kaggle-true scoring the
  teacher does NOT beat v1 on the primary strata (teacher 0.56/0.68 vs
  v1 0.84/0.68 against abomasnow), so faithful imitation correctly
  transferred v1-equivalence. The imitation rung is exhausted for this
  teacher; follow-up findings 2026-07-13: dragapult also has NO iut.v2
  edge (evidence 83f8e260…) — teacher imitation is exhausted
  PROJECT-WIDE; the level-4 outcome-weighted-cloning stage
  (outcome_weighted_stage_v2, one preregistered shot) closed with a
  recorded NEGATIVE — interim probe futility_stop at −19.4pt CI
  [−26.4, −12.5] vs fresh v1 (evidence 766f6617…): game-level win
  weights cannot do per-decision credit assignment. The recorded
  trigger now points at ADR-0006 level 5); the level-5 stage
  (value_model_stage_v1) produced a CALIBRATED value model — val ECE
  0.028, Brier 0.194, gate PASSED, artifact `models/value_v1.value.json`
  — but its return-baseline advantage weighting closed with a second
  recorded NEGATIVE (futility_stop −26.3pt CI [−32.7, −19.8], evidence
  ee2f3f6e…): in a crash-heavy environment, max(0, R−V(s)) selects for
  opponent-crash luck, and two reweighting negatives with the same
  lucario-mirror-collapse signature say the off-policy mixed corpus
  contains no better-than-v1 behavior to extract — **the constraint is
  the data, not the objective**. The TD-advantage stage
  (td_advantage_stage_v1, per-action V(s′)−V(s)) closed the ablation
  chain with a THIRD same-signature negative (futility_stop −18.2pt CI
  [−25.2, −11.1], evidence 015624b6…): per the preregistered rule the
  **entire reweighting family is closed of record** — game-level,
  state-baselined, and per-action credit all fail identically on this
  off-policy corpus. Remaining open rungs require NEW DATA or NEW
  CAPABILITY: on-policy exploration / self-play data flywheel; ADR-0005
  spikes (B1 serialization feasibility, C forward model per transition
  family — one-ply exact features).
  Self-play flywheel gen-1 (counterfactual epsilon-exploration around v1,
  deviation-pair objective on 600 on-policy games) closed with a FOURTH
  same-signature negative (futility_stop -15.7pt; evidence de77a63f...): it
  found abomasnow-beating lines (seat1 0.975 > v1's 0.827) but collapsed on
  the skill-decided lucario mirror (29% crash-excluded win rate vs v1's
  ~47%). STRUCTURAL CONCLUSION OF RECORD: opponent crashes are real Kaggle
  wins (iut.v2) and dominate the outcome signal for these opponents, so
  every outcome-based method — game-level, state-baseline, per-action TD,
  and counterfactual exploration — learns crash-induction, not general
  skill. Intrinsic to learning from THESE opponents' outcomes, not a
  credit-assignment defect. Frozen v1 is the champion of record; imitation,
  reweighting (x3), and exploration are all closed against the primary
  opponents. A different opponent pool or deck would be a NEW research
  program, not a continuation. Prior search branch: engine-cloning spikes
  (ADR-0005 — process-fork DEAD 2026-07-12 `parent_corruption`; B1
  serialization DEAD; C forward-model PARTIAL-GO). Evaluation semantics and R5 operational
  rules are locked in ADR-0013 (gate_logic_version iut.v2: verified
  opponent-agent errors count as candidate wins; infrastructure-invalid
  games are excluded symmetrically with a 10%-per-stratum ceiling). No
  sealed holdout has been generated or spent (exposure preflight blocks:
  promote-only routing is 4.4% decision share vs the 20% floor).

## Glossary (plain language)

- **Policy**: the thing that picks a move from the legal options.
- **Feature**: one number describing the game ("our active's HP is 130").
- **phi / joint features**: features that combine a move with the situation
  ("this move is an attack AND we can attack right now").
- **Distillation**: training a model to copy an existing policy — used here
  only to prove the pipeline works, never as the goal.
- **Tie-aware top-set agreement**: the model "agrees" with v1 when it picks
  any move v1 considered exactly tied for best — v1's own tie order was
  arbitrary, so exact-order matching would punish the model for noise.
- **CI (confidence interval)**: the range a rate could plausibly be given
  how few games were played; we act on the interval, not the point number.
- **Routing eligibility**: "this decision type has enough data to let the
  model play it" — a safety statement, NOT proof the model is good at it.
- **Promotion**: the ONLY way a model gets called better — a confirmation-
  phase gate pass against a freshly rerun baseline with matching provenance.
EOF