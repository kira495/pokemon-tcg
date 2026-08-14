# Test suites

The full gate ladder, live-evaluation framework, reproducibility rules, and
arena/replay commands are documented in
[`docs/testing_framework.md`](../docs/testing_framework.md). This file keeps
the concise test-authoring guidance close to the suites.

The default command runs tests that should stay useful during ordinary
development:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The default suite is defined by `pytest.ini` and includes:

- `unit/` — representation, protocol, linking, deck, and vocabulary contracts;
- `effects/` — compiler, IR, grammar, golden, and adversarial checks;
- `heuristics/` — roles, facts, controlled-deck probabilities, transition
  programs, plan graphs/portfolios, opponent scenarios, agendas, probes,
  traces, planners, evaluator, and baseline;
- `policies/` — policy lifecycle, registry, and strategic adapters;
- `search/` — belief, worlds, native lifecycle, horizons, aggregation, and
  pipeline;
- `learning/` — datasets, trace bridge, advisors, models, artifacts, splits,
  gates, and self-play contracts;
- `scenarios/` — tactical, resource, retention, and search decision cases;
- `audits/` — checked CABT, mechanic-role, card, and Effect IR corpus
  invariants;
- `arena/` — manifests, both-seat schedules, worker/watchdog execution, strict
  resume/results, reports, and statistics; and
- `replays/` — access/retry, `t -> t+1` decision alignment, ingestion,
  deduplication, archetype labels, and ladder reports.

`audits/` is part of the default run. It can also be targeted directly when
the card CSV, Effect IR compiler/grammar, mechanic-role ontology, CABT identity
catalog, or simulator snapshot changes:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests/audits
```

Useful focused runs are:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests/heuristics tests/scenarios
PYTHONPATH=src .venv/bin/python -m pytest -q tests/search tests/learning
PYTHONPATH=src .venv/bin/python -m pytest -q tests/policies tests/arena tests/replays
```

## Decision-first policy work

Improve the baseline in this order so a battle result does not hide the layer
that actually failed:

1. representation and legal-candidate recall;
2. exact CABT tactical outcomes and threshold cases;
3. plan feasibility, typed resources, and action-window preservation;
4. belief conditioning and representative-world coverage;
5. turn search, paired aggregation, and fallback behavior;
6. a small policy-label-matched, seat-swapped battle matrix whose simulator
   randomness is explicitly uncontrolled.

New policy regressions belong in `scenarios/` when they express a strategic
choice. Use `SemanticDecisionCase` from `scenarios/support.py` to describe:

- semantic action classes instead of transient option indices;
- an acceptable action set and explicit forbidden actions;
- only the pairwise preferences the position truly establishes;
- important candidates that must survive retention; and
- metamorphic variants.

`scenarios/test_decision_lab.py` is the compact registry for the initial lab:
23 hand-audited semantic positions spanning the 15 scenario anchors in the
design document. The generic transforms in `scenarios/support.py` cover:

- prompt-option permutation;
- player-seat symmetry;
- equivalent physical-card serial renumbering;
- irrelevant opponent hidden-card identity changes;
- insertion of an irrelevant simulator-offered legal action; and
- deterministic re-evaluation of an unchanged input.

Transforms assert semantic-choice invariance, not stable prompt indices.
Deterministic re-evaluations additionally require identical semantic scores
and retention.
When adding a case, assert only established acceptable, forbidden, pairwise
preference, and must-retain claims; do not turn every current ranking detail
into a golden.

Use exact-action goldens only for genuinely forced lines. For uncertain or
strategically equivalent positions, assert partial ordering and invariants.
Keep deck/rule fixtures in the test code or existing test builders; `configs/`
is runtime input and is not a scratch area for scenario data.

For search differentials, record whether search ran, overrode, rescued an
unacceptable baseline, preserved an acceptable action, caused a harmful
override, or fell back inconclusively. `SearchDecisionRecord` uses the closed
failure-stage vocabulary `candidate_retention`, `root_projection`,
`chance_certificate`, `native`, and `aggregation`.
`summarize_search_decisions()` reports search-run rate per decision
opportunity, override rate per search run, rescue rate per searched incorrect
baseline, preservation rate per searched correct baseline, harmful-override
rate per override, fallback rate per decision opportunity, and each failure
stage per decision opportunity. The decision-lab acceptance target is zero
harmful overrides; increasing override rate is not itself a goal. Keep world
sample weight, represented mass, completed mass, validated mass, and
cross-world agreement separate in assertions and reports.

Do not begin large battle batches until unit, reveal-sequence, decision,
search-differential, and small legality battle gates are green. Battle
win rate is an end-to-end symptom; regressions should first identify whether
candidate recall, heuristic ordering, belief, world selection, routing,
native execution, or aggregation failed.

The checked 24-game legality/telemetry gate is three default matchups, two
policy-seed labels, two seats, and two candidate arms:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python \
  scripts/development/run_paired_battles.py \
  --pairs 2 \
  --out outputs/paired_battles/final_heuristic_vs_search.json
```

## Deferred surfaces

Keep these limitations explicit when interpreting a green suite or battle
artifact:

- analytic fixed self-draw certificates are diagnostic-only; finite weighted
  enumeration exists as a pure primitive, but runtime CABT enumeration and a
  bounded-sampling tier do not;
- production does not supply complete `line_outcomes`, so soft milestone axes
  and `WithinClassEvaluation` remain exercised by contracts rather than live
  search leaves;
- automatic risk posture lacks certified live Prize routes and a joint
  attack-and-survival resource certificate, and therefore normally fails
  closed to Balanced;
- `PROBABILISTIC_BY_DEADLINE` is represented but has no production reachability
  producer;
- battle rescue and harmful-override metrics are unavailable because CABT
  executes only the selected branch; semantic decision cases own those
  counterfactual labels;
- prompt `proposers` are not a production recall source and are ignored by
  exhaustive candidate generation;
- invalid deck CSVs remain excluded from the opponent reservoir, but
  `ValidatedDeckLibrary.skipped` now exposes structured parse/validation
  diagnostics and the tournament gate requires zero skipped files; and
- world-selection context does not yet emit the `bench_engine`,
  `stadium_tool`, `energy_acceleration`, or `alternate_prize` labels. Committed
  high-impact package identity remains structural without those labels, while
  ordinary package relevance for those names is deferred.
