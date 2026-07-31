# Test suites

The default command runs tests that should stay useful during ordinary
development:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The default suite is defined by `pytest.ini` and includes:

- `unit/` — representation, protocol, linking, deck, and vocabulary contracts;
- `effects/` — compiler, IR, grammar, golden, and adversarial checks;
- `heuristics/` — roles, facts, planners, ledgers, evaluator, and baseline;
- `policies/` — policy lifecycle, registry, and strategic adapters;
- `search/` — belief, worlds, native lifecycle, horizons, aggregation, and
  pipeline;
- `learning/` — datasets, trace bridge, advisors, models, artifacts, splits,
  gates, and self-play contracts;
- `scenarios/` — tactical, resource, retention, and search decision cases; and
- `audits/` — checked CABT, mechanic-role, card, and Effect IR corpus
  invariants.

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
```
