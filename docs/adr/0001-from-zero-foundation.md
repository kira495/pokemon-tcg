# ADR 0001: From-Zero Domain Foundation

## Status

Accepted.

2026-07 update: this ADR records the initial foundation reset. The repo has
since added the v1 policy, low-level evaluator, and research layer on top of
that foundation. The original boundary still stands: reusable domain objects
stay in `src/pokemon_tcg_ai`, while evaluation, research schedules, generated
deck corpora, and analysis tooling live outside the core package.

## Context

The previous branch mixed card metadata, runtime state, action interpretation,
policy scoring, ordering, evaluation, and submission code. That made every
change pull old assumptions forward. This branch intentionally restarts with
only the stable foundation.

## Decision

Keep only:

- Card definitions loaded from `EN_Card_Data.csv`.
- Runtime snapshots parsed from CABT observations.
- Deck loading and validation.
- Effect text taxonomy.
- Validation scripts.

Remove for now:

- Agent factories.
- Policy scoring.
- Action ordering.
- Feature extraction.
- Match evaluation.
- Submission builders and generated outputs.

## Consequences

The branch cannot currently play a match as an intelligent agent. That is
intentional. It can load cards, understand decks, parse observations, classify
effect text, and validate the foundation.

Future policy work must build on top of these domain objects instead of adding
state or scoring fields wherever convenient.
