# ADR-0002: Two-level policy interface

Status: Accepted (2026-07)

## Decision
Two interfaces, not one. `ScoringPolicy` gives every legal option one number
(higher = better) — enough for the frozen v1 adapter, linear models, and
ordinary neural scorers. `AgentPolicy` owns the episode: `reset()` at every
deck-selection observation and `act()` returning an `ActionSelection` that
carries the chosen indices, scores, sampling probabilities (mandatory when
sampling), and `annotations` set by the acting policy itself.

## Why
Scalar-per-option is the right *common case*, but it is not universal:
routing (hybrid), statefulness (recurrent/belief policies), and future
search-backed selection are episode-level concerns. Freezing scalar scoring
as the permanent universal abstraction would force those through the wrong
hole. Initial implementations are stateless on purpose.

## Consequences
`ScoredAgentPolicy` composes one scorer + one selector; `HybridAgentPolicy`
(ADR-0012) composes two pairs. Trace writers copy `annotations` passively and
never call back into policies.
