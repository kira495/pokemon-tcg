# ADR-0012: Hybrid learned/frozen-v1 context dispatch

Status: Accepted (2026-07)

## Decision
Learned policies deploy behind `HybridAgentPolicy`, which owns TWO complete
(scorer, selector) pairs: routing-eligible contexts run the learned scorer
with stable ties; every other context runs the complete frozen-v1 behavior
surface — v1 scoring over a dual-encoded v1 feature view AND legacy
cabt_index tie selection (the v1 predictor reads raw fields the learned
schema excludes, so decisions carry both vector views built from one
factual-computation pass). `LinearPolicy` hard-fails on missing or empty
heads — silent zero-scoring is impossible. Invariants: eligible and
intentional-fallback context sets are disjoint; every eligible context has a
non-empty head; unlisted contexts fall back with reason not_routing_eligible;
views must carry identical options/order/digests; the decision ordinal
advances exactly once per decision.

ROUTING ELIGIBILITY is a data-sufficiency statement ("safe to route"), NOT
evidence of strength — strength claims come only from gate results
(ADR-0009). Eligibility thresholds are config; `other` (the aggregate
catch-all) is never eligible; `choose_prize` is an intentional fallback
(hidden information — no supported signal). Deployment follows a three-file
separation: immutable weights artifact / regenerable deploy manifest
(routing + a 14-file v1-behavior fingerprint) / append-only experiment
records with content-addressed evidence.

## Why
The first committed model had heads for only 5 of 9 contexts and one
present-but-empty head; unknown contexts silently scored zero and the tie-
breaker played those turns. Under honest eligibility thresholds this model
routes NOTHING — the hybrid makes that state safe and explicit.
