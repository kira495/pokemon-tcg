# ADR-0011: Pairwise training-example construction

Status: Accepted (2026-07)

## Decision
Within-decision pairwise logistic ranking over joint features phi(s,a,ctx).
State-only features cancel inside a decision, so state reaches a linear
ranker only through per-context weights and explicit state x action
interaction terms (expression trees, ADR-0007). Construction rules: each
decision contributes total weight 1 (1/(|T|x|R|); multi-select 1/(|S|x|R|));
semantic-duplicate options collapse into identity-digest equivalence classes
and never pair against each other; tie-aware positives use the behavior
policy's whole top tie group with no intra-tie pairs; above 8 negative
classes, sampling keeps the hardest negative plus uniform draws, seeded by
sha256(decision_id) — a HARD-NEGATIVE-MIXTURE objective, not unbiased
uniform; forced decisions are excluded; per-context multipliers are recorded
in dataset manifests, and composition reports are mandatory artifacts.
