# ADR-0003: policy.py (lexicographic v1) is frozen

Status: Accepted (2026-07)

## Decision
`src/pokemon_tcg_ai/policy.py` is never edited again. It is the permanent
baseline and parity oracle. All new policy work lives in
`src/pokemon_tcg_ai/policies/`; only `policies/lexicographic.py` may import
the frozen module.

## Why
Every learned-policy claim is "better than v1 under a gate". That statement
is only meaningful while v1 is bit-for-bit reproducible. A parity suite pins
the new pipeline to the frozen behavior across committed real decisions
(rankings AND final selections, including legacy CABT-index tie handling).

## Consequences
v1 quirks (e.g. its legacy damage model) are preserved deliberately; fixes
happen in NEW feature names, never by editing v1's inputs.
