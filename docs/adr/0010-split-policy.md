# ADR-0010: Dataset split policy

Status: Accepted (2026-07)

## Decision
Split by game_id — both seats and every decision of a game stay together.
Test = reserved deck families + locked-tier opponents; validation-tier
opponents' games go to val; the rest hash-bucket by salted game_id. Leakage
checks hard-fail. Reports break out the 2x2 generalization grid (known/
unseen decks x known/unseen opponents). Adjudicated or unknown outcomes are
excluded from outcome-derived labels. Raw categorical ids (option index,
select/context codes, card ids) are excluded from learned feature sets; own-
deck composition is legitimate input, opponent identity never is.
