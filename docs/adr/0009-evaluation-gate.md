# ADR-0009: Evaluation and the unified promotion gate

Status: Accepted (2026-07)

## Decision
One authoritative gate (`research/analysis/promotion.py`, versioned
gate_logic_version): safety checks, then an intersection-union test over
opponent x seat strata — the fixed-weight stratified aggregate delta's CI
lower bound must exceed 0 AND every stratum must pass one-sided
non-inferiority (-5pt margin). Phases: INTERIM looks can never promote
(continue_positive_signal / inconclusive / futility_stop only); PROMOTED
exists only in CONFIRMATION phase against a freshly rerun baseline whose
compat_hash_v2 (card DB, deck hashes, opponent source trees, immutable
docker image ID, seeds, seats, schedule) matches exactly, and requires a
calibration report stamped with the current gate-logic version (observed
false-promotion rate <= 5% over simulated equal-strength pairs — an observed
rate, not a zero-error claim; recalibrate whenever gate logic, strata,
margins, or sample-size regime change). Opponent tiers: dev (abomasnow,
lucario) / validation (dragapult, model selection only) / locked test (iono,
consultation-budgeted and ledgered in research/records/; swapping reserved
decks does NOT create a new opponent). Promotion sample sizes come from
power analysis, never hard-coded.
