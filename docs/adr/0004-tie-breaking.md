# ADR-0004: Tie-breaking modes and canonical action identity

Status: Accepted (2026-07)

## Decision
Three selector modes: `cabt_index` (legacy: lowest engine option index —
reserved for frozen-v1 parity), `stable` (production default: order by the
SHA-256 digest of each option's canonical semantic identity), `seeded`
(exploration: seeded shuffle within tie groups). Python's `hash()` is banned
on every reproducibility path (it is salted per process for strings).
Canonical identity serializes rule-relevant fields only (kind, card, attack,
source/target zone+slot, number) — never the engine's option position.

## Why
Measurement: 44% of v1's decisions have score ties (up to 31-way) that were
silently resolved by engine presentation order — polluting both behavior and
any imitation labels. Identity-digest ordering removes that bias
deterministically; a 100-game experiment showed no strength change (CI
[-15.0, +10.8]).
