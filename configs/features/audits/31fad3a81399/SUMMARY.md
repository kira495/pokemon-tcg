# Feature audit — feature_set 31fad3a81399

Audited by: developer (row-by-row verification of feature values against card
text, attached energy, and printed attack costs/damage, using the evidence
columns in audit.csv). Audited at git sha (pre-commit of this audit): 9e9e521c5fbcba79b1d7cf2445d0c5606bb437c3.
Strata: 16 covered, 48 rows, all PASS after two findings were resolved.

## Findings (both resolved by widening to UNCERTAIN — never by overriding engine legality)
- F1 Neo Upper Energy: engine exposed a typed {R} attack with only Neo Upper
  attached to a BASIC — contradicting a 1x{C}-only base provision. Base mode
  now undecidable (coverage: partial) -> payability UNCERTAIN off-Stage-2.
- F2 {C}-providing Special Energy generally (second instance: Mist on Golbat
  vs a {D} cost): the engine appears to treat "provides {C}" as generic
  energy. All {C}-providing special-energy units are now pessimistic-{C} /
  optimistic-ANY (uncertain toward typed costs). A targeted engine probe can
  settle the semantics later; until then no definite claim is made either way.

## Known limitations (classified, not defects)
- L1: modeled damage uses the best PRINTED attack even when only a cheaper
  attack is currently payable (DERIVED_ESTIMATED; affects *_damage_vs_* and
  lethal estimates).
- L2: Legacy Energy and Enriching Energy are registry-reviewed only — no
  audit game exercised them (one-ACE-SPEC-per-deck constraint; the audit
  decks' ACE slots went to Neo Upper and the charizard deck's existing ACE).
- L3: empty-board rows (no active) zero all combat features by convention.

## Blocking rule
This audit contains no unresolved FAILs; feature_set 31fad3a81399 remains
approved for training use. Any future FAIL row blocks training until resolved.
