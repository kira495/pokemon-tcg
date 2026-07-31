# Notebook policy review

> Historical July 2026 ledger. The reviewed policies that remain supported are
> now ordinary entries in `src/pokemon_tcg_ai/policies/`; counts and promotion
> language below describe the archived representation-testing phase, not the
> current strategic/search architecture.

This ledger reviews every split statically without importing or executing legacy code. The machine-readable row for every split is in [`notebook_policy_review.csv`](notebook_policy_review.csv).

Promotion requires a callable policy, valid/reproducible deck (except the explicitly deck-agnostic generic policy), coherent multi-context logic, a distinct evaluation role, a canonical port with provenance, and a clean strict live-match gate. Claimed notebook leaderboard scores are context, not proof.

## Corpus result

- Splits reviewed: **286**
- Agent entrypoints: **149**
- Exact agent source families: **110**
- Structural agent families: **101**
- Strong automatic candidate rows: **64**
- Distinct candidate structures: **37**
- Duplicate: **36**
- Hold: **93**
- Promoted: **8**
- Reject: **149**

## Promoted policies

| Key | Source | Port fidelity | Why it belongs |
|---|---|---|---|
| `crustle` | `biohack44-beating-the-day-2-new` | `reviewed_strategy_port` | Coherent wall strategy and a useful denial regression opponent. |
| `archaludon` | `masamikobayashi-a-sample-archaludon-75-wr-vs-my-1300-starmie` | `reviewed_strategy_port` | Coherent acceleration/disruption plan and a reproducible deck. |
| `garchomp` | `masamikobayashi-a-sample-cynthia-garchomp-ex-deck` | `reviewed_strategy_port` | Readable evolution/bench-development plan and a reproducible deck. |
| `generic` | `maximim-ptcg-generic-heuristic-baseline-agent` | `full_canonical_port` | Deck-agnostic scoring baseline; readable and useful across archetypes. |
| `alakazam` | `ryotasueyoshi-rule-based-not-psychic-alakazam-best-5th` | `reviewed_strategy_port` | Sophisticated hand-size and damage planning; valuable distinct matchup. |
| `library_out` | `soutasakurai-max-elo-1208-libraryout-w-crustle-great-tusk` | `reviewed_strategy_port` | Distinct deck-out/control objective that stresses non-damage play. |
| `lucario` | `yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit` | `full_canonical_port` | Distinct attack-plan/prize-race logic and a matching valid deck. |
| `dragapult` | `zoli800-top-dragapult-ex-tempo-control-agent` | `reviewed_strategy_port` | Clean, class-based tempo policy with broad prompt coverage. |

`full_canonical_port` preserves the source policy's decision structure in the canonical API. `reviewed_strategy_port` preserves the source's archetype, priorities, and tactical identity through the shared typed scoring engine; it is not represented as a line-for-line translation.

## Held substantial families

These passed the automatic depth gate but were not promoted. They remain useful research material, especially if later evaluation shows the promoted set lacks their matchup or strategic behavior.

| Source | Exact family | Reason |
|---|---|---|
| `dicer992-archaludon-judge-rule-based-agent` | `src-180` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `kokinnwakashuu-ptcg-diary-day1` | `src-234` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `kokinnwakashuu-ptcg-diary-day2` | `src-146` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `kokinnwakashuu-ptcg-diary-day4` | `src-192` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-alakazam-mirror-setup-speed-en` | `src-024` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-alakazam-no-tech-pivot-en` | `src-024` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-archeops-draw` | `src-184` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-crustle-wall` | `src-021` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-bloodmoon-ursaluna-turning-140-into-520` | `src-190` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-bronzong-evolution-jammer-vs-alakazam` | `src-078` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-empoleon-ex-metang-steel-acceleration` | `src-201` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-glaceon-ex-exact-6-puzzle-vs-fast-meta` | `src-092` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-hearthflame-ogerpon-ex-280-falls-short` | `src-137` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-iron-thorns-ex-how-far-can-ability-lock-go` | `src-219` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-leafeon-ex-energy-punish-with-prize-delay` | `src-161` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-magcargo-ex-ground-burn-chasing-420-damage` | `src-228` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-mega-froslass-ex-is-sleep-worth-it` | `src-063` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-mega-gengar-ex-outside-the-prize-race` | `src-197` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-mega-kangaskhan-ex-turn-two-speed-deck` | `src-013` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-mega-scrafty-ex-can-counter-damage-carry` | `src-185` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-slowking-copy-attack-follow-up` | `src-152` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-en-team-rocket-s-kangaskhan-ex-220-pressure` | `src-226` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-english-archeops-devolve-fossil-tax` | `src-240` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-english-tr-moltres-ex-can-removal-win` | `src-127` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-english-wugtrio-ex-bench-snipe-falls-short` | `src-087` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-jp-ai-ex` | `src-031` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `naoto714-mega-lucario-hop-alakazam-target-en` | `src-089` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `penguin069-public-scores-915` | `src-108` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `stealthtechnologies-pure-dragapult-ex-deck` | `src-101` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |
| `suneetsaini-ptcgai-optimize-baseline` | `src-045` | Substantial policy, but redundant with a promoted archetype or lacks enough independent evidence to expand the trusted package. |

## Reading the verdicts

- **Promoted:** trusted canonical package plus live gate.
- **Hold:** real policy-shaped code worth retaining, but not yet distinct or evidenced enough to enlarge the trusted API.
- **Duplicate:** exact source and exact deck package is already represented by another split.
- **Reject:** not an agent, syntactically broken, invalidly packaged, or only a trivial callback.

The CSV includes every verdict, reason, syntax/deck result, source and structural family, prompt coverage signals, global/broad-catch counts, and duplicate representative.
