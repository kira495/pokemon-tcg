# PTCG AI Battle — Max-Efficiency Challenger Build (V4)

> Extracted from `lucifer19__battlecore-compact-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle — Max-Efficiency Challenger Build (V4)

## Verdict first

| | |
|---|---|
| **Shipped agent** | Profile A — *Archaludon Metal Tempo* (Profile B — *Alakazam/Dunsparce* — decorrelated second slot) |
| **Bytes** | Byte-identical to the benchmarked build; SHA-256-gated at pack time |
| **Local evidence** | ~20,000 games on the native `libcg` engine, color-swapped pairs, Wilson 95% intervals |
| **Main negative result** | A Search-API attack oracle was implemented, debugged, and arena-gated — **no measurable gain** at this panel's detection limit → not shipped |
| **Main methodological result** | A **sham-search placebo control** exposed measurement contamination: in-process agent-side searches perturb the live engine's RNG stream. The arena was rebuilt with Kaggle-faithful process isolation. |

**What this notebook is.** A compact, integrity-gated builder that packages a validated rule-based challenger into `submission.tar.gz` (top-level `main.py` + `deck.csv` + `cg/`). Stability over leaderboard hacks: every gate is verified at build time, every strategic claim below carries an explicit falsification condition, and every rejected hypothesis is reported with its confidence interval — not buried.

**Why negative results are the headline.** In an episode-noisy competition, the honest signal is a locally reproducible, interval-bounded win rate. This notebook treats agent improvement as a falsification exercise: five hypotheses were tested, five failed to clear significance, and the measurement pipeline itself was validated with a placebo control before any verdict was trusted.

*Thanks to the Kaggle and Pokémon TCG AI Battle community — the public starter agents, the RL/MCTS sample code (whose Search API pattern is stress-tested in §4), and everyone sharing meta snapshots. This notebook stands on that work.*

<!-- notebook cell 3 -->

## 1. Build Contract & Integrity Gates

The single visible knob is the profile selector below. Everything else is gated:

1. **Payload SHA-256** — the exact `main.py` / `deck.csv` bytes are re-hashed against the benchmarked build before packing. A byte flip anywhere aborts the build.
2. **Deck legality** — 60 cards, max 4 copies per ID.
3. **`py_compile`** — the agent must byte-compile.
4. **Engine provenance** — the packaged `cg/` engine's `sim.py` / `game.py` are hashed and recorded, so "byte-identical agent" also means "benchmarked against a pinned engine", not just identical agent bytes.
5. **On-Kaggle strictness** — smoke-test failures are *tolerated offline* (sandbox engines ship divergent ctypes builds) but **fatal on Kaggle**: if the agent cannot initialize on the real engine, the build aborts instead of shipping a hash-verified corpse.
6. **Mid-game decision smoke test** — beyond the `select=None` deck reply, the agent is called with five schema-faithful mid-game observations (built to `cg/api.py`'s `Observation → SelectData → Option` dataclass contract: END-only, attack-vs-end, card pick, yes/no, empty options) and must return a legal list of option indices for each. This exercises the actual decision path — the code that plays the game — not just deck registration, and the exact cases were pre-validated against the native `libcg` engine and these exact agent bytes.

<!-- notebook cell 7 -->

## 2. Agent Strategy (already inside `main.py`)

The shipped agent is a deterministic greedy policy over scored legal options — fast, timeout-proof, and defensive:

- **Defensive parsing:** every observation field access is guarded; any per-option scoring exception scores that option −∞; any top-level exception falls back to a legal random/first sample. The agent can only ever return legal indices — an invariant that is now *asserted* by the mid-game smoke test above, not just claimed.
- **Tactical ladder:** evolve-with-Alloy (energy re-attach from discard) > lethal Boss / stadium / items > board development > draw supporters > delayed setups > generic > attack (always last, since attacking ends the turn).
- **Prize-race reasoning:** lethal detection vs the visible active, ex-exposure awareness, prize-value-weighted Boss targeting.
- **In-game memory:** tracks the opponent's last attack and per-turn logs to infer threat ceilings.
- **Opponent inference:** archetype detection from visible cards switches damage-ceiling assumptions, heal thresholds, and hard overrides (six distinct matchup policies: Crustle, Hop, Starmie, Lucario, Alakazam-line, generic).
- **Risk-aware healing:** Jumbo Ice Cream usage is gated by matchup-specific expected-damage models (including a live hand-size damage model vs the Alakazam line).
- **Energy economy:** Turbo Flare acceleration on turn 1, Assemble Alloy re-attachment on evolve, bench banking rules.

The two figures below render this policy as it is encoded: the decision ladder is the exact priority ordering the greedy scorer walks, and the matchup matrix shows which policy dimensions each archetype override touches.

<!-- notebook cell 10 -->

## 3. Validation — a Falsification Protocol, Not a Victory Lap

All numbers come from a local arena on the native `libcg` engine: **~20,000 games total, color-swapped pairs, Wilson 95% intervals**, one OS process per agent (Kaggle-faithful isolation — the reason for that is the story of §4.3).

### 3.1 Design note: paired games, honest tests

Color-swapped games are **paired**, not independent: each matchup is played once per side with the same conditions. Comparing two independent Wilson intervals ("do the CIs overlap?") is therefore a *weak and biased* test — overlapping 95% CIs do not imply non-significance, and ignoring pairing discards power. The protocol here is:

1. Report Wilson intervals per arm (transparent, conservative).
2. Where per-game records exist, the correct primary test is **McNemar on the paired color-swapped outcomes** (next arena run logs per-pair results explicitly to enable it).
3. Every "no effect" verdict is stated as a **minimum detectable effect** (MDE) at 80% power — *"we could not detect an effect ≥ X pp"* — which is falsifiable, unlike "the CIs overlap."

### 3.2 Policy-edit screen (in-process arena)

Four targeted edits vs the Alakazam axis (largest ladder archetype), each a pre-registered hypothesis with a win-rate threshold as its falsification condition:

| Hypothesis | Win rate | vs baseline ≈ 0.48 | Verdict |
|---|---|---|---|
| H1 Judge weaponization | 0.460 | no gain | **falsified** |
| H2 ex-exposure cap | 0.442 | worse | **falsified** |
| H3 Bench hardening | 0.423 | worse | **falsified** |
| H4 Mirror rebuild-snipe | 0.479 / 0.491-mirror | within noise | **falsified** |

### 3.3 The sham-search control — the notebook's most important finding

Following the official RL/MCTS sample, an **attack oracle** was added: each ATTACK option is simulated via `search_begin`/`search_step` with determinized hidden zones, detecting engine-verified lethals. Two engineering bugs were found and fixed first:

1. *KO mis-measurement* — after a KO the opponent promotes a new active, so naïve "HP before − HP after" scores kill shots as ~0. Fix: detect the agent's own prize count dropping.
2. *Turn-boundary contamination* — stepping the simulation past the agent's own decisions lets a phantom opponent act. Fix: halt at the turn boundary.

Then the decisive step: a **placebo arm**. A variant ran every search but **discarded the results** — behaviorally identical to baseline by construction. It should have measured ≈ 0.48. It measured **0.450**.

> **In a shared process, agent-side searches perturb the live engine's RNG stream. The measurement gate itself was contaminated.** Any oracle-vs-baseline comparison made in that arena was invalid — in either direction.

This is the placebo-control logic of clinical trials applied to an agent arena, and it is why the arena was rebuilt with **one OS process per agent** (exactly Kaggle's isolation model) before any verdict was allowed.

### 3.4 Clean gate under process isolation

| Arm | Win rate | Wilson 95% |
|---|---|---|
| Baseline vs Alakazam axis | 0.461 | [0.436, 0.485] |
| Lethal-only oracle vs same axis | 0.456 | [0.432, 0.481] |
| Baseline mirror | 0.478 | [0.450, 0.507] |

No measurable gain anywhere. The oracle adds a runtime dependency (and a timeout surface) for zero demonstrated benefit at this panel's detection limit → **not shipped**. The agent ships byte-identical to its benchmarked build. The cell below computes exactly how large an effect this gate *could* have detected — the honest boundary of the claim.

<!-- notebook cell 14 -->

## 4. Limitations & Next Experiments — the Falsification Frontier

- **Two-deck local panel.** Validation covers the Archaludon mirror and the Alakazam axis (~33% of the live field). Lucario / Hop / Starmie / Crustle exist only as policy *assumptions* (the "assumed" rows in Figure 2), not playable agents. Building faithful agents for those archetypes is the highest-value next step: it converts four hard-coded override policies from assumptions into testable claims, and it is the only way to distinguish the current local optimum from a global one.
- **Oracle upside is real but unproven here.** Verified-lethal selection is non-negative by construction under Kaggle's process isolation; its delta cases were simply too rare against this panel to clear the ~5 pp detection limit computed in §3.4. Re-gate it — with per-pair McNemar logging — once the full meta panel exists.
- **Paired-test upgrade.** The current evidence uses per-arm Wilson intervals; the next arena run logs color-swapped pairs explicitly so McNemar becomes the primary test. Expected power gain is substantial at equal game counts.
- **No cross-episode learning** by design: Kaggle evaluation does not guarantee writable persistent storage, so the agent uses in-episode memory plus static offline knowledge only.
- **Leaderboard scores are episode-noisy** — and that claim is now *modeled with its own falsification check*, not asserted (Figure 4). The p = 0.5 pure-luck hypothesis is in fact rejected by the model (fewer than 1% of median-strength trajectories ever reach the observed 1054 ceiling); the observed 600→1054 range instead implies a clearly above-median agent converging from a cold start. The operative claim survives in sharper form: *version-to-version* score deltas smaller than roughly two stationary rating SDs (≈ the band printed under Figure 4) carry no quality signal, which covers every V1-vs-V2 gap this agent has posted. Local Wilson-bounded win rates remain the honest signal.

### Reproducibility contract

| Item | Pin |
|---|---|
| Agent bytes | SHA-256 gated (`main.py`, `deck.csv`) — printed at build |
| Engine | `cg/` source path + `sim.py`/`game.py`/`api.py`/`utils.py` SHA-256 recorded in `BUILD_META` at pack time |
| Meta snapshot | 2026-06-28 |
| Figure 4 simulation | seeded (`20260628`) — fully deterministic |
| Arena protocol | color-swapped pairs, one OS process per agent, sham-search placebo validated |
