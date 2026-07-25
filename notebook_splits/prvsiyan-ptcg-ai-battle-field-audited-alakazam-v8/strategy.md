# Prvsiyan  Ptcg Ai Battle Field Audited Alakazam V8

> Extracted from `prvsiyan__ptcg-ai-battle-field-audited-alakazam-v8.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

<div style="padding: 24px 28px; border-radius: 16px; background: linear-gradient(120deg, #220c3c, #174f70); color: #fff;">
  <div style="font-size: 13px; letter-spacing: .14em; opacity: .82;">POKÉMON TCG AI BATTLE · PUBLIC, REPRODUCIBLE ENTRY</div>
  <h1 style="margin: 8px 0 7px; color: #fff;">Field-Audited Alakazam v8</h1>
  <div style="font-size: 17px; opacity: .94;">A deterministic four-Alakazam evolution policy for the current public field: fast setup, hand-sized knockout math, and explicit stadium / disruption rules.</div>
</div>

This notebook builds the competition-ready `submission.tar.gz` inside Kaggle, using only the official competition input. No internet, model weights, private data, or hidden-card prediction is used.

**Score discipline.** Local matches are diagnostics, not a leaderboard score. The public score is established only after Kaggle completes official competition episodes for the archive generated here.

<!-- notebook cell 2 -->

## Why this pivot

The preceding public Great Tusk control archive was audited across 50 recent official episodes. Its observed win rates were only 36.8% against Alakazam (7/19), 44.4% against Archaludon (4/9), 25.0% against Grimmsnarl (1/4), and 0/5 against Crustle. That is sufficient evidence to replace—not cosmetically retune—the deck family.

Public replays showed the current Alakazam family repeatedly using four Abra, four Kadabra, four Alakazam, four Rare Candy, and a draw / disruption shell. The list below was transcribed from public episode 87347575. The deterministic policy is adapted from [Tientrum's public search-augmented Alakazam notebook](https://www.kaggle.com/code/tientrum/search-augmented-heuristic-agent-alakazam). Its search layer is deliberately excluded: it was not reliably bounded in the released local SDK, whereas the deterministic tuned heuristic completed all validation games.

| Public source | What is reused | Guardrail in this release |
|---|---|---|
| [Search-augmented Alakazam](https://www.kaggle.com/code/tientrum/search-augmented-heuristic-agent-alakazam) | Tuned deterministic option scoring, Alakazam hand-size damage calculation, evolution and draw sequencing. | No forward-search calls; the exported `agent` is the tested deterministic fallback only. |
| [Rule-based Alakazam, former best-5th](https://www.kaggle.com/code/ryotasueyoshi/rule-based-not-psychic-alakazam-best-5th) | Publicly documented Alakazam evolution / draw plan. | Used as a policy benchmark with the observed current deck, not described as the current ladder. |
| [Meta Snapshot, 18 July](https://www.kaggle.com/code/pilkwang/pok-mon-tcg-ai-battle-meta-snapshot-18-july) | Evidence that Alakazam became a major public-field family while old Crustle-only reasoning decayed. | Candidate is evaluated against several matchup families rather than relying on a historical notebook score. |

Historical notebook scores belong to their authors and time periods; none is a promise for this archive.

<!-- notebook cell 3 -->

## Deterministic policy

Every decision scores only actions exposed by the official engine.

1. **Build the attacker:** establish Abra and Dunsparce lines, evolve through Kadabra / Rare Candy, then attach Psychic energy to Alakazam.
2. **Convert hand to damage:** `Powerful Hand` deals 20 damage per hand card, so the policy tracks immediate and attainable hand size before choosing a target.
3. **Preserve the draw engine:** Dudunsparce, Hilda, Dawn, Poké Pad, Night Stretcher, and recovery are used only when they retain a legal route to the next attacker.
4. **Disrupt precisely:** Enhanced Hammer handles visible special-energy defenses; Xerosic trims an opponent's large hand; Neutralization Zone is prioritized against visible ex pressure.
5. **Stay robust:** the entrypoint has a legal minimum-choice fallback. The optional search code from the public parent is omitted entirely.

<!-- notebook cell 4 -->

## Released-engine validation (diagnostic, not Elo)

Each row alternated player order and completed all games without an agent exception in the released simulator. The Grimmsnarl proxy uses a public high-score replay deck and a local legality-aware proxy policy; the other rows name their public policy source. These are matchup tests, not an estimate of Kaggle's public score.

| V8 candidate matchup | Completed games | Candidate wins |
|---|---:|---:|
| Current observed deck + public rule-based Alakazam policy | 100 | 49.0% |
| Observed Grimmsnarl / Froslass proxy | 100 | 93.0% |
| [Dashimaki public Crustle policy](https://www.kaggle.com/code/dashimaki360/beating-the-day-1-1-crustle-bot) | 100 | 90.0% |
| [Lucifer19 public Archaludon policy](https://www.kaggle.com/code/lucifer19/battlecore-compact-agent) | 100 | 78.0% |
| [Borealis public Mega Lucario policy](https://www.kaggle.com/code/borealis27/elo-1050-rule-based-agent-matchup-tests) | 100 | 84.0% |
| Great Tusk v6 control exact parent | 200 | 29.5% |

The final row is retained intentionally as a known weakness. It is a lower-rated, infrequent family in the audited V6 sample, and it is not hidden or rebranded as a strength.

<!-- notebook cell 6 -->

## 1. Exact 60-card observed-field deck

<!-- notebook cell 8 -->

## 2. Attributed standalone deterministic policy

<!-- notebook cell 10 -->

## 3. Build a clean competition archive

<!-- notebook cell 12 -->

## 4. Execute the generated archive with the official engine

<!-- notebook cell 14 -->

## Submission handoff

This completed notebook exposes `/kaggle/working/submission.tar.gz`. Submit that output through the competition's code-submission flow. The agent begins at the competition's initial rating; its **public score must be read from Kaggle's simulation leaderboard after completed matches**, not inferred from this notebook's local smoke game.

### Reproducibility checklist

- [x] 60-card `deck.csv`
- [x] top-level `main.py` exporting `agent(obs_dict, configuration=None)`
- [x] released `cg` SDK included in the archive
- [x] archive membership and hashes printed
- [x] official-engine self-game executed in the Kaggle runtime
- [x] no external model, internet, or secret required
- [x] deterministic search-free entrypoint audited locally
