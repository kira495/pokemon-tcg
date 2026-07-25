# Prvsiyan  Ptcg Ai Battle Search Audited Alakazam V10

> Extracted from `prvsiyan__ptcg-ai-battle-search-audited-alakazam-v10.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

<div style="padding: 24px 28px; border-radius: 16px; background: linear-gradient(120deg, #220c3c, #174f70); color: #fff;">
  <div style="font-size: 13px; letter-spacing: .14em; opacity: .82;">POKÉMON TCG AI BATTLE · PUBLIC, REPRODUCIBLE ENTRY</div>
  <h1 style="margin: 8px 0 7px; color: #fff;">Search-Audited Alakazam v10</h1>
  <div style="font-size: 17px; opacity: .94;">A four-Alakazam evolution policy with bounded forward search, deterministic option scoring, and a crash-safe legal fallback.</div>
</div>

This notebook builds the competition-ready `submission.tar.gz` inside Kaggle, using only the official competition input. No internet, model weights, private data, or hidden-card prediction is used.

**Score discipline.** Local matches are diagnostics, not a leaderboard score. The public score is established only after Kaggle completes official competition episodes for the archive generated here.

<!-- notebook cell 2 -->

## Why this pivot

The preceding public Great Tusk control archive was audited across 50 recent official episodes. Its observed win rates were only 36.8% against Alakazam (7/19), 44.4% against Archaludon (4/9), 25.0% against Grimmsnarl (1/4), and 0/5 against Crustle. That is sufficient evidence to replace—not cosmetically retune—the deck family.

Public replays showed the current Alakazam family repeatedly using four Abra, four Kadabra, four Alakazam, four Rare Candy, and a draw / disruption shell. The list below was transcribed from public episode 87347575. The policy is adapted from [Tientrum's public search-augmented Alakazam notebook](https://www.kaggle.com/code/tientrum/search-augmented-heuristic-agent-alakazam), including its bounded forward-search selector.

| Public source | What is reused | Guardrail in this release |
|---|---|---|
| [Search-augmented Alakazam](https://www.kaggle.com/code/tientrum/search-augmented-heuristic-agent-alakazam) | Tuned deterministic option scoring, Alakazam hand-size damage calculation, evolution and draw sequencing. | Search only considers legal MAIN actions, caps each decision at 0.8 seconds, and returns the deterministic legal fallback after any search fault. |
| [Rule-based Alakazam, former best-5th](https://www.kaggle.com/code/ryotasueyoshi/rule-based-not-psychic-alakazam-best-5th) | Publicly documented Alakazam evolution / draw plan. | Used as a policy benchmark with the observed current deck, not described as the current ladder. |
| [Meta Snapshot, 18 July](https://www.kaggle.com/code/pilkwang/pok-mon-tcg-ai-battle-meta-snapshot-18-july) | Evidence that Alakazam became a major public-field family while old Crustle-only reasoning decayed. | Candidate is evaluated against several matchup families rather than relying on a historical notebook score. |

Historical notebook scores belong to their authors and time periods; none is a promise for this archive.

<!-- notebook cell 3 -->

## Policy: deterministic scoring plus bounded search

Every decision starts from only actions exposed by the official engine. At a MAIN decision with a viable search input, the agent evaluates a small set of top heuristic actions with up to three hidden-card determinizations, then selects the best bounded rollout. All other contexts use the deterministic ordering directly.

1. **Build the attacker:** establish Abra and Dunsparce lines, evolve through Kadabra / Rare Candy, then attach Psychic energy to Alakazam.
2. **Convert hand to damage:** `Powerful Hand` deals 20 damage per hand card, so the policy tracks immediate and attainable hand size before choosing a target.
3. **Preserve the draw engine:** Dudunsparce, Hilda, Dawn, Poké Pad, Night Stretcher, and recovery are used only when they retain a legal route to the next attacker.
4. **Disrupt precisely:** Enhanced Hammer handles visible special-energy defenses and visible Team Rocket's Energy attachments; Xerosic trims an opponent's large hand; Neutralization Zone is prioritized against visible ex pressure.
5. **Stay robust:** the entrypoint has a legal minimum-choice fallback. Search exceptions, malformed states, or exhausted budget return that fallback rather than an invalid action.

<!-- notebook cell 4 -->

## Released-engine validation (diagnostic, not Elo)

Each row alternated player order and completed all games without an agent exception in the released simulator. The Grimmsnarl proxy uses a public high-score replay deck and a local legality-aware proxy policy; the other rows name their public policy source. These are directional matchup tests, not an estimate of Kaggle's public score.

| Diagnostic matchup | Completed games | Candidate wins |
|---|---:|---:|
| Current observed deck + public rule-based Alakazam policy | 16 | 68.8% |
| Observed Grimmsnarl / Froslass proxy | 12 | 91.7% |
| [Dashimaki public Crustle policy](https://www.kaggle.com/code/dashimaki360/beating-the-day-1-1-crustle-bot) | 16 | 93.8% |
| [Lucifer19 public Archaludon policy](https://www.kaggle.com/code/lucifer19/battlecore-compact-agent) | 16 | 87.5% |
| Great Tusk v6 control exact parent | 24 | 62.5% |
            | Current public Rocket-Spidops deck + public Team Rocket proxy (V9 / V10) | 24 each | 20.8% / 37.5% |

The V10 Team Rocket probe uses the current public replay deck and a public Team Rocket policy adapted only to recognize the visibly present Spidops line; it is a directional proxy, not a leaderboard claim. The V10 rule made zero different choices across 133 replay selections from a public Dragapult-versus-Grimmsnarl game with no Team Rocket's Energy attached. These suites are deliberately smaller than the V8 diagnostic suite because each MAIN decision includes bounded rollouts. The especially large improvement against the exact Great Tusk parent is retained as a promising but provisional result; official episodes remain the deciding evidence.

<!-- notebook cell 6 -->

## 1. Exact 60-card observed-field deck

<!-- notebook cell 8 -->

## 2. Attributed standalone search-enabled policy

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
- [x] bounded forward search with deterministic legal fallback audited locally
