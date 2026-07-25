# Prvsiyan  Ptcg Ai Battle Control V11 Meta Portfolio

> Extracted from `prvsiyan__ptcg-ai-battle-control-v11-meta-portfolio.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->


<div style="padding: 24px 28px; border-radius: 16px; background: linear-gradient(120deg, #18351d, #8a4b16); color: #fff;">
  <div style="font-size: 13px; letter-spacing: .14em; opacity: .82;">POKÉMON TCG AI BATTLE · PUBLIC, REPRODUCIBLE ENTRY</div>
  <h1 style="margin: 8px 0 7px; color: #fff;">Great Tusk / Crustle Control v11</h1>
  <div style="font-size: 17px; opacity: .94;">A visible-state control policy that chooses between library pressure, a non-ex Crustle wall, and a direct Great Tusk prize race.</div>
</div>

This notebook creates the competition-ready `submission.tar.gz` inside Kaggle using only the official competition input. It does not use internet access, model weights, private data, or hidden-card inference.

**Score discipline.** The local suite below is diagnostic evidence, not a leaderboard score. The public score is established only after Kaggle completes official competition episodes for the archive built here.

<!-- notebook cell 2 -->


## Why this control portfolio

The source policy is based on [Souta Sakurai's public 1208-Elo Great Tusk / Crustle notebook](https://www.kaggle.com/code/soutasakurai/max-elo-1208-libraryout-w-crustle-great-tusk). This release retains its 60-card list and deterministic legal-action policy, then makes one auditable visible-state refinement: once an opponent has actually revealed a Crustle (board or discard), it treats that matchup as a direct Great Tusk prize race rather than passively pursuing library-out.

The rule uses only cards in the official observation. It never predicts a facedown card, an opponent's hand, or a future draw.

| Public evidence | Result for this release | Interpretation |
|---|---:|---|
| Current public replay Spidops deck + adapted public Team Rocket policy | 13/16 | Strong directional result; the deck's disruption and non-ex wall matter. |
| [Public Lucario v8 policy](https://www.kaggle.com/code/maulikgajera/the-pok-mon-ptcg-ai-battle-agent) | 13/16 | Directional result against a current publicly run policy. |
| [Public Dragapult tempo policy](https://www.kaggle.com/code/zoli800/top-dragapult-ex-tempo-control-agent) | 16/16 | Small, directional suite—not an Elo forecast. |
| Alakazam V10 Rocket-Hammer policy | 11/16 | Establishes a useful complementary matchup profile. |
| Exact classic-Crustle replay deck + public Crustle proxy | 5/32 | Known weakness; a separate Alakazam entry covers this archetype. |

All public notebook scores and historical Elo labels belong to their authors and time periods. They are not promises for this archive.

<!-- notebook cell 3 -->


## Policy: three public-information routes

Every choice is selected only from the legal options supplied by the official engine.

1. **Library pressure:** accelerate Great Tusk's deck-out route when the visible race permits it.
2. **Non-ex wall:** evolve Dwebble into Crustle and use Neutralization Zone where visible ex pressure makes that route valuable.
3. **Prize-race correction:** when Crustle is visibly established on the opponent's field or discard, prefer the direct Great Tusk damage plan instead of waiting for a one-card mill clock.
4. **Specific counterplay:** use public board signatures for Alakazam, Dragapult, Lucario, and Rocket-Spidops priorities; absent signatures leave the generic policy unchanged.
5. **Robustness:** the entrypoint orders legal choices and has a legal fallback rather than returning an invalid move.

<!-- notebook cell 4 -->


## Released-engine validation (diagnostic, not Elo)

The small local panels alternate player order and completed without agent exceptions using the released SDK. The Rocket and classic-Crustle panels combine exact public replay decks with public policies used as directional proxies. They are intentionally reported as testing evidence rather than a simulated Kaggle rating.

The contrasting Crustle result is included because it informs a portfolio decision: the control policy is a strong lead in the current Rocket / Dragapult / Lucario panel, while the existing public Alakazam policy is retained as the counter for the classic-Crustle family.

<!-- notebook cell 6 -->

## 1. Exact 60-card control deck

<!-- notebook cell 8 -->

## 2. Attributed standalone control policy

<!-- notebook cell 10 -->

## 3. Build a clean competition archive

<!-- notebook cell 12 -->

## 4. Execute the generated archive with the official engine

<!-- notebook cell 14 -->


## Submission handoff

This completed notebook exposes `/kaggle/working/submission.tar.gz`. Submit that output through Kaggle's **Submit to competition** flow. The agent begins at the competition's initial rating; its public score must be read from Kaggle after completed episodes, never inferred from this smoke test.

### Reproducibility checklist

- [x] 60-card `deck.csv`
- [x] top-level `main.py` exporting the agent
- [x] released `cg` SDK included in the archive
- [x] archive membership and hashes printed
- [x] official-engine self-game executed in the Kaggle runtime
- [x] no external model, internet, or secret required
- [x] matchup rule only reads visible, official observation state
