# Pokémon TCG AI Battle — Beginner Diary (Day 2)

> Extracted from `kokinnwakashuu__ptcg-diary-day2.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle — Beginner Diary (Day 2)

**Previous:** [Day 1 — engine + basic Lucario rule bot](https://www.kaggle.com/code/kokinnwakashuu/ptcg-diary-day1)

Day 1 beat random often, but the public meta includes a **Crustle wall** (card 345): its ability blocks all damage from opponent Pokémon ex. Mega Lucario ex swings for zero into it.

Day 2 adds **Crustle-aware attack routing** — pivot to Hariyama / non-ex lines when the wall is up. Forward search stays off for a stable submission budget.

<!-- notebook cell 2 -->

## Setup

<!-- notebook cell 4 -->

## Day 2 agent

Scoring logic follows the public Lucario heuristic family; Crustle routing is the main change vs Day 1. Inspired by [romanrozen v10](https://www.kaggle.com/code/romanrozen/strong-start-baseline-agent-v10-lb-950) — reimplemented in my own notebook, not copied verbatim.

<!-- notebook cell 7 -->

## Validation

<!-- notebook cell 10 -->

## Package submission

<!-- notebook cell 12 -->

## Day 2 done

- Crustle-aware Lucario heuristic
- Beats Day 1 in local head-to-head
- `submission.tar.gz` ready for the leaderboard

**Day 3:** imitation learning from strong public agents.

**References:** [Day 1](https://www.kaggle.com/code/kokinnwakashuu/ptcg-diary-day1) · [Competition rules](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/rules) · [romanrozen v10](https://www.kaggle.com/code/romanrozen/strong-start-baseline-agent-v10-lb-950)
