# Pokémon TCG AI Battle — Beginner Diary (Day 4)

> Extracted from `kokinnwakashuu__ptcg-diary-day4.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle — Beginner Diary (Day 4)

**Previous:** [Day 1](https://www.kaggle.com/code/kokinnwakashuu/ptcg-diary-day1) · [Day 2](https://www.kaggle.com/code/kokinnwakashuu/ptcg-diary-day2) · [Day 3](https://www.kaggle.com/code/kokinnwakashuu/ptcg-diary-day3)

Day 3 IL rerank held at ~910 LB. Next step is not more IL — it is **hardening** the rule bot.

Day 4 adds an **anti-stall guard** (force END after 45 main-phase actions) and runs **matchup checks** vs Day 2 and random. Forward search stays off until we wire the belief-state `search_begin` API correctly.

<!-- notebook cell 2 -->

## Setup

<!-- notebook cell 4 -->

## Day 4 agent

<!-- notebook cell 8 -->

## Matchup validation

<!-- notebook cell 10 -->

## Package submission

<!-- notebook cell 12 -->

## Day 4 done

- Anti-stall END guard on top of Day 2 Crustle-aware heuristic
- Matchup checks vs random and Day 2
- Forward search deferred (needs belief-state arguments in current SDK)

**Day 5:** wire `search_begin` with deck/prize beliefs, or try a second deck archetype.

**References:** [Day 3](https://www.kaggle.com/code/kokinnwakashuu/ptcg-diary-day3) · [Competition rules](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/rules)
