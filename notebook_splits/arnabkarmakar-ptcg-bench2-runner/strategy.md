# Arnabkarmakar  Ptcg Bench2 Runner

> Extracted from `arnabkarmakar__ptcg-bench2-runner.py`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

ptcg-bench2: benchmark two adapted public agents vs the dragapult_mcts anchor.

Questions:
  1. Does archaludon (adapted from masamikobayashi's public notebook) beat the anchor?
  2. Does lucario1084 (makthanithin's 1084.5 baseline) beat the anchor?
  3. How do both do against each other and vs the meta field
     (alakazam / lucario / crustle / w_wall decks piloted by the generic
     turn-lookahead agent, W_DEFAULT, 0.15s budget)?

Seat-balanced: each cell plays n=32 games, 16 per seat (alternating),
battle_finish() between games. Results written to
/kaggle/working/bench_results.json.
