# Arnabkarmakar  Ptcg Bench Runner

> Extracted from `arnabkarmakar__ptcg-bench-runner.py`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

ptcg-bench: rigorous self-play benchmark.

Questions:
  1. Is alakazam_pilot v2 stronger than the dragapult_mcts anchor (head-to-head)?
  2. How do both (and water_evo) do against the meta field
     (alakazam / lucario / crustle / w_wall decks piloted by the generic
     turn-lookahead agent, W_DEFAULT, 0.15s budget)?

Seat-balanced: each cell plays n=32 games, 16 per seat (alternating).
Results printed as a win-rate table and written to
/kaggle/working/bench_results.json.
