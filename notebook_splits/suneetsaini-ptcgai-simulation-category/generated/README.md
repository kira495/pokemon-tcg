"""Pokemon TCG AI Battle Challenge - Simulation submission (v2 optimized).

Files:
  main.py   - agent entry point. Exposes agent(obs) -> list[int].
  deck.csv  - 60 card IDs (one per row, header card_id).
  README.md - this file.

Strategy:
  - Deck: Mega Lucario ex aggro (2-4-4 line, 33 Water energy, supporting trainers).
  - Agent: multi-factor option scorer with game-state context.
    Prefers KO attacks > energy attach (when unpowered) > draw (when hand small)
    > evolve (Lucario line) > bench > switch (when active weak) > end_turn.
  - Never crashes; always returns a valid action.
"""