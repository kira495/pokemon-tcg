"""Kaggle replay acquisition, ingestion, and ladder analysis.

Logic in this package is adapted — never executed — from competitor
notebooks in ``notebook_splits/`` (primarily ``llccqq624-ptcg-replay-data-
miner``, ``myso1987-...-leaderboard-deck-meta-by-score-band``, and
``inui0702-de-blind-your-agent-ground-truth-w-l-from-replays``), with each
adaptation credited at the definition site.

Raw episode data stays under the gitignored ``data/`` tree.  The bulk
acquisition path is the official daily datasets
(``kaggle/pokemon-tcg-ai-battle-episodes-YYYY-MM-DD``); ingestion streams
episodes straight out of those zips into Parquet extracts without ever
materializing the ~21 GB/day uncompressed JSON on disk.
"""

from .decisions import (
    RecordedDecision,
    episode_summary,
    extract_decklists,
    first_player_seat,
    iter_recorded_decisions,
    winner_seat_from_rewards,
)

__all__ = [
    "RecordedDecision",
    "episode_summary",
    "extract_decklists",
    "first_player_seat",
    "iter_recorded_decisions",
    "winner_seat_from_rewards",
]
