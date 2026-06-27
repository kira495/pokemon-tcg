"""Kaggle CABT entry point for the reusable v1 heuristic policy.

Kaggle executes this file as raw Python, so `__file__` may not exist. Keep all
paths explicit and keep the deck embedded for the initial deck-selection call.
"""

from __future__ import annotations

from pathlib import Path

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.policy import choose_action


DECK = [
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2,
    788, 788, 788, 788,
    789, 789, 789,
    790, 790, 790,
    928, 928,
    791, 791,
    795, 795,
    407, 407,
    99, 99,
    1079, 1079, 1079, 1079,
    1086, 1086, 1086, 1086,
    1088,
    1119, 1119,
    1121, 1121, 1121, 1121,
    1123, 1123,
    1145, 1145,
    1182, 1182, 1182,
    1198, 1198, 1198,
    1232,
]


def _card_csv_path() -> Path:
    # Kaggle places submission files here. The local fallback keeps raw-exec
    # tests convenient when running from the submission directory.
    kaggle_path = Path("/kaggle_simulations/agent/EN_Card_Data.csv")
    if kaggle_path.exists():
        return kaggle_path
    return Path("EN_Card_Data.csv")


CARDS = load_card_db(_card_csv_path())


def agent(obs_dict: dict) -> list[int]:
    return choose_action(obs_dict, DECK, CARDS)
