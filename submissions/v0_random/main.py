"""Kaggle CABT submission entry point.

This v0 agent is intentionally simple: choose random legal options only.
The simulator provides legal choices in obs_dict["select"]["option"], and
expects us to return indices into that list.
"""

from __future__ import annotations

import random
from typing import Any


DECK = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    25, 25, 25, 25,
    27, 27, 27, 27,
    28, 28, 28, 28,
    45, 45, 45, 45,
    67, 67, 67, 67,
    68, 68, 68, 68,
    71, 71, 71, 71,
    73, 73, 73, 73,
    89, 89, 89, 89,
    127, 127, 127, 127,
]


def agent(obs_dict: dict[str, Any]) -> list[int]:
    """Return a legal random selection for the current CABT observation."""
    select = obs_dict.get("select") or {}

    if not select:
        return DECK

    options = select.get("option") or []
    max_count = int(select.get("maxCount") or 0)

    if not options or max_count <= 0:
        return []

    count = min(max_count, len(options))
    return random.sample(range(len(options)), count)
