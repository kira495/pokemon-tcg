"""Frozen primary-opponent-set artifact (ADR-0013 §6).

The primary opponent×seat stratum set is resolved once (end of Step 2) and
frozen as an immutable JSON artifact whose ``content_hash`` is referenced by
G2, holdout sizing, exposure, power, calibration, and the candidate bundle.
Changing the set means writing a NEW versioned artifact and invalidating
every downstream schedule/calibration artifact — never editing in place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from research.records.frozen_config import compute_content_hash, load_frozen_config


ROOT = Path(__file__).resolve().parents[2]
PRIMARY_OPPONENT_SET_V1 = (
    ROOT / "research" / "configs" / "promotion" / "primary_opponent_set_v1.json"
)


def load_primary_opponent_set(path: str | Path = PRIMARY_OPPONENT_SET_V1) -> dict[str, Any]:
    """Load and hash-verify the frozen set; tampering is a hard failure."""
    return load_frozen_config(path)


def primary_stratum_keys(payload: dict[str, Any]) -> list[str]:
    keys = []
    for entry in payload["primary_strata"]:
        for seat in entry["seats"]:
            keys.append(f"{entry['opponent_id']}/seat{seat}")
    return sorted(keys)


__all__ = [
    "PRIMARY_OPPONENT_SET_V1",
    "compute_content_hash",
    "load_primary_opponent_set",
    "primary_stratum_keys",
]
