"""Parquet-ready metadata views that can later be encoded into learning contracts."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

LEARNING_VIEWS_VERSION = "replay-learning-views.v1"


def _jsonable_semantic(value: Any) -> Any:
    """Normalize parquet-restored semantic option ids for stable JSON."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, np.ndarray):
        return [_jsonable_semantic(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_jsonable_semantic(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable_semantic(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def _semantic_selection_json(value: Any) -> str:
    return json.dumps(_jsonable_semantic(value), sort_keys=True)


def build_learning_views(decisions: pd.DataFrame, episodes: pd.DataFrame, trajectory_labels: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Return BC/value/transition rows with join keys, weights and semantics only."""
    base = decisions.merge(episodes[["episode_id", "winner_seat"]], on="episode_id", how="left")
    base["group_id"] = base["episode_id"].astype(str)
    base["example_weight"] = 1.0
    base["semantic_selection_json"] = base["chosen_semantic_option_ids"].map(
        _semantic_selection_json
    )
    bc = base[["decision_id", "episode_id", "seat", "group_id", "example_weight", "select_type", "select_context", "semantic_selection_json", "exact_state_fp", "coarse_state_fp", "forced_decision"]].copy()
    value = base[["decision_id", "episode_id", "seat", "group_id", "example_weight", "exact_state_fp", "coarse_state_fp", "winner_seat"]].copy()
    value["terminal_outcome"] = value.apply(lambda row: None if pd.isna(row.winner_seat) else 1.0 if row.winner_seat == row.seat else -1.0, axis=1)
    if trajectory_labels is not None and not trajectory_labels.empty:
        value = value.merge(trajectory_labels[["decision_id", "turns_to_terminal", "prize_lead"]], on="decision_id", how="left")
    transitions = base[["decision_id", "episode_id", "seat", "group_id", "exact_state_fp", "coarse_state_fp"]].copy()
    transitions["next_decision_id"] = transitions.groupby(["episode_id", "seat"])["decision_id"].shift(-1)
    return {"bc": bc, "value": value, "transition": transitions}


def write_learning_views(views: dict[str, pd.DataFrame], *, root) -> list:
    """Write versioned metadata views as normal date-partitioned lake tables."""
    from pokemon_tcg_ai.replays.lake_paths import shard_path
    from pokemon_tcg_ai.replays.lake_write import atomic_write_parquet

    paths = []
    for name, frame in views.items():
        if frame.empty:
            continue
        date = "derived"
        path = shard_path(
            root, f"learning_{name}_view", date=date,
            source_sha256="learning-views-" + LEARNING_VIEWS_VERSION,
        )
        atomic_write_parquet(frame, path)
        paths.append(path)
    return paths


__all__ = ["LEARNING_VIEWS_VERSION", "build_learning_views", "write_learning_views"]
