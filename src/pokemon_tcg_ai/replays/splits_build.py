"""Freeze practical replay-lake holdouts without injecting provenance as features."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import pandas as pd

SPLITS_BUILD_VERSION = "replay-lake-splits.v1"


def _partition(token: str, *, validation_fraction: float, test_fraction: float) -> str:
    bucket = int(sha256(token.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if bucket < test_fraction else "validation" if bucket < test_fraction + validation_fraction else "train"


def build_split_manifest(seats: pd.DataFrame, episodes: pd.DataFrame, state_fingerprints: pd.DataFrame | None = None, *, validation_fraction: float = 0.1, test_fraction: float = 0.1) -> dict[str, Any]:
    """Create deterministic temporal and provenance holdout assignments."""
    if "date" not in episodes.columns:
        raise KeyError("episodes frame is missing required column 'date'")
    # Seats shards also carry hive ``date``; drop it so the merge keeps a
    # single ``date`` column instead of pandas ``date_x`` / ``date_y``.
    seat_frame = seats.drop(columns=["date"], errors="ignore")
    frame = seat_frame.merge(episodes[["episode_id", "date"]], on="episode_id", how="left")
    if "date" not in frame.columns:
        raise KeyError("seat/episode merge did not produce a 'date' column")
    if state_fingerprints is not None and not state_fingerprints.empty:
        state_groups = (
            state_fingerprints.dropna(subset=["coarse_state_fp"])
            .groupby(["episode_id", "seat"])["coarse_state_fp"]
            .agg(lambda values: sorted(set(map(str, values)))[0])
            .rename("coarse_state_fp")
            .reset_index()
        )
        frame = frame.merge(state_groups, on=["episode_id", "seat"], how="left")
    frame["date_week"] = pd.to_datetime(frame["date"]).dt.to_period("W").astype(str)
    frame["policy_instance"] = frame.apply(lambda row: f"submission:{row['submission_id']}" if pd.notna(row.get("submission_id")) else f"proxy:{row.get('team_name')}|{row.get('exact_deck_fingerprint')}|{row['date_week']}", axis=1)
    axes = {"temporal": "date_week", "policy_instance": "policy_instance", "exact_deck": "exact_deck_fingerprint", "deck_family": "archetype", "near_duplicate_state": "coarse_state_fp"}
    assignments = {}
    for name, column in axes.items():
        if column not in frame:
            continue
        assignments[name] = [{"episode_id": row.episode_id, "seat": int(row.seat), "token": str(getattr(row, column)), "partition": _partition(f"{name}:{getattr(row, column)}", validation_fraction=validation_fraction, test_fraction=test_fraction)} for row in frame[["episode_id", "seat", column]].dropna().itertuples(index=False)]
    return {"manifest_version": SPLITS_BUILD_VERSION, "validation_fraction": validation_fraction, "test_fraction": test_fraction, "assignments": assignments, "note": "Assignments are deterministic frozen provenance holdouts; exact deck/family axes can be upgraded to learning.splits contracts once authoritative DeckProfile provenance is available."}


def write_split_manifest(manifest: dict[str, Any], path: Path) -> Path:
    """Freeze a sorted, reviewable JSON manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


__all__ = ["SPLITS_BUILD_VERSION", "build_split_manifest", "write_split_manifest"]
