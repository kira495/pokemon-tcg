"""Materialize realized trajectory labels from semantic replay decisions."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from pokemon_tcg_ai.learning.contracts import canonical_fingerprint
from pokemon_tcg_ai.replays.lake_paths import LAKE_ROOT, TRAJECTORY_LABEL_VERSION, shard_path
from pokemon_tcg_ai.replays.lake_read import list_dates, list_shards, load_table
from pokemon_tcg_ai.replays.lake_write import atomic_write_parquet
from pokemon_tcg_ai.replays.trajectory_labels import label_seat_trajectory

_DECISION_COLUMNS = [
    "decision_id",
    "episode_id",
    "date",
    "seat",
    "decision_seq",
    "turn",
    "select_type",
    "select_context",
    "chosen_indices",
    "chosen_semantic_option_ids",
    "forced_decision",
    "exact_state_fp",
    "coarse_state_fp",
]


def _build_trajectory_labels_for_date(
    root: Path, date: str, *, skip_existing: bool = False
) -> tuple[Path | None, int, bool]:
    """Build one independent date partition, suitable for a worker process.

    Returns ``(path, row_count, skipped)``.
    """
    existing = list_shards("trajectory_labels", root=root, dates=[date])
    if skip_existing and existing:
        path = existing[0]
        rows = len(pd.read_parquet(path, columns=["decision_id"]))
        return path, rows, True

    episodes = load_table("episodes", root=root, dates=[date])
    decisions = load_table(
        "decisions", root=root, dates=[date], columns=_DECISION_COLUMNS
    )
    if episodes.empty or decisions.empty:
        return None, 0, False
    rows: list[dict] = []
    for _, episode in episodes.iterrows():
        episode_id = episode["episode_id"]
        for seat in (0, 1):
            own = decisions[
                (decisions["episode_id"] == episode_id) & (decisions["seat"] == seat)
            ]
            rows.extend(
                label_seat_trajectory(
                    own.to_dict("records"),
                    terminal_reward=episode.get(f"reward_{seat}"),
                    winner_seat=episode.get("winner_seat"),
                    seat=seat,
                )
            )
    if not rows:
        return None, 0, False
    frame = pd.DataFrame(rows)
    stable = (
        frame.merge(episodes[["episode_id", "date"]], on="episode_id", how="left")
        .sort_values(["episode_id", "seat", "decision_seq"])
    )
    digest = canonical_fingerprint(
        {
            "version": TRAJECTORY_LABEL_VERSION,
            "date": str(date),
            "decision_ids": stable["decision_id"].tolist(),
        }
    )
    path = shard_path(root, "trajectory_labels", date=str(date), source_sha256=digest)
    atomic_write_parquet(stable, path)
    return path, len(stable), False


def _build_trajectory_labels_for_date_job(
    args: tuple[str, str, bool],
) -> tuple[str, Path | None, int, bool]:
    root_s, date, skip_existing = args
    path, rows, skipped = _build_trajectory_labels_for_date(
        Path(root_s), date, skip_existing=skip_existing
    )
    return date, path, rows, skipped


def build_trajectory_labels(
    *,
    root: Path = LAKE_ROOT,
    dates: list[str] | None = None,
    workers: int = 1,
    skip_existing: bool = False,
) -> list[Path]:
    """Label each episode/seat trajectory and write deterministic date shards."""
    target_dates = dates or list_dates("episodes", root=root)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    paths: list[Path] = []
    jobs = [(str(root), date, skip_existing) for date in target_dates]
    if workers == 1:
        results = (_build_trajectory_labels_for_date_job(job) for job in jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_build_trajectory_labels_for_date_job, jobs))
    for date, path, rows, skipped in results:
        if path is None:
            continue
        paths.append(path)
        suffix = " skipped" if skipped else ""
        print(f"trajectory_labels {date}: rows={rows}{suffix}", flush=True)
    return paths


__all__ = ["build_trajectory_labels"]
