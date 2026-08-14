"""Stream daily episode zips into Parquet extracts.

Two tables, partitioned by ``date=YYYY-MM-DD`` under
``data/replays/parquet/``:

- ``episodes``: one row per episode (metadata, decks, archetypes, scores).
- ``decisions``: one row per recorded decision (the t -> t+1 alignment).

Ingestion is incremental and deduplicating: a date partition that already
contains an episode id is never rewritten (``extraction_version`` bumps
force a reingest by changing the partition filename).  The heavy episode
JSON is read straight from the zip and never persisted uncompressed —
per ``docs/insights/kaggle_discussion.md`` the raw documents are mostly
visualization payload.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pokemon_tcg_ai.models import CardDefinition

from .archetypes import classify_archetype
from .decisions import episode_summary, iter_recorded_decisions
from .store import PARQUET_ROOT, iter_zip_episodes, sha256_bytes

EXTRACTION_VERSION = "replay-extract.v1"


def _episode_row(
    date: str,
    summary: Mapping[str, Any],
    cards: Mapping[int, CardDefinition] | None,
) -> dict[str, Any]:
    agents = summary["agents"]
    rewards = summary["rewards"]
    row = {
        "episode_id": summary["episode_id"],
        "date": date,
        "extraction_version": EXTRACTION_VERSION,
        "step_count": summary["step_count"],
        "reward_0": rewards[0] if len(rewards) > 0 else None,
        "reward_1": rewards[1] if len(rewards) > 1 else None,
        "winner_seat": summary["winner_seat"],
        "first_player_seat": summary["first_player_seat"],
        "deck_0": summary["deck_0"],
        "deck_1": summary["deck_1"],
        "decision_count_0": summary["decision_count_0"],
        "decision_count_1": summary["decision_count_1"],
        "decisions_in_range": summary["decisions_in_range"],
        "decisions_total": summary["decisions_total"],
    }
    for seat in (0, 1):
        agent = agents[seat] if len(agents) > seat else {}
        row[f"team_name_{seat}"] = agent.get("team_name")
        row[f"submission_id_{seat}"] = agent.get("submission_id")
        row[f"team_id_{seat}"] = agent.get("team_id")
        row[f"updated_score_{seat}"] = agent.get("updated_score")
        if cards is not None:
            row[f"archetype_{seat}"] = classify_archetype(
                summary[f"deck_{seat}"], cards
            )
    return row


def _decision_rows(
    date: str,
    episode_id: str,
    episode: Mapping[str, Any],
    winner_seat: int | None,
) -> list[dict[str, Any]]:
    rows = []
    for decision in iter_recorded_decisions(episode):
        rows.append(
            {
                "episode_id": episode_id,
                "date": date,
                "step_index": decision.step_index,
                "seat": decision.seat,
                "turn": decision.turn,
                "select_type": decision.select_type,
                "select_context": decision.select_context,
                "option_count": decision.option_count,
                "chosen_index": decision.chosen_indices[0],
                "chosen_count": len(decision.chosen_indices),
                "chosen_in_range": decision.chosen_in_range,
                "seat_is_winner": (
                    None
                    if winner_seat is None
                    else decision.seat == winner_seat
                ),
            }
        )
    return rows


def _partition_path(root: Path, table: str, date: str) -> Path:
    return (
        root
        / table
        / f"date={date}"
        / f"{table}-{EXTRACTION_VERSION}.parquet"
    )


def existing_episode_ids(root: Path, date: str) -> set[str]:
    import pandas as pd

    path = _partition_path(root, "episodes", date)
    if not path.exists():
        return set()
    return set(
        pd.read_parquet(path, columns=["episode_id"])["episode_id"]
    )


def ingest_zip(
    zip_path: Path,
    *,
    date: str,
    cards: Mapping[int, CardDefinition] | None,
    parquet_root: Path = PARQUET_ROOT,
    limit: int | None = None,
) -> dict[str, Any]:
    """Ingest one daily zip; returns counts and the partition paths."""

    import pandas as pd

    already = existing_episode_ids(parquet_root, date)
    episode_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    skipped = 0
    corrupt = 0
    for episode_id, document, payload in iter_zip_episodes(zip_path):
        if episode_id in already:
            skipped += 1
            continue
        if limit is not None and len(episode_rows) >= limit:
            break
        if document is None:
            corrupt += 1
            continue
        try:
            summary = episode_summary(episode_id, document)
        except Exception:
            corrupt += 1
            continue
        episode_rows.append(
            {
                **_episode_row(date, summary, cards),
                "source_zip": zip_path.name,
                "source_sha256": sha256_bytes(payload),
            }
        )
        decision_rows.extend(
            _decision_rows(
                date, episode_id, document, summary["winner_seat"]
            )
        )

    written: dict[str, str] = {}
    if episode_rows:
        for table, rows in (
            ("episodes", episode_rows),
            ("decisions", decision_rows),
        ):
            path = _partition_path(parquet_root, table, date)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(rows)
            if path.exists():
                frame = pd.concat(
                    [pd.read_parquet(path), frame], ignore_index=True
                )
            frame.to_parquet(path, index=False)
            written[table] = str(path)
    return {
        "date": date,
        "ingested_episodes": len(episode_rows),
        "ingested_decisions": len(decision_rows),
        "skipped_existing": skipped,
        "corrupt_episodes": corrupt,
        "paths": written,
    }


def load_table(
    table: str,
    *,
    parquet_root: Path = PARQUET_ROOT,
    dates: list[str] | None = None,
) -> Any:
    """Load one table across partitions as a pandas DataFrame."""

    import pandas as pd

    root = parquet_root / table
    if not root.exists():
        raise FileNotFoundError(f"no ingested partitions under {root}")
    frames = []
    for partition in sorted(root.glob("date=*")):
        date = partition.name.split("=", 1)[1]
        if dates is not None and date not in dates:
            continue
        for path in sorted(partition.glob("*.parquet")):
            frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError(
            f"no partitions matched under {root} for dates={dates}"
        )
    return pd.concat(frames, ignore_index=True)


__all__ = [
    "EXTRACTION_VERSION",
    "existing_episode_ids",
    "ingest_zip",
    "load_table",
]
