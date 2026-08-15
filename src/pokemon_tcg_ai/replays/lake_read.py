"""Safe, dependency-light readers for partitioned replay-lake Parquet tables."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from pokemon_tcg_ai.replays.lake_paths import LAKE_ROOT, table_dir


def list_shards(
    table: str, *, root: Path = LAKE_ROOT, dates: Iterable[str] | None = None
) -> list[Path]:
    """Return sorted Parquet shards, optionally restricted to date partitions."""
    base = table_dir(root, table)
    if not base.exists():
        return []
    allowed = None if dates is None else {str(date) for date in dates}
    shards = [
        path
        for path in base.glob("date=*/*.parquet")
        if allowed is None or path.parent.name.removeprefix("date=") in allowed
    ]
    return sorted(shards)


def list_dates(table: str, *, root: Path = LAKE_ROOT) -> list[str]:
    """Return sorted YYYY-MM-DD partition names present for ``table``."""
    return sorted(
        {
            path.parent.name.removeprefix("date=")
            for path in list_shards(table, root=root)
        }
    )


def concatenate_partitions(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate compatible frames without losing columns from sparse shards."""
    materialized = [frame for frame in frames if frame is not None and len(frame)]
    return pd.concat(materialized, ignore_index=True, sort=False) if materialized else pd.DataFrame()


def read_shards(shards: Iterable[Path], *, columns: list[str] | None = None) -> pd.DataFrame:
    """Read existing shards individually so empty/missing tables are harmless."""
    frames = [pd.read_parquet(path, columns=columns) for path in shards]
    return concatenate_partitions(frames)


def load_table(
    table: str,
    *,
    root: Path = LAKE_ROOT,
    dates: Iterable[str] | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load a lake table across deterministically sorted date partitions."""
    return read_shards(list_shards(table, root=root, dates=dates), columns=columns)


def write_report(report: dict[str, Any], markdown: str, *, root: Path, stem: str) -> tuple[Path, Path]:
    """Write stable JSON and Markdown sibling report files."""
    import json

    root.mkdir(parents=True, exist_ok=True)
    json_path, md_path = root / f"{stem}.json", root / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    return json_path, md_path


__all__ = [
    "concatenate_partitions",
    "list_dates",
    "list_shards",
    "load_table",
    "read_shards",
    "write_report",
]
