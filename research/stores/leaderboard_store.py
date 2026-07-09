"""JSONL leaderboard/archive records for research runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from research import SCHEMA_VERSION


@dataclass(frozen=True)
class LeaderboardRecord:
    schema_version: str
    run_id: str
    candidate_id: str
    gate_result: str
    metrics: dict[str, Any]
    artifact_dir: str
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def append_record(path: Path, record: LeaderboardRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")


def make_record(
    *,
    run_id: str,
    candidate_id: str,
    gate_result: str,
    metrics: dict[str, Any],
    artifact_dir: Path,
    failure_reason: str | None = None,
) -> LeaderboardRecord:
    return LeaderboardRecord(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        candidate_id=candidate_id,
        gate_result=gate_result,
        metrics=metrics,
        artifact_dir=str(artifact_dir),
        failure_reason=failure_reason,
    )


__all__ = ["LeaderboardRecord", "append_record", "make_record"]
