"""Immutable game/outcome table, joined with decision records at export time.

One append-only ``games.jsonl`` per run. Decision traces never carry
outcomes; the join key is ``game_id`` (ADR-0008).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


GAME_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class GameRecordV2:
    game_id: str
    run_id: str
    seats: Mapping[str, Any]  # {"0": {policy, deck_source, deck_sha256}, "1": {...}}
    rewards: tuple[Any, ...]
    winner: str
    winner_reason: str
    adjudication_step: int | None = None
    replay_path: str | None = None
    replay_sha256: str | None = None
    environment: Mapping[str, Any] = field(default_factory=dict)
    schema: int = GAME_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "game_id": self.game_id,
            "run_id": self.run_id,
            "seats": {key: dict(value) for key, value in self.seats.items()},
            "rewards": list(self.rewards),
            "winner": self.winner,
            "winner_reason": self.winner_reason,
            "adjudication_step": self.adjudication_step,
            "replay_path": self.replay_path,
            "replay_sha256": self.replay_sha256,
            "environment": dict(self.environment),
        }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_game(path: str | Path, record: GameRecordV2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")


def read_games(path: str | Path) -> Iterator[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def games_by_id(path: str | Path) -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for record in read_games(path):
        game_id = record.get("game_id")
        if game_id in table:
            raise ValueError(f"duplicate game_id in {path}: {game_id}")
        table[str(game_id)] = record
    return table


__all__ = [
    "GAME_SCHEMA_VERSION",
    "GameRecordV2",
    "append_game",
    "file_sha256",
    "games_by_id",
    "read_games",
]
