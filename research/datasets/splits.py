"""Grouped dataset splits with leakage guarantees (ADR-0010, addendum §5).

Rules, applied per game (both seats and all decisions of a game stay
together — the group key is ``game_id``):

1. any seat played by a locked-tier opponent        -> "test"
2. any deck family in the reserved set              -> "test"
3. any seat played by a validation-tier opponent    -> "val"
4. otherwise: SHA-256(game_id + salt) buckets into "train"/"val"

The 2x2 generalization grid (known/unseen decks x known/unseen opponents,
relative to the train split's composition) is emitted for every non-train
game so reports can break out generalization separately.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .export_decisions import deck_family_from_source


SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitConfig:
    val_fraction: float = 0.15
    locked_opponents: frozenset[str] = frozenset({"iono"})
    validation_opponents: frozenset[str] = frozenset({"dragapult_ex"})
    reserved_deck_families: frozenset[str] = frozenset()
    salt: str = "splits.v1"

    @classmethod
    def from_file(cls, path: str | Path) -> "SplitConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            val_fraction=float(data.get("val_fraction", 0.15)),
            locked_opponents=frozenset(data.get("locked_opponents", ["iono"])),
            validation_opponents=frozenset(data.get("validation_opponents", ["dragapult_ex"])),
            reserved_deck_families=frozenset(data.get("reserved_deck_families", [])),
            salt=str(data.get("salt", "splits.v1")),
        )


def _game_policies(game: Mapping) -> set[str]:
    return {str(seat.get("policy")) for seat in (game.get("seats") or {}).values()}


def _game_deck_families(game: Mapping) -> set[str]:
    return {
        deck_family_from_source(seat.get("deck_source"))
        for seat in (game.get("seats") or {}).values()
    }


def split_for_game(game: Mapping, config: SplitConfig) -> str:
    policies = _game_policies(game)
    families = _game_deck_families(game)
    if policies & config.locked_opponents:
        return "test"
    if families & config.reserved_deck_families:
        return "test"
    if policies & config.validation_opponents:
        return "val"
    digest = hashlib.sha256(
        f"{config.salt}|{game['game_id']}".encode("utf-8")
    ).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return "val" if bucket < config.val_fraction else "train"


@dataclass
class SplitAssignment:
    by_game: dict[str, str] = field(default_factory=dict)
    train_deck_families: set[str] = field(default_factory=set)
    train_opponents: set[str] = field(default_factory=set)

    def grid_cell(self, game: Mapping) -> str:
        """2x2 generalization cell relative to the train composition."""
        decks_known = _game_deck_families(game) <= self.train_deck_families
        opponents_known = _game_policies(game) <= self.train_opponents
        deck_part = "known_decks" if decks_known else "unseen_decks"
        opp_part = "known_opponents" if opponents_known else "unseen_opponents"
        return f"{deck_part}/{opp_part}"


def assign_splits(games: Iterable[Mapping], config: SplitConfig) -> SplitAssignment:
    assignment = SplitAssignment()
    games = list(games)
    for game in games:
        split = split_for_game(game, config)
        assignment.by_game[str(game["game_id"])] = split
        if split == "train":
            assignment.train_deck_families.update(_game_deck_families(game))
            assignment.train_opponents.update(_game_policies(game))
    return assignment


def check_leakage(games: Sequence[Mapping], assignment: SplitAssignment, config: SplitConfig) -> None:
    """Hard-fails on any leakage-rule violation."""
    for game in games:
        game_id = str(game["game_id"])
        split = assignment.by_game.get(game_id)
        if split not in SPLITS:
            raise ValueError(f"{game_id}: unassigned or invalid split {split!r}")
        policies = _game_policies(game)
        families = _game_deck_families(game)
        if split != "test":
            leaked_opponents = policies & config.locked_opponents
            if leaked_opponents:
                raise ValueError(f"{game_id}: locked opponent {leaked_opponents} in {split}")
            leaked_families = families & config.reserved_deck_families
            if leaked_families:
                raise ValueError(f"{game_id}: reserved deck family {leaked_families} in {split}")
        if split == "train" and policies & config.validation_opponents:
            raise ValueError(f"{game_id}: validation opponent in train")


def split_dataset_rows(rows: Iterable[Mapping], assignment: SplitAssignment) -> dict[str, list[Mapping]]:
    """Route exported decision rows by their game's split. Rows from games
    without an assignment are an error (split must cover the dataset)."""
    buckets: dict[str, list[Mapping]] = {split: [] for split in SPLITS}
    for row in rows:
        split = assignment.by_game.get(str(row["game_id"]))
        if split is None:
            raise ValueError(f"row {row['decision_id']} has no split assignment")
        buckets[split].append(row)
    return buckets


__all__ = [
    "SPLITS",
    "SplitAssignment",
    "SplitConfig",
    "assign_splits",
    "check_leakage",
    "split_dataset_rows",
    "split_for_game",
]
