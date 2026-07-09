"""Experiment config loading and match schedule expansion."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from research import SCHEMA_VERSION


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class MatchSpec:
    schema_version: str
    game_id: str
    seed: int
    candidate_id: str
    candidate_agent: str
    opponent_id: str
    opponent_agent: str
    candidate_deck_id: str | None
    candidate_deck_bucket: str | None
    candidate_deck_tags: tuple[str, ...]
    candidate_player_index: int
    opponent_player_index: int
    p0_agent: str
    p1_agent: str
    p0_deck: str | None
    p1_deck: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "game_id": self.game_id,
            "seed": self.seed,
            "candidate_id": self.candidate_id,
            "candidate_agent": self.candidate_agent,
            "opponent_id": self.opponent_id,
            "opponent_agent": self.opponent_agent,
            "candidate_deck_id": self.candidate_deck_id,
            "candidate_deck_bucket": self.candidate_deck_bucket,
            "candidate_deck_tags": list(self.candidate_deck_tags),
            "candidate_player_index": self.candidate_player_index,
            "opponent_player_index": self.opponent_player_index,
            "p0_agent": self.p0_agent,
            "p1_agent": self.p1_agent,
            "p0_deck": self.p0_deck,
            "p1_deck": self.p1_deck,
        }


def load_experiment(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        if path.suffix.lower() == ".json":
            data = json.load(f)
        else:
            data = yaml.safe_load(f) or {}
    data.setdefault("schema_version", SCHEMA_VERSION)
    return data


def load_opponents(path: Path) -> list[dict[str, Any]]:
    data = load_experiment(path)
    return list(data.get("opponents") or [])


def load_deck_manifest(path: Path) -> list[dict[str, Any]]:
    data = load_experiment(path)
    return list(data.get("decks") or [])


def expand_schedule(
    experiment: dict[str, Any],
    *,
    root: Path = ROOT,
    max_games: int | None = None,
) -> list[MatchSpec]:
    candidate = experiment.get("candidate") or {}
    candidate_id = str(candidate.get("id") or candidate.get("agent") or "candidate")
    candidate_agent = str(candidate.get("agent") or "v1")
    candidate_decks = _candidate_decks(candidate, root=root)
    opponent_config = _resolve_path(root, experiment.get("opponent_config") or "research/configs/opponents/kaggle_train.yaml")
    opponents = load_opponents(opponent_config)
    seeds = [int(seed) for seed in (experiment.get("seeds") or [1])]
    games_per_matchup = int(experiment.get("games_per_matchup") or 1)
    both_seats = bool(experiment.get("both_seats", True))

    specs: list[MatchSpec] = []
    ordinal = 1
    for candidate_deck in candidate_decks:
        candidate_deck_id = candidate_deck.get("deck_id")
        candidate_deck_path = candidate_deck.get("path")
        candidate_deck_bucket = candidate_deck.get("bucket")
        candidate_deck_tags = tuple(str(tag) for tag in (candidate_deck.get("strategy_tags") or ()))
        deck_part = f"_{candidate_deck_id}" if candidate_deck_id else ""
        for opponent in opponents:
            opponent_id = str(opponent.get("id") or opponent.get("agent") or "opponent")
            opponent_agent = str(opponent.get("agent") or opponent_id)
            opponent_deck = opponent.get("deck")
            seats = (0, 1) if both_seats else (0,)
            for seed in seeds:
                for seat in seats:
                    for _ in range(games_per_matchup):
                        if seat == 0:
                            p0_agent, p1_agent = candidate_agent, opponent_agent
                            p0_deck, p1_deck = candidate_deck_path, opponent_deck
                        else:
                            p0_agent, p1_agent = opponent_agent, candidate_agent
                            p0_deck, p1_deck = opponent_deck, candidate_deck_path
                        specs.append(
                            MatchSpec(
                                schema_version=SCHEMA_VERSION,
                                game_id=f"game_{ordinal:04d}_{candidate_id}{deck_part}_vs_{opponent_id}_seat{seat}",
                                seed=seed,
                                candidate_id=candidate_id,
                                candidate_agent=candidate_agent,
                                opponent_id=opponent_id,
                                opponent_agent=opponent_agent,
                                candidate_deck_id=str(candidate_deck_id) if candidate_deck_id else None,
                                candidate_deck_bucket=str(candidate_deck_bucket) if candidate_deck_bucket else None,
                                candidate_deck_tags=candidate_deck_tags,
                                candidate_player_index=seat,
                                opponent_player_index=1 - seat,
                                p0_agent=p0_agent,
                                p1_agent=p1_agent,
                                p0_deck=str(p0_deck) if p0_deck else None,
                                p1_deck=str(p1_deck) if p1_deck else None,
                            )
                        )
                        ordinal += 1
                        if max_games is not None and len(specs) >= max_games:
                            return specs
    return specs


def _candidate_decks(candidate: dict[str, Any], *, root: Path) -> list[dict[str, Any]]:
    manifest = candidate.get("deck_manifest")
    if not manifest:
        deck = candidate.get("deck")
        return [
            {
                "deck_id": candidate.get("deck_id"),
                "bucket": candidate.get("deck_bucket"),
                "path": deck,
                "strategy_tags": candidate.get("deck_tags") or (),
            }
        ]

    decks = load_deck_manifest(_resolve_path(root, manifest))
    requested_buckets = candidate.get("deck_buckets")
    if requested_buckets is None and candidate.get("deck_bucket"):
        requested_buckets = [candidate.get("deck_bucket")]
    requested = {str(bucket) for bucket in requested_buckets or ()}
    deck_ids = {str(deck_id) for deck_id in candidate.get("deck_ids") or ()}
    selected = []
    for deck in decks:
        if requested and str(deck.get("bucket")) not in requested:
            continue
        if deck_ids and str(deck.get("deck_id")) not in deck_ids:
            continue
        if deck.get("validation_status") not in {None, "valid"}:
            continue
        selected.append(deck)
    if not selected:
        raise ValueError("candidate deck manifest produced no selected decks")
    return selected


def _resolve_path(root: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


__all__ = ["MatchSpec", "expand_schedule", "load_deck_manifest", "load_experiment", "load_opponents"]
