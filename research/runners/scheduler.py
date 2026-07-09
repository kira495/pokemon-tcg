"""Simple schedule utilities for research runs."""

from __future__ import annotations

from research.runners.matchmaker import MatchSpec


def limit_schedule(specs: list[MatchSpec], max_games: int | None) -> list[MatchSpec]:
    return specs if max_games is None else specs[:max_games]


__all__ = ["limit_schedule"]
