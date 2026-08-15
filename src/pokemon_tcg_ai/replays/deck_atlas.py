"""Deck catalog and observational structural/policy weakness summaries."""
from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from pokemon_tcg_ai.arena.stats import wilson_interval

DECK_ATLAS_VERSION = "replay-deck-atlas.v1"


def card_count_jaccard(left: dict[Any, int], right: dict[Any, int]) -> float:
    """Multiset Jaccard similarity for exact card-count inventories."""
    keys = set(left) | set(right)
    union = sum(max(int(left.get(key, 0)), int(right.get(key, 0))) for key in keys)
    return sum(min(int(left.get(key, 0)), int(right.get(key, 0))) for key in keys) / union if union else 1.0


def cluster_near_duplicates(inventories: dict[str, dict[Any, int]], *, threshold: float = 0.9) -> list[list[str]]:
    """Connected components of inventories whose multiset Jaccard meets threshold."""
    remaining = set(inventories)
    clusters: list[list[str]] = []
    while remaining:
        todo, component = [min(remaining)], set()
        while todo:
            deck = todo.pop()
            if deck in component:
                continue
            component.add(deck)
            for other in sorted(remaining - component):
                if card_count_jaccard(inventories[deck], inventories[other]) >= threshold:
                    todo.append(other)
        remaining -= component
        clusters.append(sorted(component))
    return sorted(clusters, key=lambda group: (-len(group), group))


def build_deck_atlas(decks: pd.DataFrame, deck_cards: pd.DataFrame, episodes: pd.DataFrame, *, shrinkage_games: float = 20.0, near_duplicate_threshold: float = 0.9) -> dict[str, Any]:
    """Build exact catalog; estimates are descriptive, never policy causal claims."""
    inventories = {fp: dict(zip(group["card_id"], group["count"])) for fp, group in deck_cards.groupby("exact_deck_fingerprint")}
    global_wins = sum((episodes.get("winner_seat") == seat).sum() for seat in (0, 1))
    global_games = int(episodes["winner_seat"].notna().sum() * 2)
    prior = global_wins / global_games if global_games else 0.5
    records = []
    for fp, group in decks.groupby("exact_deck_fingerprint"):
        appearances = []
        for seat in (0, 1):
            column = f"exact_deck_fingerprint_{seat}"
            matches = episodes[episodes.get(column) == fp] if column in episodes else episodes.iloc[0:0]
            appearances.extend((matches["winner_seat"] == seat).dropna().tolist())
        games, wins = len(appearances), int(sum(appearances))
        low, high = wilson_interval(wins, games) if games else (0.0, 1.0)
        records.append({"exact_deck_fingerprint": fp, "archetype": sorted(group.get("archetype", pd.Series(dtype=str)).dropna().astype(str).unique().tolist()), "card_count": int(sum(inventories.get(fp, {}).values())), "games": games, "wins": wins, "win_rate": wins / games if games else None, "win_rate_ci95": [low, high] if games else None, "shrinkage_win_rate": (wins + shrinkage_games * prior) / (games + shrinkage_games)})
    clusters = cluster_near_duplicates(inventories, threshold=near_duplicate_threshold)
    return {"report_version": DECK_ATLAS_VERSION, "global_prior_win_rate": prior, "shrinkage_games": shrinkage_games, "exact_decks": sorted(records, key=lambda x: (-x["games"], x["exact_deck_fingerprint"])), "near_duplicate_clusters": [{"cluster_id": f"nd-{index:04d}", "deck_fingerprints": group} for index, group in enumerate(clusters)], "hypotheses": {"structural": "Differences by exact deck/card inventory; observational and confounded by pilots/meta.", "policy": "Differences by team/policy instance within a fixed deck; not a causal policy estimate."}}


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Deck atlas", "", "## Exact decks", "", "| deck | games | win rate | shrinkage win rate |", "| --- | --- | --- | --- |"]
    lines += [f"| {row['exact_deck_fingerprint']} | {row['games']} | {row['win_rate'] if row['win_rate'] is not None else '—'} | {row['shrinkage_win_rate']:.3f} |" for row in report["exact_decks"][:50]]
    return "\n".join(lines) + "\n"


__all__ = ["DECK_ATLAS_VERSION", "build_deck_atlas", "card_count_jaccard", "cluster_near_duplicates", "render_markdown"]
