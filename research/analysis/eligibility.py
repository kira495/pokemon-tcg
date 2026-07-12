"""G2 model-support reporting against the frozen eligibility v2 floors.

G2 is DATA SUFFICIENCY only (ADR-0013, routing_eligibility/v2.json): does a
context have enough coverage — decisions, games, per-primary-stratum games,
both seats, independent runs — to trust the model's inputs at all. No
agreement or quality term lives here; that is G3.

A context that cannot meet a floor is UNSUPPORTED (routes to v1) — never
silently exempted.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from research.datasets.fingerprint import read_split_rows


def row_stratum(row: Mapping[str, Any]) -> str:
    opponent = (row.get("provenance") or {}).get("opponent_policy") or "unknown"
    return f"{opponent}/seat{row['seat']}"


def g2_support_report(
    dataset_dir: str | Path,
    behaviors: set[str],
    eligibility: Mapping[str, Any],
    primary_strata: Iterable[str],
    *,
    split: str = "train",
) -> dict[str, Any]:
    floors = eligibility["g2_model_support"]
    never_routed = set(eligibility.get("never_routed") or ())
    primary = sorted(primary_strata)

    decisions: dict[str, int] = defaultdict(int)
    games: dict[str, set[str]] = defaultdict(set)
    stratum_games: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    seats: dict[str, set[int]] = defaultdict(set)
    runs: dict[str, set[str]] = defaultdict(set)
    deck_families: dict[str, set[str]] = defaultdict(set)

    for row in read_split_rows(dataset_dir, split):
        if row["behavior"]["policy"] not in behaviors:
            continue
        context = row["context_key"]
        decisions[context] += 1
        games[context].add(row["game_id"])
        stratum_games[context][row_stratum(row)].add(row["game_id"])
        seats[context].add(int(row["seat"]))
        provenance = row.get("provenance") or {}
        if provenance.get("run_id"):
            runs[context].add(str(provenance["run_id"]))
        if provenance.get("deck_family"):
            deck_families[context].add(str(provenance["deck_family"]))

    report: dict[str, Any] = {
        "gate": "g2_model_support",
        "dataset": str(dataset_dir),
        "split": split,
        "behaviors": sorted(behaviors),
        "primary_strata": primary,
        "floors": dict(floors),
        "per_context": {},
    }
    for context in sorted(decisions):
        per_stratum = {
            stratum: len(stratum_games[context].get(stratum, ()))
            for stratum in primary
        }
        checks = {
            "min_unique_train_decisions": decisions[context] >= floors["min_unique_train_decisions"],
            "min_unique_train_games": len(games[context]) >= floors["min_unique_train_games"],
            "min_distinct_games_per_primary_stratum": all(
                count >= floors["min_distinct_games_per_primary_stratum"]
                for count in per_stratum.values()
            ),
            "require_both_seats": (not floors.get("require_both_seats")) or seats[context] == {0, 1},
            "min_independent_runs": len(runs[context]) >= floors["min_independent_runs"],
        }
        never = context in never_routed
        report["per_context"][context] = {
            "unique_train_decisions": decisions[context],
            "unique_train_games": len(games[context]),
            "games_per_primary_stratum": per_stratum,
            "seats": sorted(seats[context]),
            "independent_runs": len(runs[context]),
            "deck_families": sorted(deck_families[context]),
            "checks": checks,
            "never_routed": never,
            "supported": (not never) and all(checks.values()),
        }
    return report


__all__ = ["g2_support_report", "row_stratum"]
