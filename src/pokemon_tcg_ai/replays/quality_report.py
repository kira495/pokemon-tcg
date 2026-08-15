"""Corpus reconciliation, relational integrity and privacy checks."""
from __future__ import annotations

from typing import Any
import pandas as pd

QUALITY_REPORT_VERSION = "replay-corpus-quality.v1"


def build_quality_report(
    episodes: pd.DataFrame,
    decisions: pd.DataFrame,
    options: pd.DataFrame,
    selections: pd.DataFrame,
    *,
    inventory_episode_count: int | None = None,
) -> dict[str, Any]:
    decision_ids = set(decisions.get("decision_id", []))
    actor_states = decisions.get("actor_state_json", pd.Series(dtype=str)).fillna("")
    # The compact state schema nests this under ``opponent``. A non-null
    # array would be an actor-perspective privacy breach.
    private_hand_leaks = int(
        actor_states.str.contains(
            r'"opponent"\s*:\s*\{[^}]*"hand_card_ids"\s*:\s*\[',
            regex=True,
        ).sum()
    )
    date_schema = (
        episodes.groupby(["date", "schema_version", "module_version"], dropna=False)
        .size()
        .reset_index(name="episodes")
        .to_dict("records")
        if not episodes.empty
        else []
    )
    return {
        "report_version": QUALITY_REPORT_VERSION,
        "inventory_episode_count": inventory_episode_count,
        "lake_episode_count": int(len(episodes)),
        "inventory_delta": (
            None
            if inventory_episode_count is None
            else int(len(episodes)) - inventory_episode_count
        ),
        "duplicates": {
            "episode_id": int(
                episodes.get("episode_id", pd.Series(dtype=object)).duplicated().sum()
            ),
            "content_sha256": int(
                episodes.get("content_sha256", pd.Series(dtype=object))
                .dropna()
                .duplicated()
                .sum()
            ),
        },
        "foreign_keys": {
            "orphan_options": int(
                (~options.get("decision_id", pd.Series(dtype=object)).isin(decision_ids)).sum()
            ),
            "orphan_selections": int(
                (~selections.get("decision_id", pd.Series(dtype=object)).isin(decision_ids)).sum()
            ),
        },
        "alignment_and_legality": {
            "decisions": int(len(decisions)),
            "invalid_selection_count": int(
                (~decisions.get("selection_valid", pd.Series(dtype=bool)).fillna(False)).sum()
            ),
            "out_of_range_selection_count": int(
                (~decisions.get("chosen_in_range", pd.Series(dtype=bool)).fillna(False)).sum()
            ),
        },
        "episode_flags": {
            field: int(
                episodes.get(field, pd.Series(dtype=bool)).fillna(False).sum()
            )
            for field in (
                "missing_rewards",
                "missing_deck_0",
                "missing_deck_1",
                "missing_first_player",
                "unfinished",
            )
        }
        | {
            "unknown_cards": int(
                episodes.get("unknown_card_count", pd.Series(dtype=int)).fillna(0).sum()
            ),
            "parse_errors": int(
                episodes.get("parse_error_count", pd.Series(dtype=int)).fillna(0).sum()
            ),
        },
        "schema_by_date": date_schema,
        "perspective_privacy": {
            "opponent_hand_card_ids_non_null": private_hand_leaks,
            "passes": private_hand_leaks == 0,
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    return f"# Replay corpus quality\n\nLake episodes: {report['lake_episode_count']}.\n\nOpponent-hand privacy check: {'pass' if report['perspective_privacy']['passes'] else 'FAIL'}.\n"


def write_quality_report(report: dict[str, Any], *, report_root) -> tuple:
    from pokemon_tcg_ai.replays.lake_read import write_report
    return write_report(report, render_markdown(report), root=report_root, stem="corpus_quality")


__all__ = ["QUALITY_REPORT_VERSION", "build_quality_report", "render_markdown", "write_quality_report"]
