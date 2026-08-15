"""Balanced, reviewable critical-decision case-bank construction."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import pandas as pd

CASE_BANK_VERSION = "replay-critical-case-bank.v1"


def build_case_bank(
    shadow: pd.DataFrame,
    decisions: pd.DataFrame,
    observations: pd.DataFrame,
    options: pd.DataFrame,
    trajectory_labels: pd.DataFrame | None = None,
    *,
    per_context_limit: int = 100,
) -> pd.DataFrame:
    """Select bounded disagreement/failure representatives for review."""

    candidates = shadow[
        (shadow["status"] == "completed")
        & (~shadow["semantic_agreement"].fillna(False))
    ].copy()
    if candidates.empty:
        return pd.DataFrame()
    merged = candidates.merge(
        decisions,
        on=["decision_id", "episode_id", "seat", "decision_seq", "select_type", "select_context"],
        how="left",
        suffixes=("", "_recorded"),
    ).merge(
        observations[
            ["decision_id", "observation_json", "observation_fingerprint"]
        ],
        on="decision_id",
        how="left",
    )
    if trajectory_labels is not None and not trajectory_labels.empty:
        merged = merged.merge(
            trajectory_labels[
                [
                    "decision_id",
                    "turns_to_terminal",
                    "prize_lead",
                    "terminal",
                ]
            ],
            on="decision_id",
            how="left",
        )
    option_groups = (
        options.groupby("decision_id")
        .apply(lambda group: group.to_dict("records"), include_groups=False)
        .to_dict()
    )
    selected: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[pd.Series]] = defaultdict(list)
    for _, row in merged.iterrows():
        grouped[(str(row.get("select_type")), str(row.get("select_context")))].append(row)
    for context, rows in sorted(grouped.items()):
        # High criticality first: competitive, long-lived, retained-recorded
        # failures then deterministic IDs for reproducibility.
        ranked = sorted(
            rows,
            key=lambda row: (
                not bool(row.get("recorded_candidate_retained", False)),
                bool(row.get("forced_decision", False)),
                -(float(row.get("turns_to_terminal", 0)) if pd.notna(row.get("turns_to_terminal")) else 0),
                str(row["decision_id"]),
            ),
        )
        for row in ranked[:per_context_limit]:
            selection = {
                "case_id": f"case:{row['decision_id']}",
                "decision_id": row["decision_id"],
                "episode_id": row["episode_id"],
                "seat": int(row["seat"]),
                "semantic_context": context,
                "actor_visible_observation_json": row.get("observation_json"),
                "legal_options_json": json.dumps(
                    option_groups.get(row["decision_id"], []), sort_keys=True
                ),
                "recorded_semantic_option_ids": row.get(
                    "recorded_semantic_option_ids"
                ),
                "heuristic_semantic_option_ids": row.get(
                    "heuristic_semantic_option_ids"
                ),
                "heuristic_trace_json": row.get("heuristic_trace_json"),
                "realized_terminal": row.get("terminal"),
                "selection_reason": (
                    "heuristic_semantic_disagreement"
                    if bool(row.get("recorded_candidate_generated", False))
                    else "candidate_generation_failure"
                ),
                "earliest_likely_layer": (
                    "heuristic_scoring"
                    if bool(row.get("recorded_candidate_retained", False))
                    else (
                        "candidate_generation"
                        if not bool(row.get("recorded_candidate_generated", False))
                        else "candidate_retention"
                    )
                ),
                "review_status": "unreviewed",
                "case_bank_version": CASE_BANK_VERSION,
            }
            selected.append(selection)
    return pd.DataFrame(selected)


__all__ = ["CASE_BANK_VERSION", "build_case_bank"]
