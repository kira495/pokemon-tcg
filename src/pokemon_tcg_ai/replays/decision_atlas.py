"""Semantic decision distributions; never infer behavior from option positions."""
from __future__ import annotations

import json
from collections import Counter
from math import log2
from typing import Any

import pandas as pd

DECISION_ATLAS_VERSION = "replay-decision-atlas.v1"


def _entropy(values: list[str]) -> float:
    counts = Counter(values)
    total = sum(counts.values())
    return -sum(count / total * log2(count / total) for count in counts.values()) if total else 0.0


def build_decision_atlas(decisions: pd.DataFrame, seats: pd.DataFrame | None = None) -> dict[str, Any]:
    frame = decisions.copy()
    if seats is not None and not seats.empty:
        frame = frame.merge(seats[["episode_id", "seat", "exact_deck_fingerprint"]], on=["episode_id", "seat"], how="left")
    semantic = frame.get("chosen_semantic_option_ids", pd.Series(index=frame.index, dtype=object)).map(lambda value: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else str(value))
    frame["semantic_selection"] = semantic
    frame["phase"] = frame.get("turn", pd.Series(index=frame.index)).map(lambda turn: "setup" if pd.notna(turn) and turn <= 0 else "turn")
    groups = []
    for key, group in frame.groupby(["select_type", "select_context", "phase", "exact_deck_fingerprint"], dropna=False):
        groups.append({"select_type": key[0], "context": key[1], "phase": key[2], "deck": key[3], "decisions": len(group), "semantic_action_entropy": _entropy(group["semantic_selection"].tolist()), "forced_rate": float(group.get("forced_decision", pd.Series(False, index=group.index)).mean()), "competitive_rate": float((~group.get("forced_decision", pd.Series(False, index=group.index))).mean()), "semantic_action_distribution": [{"selection": name, "count": count, "rate": count / len(group)} for name, count in sorted(Counter(group["semantic_selection"]).items())]})
    return {"report_version": DECISION_ATLAS_VERSION, "groups": sorted(groups, key=lambda item: -item["decisions"])}


__all__ = ["DECISION_ATLAS_VERSION", "build_decision_atlas"]
