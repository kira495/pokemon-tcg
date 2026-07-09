"""Small helpers for comparing candidate metrics to a baseline."""

from __future__ import annotations

from typing import Any

from research import SCHEMA_VERSION


def compare_metrics(candidate: dict[str, Any], baseline: dict[str, Any] | None) -> dict[str, Any]:
    if baseline is None:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "no_baseline",
            "deltas": {},
        }
    keys = (
        "clean_win_rate",
        "our_error_rate",
        "opponent_error_rate",
        "unknown_result_rate",
        "missed_lethal_count",
    )
    deltas: dict[str, float | None] = {}
    for key in keys:
        left = candidate.get(key)
        right = baseline.get(key)
        deltas[key] = round(float(left) - float(right), 6) if isinstance(left, (int, float)) and isinstance(right, (int, float)) else None
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "compared",
        "deltas": deltas,
    }


__all__ = ["compare_metrics"]
