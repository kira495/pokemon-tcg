"""Candidate-vs-baseline comparison with confidence intervals (ADR-0009).

Baseline compatibility (addendum §7): a comparison is valid only when both
runs used the same evaluation manifest — opponents, decks, seeds, seats,
schedule — summarized by ``evaluation_compat_hash``. Callers hard-fail (or
mark invalid) on mismatch rather than comparing apples to oranges.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from research import SCHEMA_VERSION
from research.analysis.stats import newcombe_diff_ci


_COMPAT_KEYS = (
    "opponent_config",
    "opponents",
    "seeds",
    "games_per_matchup",
    "both_seats",
    "candidate_deck",
    "deck_manifest",
    "deck_bucket",
    "deck_ids",
    "deck_buckets",
)


def evaluation_compat_hash(manifest: dict[str, Any]) -> str:
    """Hash of the evaluation-manifest fields that must match for a valid
    baseline comparison. Candidate identity is deliberately excluded."""
    experiment = manifest.get("experiment_config") or {}
    candidate = dict(experiment.get("candidate") or {})
    candidate.pop("id", None)
    candidate.pop("agent", None)
    payload = {
        "candidate_eval_fields": candidate,
        **{key: experiment.get(key) for key in _COMPAT_KEYS if key in experiment},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _clean_counts(metrics: dict[str, Any]) -> tuple[int, int] | None:
    results = metrics.get("candidate_results")
    if not isinstance(results, dict):
        return None
    wins = int(results.get("clean_win", 0))
    clean_games = wins + int(results.get("clean_loss", 0)) + int(results.get("draw", 0))
    if clean_games <= 0:
        return None
    return wins, clean_games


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
        deltas[key] = (
            round(float(left) - float(right), 6)
            if isinstance(left, (int, float)) and isinstance(right, (int, float))
            else None
        )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "compared",
        "deltas": deltas,
    }

    candidate_counts = _clean_counts(candidate)
    baseline_counts = _clean_counts(baseline)
    if candidate_counts and baseline_counts:
        delta, low, high = newcombe_diff_ci(*candidate_counts, *baseline_counts)
        report["status"] = "compared_with_ci"
        report["clean_win_rate_over_clean_games"] = {
            "candidate": candidate_counts[0] / candidate_counts[1],
            "baseline": baseline_counts[0] / baseline_counts[1],
            "candidate_counts": list(candidate_counts),
            "baseline_counts": list(baseline_counts),
            "delta": delta,
            "ci95": [low, high],
        }
    return report


__all__ = ["compare_metrics", "evaluation_compat_hash"]
