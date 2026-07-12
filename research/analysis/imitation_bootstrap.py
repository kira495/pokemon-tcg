"""Stratified game-cluster bootstrap for imitation agreement (G3, ADR-0013 §5).

Decision-level Wilson intervals are prohibited for agreement claims because
decisions within a game are correlated; the unit of resampling here is the
GAME. Mechanics, exactly as frozen in routing_eligibility/v2.json:

* resample whole games independently within each stratum, preserving each
  stratum's original game count;
* per replicate, per intended context: agreement is the weighted mean of the
  per-stratum context agreement, with the preregistered stratum weights
  renormalized over the strata that have at least one decision of that
  context in the replicate;
* a replicate with zero decisions for an intended context (across all
  strata) is INVALID for that context; if valid replicates fall below the
  minimum fraction the context fails with ``insufficient_bootstrap_support``;
* interval: percentile 2.5% / 97.5% over valid replicates;
* deterministic seed — for the sealed-holdout evaluation it is derived from
  (holdout_id, candidate_artifact_hash) via :func:`derive_seed`.

This module computes metrics; callers apply the frozen floors.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np


DEFAULT_REPLICATES = 2000
DEFAULT_MIN_VALID_FRACTION = 0.95
DEFAULT_PERCENTILES = (0.025, 0.975)


def derive_seed(holdout_id: str, candidate_artifact_hash: str) -> int:
    digest = hashlib.sha256(f"{holdout_id}:{candidate_artifact_hash}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def decision_agreements(
    rows: Sequence[Mapping[str, Any]],
    artifact: Any,
    *,
    stratum_of: Callable[[Mapping[str, Any]], str],
) -> list[dict[str, Any]]:
    """Per-decision tie-aware top-set agreement records for bootstrap input.

    Mirrors research.training.eval_offline scoring: model argmax over the
    joint features must lie in the behavior's top tie group. Forced decisions
    (single option) are excluded.
    """
    from research.training.eval_offline import weight_vector

    names = list(artifact.params["feature_order"])
    cached: dict[str, np.ndarray] = {}
    records = []
    for row in rows:
        options = row["options"]
        if len(options) <= 1:
            continue
        context = row["context_key"]
        if context not in cached:
            cached[context] = weight_vector(artifact, context, names)
        scores = np.asarray(row["features"]["joint"], dtype=np.float32) @ cached[context]
        model_position = int(np.argmax(scores))

        behavior_scores = row["behavior"].get("scores")
        index_to_position = {option["index"]: pos for pos, option in enumerate(options)}
        chosen_positions = {
            index_to_position[i]
            for i in row["behavior"]["chosen_indices"]
            if i in index_to_position
        }
        if behavior_scores:
            top = max(behavior_scores)
            top_set = {pos for pos, s in enumerate(behavior_scores) if s == top}
        else:
            top_set = chosen_positions
        if not top_set:
            continue
        records.append(
            {
                "game_id": row["game_id"],
                "stratum": stratum_of(row),
                "context": context,
                "agree": int(model_position in top_set),
            }
        )
    return records


def _context_agreement(
    games: Mapping[str, list[dict[str, Any]]],
    sampled_ids: Mapping[str, list[str]],
    context: str,
    weights: Mapping[str, float],
) -> float | None:
    """Weighted per-context agreement for one replicate (or the point estimate)."""
    per_stratum: dict[str, tuple[int, int]] = {}
    for stratum, game_ids in sampled_ids.items():
        agree = total = 0
        for game_id in game_ids:
            for record in games[game_id]:
                if record["context"] == context:
                    total += 1
                    agree += record["agree"]
        if total:
            per_stratum[stratum] = (agree, total)
    if not per_stratum:
        return None
    weight_total = sum(weights.get(stratum, 0.0) for stratum in per_stratum)
    if weight_total <= 0:
        return None
    return sum(
        weights.get(stratum, 0.0) / weight_total * agree / total
        for stratum, (agree, total) in per_stratum.items()
    )


def game_cluster_agreement(
    records: Sequence[Mapping[str, Any]],
    contexts: Sequence[str],
    *,
    stratum_weights: Mapping[str, float] | None = None,
    n_replicates: int = DEFAULT_REPLICATES,
    seed: int,
    min_valid_fraction: float = DEFAULT_MIN_VALID_FRACTION,
    percentiles: tuple[float, float] = DEFAULT_PERCENTILES,
) -> dict[str, Any]:
    """Bootstrap agreement per intended context from decision_agreements output."""
    games: dict[str, list[dict[str, Any]]] = defaultdict(list)
    strata: dict[str, list[str]] = defaultdict(list)
    for record in records:
        games[record["game_id"]].append(record)
    for game_id, members in games.items():
        strata[members[0]["stratum"]].append(game_id)
    for game_ids in strata.values():
        game_ids.sort()
    if not games:
        raise ValueError("no agreement records")

    observed = sorted(strata)
    weights = (
        dict(stratum_weights)
        if stratum_weights is not None
        else {stratum: 1.0 / len(observed) for stratum in observed}
    )

    original_ids = {stratum: list(game_ids) for stratum, game_ids in strata.items()}
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {context: [] for context in contexts}
    for _ in range(n_replicates):
        sampled = {
            stratum: [game_ids[rng.randrange(len(game_ids))] for _ in game_ids]
            for stratum, game_ids in strata.items()
        }
        for context in contexts:
            value = _context_agreement(games, sampled, context, weights)
            if value is not None:
                draws[context].append(value)

    report: dict[str, Any] = {
        "method": "stratified_game_cluster_bootstrap",
        "n_replicates": n_replicates,
        "seed": seed,
        "percentiles": list(percentiles),
        "min_valid_fraction": min_valid_fraction,
        "strata": {stratum: len(game_ids) for stratum, game_ids in sorted(strata.items())},
        "stratum_weights": {k: weights[k] for k in sorted(weights)},
        "per_context": {},
    }
    for context in contexts:
        valid = sorted(draws[context])
        valid_fraction = len(valid) / n_replicates
        point = _context_agreement(games, original_ids, context, weights)
        decisions = sum(1 for r in records if r["context"] == context)
        unique_games = len({r["game_id"] for r in records if r["context"] == context})
        entry: dict[str, Any] = {
            "point": point,
            "decisions": decisions,
            "unique_games": unique_games,
            "valid_replicate_fraction": valid_fraction,
        }
        if valid_fraction < min_valid_fraction or point is None:
            entry["status"] = "insufficient_bootstrap_support"
            entry["ci"] = None
        else:
            low_index = int(percentiles[0] * len(valid))
            high_index = min(len(valid) - 1, int(percentiles[1] * len(valid)))
            entry["status"] = "ok"
            entry["ci"] = [valid[low_index], valid[high_index]]
        report["per_context"][context] = entry
    return report


__all__ = [
    "DEFAULT_MIN_VALID_FRACTION",
    "DEFAULT_PERCENTILES",
    "DEFAULT_REPLICATES",
    "decision_agreements",
    "derive_seed",
    "game_cluster_agreement",
]
