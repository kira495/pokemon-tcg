"""Find suspicious decisions in candidate losses and non-clean games."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from research import SCHEMA_VERSION
from research.analysis.loss_taxonomy import LossLabel
from research.stores.trace_store import DecisionTrace, GameRecord


def mine_suspicious_decisions(
    games: list[GameRecord],
    decisions: list[DecisionTrace],
    labels: list[LossLabel],
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    games_by_id = {game.game_id: game for game in games}
    labels_by_decision = {
        (label.game_id, label.decision_index): label
        for label in labels
        if label.decision_index is not None
    }
    rows: list[dict[str, Any]] = []
    for decision in decisions:
        game = games_by_id.get(decision.game_id)
        if game is None or decision.player_index != game.candidate_player_index:
            continue
        if game.candidate_result == "clean_win":
            continue
        row = _score_decision(game, decision, labels_by_decision.get((decision.game_id, decision.decision_index)))
        if row["suspicion_score"] > 0:
            rows.append(row)
    rows.sort(key=lambda row: (-row["suspicion_score"], row["game_id"], row["decision_index"]))
    return rows[:limit]


def write_suspicious_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "schema_version",
        "suspicion_score",
        "game_id",
        "turn",
        "decision_index",
        "context",
        "chosen_action",
        "top_alternatives",
        "chosen_reasons",
        "alternative_reasons",
        "state_summary",
        "eventual_outcome",
        "suspected_label",
        "suspect_confidence",
        "suspect_reason",
        "replay_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _score_decision(
    game: GameRecord,
    decision: DecisionTrace,
    label: LossLabel | None,
) -> dict[str, Any]:
    ranked = decision.ranked_actions
    chosen = _chosen_action(decision)
    alternatives = [action for action in ranked if action is not chosen][:3]
    chosen_reasons = set(chosen.get("reasons") or ()) if chosen else set()
    alt_reasons: set[str] = set()
    for action in alternatives:
        alt_reasons.update(action.get("reasons") or ())

    score = 0.0
    if game.candidate_result in {"clean_loss", "our_error"}:
        score += 2.0
    elif game.candidate_result in {"unknown", "opponent_error"}:
        score += 1.0
    if label is not None:
        score += 2.0 * label.confidence
    if {"wins_now", "takes_prize", "attacks_with_lethal"} & alt_reasons and not (
        {"wins_now", "takes_prize", "attacks_with_lethal"} & chosen_reasons
    ):
        score += 2.5
    if {"develops_board_when_needed", "plays_simple_draw_when_needed", "plays_targeted_search_when_needed"} & chosen_reasons:
        if {"attacks_productively", "takes_prize", "wins_now"} & alt_reasons:
            score += 1.5
    if _top_two_tie(ranked):
        score += 0.5
    if any(action.get("kind") == "unknown" for action in ranked):
        score += 1.0
    if decision.context in {None, -1, "-1"}:
        score += 0.75

    return {
        "schema_version": SCHEMA_VERSION,
        "suspicion_score": round(score, 3),
        "game_id": game.game_id,
        "turn": decision.turn,
        "decision_index": decision.decision_index,
        "context": decision.context,
        "chosen_action": _action_summary(chosen),
        "top_alternatives": " | ".join(_action_summary(action) for action in alternatives),
        "chosen_reasons": ", ".join(sorted(chosen_reasons)),
        "alternative_reasons": ", ".join(sorted(alt_reasons)),
        "state_summary": _state_summary(decision.state_features),
        "eventual_outcome": game.candidate_result,
        "suspected_label": label.label if label else "UNCLASSIFIED_SUSPECT",
        "suspect_confidence": label.confidence if label else None,
        "suspect_reason": label.reason if label else None,
        "replay_path": decision.replay_path,
    }


def _chosen_action(decision: DecisionTrace) -> dict[str, Any] | None:
    for action in decision.ranked_actions:
        if action.get("index") == decision.chosen_index:
            return action
    return decision.ranked_actions[0] if decision.ranked_actions else None


def _action_summary(action: dict[str, Any] | None) -> str:
    if not action:
        return ""
    reasons = ",".join(action.get("reasons") or ())
    return f"idx={action.get('index')} kind={action.get('kind')} score={action.get('score')} reasons={reasons}"


def _state_summary(features: dict[str, float]) -> str:
    if not features:
        return "unavailable"
    keys = (
        "turn_number",
        "us_prizes_left",
        "opp_prizes_left",
        "us_bench_count",
        "opp_bench_count",
        "us_hand_count",
        "us_can_attack",
    )
    return ", ".join(f"{key}={features[key]}" for key in keys if key in features) or "available"


def _top_two_tie(ranked: list[dict[str, Any]]) -> bool:
    if len(ranked) < 2:
        return False
    return ranked[0].get("score") == ranked[1].get("score")


__all__ = ["mine_suspicious_decisions", "write_suspicious_csv"]
