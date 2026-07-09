"""Heuristic loss and failure labels.

These labels are suspects, not proof. Every emitted label carries a confidence
and a reason string so downstream agents know how much to trust it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from research import SCHEMA_VERSION
from research.stores.trace_store import DecisionTrace, GameRecord


@dataclass(frozen=True)
class LossLabel:
    schema_version: str
    game_id: str
    label: str
    confidence: float
    reason: str
    decision_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LOSS_RESULTS = {"clean_loss", "our_error", "unknown", "runner_error"}


def label_games(
    games: Iterable[GameRecord],
    decisions: Iterable[DecisionTrace],
) -> list[LossLabel]:
    decisions_by_game: dict[str, list[DecisionTrace]] = {}
    for decision in decisions:
        decisions_by_game.setdefault(decision.game_id, []).append(decision)

    labels: list[LossLabel] = []
    for game in games:
        labels.extend(label_game(game, decisions_by_game.get(game.game_id, [])))
    return labels


def label_game(game: GameRecord, decisions: list[DecisionTrace]) -> list[LossLabel]:
    labels: list[LossLabel] = []
    if game.candidate_result == "runner_error":
        labels.append(_label(game, "INFRA_ERROR", 1.0, game.error or "runner reported an infrastructure error"))
        return labels
    if game.candidate_result == "opponent_error":
        labels.append(_label(game, "OPPONENT_ERROR", 0.9, "opponent errored; not a clean candidate win"))
    if game.candidate_result not in LOSS_RESULTS:
        return labels

    candidate_decisions = [d for d in decisions if d.player_index == game.candidate_player_index]
    if not candidate_decisions and game.candidate_result in {"clean_loss", "our_error", "unknown"}:
        labels.append(_label(game, "UNKNOWN_ACTION_CONTEXT", 0.25, "no candidate policy traces were available"))
        return labels

    if _candidate_pokemon_count(game) == 0 or game.winner_reason == "pre_error_no_pokemon":
        labels.append(_label(game, "LOST_TO_BOARD_WIPE", 0.75, "candidate had no Pokemon or no-Pokemon adjudication"))

    for decision in candidate_decisions:
        labels.extend(_labels_for_decision(game, decision))
    return _dedupe(labels)


def _labels_for_decision(game: GameRecord, decision: DecisionTrace) -> list[LossLabel]:
    labels: list[LossLabel] = []
    ranked = decision.ranked_actions
    if not ranked:
        return labels
    chosen = _chosen_action(decision)
    chosen_reasons = set(chosen.get("reasons") or ()) if chosen else set()
    alt_reasons = set()
    for action in ranked:
        if action is chosen:
            continue
        alt_reasons.update(action.get("reasons") or ())

    if any((action.get("kind") == "unknown" or action.get("context") is None) for action in ranked):
        labels.append(
            _label(game, "UNKNOWN_ACTION_CONTEXT", 0.7, "candidate saw unknown action kind or context", decision.decision_index)
        )
    if {"wins_now", "takes_prize", "attacks_with_lethal"} & alt_reasons and not (
        {"wins_now", "takes_prize", "attacks_with_lethal"} & chosen_reasons
    ):
        labels.append(
            _label(game, "MISSED_LETHAL", 0.55, "an alternative had lethal/prize reasons that the chosen action lacked", decision.decision_index)
        )
    if "takes_prize" in alt_reasons and "takes_prize" not in chosen_reasons:
        labels.append(
            _label(game, "MISSED_PRIZE", 0.55, "an alternative appeared to take a prize", decision.decision_index)
        )
    if {"develops_board_when_needed", "plays_simple_draw_when_needed", "plays_targeted_search_when_needed"} & chosen_reasons:
        if {"attacks_productively", "takes_prize", "wins_now"} & alt_reasons:
            labels.append(
                _label(
                    game,
                    "OVERDEVELOPED_INSTEAD_OF_ATTACKING",
                    0.45,
                    "chosen setup/draw/search while an alternative had attack payoff reasons",
                    decision.decision_index,
                )
            )
    if chosen and chosen.get("kind") == "attach_energy":
        labels.append(_label(game, "BAD_ENERGY_ATTACH", 0.25, "energy attach occurred in an eventual non-win", decision.decision_index))
    if decision.context in {3, 4}:
        labels.append(_label(game, "BAD_PROMOTION", 0.35, "promotion/switch context occurred in an eventual non-win", decision.decision_index))
    if decision.context in {30, "30"}:
        labels.append(_label(game, "BAD_DISCARD", 0.35, "discard context occurred in an eventual non-win", decision.decision_index))
    if decision.context in {6, 31, "6", "31"}:
        labels.append(_label(game, "BAD_SEARCH_PICK", 0.3, "search/pick context occurred in an eventual non-win", decision.decision_index))
    if chosen and chosen.get("kind") == "end_turn" and decision.legal_count <= 1:
        labels.append(_label(game, "HAND_DEADLOCK", 0.3, "candidate had only an end-turn style choice", decision.decision_index))
    return labels


def _label(
    game: GameRecord,
    label: str,
    confidence: float,
    reason: str,
    decision_index: int | None = None,
) -> LossLabel:
    return LossLabel(
        schema_version=SCHEMA_VERSION,
        game_id=game.game_id,
        label=label,
        confidence=round(float(confidence), 3),
        reason=reason,
        decision_index=decision_index,
    )


def _chosen_action(decision: DecisionTrace) -> dict[str, Any] | None:
    for action in decision.ranked_actions:
        if action.get("index") == decision.chosen_index:
            return action
    return decision.ranked_actions[0] if decision.ranked_actions else None


def _candidate_pokemon_count(game: GameRecord) -> int | None:
    score = game.adjudication_score or {}
    key = f"p{game.candidate_player_index}_pokemon_count"
    value = score.get(key)
    return int(value) if isinstance(value, (int, float)) else None


def _dedupe(labels: list[LossLabel]) -> list[LossLabel]:
    best: dict[tuple[str, int | None], LossLabel] = {}
    for label in labels:
        key = (label.label, label.decision_index)
        current = best.get(key)
        if current is None or label.confidence > current.confidence:
            best[key] = label
    return list(best.values())


__all__ = ["LossLabel", "label_game", "label_games"]
