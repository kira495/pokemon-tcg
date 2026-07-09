"""Aggregate matchup and run metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean
from typing import Any

from research import SCHEMA_VERSION
from research.analysis.loss_taxonomy import LossLabel
from research.stores.trace_store import DecisionTrace, GameRecord


SCORE_NAMES = (
    "forced_action_priority",
    "wins_now",
    "takes_prize",
    "kos_opp_active",
    "attacks_with_lethal",
    "prevents_loss",
    "guards_against_board_wipe",
    "creates_attack_backup",
    "convert_pressure_attack",
    "not_end_turn",
    "active_attach_enables_attack",
    "plays_hand_refresh_when_hand_is_bad",
    "plays_targeted_search_when_needed",
    "develops_board_when_needed",
    "plays_simple_draw_when_needed",
    "bench_attach_creates_ready_backup",
    "bench_attach_creates_near_backup",
    "safe_retreat",
    "avoids_wasting_once_per_turn_resource",
    "attacks_productively",
)


def build_metrics(
    run_id: str,
    games: list[GameRecord],
    decisions: list[DecisionTrace],
    labels: list[LossLabel],
) -> dict[str, Any]:
    total = len(games)
    result_counts = Counter(game.candidate_result for game in games)
    label_counts = Counter(label.label for label in labels)
    candidate_decisions = [d for d in decisions if _game_for_decision(games, d) and d.player_index == _game_for_decision(games, d).candidate_player_index]
    score_stats = _score_stats(candidate_decisions)
    prize_stats = _prize_stats(games)

    metrics = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "scheduled_games": total,
        "completed_games": sum(1 for game in games if game.candidate_result != "runner_error"),
        "candidate_results": dict(sorted(result_counts.items())),
        "clean_win_rate": _rate(result_counts["clean_win"], total),
        "clean_loss_rate": _rate(result_counts["clean_loss"], total),
        "our_error_rate": _rate(result_counts["our_error"], total),
        "opponent_error_rate": _rate(result_counts["opponent_error"], total),
        "runner_error_rate": _rate(result_counts["runner_error"], total),
        "unknown_result_rate": _rate(result_counts["unknown"], total),
        "adjudicated_win_rate": _rate(
            sum(1 for game in games if game.adjudicated_result == "candidate_adjudicated_win"),
            total,
        ),
        "avg_prizes_taken": prize_stats["avg_prizes_taken"],
        "avg_prizes_allowed": prize_stats["avg_prizes_allowed"],
        "avg_turns_to_win": None,
        "avg_turns_to_loss": None,
        "avg_steps_to_clean_win": _avg_steps(games, "clean_win"),
        "avg_steps_to_clean_loss": _avg_steps(games, "clean_loss"),
        "missed_lethal_count": label_counts["MISSED_LETHAL"],
        "missed_final_prize_count": label_counts["MISSED_PRIZE"],
        "board_wipe_losses": label_counts["LOST_TO_BOARD_WIPE"],
        "dead_hand_losses": label_counts["HAND_DEADLOCK"],
        "bad_discard_suspects": label_counts["BAD_DISCARD"],
        "bad_promote_suspects": label_counts["BAD_PROMOTION"],
        "bad_search_pick_suspects": label_counts["BAD_SEARCH_PICK"],
        "unknown_action_kind_count": _unknown_action_count(candidate_decisions),
        "unknown_context_count": _unknown_context_count(candidate_decisions),
        "policy_tie_rate": score_stats["policy_tie_rate"],
        "near_tie_rate": score_stats["near_tie_rate"],
        "top_score_first_diff_index_counts": score_stats["first_diff_index_counts"],
        "top_score_first_diff_name_counts": score_stats["first_diff_name_counts"],
        "top_score_first_diff_abs_margin_avg": score_stats["first_diff_abs_margin_avg"],
        "replay_derived_metrics_available": prize_stats["available"],
        "matchups": matchup_metrics(games),
        "loss_label_counts": dict(sorted(label_counts.items())),
    }
    return metrics


def matchup_metrics(games: list[GameRecord]) -> list[dict[str, Any]]:
    groups: dict[str, list[GameRecord]] = defaultdict(list)
    for game in games:
        groups[str(game.opponent_agent or "unknown")].append(game)
    rows: list[dict[str, Any]] = []
    for opponent, items in sorted(groups.items()):
        counts = Counter(game.candidate_result for game in items)
        total = len(items)
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "opponent": opponent,
                "games": total,
                "clean_win_rate": _rate(counts["clean_win"], total),
                "clean_loss_rate": _rate(counts["clean_loss"], total),
                "our_error_rate": _rate(counts["our_error"], total),
                "opponent_error_rate": _rate(counts["opponent_error"], total),
                "unknown_result_rate": _rate(counts["unknown"], total),
                "runner_error_rate": _rate(counts["runner_error"], total),
                "candidate_results": dict(sorted(counts.items())),
            }
        )
    return rows


def _score_stats(decisions: list[DecisionTrace]) -> dict[str, Any]:
    exact_ties = 0
    near_ties = 0
    first_diff_counts: Counter[int | str] = Counter()
    first_diff_name_counts: Counter[str] = Counter()
    margins: list[float] = []
    comparable = 0
    for decision in decisions:
        ranked = decision.ranked_actions
        if len(ranked) < 2:
            continue
        top_score = ranked[0].get("score")
        second_score = ranked[1].get("score")
        if not isinstance(top_score, list) or not isinstance(second_score, list):
            continue
        comparable += 1
        diff = _first_diff(top_score, second_score)
        if diff is None:
            exact_ties += 1
            near_ties += 1
            continue
        index, top_value, second_value = diff
        margin = abs(float(top_value) - float(second_value))
        if margin <= 0.001:
            near_ties += 1
        first_diff_counts[index] += 1
        if index < len(SCORE_NAMES):
            first_diff_name_counts[SCORE_NAMES[index]] += 1
        margins.append(margin)
    return {
        "policy_tie_rate": _rate(exact_ties, comparable),
        "near_tie_rate": _rate(near_ties, comparable),
        "first_diff_index_counts": {str(k): v for k, v in sorted(first_diff_counts.items(), key=lambda item: str(item[0]))},
        "first_diff_name_counts": dict(sorted(first_diff_name_counts.items())),
        "first_diff_abs_margin_avg": round(mean(margins), 6) if margins else None,
    }


def _first_diff(top_score: list[Any], second_score: list[Any]) -> tuple[int, float, float] | None:
    for index, (top_value, second_value) in enumerate(zip(top_score, second_score, strict=False)):
        if top_value != second_value:
            try:
                return index, float(top_value), float(second_value)
            except (TypeError, ValueError):
                return index, 0.0, 0.0
    return None


def _prize_stats(games: list[GameRecord]) -> dict[str, Any]:
    taken: list[float] = []
    allowed: list[float] = []
    for game in games:
        score = game.adjudication_score or {}
        candidate_left = score.get(f"p{game.candidate_player_index}_prizes_left")
        opponent_left = score.get(f"p{game.opponent_player_index}_prizes_left")
        if isinstance(candidate_left, (int, float)):
            taken.append(6.0 - float(candidate_left))
        if isinstance(opponent_left, (int, float)):
            allowed.append(6.0 - float(opponent_left))
    return {
        "available": bool(taken or allowed),
        "avg_prizes_taken": round(mean(taken), 3) if taken else None,
        "avg_prizes_allowed": round(mean(allowed), 3) if allowed else None,
    }


def _avg_steps(games: list[GameRecord], result: str) -> float | None:
    values = [game.steps for game in games if game.candidate_result == result and game.steps is not None]
    return round(mean(values), 3) if values else None


def _unknown_action_count(decisions: list[DecisionTrace]) -> int:
    return sum(1 for decision in decisions for action in decision.ranked_actions if action.get("kind") == "unknown")


def _unknown_context_count(decisions: list[DecisionTrace]) -> int:
    return sum(1 for decision in decisions if decision.context in {None, -1, "-1"})


def _game_for_decision(games: list[GameRecord], decision: DecisionTrace) -> GameRecord | None:
    for game in games:
        if game.game_id == decision.game_id:
            return game
    return None


def _rate(count: int | float, total: int) -> float | None:
    return round(float(count) / total, 6) if total else None


__all__ = ["build_metrics", "matchup_metrics"]
