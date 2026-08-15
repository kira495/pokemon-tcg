"""Realized trajectory labels from ordered lake decisions (policy-independent).

These are observational associations along the recorded trajectory, not
counterfactual action values. Opponent responses and later policy choices
confound any causal reading.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pokemon_tcg_ai.replays.lake_paths import TRAJECTORY_LABEL_VERSION


def _state(decision: Mapping[str, Any]) -> dict[str, Any]:
    raw = decision.get("actor_state_json")
    if not isinstance(raw, str) or not raw:
        return {"available": False}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {"available": False}
    return payload if isinstance(payload, dict) else {"available": False}


def _prizes(state: Mapping[str, Any]) -> tuple[int | None, int | None]:
    if not state.get("available"):
        return None, None
    actor = state.get("actor") or {}
    opponent = state.get("opponent") or {}
    return actor.get("prizes_left"), opponent.get("prizes_left")


def label_seat_trajectory(
    decisions: Sequence[Mapping[str, Any]],
    *,
    terminal_reward: float | None,
    winner_seat: int | None,
    seat: int,
) -> list[dict[str, Any]]:
    """Attach realized horizon labels to one seat's ordered decisions."""

    ordered = sorted(
        decisions,
        key=lambda row: (
            int(row.get("decision_seq") or 0),
            int(row.get("step_index") or 0),
        ),
    )
    rows: list[dict[str, Any]] = []
    first_attack_turn: int | None = None
    first_prize_gain_turn: int | None = None
    prev_actor_prizes: int | None = None

    for index, decision in enumerate(ordered):
        state = _state(decision)
        actor_prizes, opp_prizes = _prizes(state)
        turn = decision.get("turn")
        select_type = decision.get("select_type")
        if select_type == "ATTACK" and first_attack_turn is None:
            first_attack_turn = turn if isinstance(turn, int) else None
        if (
            isinstance(actor_prizes, int)
            and isinstance(prev_actor_prizes, int)
            and actor_prizes < prev_actor_prizes
            and first_prize_gain_turn is None
        ):
            first_prize_gain_turn = turn if isinstance(turn, int) else None
        if isinstance(actor_prizes, int):
            prev_actor_prizes = actor_prizes

        def horizon_delta(target_index: int | None) -> dict[str, Any]:
            if target_index is None or target_index >= len(ordered):
                return {
                    "available": False,
                    "prize_change": None,
                    "prize_lead": None,
                    "turns_ahead": None,
                }
            future = _state(ordered[target_index])
            future_actor, future_opp = _prizes(future)
            prize_change = None
            prize_lead = None
            if isinstance(actor_prizes, int) and isinstance(future_actor, int):
                prize_change = actor_prizes - future_actor
            if isinstance(future_actor, int) and isinstance(future_opp, int):
                prize_lead = future_opp - future_actor
            turns_ahead = None
            if isinstance(turn, int) and isinstance(ordered[target_index].get("turn"), int):
                turns_ahead = ordered[target_index]["turn"] - turn
            return {
                "available": True,
                "prize_change": prize_change,
                "prize_lead": prize_lead,
                "turns_ahead": turns_ahead,
            }

        # Approximate semantic horizons using later decisions of the same seat.
        next_own = index + 1 if index + 1 < len(ordered) else None
        end_next_own = None
        if next_own is not None:
            # end of next own turn ≈ last decision sharing that turn number
            next_turn = ordered[next_own].get("turn")
            end_next_own = next_own
            for cursor in range(next_own, len(ordered)):
                if ordered[cursor].get("turn") != next_turn:
                    break
                end_next_own = cursor

        terminal_outcome = None
        if winner_seat is None and terminal_reward == 0:
            terminal_outcome = 0.0
        elif winner_seat is not None:
            terminal_outcome = 1.0 if winner_seat == seat else -1.0
        elif terminal_reward is not None:
            terminal_outcome = float(terminal_reward)

        rows.append(
            {
                "decision_id": decision.get("decision_id"),
                "episode_id": decision.get("episode_id"),
                "seat": seat,
                "decision_seq": decision.get("decision_seq"),
                "label_version": TRAJECTORY_LABEL_VERSION,
                "label_kind": "realized_trajectory",
                "not_counterfactual_action_value": True,
                "actor_prizes_left": actor_prizes,
                "opponent_prizes_left": opp_prizes,
                "prize_lead": (
                    None
                    if actor_prizes is None or opp_prizes is None
                    else opp_prizes - actor_prizes
                ),
                "bench_count": (state.get("actor") or {}).get("bench_count"),
                "active_card_id": ((state.get("actor") or {}).get("active") or {}).get(
                    "card_id"
                ),
                "turns_to_first_attack": (
                    None
                    if first_attack_turn is None or not isinstance(turn, int)
                    else max(0, first_attack_turn - turn)
                ),
                "turns_to_first_prize": (
                    None
                    if first_prize_gain_turn is None or not isinstance(turn, int)
                    else max(0, first_prize_gain_turn - turn)
                ),
                "turns_to_terminal": len(ordered) - index - 1,
                "next_decision": horizon_delta(next_own),
                "end_of_next_own_turn": horizon_delta(end_next_own),
                "terminal": {
                    "available": terminal_outcome is not None,
                    "actor_outcome": terminal_outcome,
                    "winner_seat": winner_seat,
                },
            }
        )
    return rows


__all__ = ["label_seat_trajectory"]
