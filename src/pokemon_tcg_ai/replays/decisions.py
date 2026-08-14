"""Pure extraction over a single raw episode JSON document.

Episode layout (established across competitor notebooks and the official
daily datasets): ``steps[t]`` is a two-seat list of
``{action, reward, info, observation, status}``; terminal ``rewards`` are
``[r0, r1]``.  The action chosen for the observation shown at step ``t`` is
recorded at step ``t + 1`` — the off-by-one documented in
``notebook_splits/inui0702-de-blind-your-agent-ground-truth-w-l-from-
replays`` (cell 11), which this module owns for the whole project.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DECK_SIZE = 60


def _seat_entry(step: Sequence[Any], seat: int) -> Mapping[str, Any] | None:
    if not isinstance(step, Sequence) or len(step) <= seat:
        return None
    entry = step[seat]
    return entry if isinstance(entry, Mapping) else None


def _observation(entry: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if entry is None:
        return {}
    observation = entry.get("observation")
    return observation if isinstance(observation, Mapping) else {}


def _is_deck_action(action: Any) -> bool:
    return (
        isinstance(action, Sequence)
        and not isinstance(action, (str, bytes))
        and len(action) == DECK_SIZE
        and all(
            isinstance(card, int) and not isinstance(card, bool)
            for card in action
        )
    )


def extract_decklists(
    steps: Sequence[Any],
) -> tuple[list[int] | None, list[int] | None]:
    """Return each seat's submitted 60-card list, if recorded.

    The deck is the first 60-length integer action a seat records
    (adapted from ``llccqq624-ptcg-replay-data-miner`` ``extract_decks``).
    """

    decks: list[list[int] | None] = [None, None]
    for step in steps:
        for seat in (0, 1):
            if decks[seat] is not None:
                continue
            entry = _seat_entry(step, seat)
            if entry is None:
                continue
            action = entry.get("action")
            if _is_deck_action(action):
                decks[seat] = [int(card) for card in action]
        if decks[0] is not None and decks[1] is not None:
            break
    return decks[0], decks[1]


def winner_seat_from_rewards(rewards: Sequence[Any]) -> int | None:
    """Map terminal ``[r0, r1]`` to the winning seat, None on a draw."""

    if len(rewards) != 2:
        return None
    try:
        first, second = (float(value) for value in rewards)
    except (TypeError, ValueError):
        return None
    if first > second:
        return 0
    if second > first:
        return 1
    return None


def first_player_seat(steps: Sequence[Any]) -> int | None:
    """Read ``current.firstPlayer`` from the earliest observation."""

    for step in steps[:4]:
        for seat in (0, 1):
            current = _observation(_seat_entry(step, seat)).get("current")
            if isinstance(current, Mapping):
                first_player = current.get("firstPlayer")
                if first_player in (0, 1):
                    return int(first_player)
    return None


@dataclass(frozen=True, kw_only=True)
class RecordedDecision:
    """One (observation prompt, recorded action) pair for one seat."""

    step_index: int
    seat: int
    turn: int | None
    select_type: str | None
    select_context: str | None
    option_count: int
    chosen_indices: tuple[int, ...]
    chosen_in_range: bool


def iter_recorded_decisions(
    episode: Mapping[str, Any],
) -> Iterator[RecordedDecision]:
    """Yield every decodable decision in the episode, both seats.

    A decision requires an actionable ``select`` at step ``t`` and a
    non-deck list action recorded for the same seat at ``t + 1``.  The
    final step can never yield (there is no ``t + 1``), and deck
    submissions are excluded by construction (their prompt has no
    ``select``).
    """

    steps = episode.get("steps")
    if not isinstance(steps, Sequence):
        return
    for step_index in range(len(steps) - 1):
        for seat in (0, 1):
            entry = _seat_entry(steps[step_index], seat)
            observation = _observation(entry)
            select = observation.get("select")
            if not isinstance(select, Mapping):
                continue
            following = _seat_entry(steps[step_index + 1], seat)
            action = following.get("action") if following else None
            if (
                not isinstance(action, Sequence)
                or isinstance(action, (str, bytes))
                or not action
                or _is_deck_action(action)
            ):
                continue
            try:
                chosen = tuple(int(value) for value in action)
            except (TypeError, ValueError):
                continue
            options = select.get("option")
            option_count = (
                len(options) if isinstance(options, Sequence) else 0
            )
            current = observation.get("current")
            turn = (
                current.get("turn")
                if isinstance(current, Mapping)
                else None
            )
            select_type = select.get("type")
            context = select.get("context")
            yield RecordedDecision(
                step_index=step_index,
                seat=seat,
                turn=turn if isinstance(turn, int) else None,
                select_type=(
                    str(select_type) if select_type is not None else None
                ),
                select_context=(
                    str(context) if context is not None else None
                ),
                option_count=option_count,
                chosen_indices=chosen,
                chosen_in_range=all(
                    0 <= index < option_count for index in chosen
                ),
            )


def _agent_metadata(episode: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Best-effort per-seat agent metadata across known episode shapes."""

    agents = episode.get("agents")
    seats: list[dict[str, Any]] = [{}, {}]
    if isinstance(agents, Sequence):
        for index, agent in enumerate(agents[:2]):
            if isinstance(agent, Mapping):
                seats[index] = {
                    "submission_id": agent.get("submissionId"),
                    "team_id": agent.get("teamId"),
                    "team_name": agent.get("teamName"),
                    "initial_score": agent.get("initialScore"),
                    "updated_score": agent.get("updatedScore"),
                    "reward": agent.get("reward"),
                }
    info = episode.get("info")
    if isinstance(info, Mapping):
        team_names = info.get("TeamNames")
        if isinstance(team_names, Sequence):
            for index, name in enumerate(team_names[:2]):
                seats[index].setdefault("team_name", name)
    return seats


def episode_summary(
    episode_id: str,
    episode: Mapping[str, Any],
) -> dict[str, Any]:
    """One flat metadata row for the episodes table (no card knowledge)."""

    steps = episode.get("steps")
    steps = steps if isinstance(steps, Sequence) else ()
    rewards = episode.get("rewards")
    rewards = rewards if isinstance(rewards, Sequence) else ()
    deck_0, deck_1 = extract_decklists(steps)
    decision_counts = [0, 0]
    in_range = 0
    total = 0
    for decision in iter_recorded_decisions(episode):
        decision_counts[decision.seat] += 1
        total += 1
        in_range += decision.chosen_in_range
    agents = _agent_metadata(episode)
    return {
        "episode_id": str(episode_id),
        "step_count": len(steps),
        "rewards": [
            None if value is None else float(value) for value in rewards
        ],
        "winner_seat": winner_seat_from_rewards(rewards),
        "first_player_seat": first_player_seat(steps),
        "deck_0": deck_0,
        "deck_1": deck_1,
        "decision_count_0": decision_counts[0],
        "decision_count_1": decision_counts[1],
        "decisions_in_range": in_range,
        "decisions_total": total,
        "agents": agents,
    }


__all__ = [
    "DECK_SIZE",
    "RecordedDecision",
    "episode_summary",
    "extract_decklists",
    "first_player_seat",
    "iter_recorded_decisions",
    "winner_seat_from_rewards",
]
