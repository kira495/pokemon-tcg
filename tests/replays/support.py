"""Synthetic episode fixtures for replay tests."""

from __future__ import annotations

from typing import Any

from pokemon_tcg_ai.models import CardDefinition

DECK_0 = [10] * 4 + [11] * 4 + [12] * 52
DECK_1 = [20] * 4 + [21] * 4 + [22] * 52


def card(card_id: int, name: str) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        name=name,
        stage_label="",
        rule="",
        category="Pokemon",
        previous_stage="",
        hp=100,
        card_type="Fire",
        weakness="",
        resistance="",
        retreat=1,
    )


def card_table() -> dict[int, CardDefinition]:
    return {
        10: card(10, "Dragapult ex"),
        11: card(11, "Great Tusk"),
        12: card(12, "Filler"),
        20: card(20, "Great Tusk"),
        21: card(21, "Crustle"),
        22: card(22, "Other Filler"),
    }


def _entry(
    *,
    action: Any = None,
    select: Any = None,
    turn: int | None = None,
    first_player: int | None = None,
    status: str = "ACTIVE",
    reward: Any = 0,
) -> dict[str, Any]:
    observation: dict[str, Any] = {}
    current: dict[str, Any] = {}
    if turn is not None:
        current["turn"] = turn
    if first_player is not None:
        current["firstPlayer"] = first_player
    if current:
        observation["current"] = current
    if select is not None:
        observation["select"] = select
    return {
        "action": action,
        "observation": observation,
        "status": status,
        "reward": reward,
    }


def _select(option_count: int, select_type: str = "PlayOption") -> dict:
    return {
        "type": select_type,
        "context": "TurnAction",
        "option": [{"kind": i} for i in range(option_count)],
        "min": 1,
        "max": 1,
    }


def synthetic_episode(
    *,
    rewards: tuple[Any, Any] = (1, -1),
    include_second_decision: bool = True,
) -> dict[str, Any]:
    """Five-step episode exercising the t -> t+1 alignment.

    - step 0: deck prompts (``select`` absent), no actions yet
    - step 1: both seats record their 60-card deck action
    - step 2: seat 0 sees a 3-option prompt
    - step 3: seat 0's chosen action [2]; seat 1 sees a 2-option prompt
    - step 4: seat 1's chosen action [5] (out of range), terminal
    """

    steps = [
        [
            _entry(first_player=1, turn=0),
            _entry(first_player=1, turn=0),
        ],
        [
            _entry(action=list(DECK_0), turn=0),
            _entry(action=list(DECK_1), turn=0),
        ],
        [
            _entry(select=_select(3), turn=1),
            _entry(turn=1),
        ],
        [
            _entry(action=[2], turn=1),
            _entry(
                select=_select(2, "AttackOption")
                if include_second_decision
                else None,
                turn=2,
            ),
        ],
        [
            _entry(status="DONE", reward=rewards[0], turn=2),
            _entry(
                action=[5] if include_second_decision else None,
                status="DONE",
                reward=rewards[1],
                turn=2,
            ),
        ],
    ]
    return {
        "steps": steps,
        "rewards": list(rewards),
        "agents": [
            {
                "teamName": "alpha-team",
                "submissionId": 111,
                "teamId": 1,
                "updatedScore": 1042.0,
            },
            {
                "teamName": "beta-team",
                "submissionId": 222,
                "teamId": 2,
                "updatedScore": 873.5,
            },
        ],
        "configuration": {"episodeSteps": 10_000},
    }
