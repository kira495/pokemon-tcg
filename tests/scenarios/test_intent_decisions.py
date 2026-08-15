"""Effect-resolution continuation scenarios (allocation and discard intent).

Findings P0-3: root actions did not carry intent into follow-up prompts —
Bellowing Thunder discards chose the empty set and Phantom Dive counters fell
to stable index order.  These scenarios pin the decision-level behavior.
"""

from __future__ import annotations

from tests.scenarios.support import (
    real_catalog,
    real_profile,
    run_baseline,
    selection_prompt,
)


def _in_play(card_id, serial, player=0, hp=220, max_hp=220):
    return {
        "id": card_id,
        "serial": serial,
        "playerIndex": player,
        "hp": hp,
        "maxHp": max_hp,
        "appearThisTurn": False,
        "energies": [],
        "energyCards": [],
        "tools": [],
        "preEvolution": [],
    }


def _player(active, bench=()):
    return {
        "active": [active],
        "bench": list(bench),
        "benchMax": 5,
        "hand": [],
        "handCount": 0,
        "deckCount": 30,
        "discard": [],
        "prize": [None] * 6,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def test_counter_allocation_takes_the_knockout_first() -> None:
    # Six counters (60 damage) exactly knock out the damaged bench target;
    # the healthy 200 HP target is only progress.  The knockout must win in
    # both option orders.
    cards, definitions, links = real_catalog()
    for options, ko_index in (
        (
            [
                {"type": 3, "area": 5, "index": 0, "playerIndex": 1},
                {"type": 3, "area": 5, "index": 1, "playerIndex": 1},
            ],
            0,
        ),
        (
            [
                {"type": 3, "area": 5, "index": 1, "playerIndex": 1},
                {"type": 3, "area": 5, "index": 0, "playerIndex": 1},
            ],
            1,
        ),
    ):
        raw = {
            "current": {
                "turn": 5,
                "turnActionCount": 0,
                "yourIndex": 0,
                "firstPlayer": 0,
                "supporterPlayed": False,
                "stadiumPlayed": False,
                "energyAttached": False,
                "retreated": False,
                "result": -1,
                "stadium": [],
                "looking": None,
                "players": [
                    _player(_in_play(121, 1)),
                    _player(
                        _in_play(63, 2, player=1),
                        bench=[
                            _in_play(721, 3, player=1, hp=60, max_hp=130),
                            _in_play(723, 4, player=1, hp=200, max_hp=300),
                        ],
                    ),
                ],
            },
            "select": {
                **selection_prompt(options, context=14),
                "remainDamageCounter": 6,
            },
        }
        _, baseline = run_baseline(
            raw,
            cards=cards,
            definitions=definitions,
            links=links,
            profile=real_profile((121,)),
        )
        # The option at ko_index targets the 60 HP bench slot.
        assert baseline.selected_indices == (ko_index,)
        assert (
            "counters_reach_target_hp"
            in baseline.selected_assessment.reason_codes
        )
