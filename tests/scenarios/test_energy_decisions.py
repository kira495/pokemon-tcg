"""Energy-targeting scenarios pinned from discovery-v1 findings (P1).

The old planner chose its target attack by fewest missing Energy, so a
low-value one-Energy attack eclipsed a two-Energy knockout route (the Raging
Bolt loss advanced Burst Roar before Bellowing Thunder's requirement).  The
attachment value now scales with the route's prize pressure, and only a
knockout-reaching route earns the bonus that crosses a completion gap.
"""

from __future__ import annotations

from tests.scenarios.support import (
    real_catalog,
    real_profile,
    run_baseline,
    selection_prompt,
)


def _in_play(card_id, serial, player=0, energy_ids=(), hp=220, max_hp=None):
    return {
        "id": card_id,
        "serial": serial,
        "playerIndex": player,
        "hp": hp,
        "maxHp": max_hp or hp,
        "appearThisTurn": False,
        "energies": [0] * len(energy_ids),
        "energyCards": [
            {
                "id": energy_id,
                "serial": 100 + serial * 10 + index,
                "playerIndex": player,
            }
            for index, energy_id in enumerate(energy_ids)
        ],
        "tools": [],
        "preEvolution": [],
    }


def test_knockout_route_outranks_cheap_attack_completion() -> None:
    # Hand: one basic Energy.  Attach to the active Kyogre (its Riptide is a
    # knockout route: 20x eight Water in discard = 160 vs 140 HP) versus the
    # bench Dragapult (Jet Headbutt, 70 into 140 HP - half pressure).  The
    # knockout route must win the attachment in both option orders.
    cards, definitions, links = real_catalog()
    for options, ko_index in (
        (
            [
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 4,
                    "inPlayIndex": 0,
                },
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 5,
                    "inPlayIndex": 0,
                },
            ],
            0,
        ),
        (
            [
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 5,
                    "inPlayIndex": 0,
                },
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 4,
                    "inPlayIndex": 0,
                },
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
                    {
                        "active": [_in_play(721, 1)],
                        "bench": [_in_play(121, 3)],
                        "benchMax": 5,
                        "hand": [{"id": 3, "serial": 800, "playerIndex": 0}],
                        "handCount": 1,
                        "deckCount": 30,
                        "discard": [
                            {"id": 3, "serial": 900 + index, "playerIndex": 0}
                            for index in range(8)
                        ],
                        "prize": [None] * 6,
                        "poisoned": False,
                        "burned": False,
                        "asleep": False,
                        "paralyzed": False,
                        "confused": False,
                    },
                    {
                        "active": [
                            _in_play(63, 2, player=1, hp=140, max_hp=240)
                        ],
                        "bench": [],
                        "benchMax": 5,
                        "hand": None,
                        "handCount": 4,
                        "deckCount": 30,
                        "discard": [],
                        "prize": [None] * 6,
                        "poisoned": False,
                        "burned": False,
                        "asleep": False,
                        "paralyzed": False,
                        "confused": False,
                    },
                ],
            },
            "select": selection_prompt(options),
        }
        _, baseline = run_baseline(
            raw,
            cards=cards,
            definitions=definitions,
            links=links,
            profile=real_profile((721, 121)),
        )
        assert baseline.selected_indices == (ko_index,)
