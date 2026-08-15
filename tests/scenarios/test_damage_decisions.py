"""Scaling-attack decision scenarios pinned from discovery-v1 losses.

Arena job 1e83d2aa0c78... decision 18: Bellowing Thunder (legal, 3 Energy
attached) was tagged unproductive and scored 0, so Burst Roar's flat
information bonus won and the policy looped draw resets seven times in one
loss.  These scenarios assert the baseline decision with the real cards.
"""

from __future__ import annotations

from tests.scenarios.support import (
    real_catalog,
    real_profile,
    run_baseline,
    selection_prompt,
)


def _in_play(card_id, serial, player=0, energy_ids=(), hp=220, max_hp=220):
    return {
        "id": card_id,
        "serial": serial,
        "playerIndex": player,
        "hp": hp,
        "maxHp": max_hp,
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


def _player(active, deck_count=30, hand=()):
    return {
        "active": [active],
        "bench": [],
        "benchMax": 5,
        "hand": [
            {"id": card_id, "serial": 800 + index, "playerIndex": 0}
            for index, card_id in enumerate(hand)
        ],
        "handCount": len(hand),
        "deckCount": deck_count,
        "discard": [],
        "prize": [None] * 6,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _raging_bolt_raw(options):
    return {
        "current": {
            # Odd turn with firstPlayer 0 keeps PLAYER_0 as the turn player,
            # so the attack states are "current" rather than "next".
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
                _player(_in_play(63, 1, energy_ids=(2, 2, 3))),
                _player(_in_play(121, 2, player=1)),
            ],
        },
        "select": selection_prompt(options),
    }


def _run(options):
    cards, definitions, links = real_catalog()
    return run_baseline(
        _raging_bolt_raw(options),
        cards=cards,
        definitions=definitions,
        links=links,
        profile=real_profile((63,)),
    )


def _run_with_hand(options, *, hand):
    cards, definitions, links = real_catalog()
    raw = _raging_bolt_raw(list(options))
    raw["current"]["players"][0]["hand"] = list(hand)
    raw["current"]["players"][0]["handCount"] = len(hand)
    return run_baseline(
        raw,
        cards=cards,
        definitions=definitions,
        links=links,
        profile=real_profile((63,)),
    )


def test_scaling_attack_beats_draw_reset_loop() -> None:
    # Bellowing Thunder (attack_id 72) with three attached Energy is worth
    # ~210 damage; Burst Roar (attack_id 71) is a hand reset.  The pre-fix
    # baseline chose Burst Roar seven times in the recorded loss.
    for options, thunder_index in (
        ([{"type": 13, "attackId": 72}, {"type": 13, "attackId": 71}], 0),
        ([{"type": 13, "attackId": 71}, {"type": 13, "attackId": 72}], 1),
    ):
        _, baseline = _run(options)
        assert baseline.selected_indices == (thunder_index,)
        assert "productive_attack" in baseline.selected_assessment.role_tags


def test_setup_happens_before_the_attack_closes_the_turn() -> None:
    # Attacking ends the turn, so a free energy attachment must come first;
    # the preserved attack line still wins once no setup value remains.
    _, baseline = _run_with_hand(
        [
            {"type": 13, "attackId": 72},
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 4,
                "inPlayIndex": 0,
            },
            {"type": 14},
        ],
        hand=({"id": 2, "serial": 800, "playerIndex": 0},),
    )
    assert baseline.selected_indices == (1,)
    assert (
        "attack_line_preserved"
        in baseline.selected_assessment.role_tags
    )


def test_hand_reset_value_scales_with_replacement_waste() -> None:
    # Burst Roar discards the hand to draw six.  With five cards in hand the
    # net gain is one card, so the information value must be a fraction of
    # the old flat 0.65 bonus that powered the draw-reset loop.
    _, baseline = _run_with_hand(
        [{"type": 13, "attackId": 71}, {"type": 14}],
        hand=tuple(
            {"id": 2, "serial": 800 + index, "playerIndex": 0}
            for index in range(5)
        ),
    )
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }
    information = next(
        component
        for component in by_selection[(0,)].components
        if component.code == "information_gain"
    )
    assert 0.0 < information.value < 0.2


def test_scaling_attack_beats_end_of_turn() -> None:
    _, baseline = _run(
        [{"type": 13, "attackId": 72}, {"type": 14}],
    )
    assert baseline.selected_indices == (0,)
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }
    assert (
        "productive_attack_available_before_end"
        in by_selection[(1,)].reason_codes
    )
