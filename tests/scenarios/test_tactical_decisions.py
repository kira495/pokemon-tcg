"""Tactical and board-choice scenarios from the design baseline."""

from __future__ import annotations

from dataclasses import replace

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.heuristics.baseline import run_heuristic_baseline
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    CardTrait,
    EnergyType,
    PlayerIndex,
)
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.search.engine import SearchEngine
from pokemon_tcg_ai.search.trace import SearchOutcome

from tests.heuristics import test_planners as planner_fixtures
from tests.heuristics import test_strategic_phase2 as phase2_fixtures
from tests.search import test_engine as search_fixtures

from .support import (
    SelectionOutcomeArena,
    real_catalog,
    real_profile,
    run_baseline,
    selection_prompt,
    synthetic_profile,
    world_batch,
)


def test_guaranteed_lethal_is_taken_before_additional_setup():
    cards, definitions, links = planner_fixtures._definitions()
    raw = planner_fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 5,
                "inPlayIndex": 0,
            },
        ]
    )
    raw["current"]["players"][1]["active"][0]["hp"] = 30
    raw["current"]["players"][0]["prize"] = [None]
    parsed, baseline = run_baseline(
        raw,
        cards=cards,
        definitions=definitions,
        links=links,
    )

    assert baseline.selected_indices == (0,)
    assert "visible_knockout_pressure" in baseline.selected_assessment.role_tags

    arena = SelectionOutcomeArena(
        links,
        lambda _world, selected: 0 if selected == (0,) else 1,
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=baseline.strategic_state.controlled_deck_profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=search_fixtures._config(),
    )
    searched = engine.search(
        parsed,
        baseline=baseline,
        worlds=world_batch(
            baseline.strategic_state.controlled_deck_profile
        ),
    )

    assert searched.selected_indices == (0,)
    assert searched.trace.outcome == SearchOutcome.HEURISTIC_RETAINED
    assert {
        leaf.tactical_oracle_fact
        for leaf in searched.trace.leaf_evaluations
        if leaf.candidate_id == baseline.selected_candidate.candidate_id
    } == {"immediate_legal_winning_line"}
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_productive_attack_is_chosen_over_end():
    raw = planner_fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {"type": 14},
        ]
    )
    _, baseline = run_baseline(raw)
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }

    assert baseline.selected_indices == (0,)
    assert "productive_attack" in baseline.selected_assessment.role_tags
    assert by_selection[(0,)].total_score > by_selection[(1,)].total_score
    assert "productive_attack_available_before_end" in (
        by_selection[(1,)].reason_codes
    )


def test_immediate_no_board_survival_benches_a_body():
    cards, definitions, links = real_catalog()
    raw = phase2_fixtures._raw_observation()
    raw["current"]["players"][0]["active"][0]["energies"] = []
    raw["current"]["players"][0]["active"][0]["energyCards"] = []
    raw["current"]["players"][0]["bench"] = []
    raw["current"]["players"][0]["hand"] = [
        phase2_fixtures._card(76, 104, 0)
    ]
    raw["current"]["players"][0]["handCount"] = 1
    raw["select"] = selection_prompt(
        [
            {"type": 7, "index": 0},
            {"type": 14},
        ]
    )
    parsed = parse_observation(raw, definition_index=links)
    profile = real_profile((2, 31, 46, 76))
    baseline = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )

    assert baseline.selected_indices == (0,)
    assert "bench_development" in baseline.selected_assessment.role_tags
    survival_plans = {
        plan.plan_id
        for plan in baseline.strategic_state.plans
        if plan.kind.value == "survive_opponent_reply"
    }
    assert survival_plans
    assert survival_plans.intersection(
        baseline.selected_assessment.plans_enabled
    )


def test_zero_damage_lock_requires_movement():
    cards, _, _ = planner_fixtures._definitions()
    zero_attack = replace(
        cards[100].attacks[0],
        damage="0",
        base_damage=0,
    )
    cards = {
        **cards,
        100: replace(cards[100], attacks=(zero_attack,)),
    }
    definitions = build_card_definition_index(cards)
    links = build_definition_link_index(definitions)
    raw = planner_fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {"type": 12},
        ]
    )
    profile = synthetic_profile(
        cards,
        own_card_ids=(100, 101, 300),
        label="zero-damage-lock",
    )
    _, baseline = run_baseline(
        raw,
        cards=cards,
        definitions=definitions,
        links=links,
        profile=profile,
    )
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }

    assert baseline.selected_indices == (1,)
    assert "escape_lock" in baseline.selected_assessment.role_tags
    assert "unproductive_attack" in by_selection[(0,)].role_tags
    assert by_selection[(1,)].total_score > by_selection[(0,)].total_score


def test_energy_goes_to_current_attacker_before_next_attacker():
    raw = planner_fixtures._raw_main(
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
        ]
    )
    own = raw["current"]["players"][0]
    own["active"][0]["energies"] = []
    own["active"][0]["energyCards"] = []
    raw["current"]["retreated"] = True
    _, baseline = run_baseline(raw)
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }

    assert baseline.selected_indices == (0,)
    assert "current_attacker_energy" in by_selection[(0,)].role_tags
    assert "next_attacker_energy" in by_selection[(1,)].role_tags
    assert by_selection[(0,)].total_score > by_selection[(1,)].total_score


def test_promotion_prefers_attacker_over_wall_pivot_and_low_prize_body():
    base_cards, _, _ = planner_fixtures._definitions()
    cards = {
        **base_cards,
        102: replace(
            planner_fixtures._pokemon(
                102,
                "Ready Attacker ex",
                damage=150,
                cost=(EnergyType.FIRE,),
                retreat=1,
            ),
            hp=100,
            traits=frozenset({CardTrait.EX}),
        ),
        103: replace(
            planner_fixtures._pokemon(
                103,
                "Wall ex",
                damage=0,
                cost=(EnergyType.COLORLESS,),
                retreat=3,
            ),
            hp=300,
            traits=frozenset({CardTrait.EX}),
        ),
        104: replace(
            planner_fixtures._pokemon(
                104,
                "Pivot ex",
                damage=0,
                cost=(EnergyType.COLORLESS,),
                retreat=0,
            ),
            hp=100,
            traits=frozenset({CardTrait.EX}),
        ),
        105: replace(
            planner_fixtures._pokemon(
                105,
                "Low Prize Body",
                damage=0,
                cost=(EnergyType.COLORLESS,),
                retreat=1,
            ),
            hp=100,
        ),
    }
    definitions = build_card_definition_index(cards)
    links = build_definition_link_index(definitions)
    profile = synthetic_profile(
        cards,
        own_card_ids=(100, 102, 103, 104, 105, 300),
        label="promotion-modes",
    )
    subcases = (
        ("attack-now", 1, True, (100, 300, 100, 100), 6, 0),
        ("survive-reply", 2, True, (100, 300, 100, 100), 6, 1),
        ("free-pivot", 1, False, (40, 20, 100, 100), 6, 2),
        ("single-prize-exchange", 2, False, (100, 300, 100, 100), 2, 3),
    )
    role_owner = {
        "attack_ready_promotion": 0,
        "survivor": 1,
        "free_pivot": 2,
        "low_prize_liability": 3,
    }
    for (
        label,
        turn,
        attacker_ready,
        remaining_hp,
        opponent_prizes,
        expected_index,
    ) in subcases:
        raw = planner_fixtures._raw_main([])
        raw["current"]["turn"] = turn
        raw["current"]["players"][0]["active"] = []
        raw["current"]["players"][0]["bench"] = [
            planner_fixtures._in_play(102, 2, energy=attacker_ready),
            planner_fixtures._in_play(103, 3),
            planner_fixtures._in_play(104, 4),
            planner_fixtures._in_play(105, 5),
        ]
        if attacker_ready:
            raw["current"]["players"][0]["bench"][0]["energies"] = [2]
        for index, hp in enumerate(remaining_hp):
            pokemon = raw["current"]["players"][0]["bench"][index]
            pokemon["hp"] = hp
            pokemon["maxHp"] = cards[102 + index].hp
        raw["current"]["players"][1]["prize"] = [
            None
        ] * opponent_prizes
        raw["select"] = selection_prompt(
            [
                {
                    "type": 3,
                    "area": 5,
                    "index": index,
                    "playerIndex": 0,
                }
                for index in range(4)
            ],
            select_type=1,
            context=4,
        )
        _, baseline = run_baseline(
            raw,
            cards=cards,
            definitions=definitions,
            links=links,
            profile=profile,
        )
        by_selection = {
            assessment.candidate.selected_indices: assessment
            for assessment in baseline.assessments
        }

        assert baseline.selected_indices == (expected_index,), label
        if label == "attack-now":
            for role, owner in role_owner.items():
                tagged = {
                    selection[0]
                    for selection, assessment in by_selection.items()
                    if role in assessment.role_tags
                }
                assert tagged == {owner}, role


def test_gust_selects_lethal_prize_threat_energy_and_stall_targets():
    cards, _, _ = planner_fixtures._definitions()
    cards = {
        **cards,
        201: planner_fixtures._pokemon(
            201,
            "Lethal Target",
            damage=20,
            cost=(EnergyType.COLORLESS,),
        ),
        202: replace(
            planner_fixtures._pokemon(
                202,
                "Prize Route ex",
                damage=40,
                cost=(EnergyType.COLORLESS,),
                retreat=2,
            ),
            hp=240,
            traits=frozenset({CardTrait.EX}),
        ),
        203: planner_fixtures._pokemon(
            203,
            "Ready Threat",
            damage=200,
            cost=(EnergyType.COLORLESS, EnergyType.COLORLESS),
        ),
        204: planner_fixtures._pokemon(
            204,
            "Energy Bank",
            damage=0,
            cost=(EnergyType.COLORLESS,),
        ),
        205: planner_fixtures._pokemon(
            205,
            "Stall Target",
            damage=0,
            cost=(EnergyType.COLORLESS,),
            retreat=4,
        ),
    }
    definitions = build_card_definition_index(cards)
    links = build_definition_link_index(definitions)
    profile = synthetic_profile(
        cards,
        own_card_ids=(100, 101, 300),
        label="gust-modes",
    )
    subcases = (
        ("lethal", 1, (30, 240, 150, 150, 150), (0, 0, 0, 0, 0), 0),
        ("prize-route", 2, (150, 180, 150, 150, 150), (0, 0, 0, 0, 0), 1),
        ("threat-denial", 1, (150, 240, 150, 150, 150), (0, 0, 2, 0, 0), 2),
        ("energy-denial", 1, (150, 240, 150, 150, 150), (0, 0, 0, 4, 0), 3),
        ("stall", 1, (150, 240, 150, 150, 150), (0, 0, 0, 0, 0), 4),
    )
    expected_roles = (
        "gust_lethal_target",
        "prize_route_target",
        "threat_removal",
        "energy_denial",
        "stall_target",
    )
    for (
        label,
        prizes,
        remaining_hp,
        energy_counts,
        expected_index,
    ), expected_role in zip(subcases, expected_roles, strict=True):
        raw = planner_fixtures._raw_main([])
        raw["current"]["players"][0]["prize"] = [None] * prizes
        raw["current"]["players"][1]["bench"] = [
            planner_fixtures._in_play(
                card_id,
                5 + index,
                player=1,
            )
            for index, card_id in enumerate(range(201, 206))
        ]
        for index, (hp, energy_count) in enumerate(
            zip(remaining_hp, energy_counts, strict=True)
        ):
            pokemon = raw["current"]["players"][1]["bench"][index]
            pokemon["hp"] = hp
            pokemon["maxHp"] = cards[201 + index].hp
            pokemon["energies"] = [2] * energy_count
            pokemon["energyCards"] = [
                planner_fixtures._card(
                    300,
                    500 + index * 10 + energy_index,
                    player=1,
                )
                for energy_index in range(energy_count)
            ]
        if label in {"threat-denial", "energy-denial", "stall"}:
            opponent_active = raw["current"]["players"][1]["active"][0]
            opponent_active["hp"] = 30
            opponent_active["maxHp"] = 150
        raw["select"] = selection_prompt(
            [
                {
                    "type": 3,
                    "area": 5,
                    "index": index,
                    "playerIndex": 1,
                }
                for index in range(5)
            ],
            select_type=1,
            context=3,
        )
        _, baseline = run_baseline(
            raw,
            cards=cards,
            definitions=definitions,
            links=links,
            profile=profile,
        )
        by_selection = {
            assessment.candidate.selected_indices: assessment
            for assessment in baseline.assessments
        }

        assert baseline.selected_indices == (expected_index,), label
        assert expected_role in baseline.selected_assessment.role_tags
        if label == "prize-route":
            assert "gust_one_attack_route" not in (
                baseline.selected_assessment.role_tags
            )
        assert all(
            "promotion" not in assessment.role_tags
            and "movement" not in assessment.role_tags
            for assessment in by_selection.values()
        )
