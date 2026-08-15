"""Compact semantic registry for the design document's first decision lab."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable

import pytest

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.heuristics.baseline import (
    HeuristicBaselineConfig,
    HeuristicBaselineResult,
)
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import CardTrait, EnergyType, PlayerIndex
from pokemon_tcg_ai.search.engine import SearchEngine

from tests import ROOT
from tests.heuristics import test_phase6_planners as phase6_fixtures
from tests.heuristics import test_planners as planner_fixtures
from tests.heuristics import test_strategic_phase2 as phase2_fixtures
from tests.search import test_engine as search_fixtures

from .support import (
    ActionPreference,
    SearchDecisionRecord,
    SelectionOutcomeArena,
    SemanticAction,
    SemanticDecisionCase,
    insert_irrelevant_legal_action,
    mutate_irrelevant_opponent_hidden_identity,
    permute_prompt_options,
    real_catalog,
    real_profile,
    renumber_card_serials,
    repeat_deterministic_evaluation,
    run_baseline,
    run_semantic_decision_case,
    selection_prompt,
    swap_player_seats,
    summarize_search_decisions,
    synthetic_profile,
)


@dataclass(frozen=True)
class RegisteredDecisionCase:
    """One semantic contract plus only the fixture plumbing it needs."""

    design_anchor: str
    case: SemanticDecisionCase
    raw: dict
    evaluate: Callable[[dict], HeuristicBaselineResult]


DECISION_LAB_CASE_IDS = (
    "productive-attack-before-end",
    "guaranteed-lethal-before-setup",
    "bench-body-before-no-board-loss",
    "zero-damage-lock-requires-movement",
    "energy-current-before-next-attacker",
    "promotion-attacker",
    "promotion-wall",
    "promotion-pivot",
    "promotion-low-prize-body",
    "gust-lethal",
    "gust-prize-route",
    "gust-threat-denial",
    "gust-energy-denial",
    "gust-stall",
    "tutor-preserves-evolution-route",
    "joint-discard-preserves-tutored-route",
    "safe-draw-before-specific-search",
    "preserve-final-bench-slot",
    "hold-scarce-evolution-route",
    "decline-unreachable-recovery",
    "avoid-concrete-self-deck-out",
    "robust-line-over-hidden-world-gamble",
    "retain-opaque-effect-candidate",
)


def _normalize_design_text(value: str) -> str:
    """Normalize Markdown prose without weakening phrase identity."""

    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _evaluator(
    *,
    cards=None,
    definitions=None,
    links=None,
    profile=None,
    config: HeuristicBaselineConfig | None = None,
) -> Callable[[dict], HeuristicBaselineResult]:
    def evaluate(raw: dict) -> HeuristicBaselineResult:
        viewer = PlayerIndex(raw["current"]["yourIndex"])
        return run_baseline(
            raw,
            cards=cards,
            definitions=definitions,
            links=links,
            profile=profile,
            config=config,
            root_player=viewer,
        )[1]

    return evaluate


def _references_card(card_id: int):
    def matches(assessment) -> bool:
        candidate = assessment.candidate
        return any(
            reference.card_id == card_id
            for reference in (
                *candidate.subject_references,
                *candidate.target_references,
            )
        )

    return matches


def _targets_exact_card_ids(card_ids: tuple[int, ...]):
    expected = tuple(sorted(card_ids))

    def matches(assessment) -> bool:
        observed = tuple(
            sorted(
                reference.card_id
                for reference in assessment.candidate.target_references
                if reference.card_id is not None
            )
        )
        return observed == expected

    return matches


def _role_case(
    case_id: str,
    *,
    better: tuple[str, frozenset[str]],
    worse: tuple[str, frozenset[str]],
    forbidden: bool = False,
    transforms=(),
) -> SemanticDecisionCase:
    better_name, better_roles = better
    worse_name, worse_roles = worse
    return SemanticDecisionCase(
        case_id=case_id,
        actions=(
            SemanticAction(
                name=better_name,
                required_role_tags=better_roles,
            ),
            SemanticAction(
                name=worse_name,
                required_role_tags=worse_roles,
            ),
        ),
        acceptable_actions=frozenset({better_name}),
        forbidden_actions=(
            frozenset({worse_name}) if forbidden else frozenset()
        ),
        preferences=(ActionPreference(better=better_name, worse=worse_name),),
        must_retain_actions=frozenset({better_name}),
        transforms=tuple(transforms),
    )


def _promotion_entries() -> tuple[RegisteredDecisionCase, ...]:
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
        label="decision-lab-promotion",
    )
    evaluator = _evaluator(
        cards=cards,
        definitions=definitions,
        links=links,
        profile=profile,
    )
    specifications = (
        (
            "promotion-attacker",
            1,
            True,
            (100, 300, 100, 100),
            6,
            102,
            "attack_ready_promotion",
            103,
        ),
        (
            "promotion-wall",
            2,
            True,
            (100, 300, 100, 100),
            6,
            103,
            "survivor",
            102,
        ),
        (
            "promotion-pivot",
            1,
            False,
            (40, 20, 100, 100),
            6,
            104,
            "free_pivot",
            105,
        ),
        (
            "promotion-low-prize-body",
            2,
            False,
            (100, 300, 100, 100),
            2,
            105,
            "low_prize_liability",
            103,
        ),
    )
    entries = []
    for (
        case_id,
        turn,
        attacker_ready,
        remaining_hp,
        opponent_prizes,
        selected_card,
        selected_role,
        comparison_card,
    ) in specifications:
        raw = planner_fixtures._raw_main([])
        raw["current"]["turn"] = turn
        own = raw["current"]["players"][0]
        own["active"] = []
        own["bench"] = [
            planner_fixtures._in_play(card_id, 2 + index)
            for index, card_id in enumerate(range(102, 106))
        ]
        if attacker_ready:
            own["bench"][0]["energies"] = [2]
        for index, hp in enumerate(remaining_hp):
            pokemon = own["bench"][index]
            pokemon["hp"] = hp
            pokemon["maxHp"] = cards[102 + index].hp
        raw["current"]["players"][1]["prize"] = [None] * opponent_prizes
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
        case = SemanticDecisionCase(
            case_id=case_id,
            actions=(
                SemanticAction(
                    name="preferred_promotion",
                    required_role_tags=frozenset({selected_role}),
                    matcher=_references_card(selected_card),
                ),
                SemanticAction(
                    name="comparison_promotion",
                    matcher=_references_card(comparison_card),
                ),
            ),
            acceptable_actions=frozenset({"preferred_promotion"}),
            preferences=(
                ActionPreference(
                    better="preferred_promotion",
                    worse="comparison_promotion",
                ),
            ),
            must_retain_actions=frozenset({"preferred_promotion"}),
        )
        entries.append(
            RegisteredDecisionCase(
                design_anchor="promotion as attacker, wall, pivot, or low-Prize body",
                case=case,
                raw=raw,
                evaluate=evaluator,
            )
        )
    return tuple(entries)


def _gust_entries() -> tuple[RegisteredDecisionCase, ...]:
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
        label="decision-lab-gust",
    )
    evaluator = _evaluator(
        cards=cards,
        definitions=definitions,
        links=links,
        profile=profile,
    )
    specifications = (
        (
            "gust-lethal",
            1,
            (30, 240, 150, 150, 150),
            (0, 0, 0, 0, 0),
            201,
            "gust_lethal_target",
        ),
        (
            "gust-prize-route",
            2,
            (150, 180, 150, 150, 150),
            (0, 0, 0, 0, 0),
            202,
            "prize_route_target",
        ),
        (
            "gust-threat-denial",
            1,
            (150, 240, 150, 150, 150),
            (0, 0, 2, 0, 0),
            203,
            "threat_removal",
        ),
        (
            "gust-energy-denial",
            1,
            (150, 240, 150, 150, 150),
            (0, 0, 0, 4, 0),
            204,
            "energy_denial",
        ),
        (
            "gust-stall",
            1,
            (150, 240, 150, 150, 150),
            (0, 0, 0, 0, 0),
            205,
            "stall_target",
        ),
    )
    entries = []
    for (
        case_id,
        prizes,
        remaining_hp,
        energy_counts,
        selected_card,
        selected_role,
    ) in specifications:
        raw = planner_fixtures._raw_main([])
        raw["current"]["players"][0]["prize"] = [None] * prizes
        opponent = raw["current"]["players"][1]
        opponent["bench"] = [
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
            pokemon = opponent["bench"][index]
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
        if case_id in {
            "gust-threat-denial",
            "gust-energy-denial",
            "gust-stall",
        }:
            opponent["active"][0]["hp"] = 30
            opponent["active"][0]["maxHp"] = 150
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
        comparison_card = 201 if selected_card != 201 else 205
        case = SemanticDecisionCase(
            case_id=case_id,
            actions=(
                SemanticAction(
                    name="preferred_gust_target",
                    required_role_tags=frozenset({selected_role}),
                    matcher=_references_card(selected_card),
                ),
                SemanticAction(
                    name="comparison_gust_target",
                    matcher=_references_card(comparison_card),
                ),
            ),
            acceptable_actions=frozenset({"preferred_gust_target"}),
            preferences=(
                ActionPreference(
                    better="preferred_gust_target",
                    worse="comparison_gust_target",
                ),
            ),
            must_retain_actions=frozenset({"preferred_gust_target"}),
        )
        entries.append(
            RegisteredDecisionCase(
                design_anchor=(
                    "gust for lethal, Prize route, threat denial, "
                    "Energy denial, or stall"
                ),
                case=case,
                raw=raw,
                evaluate=evaluator,
            )
        )
    return tuple(entries)


@lru_cache(maxsize=1)
def decision_lab_registry() -> tuple[RegisteredDecisionCase, ...]:
    """Return the 23 hand-audited semantic positions in the initial lab."""

    planner_cards, planner_definitions, planner_links = (
        planner_fixtures._definitions()
    )
    planner_profile = planner_fixtures._profile(planner_cards)
    planner_evaluator = _evaluator(
        cards=planner_cards,
        definitions=planner_definitions,
        links=planner_links,
        profile=planner_profile,
    )

    productive_raw = planner_fixtures._raw_main(
        [{"type": 13, "attackId": 1000}, {"type": 14}]
    )
    # A simulator-side private identity is deliberately present so the hidden
    # identity transform can prove that root policy does not consume it.
    productive_raw["current"]["players"][1]["hand"] = [
        planner_fixtures._card(300, 900, player=1)
    ]
    productive_raw["current"]["players"][1]["handCount"] = 1
    productive = RegisteredDecisionCase(
        design_anchor="productive attack versus `END`",
        case=_role_case(
            "productive-attack-before-end",
            better=(
                "productive_attack",
                frozenset({"option:attack", "productive_attack"}),
            ),
            worse=("end_turn", frozenset({"option:end"})),
            forbidden=True,
            transforms=(
                permute_prompt_options((1, 0), name="reverse-option-order"),
                mutate_irrelevant_opponent_hidden_identity(
                    101,
                    name="irrelevant-opponent-hidden-card",
                ),
                swap_player_seats(),
                *repeat_deterministic_evaluation(repetitions=2),
            ),
        ),
        raw=productive_raw,
        evaluate=planner_evaluator,
    )

    lethal_raw = planner_fixtures._raw_main(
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
    lethal_raw["current"]["players"][1]["active"][0]["hp"] = 30
    lethal_raw["current"]["players"][0]["prize"] = [None]
    lethal = RegisteredDecisionCase(
        design_anchor="guaranteed lethal versus additional setup",
        case=_role_case(
            "guaranteed-lethal-before-setup",
            better=(
                "guaranteed_lethal",
                frozenset({"option:attack", "visible_knockout_pressure"}),
            ),
            worse=("additional_setup", frozenset({"option:attach"})),
            forbidden=True,
            transforms=(
                permute_prompt_options((1, 0), name="reverse-option-order"),
                renumber_card_serials(),
                insert_irrelevant_legal_action(
                    {"type": 14},
                    name="insert-irrelevant-end",
                ),
            ),
        ),
        raw=lethal_raw,
        evaluate=planner_evaluator,
    )

    energy_raw = planner_fixtures._raw_main(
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
    energy_raw["current"]["players"][0]["active"][0]["energies"] = []
    energy_raw["current"]["players"][0]["active"][0]["energyCards"] = []
    energy_raw["current"]["retreated"] = True
    current_energy = RegisteredDecisionCase(
        design_anchor="current-attacker versus next-attacker Energy",
        case=_role_case(
            "energy-current-before-next-attacker",
            better=(
                "current_attacker_energy",
                frozenset({"current_attacker_energy"}),
            ),
            worse=(
                "next_attacker_energy",
                frozenset({"next_attacker_energy"}),
            ),
            transforms=(permute_prompt_options((1, 0)),),
        ),
        raw=energy_raw,
        evaluate=planner_evaluator,
    )

    zero_cards = dict(planner_cards)
    zero_attack = replace(
        zero_cards[100].attacks[0],
        damage="0",
        base_damage=0,
    )
    zero_cards[100] = replace(
        zero_cards[100],
        attacks=(zero_attack,),
    )
    zero_definitions = build_card_definition_index(zero_cards)
    zero_links = build_definition_link_index(zero_definitions)
    zero_profile = synthetic_profile(
        zero_cards,
        own_card_ids=(100, 101, 300),
        label="decision-lab-zero-lock",
    )
    zero_lock = RegisteredDecisionCase(
        design_anchor="zero-damage or immunity lock requiring movement",
        case=_role_case(
            "zero-damage-lock-requires-movement",
            better=("escape_lock", frozenset({"escape_lock"})),
            worse=(
                "zero_damage_attack",
                frozenset({"unproductive_attack"}),
            ),
            forbidden=True,
        ),
        raw=planner_fixtures._raw_main(
            [{"type": 13, "attackId": 1000}, {"type": 12}]
        ),
        evaluate=_evaluator(
            cards=zero_cards,
            definitions=zero_definitions,
            links=zero_links,
            profile=zero_profile,
        ),
    )

    catalog_cards, catalog_definitions, catalog_links = real_catalog()
    survival_raw = phase2_fixtures._raw_observation()
    survival_own = survival_raw["current"]["players"][0]
    survival_own["active"][0]["energies"] = []
    survival_own["active"][0]["energyCards"] = []
    survival_own["bench"] = []
    survival_own["hand"] = [phase2_fixtures._card(76, 104, 0)]
    survival_own["handCount"] = 1
    survival_raw["select"] = selection_prompt(
        [{"type": 7, "index": 0}, {"type": 14}]
    )
    survival = RegisteredDecisionCase(
        design_anchor="immediate no-board survival",
        case=_role_case(
            "bench-body-before-no-board-loss",
            better=("bench_survival_body", frozenset({"bench_development"})),
            worse=("end_with_no_bench", frozenset({"option:end"})),
            forbidden=True,
        ),
        raw=survival_raw,
        evaluate=_evaluator(
            cards=catalog_cards,
            definitions=catalog_definitions,
            links=catalog_links,
            profile=real_profile((2, 31, 46, 76)),
        ),
    )

    phase6_cards, phase6_definitions, phase6_links = (
        phase6_fixtures._definitions()
    )
    phase6_profile = phase6_fixtures._profile(phase6_cards)
    phase6_evaluator = _evaluator(
        cards=phase6_cards,
        definitions=phase6_definitions,
        links=phase6_links,
        profile=phase6_profile,
    )

    tutor_raw = phase6_fixtures._observation(
        select_type=1,
        context=7,
        hand=[],
        options=[
            {"type": 3, "area": 1, "index": index, "playerIndex": 0}
            for index in range(3)
        ],
    )
    tutor_raw["select"]["deck"] = [
        phase6_fixtures._card(500, 100),
        phase6_fixtures._card(102, 101),
        phase6_fixtures._card(101, 102),
    ]
    tutor = RegisteredDecisionCase(
        design_anchor="tutor target plus joint discard payment",
        case=SemanticDecisionCase(
            case_id="tutor-preserves-evolution-route",
            actions=(
                SemanticAction(
                    name="evolution_route_target",
                    required_role_tags=frozenset(
                        {"obligation_tutor_progress"}
                    ),
                    matcher=_references_card(102),
                ),
                SemanticAction(
                    name="unrelated_item_target",
                    matcher=_references_card(500),
                ),
            ),
            acceptable_actions=frozenset({"evolution_route_target"}),
            preferences=(
                ActionPreference(
                    better="evolution_route_target",
                    worse="unrelated_item_target",
                ),
            ),
            must_retain_actions=frozenset({"evolution_route_target"}),
        ),
        raw=tutor_raw,
        evaluate=phase6_evaluator,
    )

    discard_raw = phase6_fixtures._observation(
        select_type=1,
        context=8,
        minimum=2,
        maximum=2,
        hand=[
            phase6_fixtures._card(102, 101),
            phase6_fixtures._card(300, 201),
            phase6_fixtures._card(300, 202),
        ],
        options=[
            {"type": 3, "area": 2, "index": index, "playerIndex": 0}
            for index in range(3)
        ],
    )
    joint_discard = RegisteredDecisionCase(
        design_anchor="tutor target plus joint discard payment",
        case=SemanticDecisionCase(
            case_id="joint-discard-preserves-tutored-route",
            actions=(
                SemanticAction(
                    name="energy_pair_payment",
                    required_role_tags=frozenset(
                        {"obligation_preserving_discard"}
                    ),
                    matcher=_targets_exact_card_ids((300, 300)),
                ),
                SemanticAction(
                    name="spend_evolution_piece",
                    required_role_tags=frozenset(
                        {"unique_obligation_resource_at_risk"}
                    ),
                    matcher=_targets_exact_card_ids((102, 300)),
                ),
            ),
            acceptable_actions=frozenset({"energy_pair_payment"}),
            preferences=(
                ActionPreference(
                    better="energy_pair_payment",
                    worse="spend_evolution_piece",
                ),
            ),
            must_retain_actions=frozenset({"energy_pair_payment"}),
            transforms=(
                permute_prompt_options(
                    (2, 0, 1),
                    name="rotate-discard-options",
                ),
            ),
        ),
        raw=discard_raw,
        evaluate=phase6_evaluator,
    )

    draw_raw = phase2_fixtures._raw_observation()
    draw_own = draw_raw["current"]["players"][0]
    draw_own["active"][0]["energies"] = []
    draw_own["active"][0]["energyCards"] = []
    draw_own["hand"] = [
        phase2_fixtures._card(1085, 103, 0),
        phase2_fixtures._card(1119, 104, 0),
    ]
    draw_own["handCount"] = 2
    draw_raw["select"] = selection_prompt(
        [{"type": 7, "index": 0}, {"type": 7, "index": 1}]
    )
    draw_before_search = RegisteredDecisionCase(
        design_anchor="draw-before-search versus search-before-draw",
        case=_role_case(
            "safe-draw-before-specific-search",
            better=("safe_draw", frozenset({"draw_action"})),
            worse=("specific_search", frozenset({"tutor_target"})),
        ),
        raw=draw_raw,
        evaluate=_evaluator(
            cards=catalog_cards,
            definitions=catalog_definitions,
            links=catalog_links,
            profile=real_profile((2, 31, 46, 1085, 1119)),
        ),
    )

    bench_raw = phase6_fixtures._observation(
        select_type=0,
        context=0,
        hand=[phase6_fixtures._card(100, 10)],
        options=[{"type": 7, "index": 0}, {"type": 14}],
    )
    bench_own = bench_raw["current"]["players"][0]
    bench_own["active"][0]["energies"] = []
    bench_own["active"][0]["energyCards"] = []
    bench_own["bench"] = [
        phase6_fixtures._in_play(100, 20 + index) for index in range(4)
    ]
    bench_slot = RegisteredDecisionCase(
        design_anchor="Bench slot preservation",
        case=_role_case(
            "preserve-final-bench-slot",
            better=("preserve_slot", frozenset({"option:end"})),
            worse=(
                "fill_last_slot",
                frozenset({"last_bench_slot_at_risk"}),
            ),
            forbidden=True,
        ),
        raw=bench_raw,
        evaluate=phase6_evaluator,
    )

    evolution_raw = phase6_fixtures._observation(
        select_type=0,
        context=0,
        hand=[phase6_fixtures._card(102, 10)],
        options=[
            {
                "type": 9,
                "area": 2,
                "index": 0,
                "inPlayArea": 4,
                "inPlayIndex": 0,
            },
            {"type": 14},
        ],
    )
    evolution_own = evolution_raw["current"]["players"][0]
    evolution_own["active"][0]["hp"] = 40
    evolution_own["active"][0]["maxHp"] = 160
    evolution_own["active"][0]["energies"] = []
    evolution_own["active"][0]["energyCards"] = []
    evolution_own["bench"] = [phase6_fixtures._in_play(100, 30)]
    evolution = RegisteredDecisionCase(
        design_anchor="evolve now versus preserve a scarce evolution route",
        case=_role_case(
            "hold-scarce-evolution-route",
            better=("hold_route", frozenset({"option:end"})),
            worse=(
                "spend_scarce_evolution",
                frozenset({"scarce_evolution_route_at_risk"}),
            ),
        ),
        raw=evolution_raw,
        evaluate=phase6_evaluator,
    )

    recovery_raw = phase6_fixtures._observation(
        select_type=1,
        context=7,
        minimum=0,
        maximum=1,
        discard=[phase6_fixtures._card(500, 10)],
        options=[
            {"type": 3, "area": 3, "index": 0, "playerIndex": 0}
        ],
    )
    recovery_raw["current"]["turn"] = 1
    recovery_raw["current"]["players"][0]["prize"] = [None]
    recovery_raw["current"]["players"][1]["active"][0]["hp"] = 40
    recovery = RegisteredDecisionCase(
        design_anchor=(
            "recovery that cannot become useful before game end"
        ),
        case=SemanticDecisionCase(
            case_id="decline-unreachable-recovery",
            actions=(
                SemanticAction(
                    name="decline_recovery",
                    matcher=lambda assessment: (
                        not assessment.candidate.selected_indices
                    ),
                ),
                SemanticAction(
                    name="unreachable_recovery",
                    required_role_tags=frozenset(
                        {"defer_uncommitted_recovery"}
                    ),
                ),
            ),
            acceptable_actions=frozenset({"decline_recovery"}),
            forbidden_actions=frozenset({"unreachable_recovery"}),
            preferences=(
                ActionPreference(
                    better="decline_recovery",
                    worse="unreachable_recovery",
                ),
            ),
        ),
        raw=recovery_raw,
        evaluate=phase6_evaluator,
    )

    deckout_raw = phase2_fixtures._raw_observation()
    deckout_own = deckout_raw["current"]["players"][0]
    deckout_own["deckCount"] = 0
    deckout_own["hand"] = [phase2_fixtures._card(1181, 103, 0)]
    deckout_own["handCount"] = 1
    deckout_raw["select"] = selection_prompt(
        [{"type": 7, "index": 0}, {"type": 13, "attackId": 44}]
    )
    deckout = RegisteredDecisionCase(
        design_anchor="self-deck-out avoidance",
        case=_role_case(
            "avoid-concrete-self-deck-out",
            better=("safe_attack", frozenset({"option:attack"})),
            worse=(
                "deckout_draw",
                frozenset({"concrete_self_deck_out"}),
            ),
            forbidden=True,
            transforms=repeat_deterministic_evaluation(repetitions=2),
        ),
        raw=deckout_raw,
        evaluate=_evaluator(
            cards=catalog_cards,
            definitions=catalog_definitions,
            links=catalog_links,
            profile=real_profile((2, 31, 46, 1181)),
        ),
    )

    _, _, _, robust_profile, _, _ = search_fixtures._fixture()
    robust_raw = planner_fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 5,
                "inPlayIndex": 0,
            },
            {"type": 14},
        ]
    )
    # The robust line is a floor-certain knockout: the lethal invariant keeps
    # the attack selected over speculative bench investment, which is exactly
    # the robust-versus-brittle contrast this anchor pins.
    robust_raw["current"]["players"][1]["active"][0]["hp"] = 40
    robust = RegisteredDecisionCase(
        design_anchor="robust versus brittle choices across hidden worlds",
        case=_role_case(
            "robust-line-over-hidden-world-gamble",
            better=(
                "robust_attack",
                frozenset({"option:attack", "productive_attack"}),
            ),
            worse=("brittle_setup", frozenset({"next_attacker_energy"})),
        ),
        raw=robust_raw,
        evaluate=_evaluator(
            cards=planner_cards,
            definitions=planner_definitions,
            links=planner_links,
            profile=robust_profile,
        ),
    )

    opaque_raw = planner_fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {"type": 13, "attackId": 999999},
            {"type": 14},
        ]
    )
    opaque = RegisteredDecisionCase(
        design_anchor="opaque-effect candidate retention",
        case=SemanticDecisionCase(
            case_id="retain-opaque-effect-candidate",
            actions=(
                SemanticAction(
                    name="known_productive_attack",
                    required_role_tags=frozenset({"productive_attack"}),
                ),
                SemanticAction(
                    name="opaque_attack",
                    required_role_tags=frozenset({"unknown_semantics"}),
                ),
            ),
            acceptable_actions=frozenset(
                {"known_productive_attack", "opaque_attack"}
            ),
            must_retain_actions=frozenset({"opaque_attack"}),
        ),
        raw=opaque_raw,
        evaluate=_evaluator(
            cards=planner_cards,
            definitions=planner_definitions,
            links=planner_links,
            profile=planner_profile,
            config=HeuristicBaselineConfig(retention_limit=1),
        ),
    )

    return (
        productive,
        lethal,
        survival,
        zero_lock,
        current_energy,
        *_promotion_entries(),
        *_gust_entries(),
        tutor,
        joint_discard,
        draw_before_search,
        bench_slot,
        evolution,
        recovery,
        deckout,
        robust,
        opaque,
    )


@pytest.fixture(scope="module")
def registered_cases_by_id() -> dict[str, RegisteredDecisionCase]:
    """Build catalog-backed cases at test time, never during collection."""

    registry = decision_lab_registry()
    return {entry.case.case_id: entry for entry in registry}


def test_decision_lab_registry_is_unique_and_design_anchored(
    registered_cases_by_id: dict[str, RegisteredDecisionCase],
):
    registry = tuple(registered_cases_by_id.values())
    case_ids = tuple(entry.case.case_id for entry in registry)

    assert case_ids == DECISION_LAB_CASE_IDS
    assert len(set(case_ids)) == len(case_ids)
    assert all(entry.design_anchor for entry in registry)
    assert len({entry.design_anchor for entry in registry}) == 15

    normalized_design = _normalize_design_text(
        (ROOT / "docs" / "heuristic_search_design.md").read_text(
            encoding="utf-8"
        )
    )
    missing_anchors = tuple(
        entry.design_anchor
        for entry in registry
        if _normalize_design_text(entry.design_anchor)
        not in normalized_design
    )
    assert not missing_anchors


@pytest.mark.parametrize(
    "case_id",
    DECISION_LAB_CASE_IDS,
)
def test_registered_semantic_decision_case(
    case_id: str,
    registered_cases_by_id: dict[str, RegisteredDecisionCase],
):
    entry = registered_cases_by_id[case_id]
    outcomes = run_semantic_decision_case(
        entry.case,
        entry.raw,
        entry.evaluate,
    )
    base = outcomes[0]

    # Every declared metamorphism preserves the semantic decision even when
    # its physical prompt index changes.  Exact numeric scores are asserted
    # only for deterministic identity re-evaluations.
    assert all(outcome.chosen_action == base.chosen_action for outcome in outcomes)
    deterministic_repeats = tuple(
        outcome
        for outcome in outcomes
        if outcome.variant.startswith("deterministic-repeat:")
    )
    assert all(
        outcome.best_scores == base.best_scores
        for outcome in deterministic_repeats
    )
    assert all(
        outcome.retained_actions == base.retained_actions
        for outcome in deterministic_repeats
    )


def test_deterministic_search_differentials_have_zero_harmful_overrides():
    """Gate one real rescue and one preservation before any battle batch."""

    records = []
    specifications = (
        (
            "exact-search-rescue",
            lambda _world, selected: (
                0 if selected == (1,) else 2 if selected == (0,) else 1
            ),
            frozenset({(1,)}),
            (1,),
        ),
        (
            "exact-search-preservation",
            lambda _world, selected: 0 if selected == (0,) else 1,
            frozenset({(0,)}),
            (0,),
        ),
    )
    for case_id, outcome, acceptable_selections, expected_selection in specifications:
        definitions, links, parsed, profile, baseline, worlds = (
            search_fixtures._fixture()
        )
        arena = SelectionOutcomeArena(links, outcome)
        engine = SearchEngine(
            definitions=definitions,
            controlled_deck_profile=profile,
            root_player=PlayerIndex.PLAYER_0,
            arena_factory=lambda: arena,
            config=search_fixtures._config(),
        )

        searched = engine.search(parsed, baseline=baseline, worlds=worlds)

        assert searched.selected_indices == expected_selection
        assert arena.close_count == 1
        assert arena.live_node_count == 0
        records.append(
            SearchDecisionRecord(
                case_id=case_id,
                search_ran=bool(searched.rounds),
                search_overrode=(
                    searched.selected_indices != baseline.selected_indices
                ),
                fallback=False,
                baseline_acceptable=(
                    baseline.selected_indices in acceptable_selections
                ),
                selected_acceptable=(
                    searched.selected_indices in acceptable_selections
                ),
            )
        )

    metrics = summarize_search_decisions(tuple(records))

    assert metrics.opportunities == 2
    assert metrics.rescues == 1
    assert metrics.preserved == 1
    assert metrics.harmful_overrides == 0
    assert metrics.meets_zero_harmful_override_target
