"""Deterministic successor milestones and their Pareto ordering."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace

import pytest

from pokemon_tcg_ai import heuristics as heuristic_api
from pokemon_tcg_ai.cabt_protocol import LogType
from pokemon_tcg_ai.events import AttachEvent, AttackEvent
from pokemon_tcg_ai.heuristics.evaluator import (
    DeterministicMilestoneVector,
    DeterministicTerminalClass,
    HardClassification,
    HeuristicAssessment,
    MilestoneDominance,
    PolicyDecisionLevel,
    WithinClassEvaluation,
    build_deterministic_milestone_vector,
    classify_line_outcome,
    compare_deterministic_milestones,
    compare_line_outcomes,
    evaluate_leaf,
    explain_assessment_preference,
    _prize_clock_lower_bound,
    sort_assessments,
)
from pokemon_tcg_ai.heuristics.oracles import OracleResult, OracleStatus
from pokemon_tcg_ai.heuristics.plans import (
    Obligation,
    ObligationStatus,
    PlanKind,
    PlanStatus,
)
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.models import CardReference, PlayerIndex
from pokemon_tcg_ai.observation import parse_observation

import tests.heuristics.test_strategic_phase2 as phase2


@pytest.fixture(scope="module", autouse=True)
def _definitions() -> None:
    phase2.StrategicPhaseTwoTest.setUpClass()


def _state(raw: dict, root: PlayerIndex = PlayerIndex.PLAYER_0):
    parsed = parse_observation(
        raw,
        definition_index=phase2.StrategicPhaseTwoTest.link_index,
    )
    return build_strategic_state(
        parsed,
        definitions=phase2.StrategicPhaseTwoTest.card_index,
        controlled_deck_profile=phase2.StrategicPhaseTwoTest.profile,
        root_player=root,
    )


def _vector(**changes: object) -> DeterministicMilestoneVector:
    values = {
        "terminal_class": DeterministicTerminalClass.LIVE,
        "attacks_this_turn": 0,
        "next_attacker_readiness": 1,
        "prize_clock_lower_bound": 3,
        "survival_redundancy": 1,
        "viable_backup_plan_count": 1,
        "destroyed_critical_plan_count": 0,
        "critical_resource_consumption": 0,
        "remaining_mobility": 1,
        "catastrophic_failure": False,
    }
    values.update(changes)
    return DeterministicMilestoneVector(**values)


def _value(value: float) -> WithinClassEvaluation:
    return WithinClassEvaluation(
        floor_value=value,
        likely_value=value,
        ceiling_value=value,
        confidence=1.0,
    )


def _assessment(
    candidate_id: str,
    *,
    vector: DeterministicMilestoneVector,
    scalar: float,
) -> HeuristicAssessment:
    return HeuristicAssessment(
        candidate=SimpleNamespace(
            candidate_id=candidate_id,
            selected_indices=(ord(candidate_id[0]),),
        ),
        hard_classification=HardClassification.NONE,
        total_score=scalar,
        score_scale="test",
        components=(),
        confidence=1.0,
        reason_codes=(),
        role_tags=(),
        line_outcome=classify_line_outcome(
            candidate_id,
            within_class=_value(scalar),
            semantic_action_count=1,
            deterministic_milestones=vector,
        ),
    )


def test_milestone_contract_is_available_from_public_heuristic_api() -> None:
    assert heuristic_api.DETERMINISTIC_MILESTONE_VERSION == (
        "deterministic-milestones.v1"
    )
    assert heuristic_api.DeterministicMilestoneVector is (
        DeterministicMilestoneVector
    )
    assert heuristic_api.build_deterministic_milestone_vector is (
        build_deterministic_milestone_vector
    )
    assert heuristic_api.compare_deterministic_milestones is (
        compare_deterministic_milestones
    )
    assert heuristic_api.compare_line_outcomes is compare_line_outcomes


def test_prize_clock_axis_requires_one_complete_exact_root_route() -> None:
    state = _state(phase2._raw_observation())
    root_route = next(
        route
        for route in state.prize_routes
        if route.actor == PlayerIndex.PLAYER_0
    )
    exact = replace(
        root_route,
        attack_count_lower_bound=7,
        complete_over_visible_targets=True,
        confidence=1.0,
    )
    incomplete = replace(exact, complete_over_visible_targets=False)

    assert _prize_clock_lower_bound(
        replace(state, prize_routes=(incomplete,))
    ) is None
    assert _prize_clock_lower_bound(
        replace(state, prize_routes=(exact,))
    ) == 7
    assert _prize_clock_lower_bound(
        replace(state, prize_routes=(exact, exact))
    ) is None


@pytest.mark.parametrize(
    "field",
    (
        "attacks_this_turn",
        "next_attacker_readiness",
        "prize_clock_lower_bound",
        "survival_redundancy",
        "viable_backup_plan_count",
        "destroyed_critical_plan_count",
        "critical_resource_consumption",
        "remaining_mobility",
    ),
)
@pytest.mark.parametrize("value", (True, 1.0, "1", -1))
def test_milestone_counts_require_exact_nonnegative_integers(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError, match="exact non-negative integers"):
        _vector(**{field: value})


@pytest.mark.parametrize("value", (0, 1, 0.0, "false"))
def test_catastrophic_failure_requires_an_exact_boolean(value: object) -> None:
    with pytest.raises(ValueError, match="bool or None"):
        _vector(catastrophic_failure=value)


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"terminal_class": "forged-terminal"}, "terminal class"),
        ({"version": "forged-version"}, "version"),
        ({"evidence": (1,)}, "evidence"),
        ({"diagnostics": ("",)}, "diagnostics"),
        ({"evidence": ["not-a-tuple"]}, "evidence"),
    ),
)
def test_milestone_authority_metadata_is_strictly_typed(
    changes: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _vector(**changes)


def test_pareto_dominance_precedes_residual_scalar() -> None:
    stronger = _vector(attacks_this_turn=1, prize_clock_lower_bound=2)
    weaker = _vector()
    assert (
        compare_deterministic_milestones(stronger, weaker)
        == MilestoneDominance.FIRST_DOMINATES
    )

    strong_line = classify_line_outcome(
        "milestone-strong",
        within_class=_value(-0.8),
        semantic_action_count=1,
        deterministic_milestones=stronger,
    )
    scalar_line = classify_line_outcome(
        "scalar-strong",
        within_class=_value(0.8),
        semantic_action_count=1,
        deterministic_milestones=weaker,
    )
    assert compare_line_outcomes(strong_line, scalar_line) == -1


def test_assessment_sort_uses_stable_nondominated_fronts() -> None:
    dominant = _assessment(
        "a-dominant",
        vector=_vector(attacks_this_turn=2, prize_clock_lower_bound=2),
        scalar=-0.9,
    )
    incomparable = _assessment(
        "b-incomparable",
        vector=_vector(attacks_this_turn=0, prize_clock_lower_bound=1),
        scalar=0.9,
    )
    dominated = _assessment(
        "c-dominated",
        vector=_vector(attacks_this_turn=0, prize_clock_lower_bound=4),
        scalar=1.0,
    )
    expected = ("b-incomparable", "a-dominant", "c-dominated")

    for ordering in permutations((dominant, incomparable, dominated)):
        ranked = sort_assessments(ordering)
        assert tuple(item.candidate.candidate_id for item in ranked) == expected
        # Front extraction is a deterministic topological order of strict
        # milestone dominance: no later candidate may dominate an earlier one.
        for earlier_index, earlier in enumerate(ranked):
            for later in ranked[earlier_index + 1 :]:
                assert (
                    compare_deterministic_milestones(
                        later.line_outcome.deterministic_milestones,
                        earlier.line_outcome.deterministic_milestones,
                    )
                    != MilestoneDominance.FIRST_DOMINATES
                )


def test_assessment_sort_projects_each_milestone_once(monkeypatch) -> None:
    assessments = tuple(
        _assessment(
            f"{letter}-candidate",
            vector=_vector(
                attacks_this_turn=index,
                prize_clock_lower_bound=4 - index,
            ),
            scalar=float(index),
        )
        for index, letter in enumerate("abcd")
    )
    original = DeterministicMilestoneVector.pareto_values
    calls = 0

    def counted(vector: DeterministicMilestoneVector):
        nonlocal calls
        calls += 1
        return original(vector)

    monkeypatch.setattr(
        DeterministicMilestoneVector,
        "pareto_values",
        counted,
    )

    assert len(sort_assessments(tuple(reversed(assessments)))) == 4
    assert calls == 4


def test_pairwise_assessment_explanation_names_milestone_level() -> None:
    stronger = _assessment(
        "stronger",
        vector=_vector(attacks_this_turn=1, prize_clock_lower_bound=2),
        scalar=-1.0,
    )
    weaker = _assessment(
        "weaker",
        vector=_vector(attacks_this_turn=0, prize_clock_lower_bound=3),
        scalar=1.0,
    )

    explanation = explain_assessment_preference(stronger, weaker)

    assert explanation.preferred_candidate_id == "stronger"
    assert (
        explanation.deciding_level
        == PolicyDecisionLevel.DETERMINISTIC_MILESTONES
    )


def test_shared_unknown_mask_compares_but_mask_mismatch_fails_closed() -> None:
    first = _vector(attacks_this_turn=1, prize_clock_lower_bound=None)
    second = _vector(attacks_this_turn=0, prize_clock_lower_bound=None)
    mismatch = _vector(attacks_this_turn=0, prize_clock_lower_bound=3)

    assert (
        compare_deterministic_milestones(first, second)
        == MilestoneDominance.FIRST_DOMINATES
    )
    assert (
        compare_deterministic_milestones(first, mismatch)
        == MilestoneDominance.UNKNOWN
    )


def test_incomparable_tradeoff_uses_residual_value() -> None:
    attacks = _vector(attacks_this_turn=1, prize_clock_lower_bound=3)
    faster_clock = _vector(attacks_this_turn=0, prize_clock_lower_bound=2)
    assert (
        compare_deterministic_milestones(attacks, faster_clock)
        == MilestoneDominance.INCOMPARABLE
    )
    attacks_line = classify_line_outcome(
        "attacks",
        within_class=_value(-0.5),
        semantic_action_count=1,
        deterministic_milestones=attacks,
    )
    faster_clock_line = classify_line_outcome(
        "faster-clock",
        within_class=_value(0.5),
        semantic_action_count=1,
        deterministic_milestones=faster_clock,
    )
    assert compare_line_outcomes(attacks_line, faster_clock_line) == 1


def test_estimated_axes_do_not_create_hard_pareto_dominance() -> None:
    estimated_stronger = _vector(
        next_attacker_readiness=3,
        survival_redundancy=4,
        viable_backup_plan_count=3,
        destroyed_critical_plan_count=0,
        critical_resource_consumption=0,
        remaining_mobility=4,
    )
    estimated_weaker = _vector(
        next_attacker_readiness=0,
        survival_redundancy=0,
        viable_backup_plan_count=0,
        destroyed_critical_plan_count=2,
        critical_resource_consumption=2,
        remaining_mobility=0,
    )

    assert (
        compare_deterministic_milestones(
            estimated_stronger,
            estimated_weaker,
        )
        == MilestoneDominance.EQUIVALENT
    )

    lower_soft_value = classify_line_outcome(
        "estimated-stronger",
        within_class=_value(-0.2),
        semantic_action_count=1,
        deterministic_milestones=estimated_stronger,
    )
    higher_soft_value = classify_line_outcome(
        "estimated-weaker",
        within_class=_value(0.2),
        semantic_action_count=1,
        deterministic_milestones=estimated_weaker,
    )
    assert compare_line_outcomes(lower_soft_value, higher_soft_value) == 1


def test_exact_terminal_order_cannot_be_overridden_by_milestones() -> None:
    terminal = OracleResult(
        status=OracleStatus.PROVEN_TRUE,
        fact="terminal_result",
        value={"terminal": True, "outcome": "win", "utility": 1.0},
        evidence=("cabt_terminal_win",),
    )
    win = classify_line_outcome(
        "win",
        within_class=_value(-1.0),
        semantic_action_count=9,
        terminal=terminal,
        deterministic_milestones=_vector(
            terminal_class=DeterministicTerminalClass.WIN,
            attacks_this_turn=0,
            catastrophic_failure=False,
        ),
    )
    live = classify_line_outcome(
        "live",
        within_class=_value(1.0),
        semantic_action_count=1,
        deterministic_milestones=_vector(attacks_this_turn=9),
    )
    assert compare_line_outcomes(win, live) == -1


def test_builder_attaches_to_leaf_and_counts_executed_root_attack() -> None:
    before = _state(phase2._raw_observation())
    attack = AttackEvent(
        sequence_index=0,
        log_type=LogType.ATTACK,
        raw={"public": "attack"},
        player_index=PlayerIndex.PLAYER_0,
        card=CardReference(card_id=46, serial=100, player_index=0),
        attack_id=0,
    )
    after = replace(
        before,
        observation=replace(before.observation, events=(attack,)),
    )

    leaf = evaluate_leaf(
        after,
        boundary="complete_own_turn",
        baseline_state=before,
    )
    assert leaf.deterministic_milestones is not None
    assert leaf.deterministic_milestones.attacks_this_turn == 1
    assert leaf.deterministic_milestones.terminal_class == (
        DeterministicTerminalClass.LIVE
    )


@pytest.mark.parametrize(
    ("result", "terminal_class", "catastrophic", "utility"),
    [
        (0, DeterministicTerminalClass.WIN, False, 1.0),
        (1, DeterministicTerminalClass.LOSS, True, -1.0),
    ],
)
def test_terminal_leaf_keeps_exact_outer_result_and_milestone(
    result: int,
    terminal_class: DeterministicTerminalClass,
    catastrophic: bool,
    utility: float,
) -> None:
    before = _state(phase2._raw_observation())
    after = _state(phase2._raw_observation(result=result))

    leaf = evaluate_leaf(after, boundary="terminal", baseline_state=before)
    assert leaf.utility == utility
    assert leaf.selected_utility_source == "terminal"
    assert leaf.deterministic_milestones is not None
    assert leaf.deterministic_milestones.terminal_class == terminal_class
    assert leaf.deterministic_milestones.catastrophic_failure is catastrophic


def test_builder_counts_destroyed_plan_and_exact_critical_card_use() -> None:
    state = _state(phase2._raw_observation())
    survival = next(
        plan
        for plan in state.plans
        if plan.actor == PlayerIndex.PLAYER_0
        and plan.kind == PlanKind.SURVIVE_OPPONENT_REPLY
    )
    before_plan = replace(
        survival,
        plan_id="critical-plan",
        status=PlanStatus.SATISFIED,
        confidence=1.0,
    )
    after_plan = replace(before_plan, status=PlanStatus.IMPOSSIBLE)
    obligation = Obligation(
        obligation_id="critical-obligation",
        plan_id=before_plan.plan_id,
        requirement_id="critical-resource",
        status=ObligationStatus.SATISFIED,
        urgency=1.0,
        completion_value=1.0,
        failure_cost=1.0,
        satisfying_resources=("card:2:serial:777",),
        competing_plans=(),
        evidence=("exact_provider",),
        confidence=1.0,
    )
    before = replace(state, plans=(before_plan,), obligations=(obligation,))
    event = AttachEvent(
        sequence_index=0,
        log_type=LogType.ATTACH,
        raw={"public": "attach"},
        player_index=PlayerIndex.PLAYER_0,
        card=CardReference(card_id=2, serial=777, player_index=0),
        target=CardReference(card_id=46, serial=100, player_index=0),
    )
    after = replace(
        state,
        plans=(after_plan,),
        obligations=(),
        observation=replace(state.observation, events=(event,)),
    )

    milestones = build_deterministic_milestone_vector(before, after)
    assert milestones.destroyed_critical_plan_count == 1
    assert milestones.critical_resource_consumption == 1


def _mirror_players(value: object, key: str | None = None) -> object:
    if isinstance(value, dict):
        mirrored = {
            item_key: _mirror_players(item, item_key)
            for item_key, item in value.items()
        }
        if isinstance(mirrored.get("players"), list):
            mirrored["players"] = list(reversed(mirrored["players"]))
        return mirrored
    if isinstance(value, list):
        return [_mirror_players(item, key) for item in value]
    if key in {"playerIndex", "yourIndex", "firstPlayer"} and value in (0, 1):
        return 1 - value
    if key == "result" and value in (0, 1):
        return 1 - value
    return value


def test_root_relative_milestones_are_seat_symmetric() -> None:
    raw = phase2._raw_observation()
    mirrored = _mirror_players(deepcopy(raw))
    first = _state(raw, PlayerIndex.PLAYER_0)
    second = _state(mirrored, PlayerIndex.PLAYER_1)

    assert build_deterministic_milestone_vector(
        first,
        first,
    ) == build_deterministic_milestone_vector(second, second)


def test_builder_rejects_non_root_safe_successor() -> None:
    state = _state(phase2._raw_observation())
    snapshot = state.observation.snapshot
    assert snapshot is not None
    unsafe = replace(
        state,
        observation=replace(
            state.observation,
            snapshot=replace(
                snapshot,
                view_player_index=PlayerIndex.PLAYER_1,
            ),
        ),
    )
    with pytest.raises(ValueError, match="not a root-safe view"):
        build_deterministic_milestone_vector(state, unsafe)
