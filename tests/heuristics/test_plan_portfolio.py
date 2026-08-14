from __future__ import annotations

from dataclasses import dataclass

from pokemon_tcg_ai.heuristics import (
    HardClassification,
    HeuristicAssessment,
    PLAN_PORTFOLIO_VERSION,
    PlanPortfolioAuthority,
    PlanPortfolioAxis,
    PlanPortfolioDominance,
    PlanPortfolioVector,
    PolicyDecisionLevel,
    compare_assessments,
    compare_plan_portfolios,
    explain_assessment_preference,
    sort_assessments,
)


@dataclass(frozen=True)
class _Candidate:
    candidate_id: str
    selected_indices: tuple[int, ...]


def _axis(
    value: float,
    authority: PlanPortfolioAuthority = PlanPortfolioAuthority.HEURISTIC,
) -> PlanPortfolioAxis:
    return PlanPortfolioAxis(
        value=value,
        authority=authority,
        confidence=1.0,
        evidence=("test",),
    )


def _assessment(
    identifier: str,
    score: float,
    portfolio: PlanPortfolioVector,
    *,
    hard: HardClassification = HardClassification.NONE,
) -> HeuristicAssessment:
    return HeuristicAssessment(
        candidate=_Candidate(identifier, (int(identifier[-1]),)),
        hard_classification=hard,
        total_score=score,
        score_scale="test",
        components=(),
        confidence=1.0,
        reason_codes=(),
        role_tags=(),
        plan_portfolio=portfolio,
    )


def test_plan_portfolio_contract_is_versioned_and_positive_direction() -> None:
    vector = PlanPortfolioVector(
        candidate_id="candidate:1",
        urgent_goals_preserved=_axis(2),
        negative_opportunity_cost=_axis(-0.25),
    )
    assert vector.version == PLAN_PORTFOLIO_VERSION
    assert set(vector.axes()) == {
        "urgent_goals_preserved",
        "negative_opportunity_cost",
    }


def test_portfolio_dominance_precedes_residual_scalar_value() -> None:
    stronger = PlanPortfolioVector(
        candidate_id="candidate:1",
        urgent_goals_preserved=_axis(1),
        viable_alternative_routes=_axis(3),
    )
    weaker = PlanPortfolioVector(
        candidate_id="candidate:2",
        urgent_goals_preserved=_axis(1),
        viable_alternative_routes=_axis(2),
    )
    first = _assessment("candidate:1", -1.0, stronger)
    second = _assessment("candidate:2", 1.0, weaker)

    assert compare_plan_portfolios(
        stronger,
        weaker,
    ) == PlanPortfolioDominance.FIRST_DOMINATES
    assert compare_assessments(first, second) == -1
    assert (
        explain_assessment_preference(first, second).deciding_level
        == PolicyDecisionLevel.PLAN_PORTFOLIO
    )


def test_unknown_masks_and_different_authorities_are_not_zero() -> None:
    routes = PlanPortfolioVector(
        candidate_id="candidate:1",
        viable_alternative_routes=_axis(
            4,
            PlanPortfolioAuthority.ALLOCATOR_EXACT,
        ),
    )
    control = PlanPortfolioVector(
        candidate_id="candidate:2",
        control_lower_bound=_axis(
            0.8,
            PlanPortfolioAuthority.CONSERVATIVE_MODEL,
        ),
    )
    incompatible_authority = PlanPortfolioVector(
        candidate_id="candidate:3",
        viable_alternative_routes=_axis(
            1,
            PlanPortfolioAuthority.HEURISTIC,
        ),
    )
    assert compare_plan_portfolios(
        routes,
        control,
    ) == PlanPortfolioDominance.UNKNOWN
    assert compare_plan_portfolios(
        routes,
        incompatible_authority,
    ) == PlanPortfolioDominance.UNKNOWN


def test_incomparable_portfolios_share_a_front_and_sort_permutation_stably() -> None:
    left = PlanPortfolioVector(
        candidate_id="candidate:1",
        urgent_goals_preserved=_axis(2),
        viable_alternative_routes=_axis(1),
    )
    right = PlanPortfolioVector(
        candidate_id="candidate:2",
        urgent_goals_preserved=_axis(1),
        viable_alternative_routes=_axis(2),
    )
    first = _assessment("candidate:1", 0.2, left)
    second = _assessment("candidate:2", 0.8, right)
    assert compare_plan_portfolios(
        left,
        right,
    ) == PlanPortfolioDominance.INCOMPARABLE
    expected = ("candidate:2", "candidate:1")
    for values in ((first, second), (second, first)):
        assert tuple(
            item.candidate.candidate_id for item in sort_assessments(values)
        ) == expected


def test_hard_safety_remains_above_plan_portfolio() -> None:
    dominant = PlanPortfolioVector(
        candidate_id="candidate:1",
        urgent_goals_preserved=_axis(10),
    )
    weak = PlanPortfolioVector(
        candidate_id="candidate:2",
        urgent_goals_preserved=_axis(0),
    )
    forbidden = _assessment(
        "candidate:1",
        1.0,
        dominant,
        hard=HardClassification.FORBIDDEN,
    )
    legal = _assessment("candidate:2", -1.0, weak)
    assert compare_assessments(forbidden, legal) == 1
    assert (
        explain_assessment_preference(forbidden, legal).deciding_level
        == PolicyDecisionLevel.HARD_SAFETY
    )
