"""Exact stochastic milestone calculations stay bounded and auditable."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import combinations

import pytest

from pokemon_tcg_ai.search.belief import HiddenZoneBelief
from pokemon_tcg_ai.search.chance import (
    STOCHASTIC_MILESTONE_VERSION,
    CandidateChanceCertificate,
    CardRequirement,
    ComparisonScopeId,
    ExactChanceMethod,
    ExactRequirementAnalysis,
    ProbabilityBound,
    StochasticDominance,
    StochasticMilestoneVector,
    compare_stochastic_milestones,
    enumerate_stochastic_milestones,
    exact_draw_requirement_analysis,
    exact_hidden_draw_requirement_analysis,
    exact_hidden_zone_hit_probability,
    exact_hypergeometric_at_least,
    hidden_draw_comparison_scope_id,
)


SCOPE = ComparisonScopeId("turn-7:next-two-draws")


def _requirement(
    requirement_id: str,
    *card_ids: int,
    minimum: int = 1,
    consumes_card: bool = True,
) -> CardRequirement:
    return CardRequirement(
        requirement_id=requirement_id,
        target_card_ids=frozenset(card_ids),
        minimum=minimum,
        consumes_card=consumes_card,
    )


def test_exact_hypergeometric_known_draws() -> None:
    result = exact_hypergeometric_at_least(
        population=10,
        successes=4,
        draws=2,
    )
    assert result is not None
    assert result.is_exact
    assert result.lower == pytest.approx(2.0 / 3.0)
    assert exact_hypergeometric_at_least(
        population=2,
        successes=3,
        draws=1,
    ) is None


def test_hidden_zone_draw_and_whole_zone_search_are_distinct() -> None:
    belief = HiddenZoneBelief(
        unassigned_counts={1: 2, 2: 2},
        unassigned_zone_sizes={"deck": 2, "hand": 2},
        known_cards_by_zone={"deck": (), "hand": ()},
    )

    next_draw = exact_hidden_zone_hit_probability(
        belief,
        target_card_ids={1},
        draws=1,
    )
    whole_deck = exact_hidden_zone_hit_probability(
        belief,
        target_card_ids={1},
    )

    assert next_draw is not None
    assert whole_deck is not None
    assert next_draw.lower == pytest.approx(0.5)
    assert whole_deck.lower == pytest.approx(5.0 / 6.0)


def test_known_positions_fail_closed_for_next_draw_certificates() -> None:
    belief = HiddenZoneBelief(
        unassigned_counts={1: 2, 2: 2},
        unassigned_zone_sizes={"deck": 2, "hand": 2},
        known_cards_by_zone={"deck": (), "hand": ()},
        known_positions_by_zone={"deck": {0: 1}},
    )

    assert exact_hidden_zone_hit_probability(
        belief,
        target_card_ids={1},
        draws=1,
    ) is None
    # Position is irrelevant to a whole-zone search, whose count marginal is
    # still exact.
    assert exact_hidden_zone_hit_probability(
        belief,
        target_card_ids={1},
    ) is not None


def test_hidden_draw_requirement_wrapper_rejects_fixed_deck_information() -> None:
    requirements = (_requirement("energy", 1),)
    exchangeable = HiddenZoneBelief(
        unassigned_counts={1: 2, 2: 2},
        unassigned_zone_sizes={"deck": 2, "hand": 2},
        known_cards_by_zone={"deck": (), "hand": ()},
    )
    fixed_card = HiddenZoneBelief(
        unassigned_counts={1: 1, 2: 2},
        unassigned_zone_sizes={"deck": 1, "hand": 2},
        known_cards_by_zone={"deck": (1,), "hand": ()},
    )
    fixed_position = HiddenZoneBelief(
        unassigned_counts={1: 2, 2: 2},
        unassigned_zone_sizes={"deck": 2, "hand": 2},
        known_cards_by_zone={"deck": (), "hand": ()},
        known_positions_by_zone={"deck": {1: 1}},
    )

    result = exact_hidden_draw_requirement_analysis(
        exchangeable,
        draws=1,
        requirements=requirements,
    )

    assert result is not None
    assert result.population == 4
    assert result.all_requirements.lower == pytest.approx(0.5)
    assert exact_hidden_draw_requirement_analysis(
        fixed_card,
        draws=1,
        requirements=requirements,
    ) is None
    assert exact_hidden_draw_requirement_analysis(
        fixed_position,
        draws=1,
        requirements=requirements,
    ) is None


def test_hidden_draw_wrapper_rejects_nonconserving_forged_population() -> None:
    forged = HiddenZoneBelief(
        unassigned_counts={1: 2, 2: 2},
        unassigned_zone_sizes={"deck": 1, "hand": 1},
        known_cards_by_zone={"deck": (), "hand": ()},
    )

    assert forged.is_consistent
    assert exact_hidden_draw_requirement_analysis(
        forged,
        draws=1,
        requirements=(_requirement("energy", 1),),
    ) is None


def test_multivariate_draw_analysis_handles_disjoint_requirements() -> None:
    result = exact_draw_requirement_analysis(
        {1: 2, 2: 2, 3: 2},
        draws=2,
        requirements=(
            _requirement("energy", 1),
            _requirement("evolution", 2),
        ),
    )
    assert result is not None
    assert result.total_combination_weight == 15
    assert result.achievement_state_count > 0
    assert not hasattr(result, "branch_count")
    assert result.all_requirements.lower == pytest.approx(4.0 / 15.0)
    assert result.any_requirement.lower == pytest.approx(14.0 / 15.0)
    assert result.miss_every_requirement.lower == pytest.approx(1.0 / 15.0)
    assert dict(result.individual_requirements)["energy"].lower == (
        pytest.approx(9.0 / 15.0)
    )


def test_consumed_requirements_cannot_reuse_one_physical_card() -> None:
    result = exact_draw_requirement_analysis(
        {1: 2, 2: 2, 3: 2},
        draws=1,
        requirements=(
            _requirement("first", 1, 2),
            _requirement("second", 2, 3),
        ),
    )
    assert result is not None
    assert result.all_requirements.lower == pytest.approx(0.0)
    assert result.any_requirement.lower == pytest.approx(1.0)
    assert result.miss_every_requirement.lower == pytest.approx(0.0)


def test_overlap_requires_explicit_non_consuming_semantics() -> None:
    result = exact_draw_requirement_analysis(
        {1: 2, 2: 2, 3: 2},
        draws=1,
        requirements=(
            _requirement("first", 1, 2, consumes_card=False),
            _requirement("second", 2, 3, consumes_card=False),
        ),
    )

    assert result is not None
    assert result.all_requirements.lower == pytest.approx(1.0 / 3.0)
    assert result.any_requirement.lower == pytest.approx(1.0)

    mixed = exact_draw_requirement_analysis(
        {1: 1, 2: 1},
        draws=1,
        requirements=(
            _requirement("consumed", 1),
            _requirement("observed", 1, consumes_card=False),
        ),
    )
    assert mixed is not None
    assert mixed.all_requirements.lower == pytest.approx(0.5)


def test_multivariate_weights_match_brute_force_with_quantity_requirements() -> None:
    cards = (1, 1, 2, 2, 3)
    requirements = (
        _requirement("two-compatible", 1, 2, minimum=2),
        _requirement("special", 2, 3),
    )
    result = exact_draw_requirement_analysis(
        {1: 2, 2: 2, 3: 1},
        draws=3,
        requirements=requirements,
    )
    assert result is not None

    branches = tuple(combinations(range(len(cards)), 3))
    all_hits = sum(
        sum(cards[index] in {1, 2} for index in branch) >= 2
        and any(cards[index] in {2, 3} for index in branch)
        for branch in branches
    )
    assert result.all_requirements.lower == pytest.approx(
        all_hits / len(branches)
    )


def test_oversized_draw_problem_fails_closed_without_sampling() -> None:
    requirements = tuple(
        _requirement(f"requirement-{index}", index + 1)
        for index in range(5)
    )
    assert exact_draw_requirement_analysis(
        {index + 1: 4 for index in range(10)},
        draws=4,
        requirements=requirements,
    ) is None
    assert exact_draw_requirement_analysis(
        {1: 20},
        draws=13,
        requirements=(_requirement("one", 1),),
    ) is None


def test_finite_branch_enumeration_builds_exact_probability_axes() -> None:
    result = enumerate_stochastic_milestones(
        (
            (
                0.25,
                {
                    "terminal_win": True,
                    "terminal_loss": False,
                    "attack_continuity": True,
                    "catastrophic_failure": False,
                },
            ),
            (
                0.75,
                {
                    "terminal_win": False,
                    "terminal_loss": True,
                    "attack_continuity": False,
                    "catastrophic_failure": True,
                },
            ),
        ),
        comparison_scope_id=SCOPE,
    )
    assert result is not None
    assert result.comparison_scope_id == SCOPE
    assert result.method == ExactChanceMethod.ENUMERATED
    assert result.branch_count == 2
    assert result.terminal_win_probability == ProbabilityBound.exact(0.25)
    assert result.terminal_loss_probability == ProbabilityBound.exact(0.75)
    with pytest.raises(ValueError, match="sum to one"):
        enumerate_stochastic_milestones(
            ((0.9, {"attack_continuity": True}),),
            comparison_scope_id=SCOPE,
        )


def test_finite_enumeration_rejects_non_boolean_outcomes_and_zero_weight() -> None:
    with pytest.raises(ValueError, match="strict booleans"):
        enumerate_stochastic_milestones(
            ((1.0, {"attack_continuity": 1}),),
            comparison_scope_id=SCOPE,
        )
    with pytest.raises(ValueError, match="finite and positive"):
        enumerate_stochastic_milestones(
            (
                (0.0, {"attack_continuity": True}),
                (1.0, {"attack_continuity": False}),
            ),
            comparison_scope_id=SCOPE,
        )
    with pytest.raises(ValueError, match="terminal win and loss"):
        enumerate_stochastic_milestones(
            (
                (
                    1.0,
                    {"terminal_win": True, "terminal_loss": True},
                ),
            ),
            comparison_scope_id=SCOPE,
        )
    assert enumerate_stochastic_milestones(
        (),
        comparison_scope_id=SCOPE,
    ) is None


def test_finite_enumeration_fails_closed_above_32_branches() -> None:
    branches = tuple(
        (1.0 / 33.0, {"attack_continuity": bool(index % 2)})
        for index in range(33)
    )

    assert enumerate_stochastic_milestones(
        branches,
        comparison_scope_id=SCOPE,
    ) is None


def test_stochastic_pareto_requires_equal_axis_evidence() -> None:
    stronger = StochasticMilestoneVector(
        comparison_scope_id=SCOPE,
        terminal_win_probability=ProbabilityBound.exact(0.6),
        terminal_loss_probability=ProbabilityBound.exact(0.1),
        attack_continuity_probability=ProbabilityBound.exact(0.8),
        catastrophic_failure_probability=ProbabilityBound.exact(0.1),
    )
    weaker = StochasticMilestoneVector(
        comparison_scope_id=SCOPE,
        terminal_win_probability=ProbabilityBound.exact(0.5),
        terminal_loss_probability=ProbabilityBound.exact(0.1),
        attack_continuity_probability=ProbabilityBound.exact(0.7),
        catastrophic_failure_probability=ProbabilityBound.exact(0.2),
    )
    missing_axis = StochasticMilestoneVector(
        comparison_scope_id=SCOPE,
        terminal_win_probability=ProbabilityBound.exact(0.5),
    )

    assert compare_stochastic_milestones(
        stronger,
        weaker,
    ) == StochasticDominance.FIRST_DOMINATES
    assert compare_stochastic_milestones(
        stronger,
        missing_axis,
    ) == StochasticDominance.UNKNOWN


def test_stochastic_pareto_treats_roundoff_scale_differences_as_equal() -> None:
    first = StochasticMilestoneVector(
        comparison_scope_id=SCOPE,
        attack_continuity_probability=ProbabilityBound.exact(0.5),
    )
    roundoff_peer = StochasticMilestoneVector(
        comparison_scope_id=SCOPE,
        attack_continuity_probability=ProbabilityBound.exact(0.5 + 5e-13),
    )

    assert (
        compare_stochastic_milestones(first, roundoff_peer)
        == StochasticDominance.EQUIVALENT
    )


def test_comparison_scope_identifies_question_not_draw_treatment() -> None:
    common = {
        "strategic_state_fingerprint": "state",
        "belief_fingerprint": "belief",
        "plan_id": "plan:attack-next-turn",
        "requirement_ids": ("energy", "switch"),
        "deadline": "before_next_attack",
    }
    same_question = hidden_draw_comparison_scope_id(**common)
    different_requirements = hidden_draw_comparison_scope_id(
        **{**common, "requirement_ids": ("energy",)},
    )
    reordered_requirements = hidden_draw_comparison_scope_id(
        **{**common, "requirement_ids": ("switch", "energy")},
    )
    different_deadline = hidden_draw_comparison_scope_id(
        **{**common, "deadline": "before_turn_end"},
    )
    draw_one = StochasticMilestoneVector(
        comparison_scope_id=same_question,
        attack_continuity_probability=ProbabilityBound.exact(0.2),
    )
    draw_three = StochasticMilestoneVector(
        comparison_scope_id=same_question,
        attack_continuity_probability=ProbabilityBound.exact(0.6),
    )
    other_question = StochasticMilestoneVector(
        comparison_scope_id=different_requirements,
        attack_continuity_probability=ProbabilityBound.exact(0.9),
    )
    other_deadline = StochasticMilestoneVector(
        comparison_scope_id=different_deadline,
        attack_continuity_probability=ProbabilityBound.exact(0.9),
    )

    assert same_question == hidden_draw_comparison_scope_id(**common)
    assert same_question != reordered_requirements
    assert compare_stochastic_milestones(
        draw_three,
        draw_one,
    ) == StochasticDominance.FIRST_DOMINATES
    assert compare_stochastic_milestones(
        draw_one,
        other_question,
    ) == StochasticDominance.UNKNOWN
    assert compare_stochastic_milestones(
        draw_one,
        other_deadline,
    ) == StochasticDominance.UNKNOWN


def test_exact_vector_rejects_forged_partial_coverage_or_uncertainty() -> None:
    with pytest.raises(ValueError, match="full branch coverage"):
        StochasticMilestoneVector(
            comparison_scope_id=SCOPE,
            attack_continuity_probability=ProbabilityBound.exact(0.5),
            branch_coverage=0.5,
        )
    with pytest.raises(ValueError, match="uncertain intervals"):
        StochasticMilestoneVector(
            comparison_scope_id=SCOPE,
            attack_continuity_probability=ProbabilityBound(
                lower=0.4,
                upper=0.6,
            ),
        )
    assert math.isclose(
        ProbabilityBound.exact(0.5).lower,
        ProbabilityBound.exact(0.5).upper,
    )


def test_probability_and_vector_constructor_invariants() -> None:
    for lower, upper in (
        (True, 1.0),
        (0.6, 0.5),
        (-0.1, 0.5),
        (0.0, math.inf),
    ):
        with pytest.raises(ValueError):
            ProbabilityBound(lower=lower, upper=upper)
    with pytest.raises(ValueError):
        ProbabilityBound.exact(False)
    with pytest.raises(ValueError, match="cannot exceed one"):
        StochasticMilestoneVector(
            comparison_scope_id=SCOPE,
            terminal_win_probability=ProbabilityBound.exact(0.7),
            terminal_loss_probability=ProbabilityBound.exact(0.4),
        )
    with pytest.raises(ValueError, match="typed comparison scope"):
        StochasticMilestoneVector(
            comparison_scope_id="raw-scope",  # type: ignore[arg-type]
            attack_continuity_probability=ProbabilityBound.exact(0.5),
        )
    with pytest.raises(ValueError, match="positive branch count"):
        StochasticMilestoneVector(
            comparison_scope_id=SCOPE,
            attack_continuity_probability=ProbabilityBound.exact(0.5),
            method=ExactChanceMethod.ENUMERATED,
            branch_count=0,
        )
    with pytest.raises(ValueError, match="cannot claim enumerated"):
        StochasticMilestoneVector(
            comparison_scope_id=SCOPE,
            attack_continuity_probability=ProbabilityBound.exact(0.5),
            method=ExactChanceMethod.ANALYTIC_EXACT,
            branch_count=1,
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        StochasticMilestoneVector(
            comparison_scope_id=SCOPE,
            attack_continuity_probability=ProbabilityBound.exact(0.5),
            branch_count=True,
        )


def test_card_and_integer_inputs_reject_bool_or_invalid_id_aliases() -> None:
    normalized = CardRequirement(
        requirement_id="energy",
        target_card_ids=[2, 1, 2],  # type: ignore[arg-type]
    )
    assert normalized.target_card_ids == frozenset({1, 2})
    with pytest.raises(ValueError, match="positive integer IDs"):
        _requirement("bad", True)
    with pytest.raises(ValueError, match="positive integer IDs"):
        _requirement("bad", 0)
    with pytest.raises(ValueError, match="consumes_card must be boolean"):
        CardRequirement(
            requirement_id="bad",
            target_card_ids=frozenset({1}),
            consumes_card=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="positive integer"):
        _requirement("bad", 1, minimum=True)
    with pytest.raises(ValueError, match="population"):
        exact_hypergeometric_at_least(
            population=True,
            successes=1,
            draws=1,
        )
    with pytest.raises(ValueError, match="integer IDs"):
        exact_draw_requirement_analysis(
            {True: 1},
            draws=1,
            requirements=(_requirement("one", 1),),
        )
    with pytest.raises(ValueError, match="draw count"):
        exact_draw_requirement_analysis(
            {1: 1},
            draws=True,
            requirements=(_requirement("one", 1),),
        )


def test_exact_requirement_analysis_rejects_forged_metadata_and_order() -> None:
    analysis = exact_draw_requirement_analysis(
        {1: 2, 2: 2},
        draws=2,
        requirements=(
            _requirement("one", 1),
            _requirement("two", 2),
        ),
    )
    assert analysis is not None

    with pytest.raises(ValueError, match="conserve"):
        replace(
            analysis,
            total_combination_weight=analysis.total_combination_weight + 1,
        )
    with pytest.raises(ValueError, match="positive integer"):
        replace(analysis, achievement_state_count=True)
    with pytest.raises(ValueError, match="cannot exceed physical"):
        replace(
            analysis,
            achievement_state_count=analysis.total_combination_weight + 1,
        )
    with pytest.raises(ValueError, match="analytic exact"):
        replace(analysis, method=ExactChanceMethod.ENUMERATED)
    with pytest.raises(ValueError, match="exact probability bounds"):
        replace(
            analysis,
            any_requirement=ProbabilityBound(lower=0.5, upper=0.6),
        )
    with pytest.raises(ValueError, match="cannot exceed any-hit"):
        replace(
            analysis,
            all_requirements=ProbabilityBound.exact(0.8),
            any_requirement=ProbabilityBound.exact(0.7),
            miss_every_requirement=ProbabilityBound.exact(0.3),
        )


def _candidate_certificate(
    *,
    candidate_id: str = "candidate:draw-two",
    draws: int = 2,
) -> CandidateChanceCertificate:
    requirements = (
        _requirement("energy", 1),
        _requirement("switch", 2),
    )
    analysis = exact_draw_requirement_analysis(
        {1: 2, 2: 2, 3: 2},
        draws=draws,
        requirements=requirements,
    )
    assert analysis is not None
    scope = hidden_draw_comparison_scope_id(
        strategic_state_fingerprint="state-fingerprint",
        belief_fingerprint="belief-fingerprint",
        plan_id="plan:attack-next-turn",
        requirement_ids=("energy", "switch"),
        deadline="before_next_attack",
    )
    vector = StochasticMilestoneVector(
        comparison_scope_id=scope,
        attack_continuity_probability=analysis.all_requirements,
        evidence=("exact_hidden_draw_requirements",),
    )
    return CandidateChanceCertificate(
        candidate_id=candidate_id,
        comparison_scope_id=scope,
        strategic_state_fingerprint="state-fingerprint",
        belief_fingerprint="belief-fingerprint",
        plan_id="plan:attack-next-turn",
        requirement_ids=("energy", "switch"),
        deadline="before_next_attack",
        draws=draws,
        analysis=analysis,
        vector=vector,
        evidence=("exchangeable_hidden_population",),
    )


def test_candidate_chance_certificate_binds_exact_question_and_treatment() -> None:
    draw_one = _candidate_certificate(
        candidate_id="candidate:draw-one",
        draws=1,
    )
    draw_three = _candidate_certificate(
        candidate_id="candidate:draw-three",
        draws=3,
    )

    assert draw_one.comparison_scope_id == draw_three.comparison_scope_id
    assert draw_one.analysis.draws == 1
    assert draw_three.analysis.draws == 3
    assert compare_stochastic_milestones(
        draw_three.vector,
        draw_one.vector,
    ) == StochasticDominance.FIRST_DOMINATES


def test_candidate_chance_certificate_rejects_forged_links() -> None:
    certificate = _candidate_certificate()
    other_scope = hidden_draw_comparison_scope_id(
        strategic_state_fingerprint="state-fingerprint",
        belief_fingerprint="belief-fingerprint",
        plan_id="plan:attack-next-turn",
        requirement_ids=("energy",),
        deadline="before_next_attack",
    )

    with pytest.raises(ValueError, match="exact question"):
        replace(certificate, belief_fingerprint="other-belief")
    with pytest.raises(ValueError, match="disagree with analysis"):
        replace(certificate, requirement_ids=("switch", "energy"))
    with pytest.raises(ValueError, match="exact question"):
        replace(certificate, deadline="before_turn_end")
    with pytest.raises(ValueError, match="draw count disagrees"):
        replace(certificate, draws=1)
    with pytest.raises(ValueError, match="vector scope"):
        replace(
            certificate,
            vector=replace(
                certificate.vector,
                comparison_scope_id=other_scope,
            ),
        )
    with pytest.raises(ValueError, match="continuity"):
        replace(
            certificate,
            vector=replace(
                certificate.vector,
                attack_continuity_probability=ProbabilityBound.exact(0.0),
            ),
        )
    with pytest.raises(ValueError, match="unrelated axes"):
        replace(
            certificate,
            vector=replace(
                certificate.vector,
                terminal_win_probability=ProbabilityBound.exact(0.0),
            ),
        )
    enumerated = StochasticMilestoneVector(
        comparison_scope_id=certificate.comparison_scope_id,
        attack_continuity_probability=certificate.analysis.all_requirements,
        method=ExactChanceMethod.ENUMERATED,
        branch_count=1,
    )
    with pytest.raises(ValueError, match="vector must be analytic exact"):
        replace(certificate, vector=enumerated)
    with pytest.raises(ValueError, match="named evidence"):
        replace(certificate, evidence=())
    with pytest.raises(ValueError, match="candidate ID"):
        replace(certificate, candidate_id="")
    with pytest.raises(ValueError, match="semantic deadline"):
        replace(certificate, deadline="")
    with pytest.raises(ValueError, match="version"):
        replace(certificate, version="stochastic-milestones.v1")


def test_candidate_certificate_version_and_method_are_exact() -> None:
    certificate = _candidate_certificate()

    assert certificate.version == STOCHASTIC_MILESTONE_VERSION
    assert certificate.analysis.method == ExactChanceMethod.ANALYTIC_EXACT
    assert certificate.vector.method == ExactChanceMethod.ANALYTIC_EXACT
    assert certificate.vector.branch_count == 0
