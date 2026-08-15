from __future__ import annotations

from dataclasses import replace

from pokemon_tcg_ai.heuristics.baseline import (
    HeuristicBaselineConfig,
    run_heuristic_baseline,
)
from pokemon_tcg_ai.heuristics.evaluator import (
    LineOutcomeAvailability,
    PolicyDecisionLevel,
    RiskPosture,
    WithinClassEvaluation,
    classify_line_outcome,
)
from pokemon_tcg_ai.heuristics.oracles import OracleResult, OracleStatus
from pokemon_tcg_ai.heuristics.intent import (
    ContingentRecommendation,
    IntentResolutionStatus,
)
from pokemon_tcg_ai.heuristics.planners.base import annotation
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation

from tests.heuristics import test_intent as intent_fixtures
from tests.heuristics import test_planners as fixtures


_OPTIONS = (
    {"type": 13, "attackId": 1000},
    {
        "type": 8,
        "area": 2,
        "index": 0,
        "inPlayArea": 5,
        "inPlayIndex": 0,
    },
    {"type": 14},
)


def _baseline(
    *,
    line_outcomes=None,
    options=None,
    incoming_intent=None,
    config=None,
):
    cards, definitions, links = fixtures._definitions()
    raw = fixtures._raw_main(list(options or _OPTIONS))
    # A floor-guaranteed knockout keeps the attack as the baseline choice
    # (the lethal invariant disables setup-first preservation), preserving
    # the decision shape these fixtures were written around.
    raw["current"]["players"][1]["active"][0]["hp"] = 40
    parsed = parse_observation(raw, definition_index=links)
    result = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=fixtures._profile(cards),
        root_player=PlayerIndex.PLAYER_0,
        line_outcomes=line_outcomes,
        incoming_intent=incoming_intent,
        config=config,
    )
    return parsed, result


class _ProtectEndPlanner:
    code = "test_protect_end"

    def annotate(self, context, candidate):
        del context
        if "option:end" not in candidate.role_tags:
            return None
        return annotation(
            candidate,
            planner=self.code,
            protected=True,
            reason_codes=("test_planner_protection",),
        )


def test_baseline_is_deterministic_legal_and_prefers_ready_attack():
    parsed, first = _baseline()
    _, repeated = _baseline()
    prompt = parsed.actionable_prompt

    assert prompt is not None
    assert first.selected_indices == (0,)
    assert first.selected_indices == repeated.selected_indices
    assert not prompt.validate_selection(first.selected_indices)
    assert first.selected_assessment.total_score > 0
    assert first.emergency_fallback.candidate_id in {
        candidate.candidate_id
        for candidate in first.retained_candidates
    }
    selected_transition = next(
        transition
        for transition in first.transitions
        if transition.candidate_id == first.selected_candidate.candidate_id
    )
    assert first.outgoing_intent is not None
    assert (
        first.outgoing_intent.parent_program_id
        == selected_transition.program.program_id
    )
    assert (
        first.outgoing_intent.parent_program_branch_ids
        == selected_transition.program.dependent_prompt_parent_branch_ids
    )


def test_baseline_default_derives_typed_fail_closed_risk_posture():
    _, result = _baseline()

    assert result.risk_posture == RiskPosture.BALANCED
    assert result.risk_posture_decision.posture == result.risk_posture
    assert not result.risk_posture_decision.explicit_override
    assert result.risk_posture_decision.reason_codes == (
        "risk_posture_balanced_fail_closed",
    )
    assert "own_prize_clock_not_exact" in (
        result.risk_posture_decision.proof_gaps
    )


def test_baseline_explicit_risk_posture_remains_an_override():
    _, result = _baseline(
        config=HeuristicBaselineConfig(
            risk_posture=RiskPosture.PRESSING,
        )
    )

    assert result.risk_posture == RiskPosture.PRESSING
    assert result.risk_posture_decision.explicit_override
    assert result.risk_posture_decision.own_prize_clock is None
    assert result.risk_posture_decision.proof_gaps == ()
    assert result.risk_posture_decision.reason_codes == (
        "risk_posture_explicit_override:pressing",
    )


def test_baseline_propagates_planner_explanations_and_retention_roles():
    _, result = _baseline()
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in result.assessments
    }

    assert "productive_attack" in by_selection[(0,)].role_tags
    # CABT did not offer a legal retreat in this prompt, so an unused quota is
    # not enough to claim a current-turn promotion.
    assert "next_attacker_energy" in by_selection[(1,)].role_tags
    assert "end_turn" in by_selection[(2,)].role_tags
    assert by_selection[(2,)].total_score < 0
    assert "attack" in result.retention_report.covered_roles
    assert result.reason_codes == (
        "shared_policy_comparator_selected",
        "policy_deciding_level:plan_portfolio",
        "line_outcome_availability:not_evaluated",
    )
    assert (
        result.selection_deciding_level
        == PolicyDecisionLevel.PLAN_PORTFOLIO
    )


def test_real_planner_protection_reaches_baseline_retention_report():
    _, result = _baseline(
        config=HeuristicBaselineConfig(
            planners=(_ProtectEndPlanner(),),
            retention_limit=1,
        )
    )
    protected = next(
        candidate
        for candidate in result.generated_candidates
        if candidate.selected_indices == (2,)
    )
    protected_annotation = next(
        item
        for item in result.annotations
        if item.candidate_id == protected.candidate_id
    )

    assert not protected.unknown_semantics
    assert protected != result.emergency_fallback
    assert protected_annotation.protected
    assert protected.candidate_id in (
        result.retention_report.protected_candidate_ids
    )
    assert protected.candidate_id in {
        candidate.candidate_id for candidate in result.retained_candidates
    }


def test_resolution_intent_seed_and_follow_are_protected_end_to_end():
    _, _, incoming = intent_fixtures._intent()
    raw = {
        "current": intent_fixtures._current(),
        "logs": [
            {
                "type": 15,
                "playerIndex": 0,
                "cardId": 100,
                "serial": 1,
                "attackId": 11,
            }
        ],
        "select": intent_fixtures._select(
            select_type=1,
            context=15,
            effect=intent_fixtures._card(100, 1, 0),
            options=[
                {
                    "type": 3,
                    "area": 4,
                    "index": 0,
                    "playerIndex": 1,
                },
                {"type": 14},
            ],
        ),
    }
    parsed = intent_fixtures._parse(raw)
    links = intent_fixtures._definitions()
    incoming = replace(
        incoming,
        role_targets=("option:end",),
        contingent_recommendations=(
            ContingentRecommendation(
                source_component=incoming.source_component,
                role_tags=("option:end",),
                branch_consensus=True,
            ),
        ),
    )
    result = run_heuristic_baseline(
        parsed,
        definitions=links.definition_index,
        controlled_deck_profile=fixtures._profile(dict(links.cards)),
        root_player=PlayerIndex.PLAYER_0,
        incoming_intent=incoming,
        config=HeuristicBaselineConfig(retention_limit=1),
    )
    resolution = result.incoming_intent_resolution
    assert resolution is not None
    assert resolution.status == IntentResolutionStatus.FOLLOWED
    protected_id = resolution.recommended_candidate_id
    assert protected_id is not None
    assert resolution.seed_candidate_ids == (protected_id,)
    assert protected_id != result.emergency_fallback.candidate_id
    protected = next(
        candidate
        for candidate in result.generated_candidates
        if candidate.candidate_id == protected_id
    )
    assert not protected.unknown_semantics
    assert protected_id in result.retention_report.protected_candidate_ids
    assert protected_id in {
        candidate.candidate_id for candidate in result.retained_candidates
    }


def test_cabt_line_outcome_overrides_prompt_local_action_score():
    _, initial = _baseline()
    attack_score = initial.selected_assessment.total_score
    end_turn = next(
        assessment
        for assessment in initial.assessments
        if assessment.candidate.selected_indices == (2,)
    )
    assert end_turn.total_score < attack_score
    terminal = OracleResult(
        status=OracleStatus.PROVEN_TRUE,
        fact="terminal_result",
        value={"terminal": True, "outcome": "win", "utility": 1.0},
        evidence=("cabt_complete_line_terminal_win",),
    )
    proven_line = classify_line_outcome(
        end_turn.candidate.candidate_id,
        within_class=WithinClassEvaluation(
            floor_value=-100.0,
            likely_value=-100.0,
            ceiling_value=-100.0,
            confidence=1.0,
        ),
        semantic_action_count=1,
        terminal=terminal,
    )

    _, result = _baseline(
        line_outcomes={end_turn.candidate.candidate_id: proven_line},
        config=HeuristicBaselineConfig(retention_limit=1),
    )

    assert result.selected_indices == (2,)
    assert result.selected_assessment.line_outcome is proven_line
    assert (
        result.selected_assessment.line_outcome_availability
        == LineOutcomeAvailability.AVAILABLE
    )
    assert (
        result.selection_deciding_level
        == PolicyDecisionLevel.DETERMINISTIC_OUTCOME
    )
    assert "policy_deciding_level:deterministic_outcome" in result.reason_codes
    assert end_turn.candidate.candidate_id in (
        result.retention_report.protected_candidate_ids
    )
    assert end_turn.candidate.candidate_id in {
        candidate.candidate_id for candidate in result.retained_candidates
    }


def test_first_deciding_level_is_stable_under_option_permutation():
    _, original = _baseline()
    _, permuted = _baseline(options=tuple(reversed(_OPTIONS)))

    assert "productive_attack" in original.selected_assessment.role_tags
    assert "productive_attack" in permuted.selected_assessment.role_tags
    assert (
        original.selection_deciding_level
        == permuted.selection_deciding_level
        == PolicyDecisionLevel.PLAN_PORTFOLIO
    )
    assert original.reason_codes[1] == permuted.reason_codes[1]
