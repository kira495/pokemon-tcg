from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from pokemon_tcg_ai.heuristics.evaluator import (
    WithinClassEvaluation,
    classify_line_outcome,
)
from pokemon_tcg_ai.heuristics.oracles import OracleResult, OracleStatus
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.policies.strategic import StrategicHeuristicPolicy
from pokemon_tcg_ai.policies.strategic_search import StrategicSearchPolicy
from pokemon_tcg_ai.search.posterior import (
    OPEN_WORLD_PRIOR_MASS,
    build_opponent_prior,
)

from tests.heuristics import test_strategic_phase2 as phase2
from tests.heuristics.test_baseline import _baseline
from tests.search.test_pipeline import _TerminalArena, _config


def _actionable():
    phase2.StrategicPhaseTwoTest.setUpClass()
    raw = phase2._raw_observation()
    raw["select"] = {
        "type": 0,
        "context": 0,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": None,
        "option": [
            {"type": 13, "attackId": 45},
            {"type": 14},
        ],
    }
    return parse_observation(
        raw,
        definition_index=phase2.StrategicPhaseTwoTest.link_index,
    )


def _search_actionable():
    phase2.StrategicPhaseTwoTest.setUpClass()
    raw = phase2._raw_observation()
    raw["current"]["players"][0]["deckCount"] = 54
    raw["current"]["players"][1]["deckCount"] = 53
    raw["select"] = {
        "type": 0,
        "context": 0,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": None,
        "option": [
            {"type": 13, "attackId": 45},
            {"type": 14},
        ],
    }
    return parse_observation(
        raw,
        definition_index=phase2.StrategicPhaseTwoTest.link_index,
    )


def _fire_prior():
    fire = tuple(phase2.StrategicPhaseTwoTest.deck)
    return build_opponent_prior(
        unknown_library=((fire, 1.0, "test-library", "fire"),),
        unknown_mass=1.0,
    )


def test_strategic_policy_converts_baseline_to_valid_decision():
    parsed = _actionable()
    policy = StrategicHeuristicPolicy(
        deck=phase2.StrategicPhaseTwoTest.deck,
        cards=phase2.StrategicPhaseTwoTest.cards,
        seed=7,
        seat=0,
    )

    decision = policy.decide(parsed)
    prompt = parsed.actionable_prompt

    assert prompt is not None
    assert decision.selected_indices == (0,)
    assert not prompt.validate_selection(decision.selected_indices)
    assert decision.diagnostics["policy"] == "strategic"
    assert decision.diagnostics.get("fallback") is None
    assert (
        decision.diagnostics["ranked_option_score_scale"]
        == "shared_policy_rank.v1"
    )
    assert decision.diagnostics["policy_deciding_level"]
    assert decision.diagnostics["line_outcome_availability"] == "not_evaluated"
    assert policy.last_result is not None
    assert (
        policy.public_knowledge.update_fingerprint
        == policy.last_result.strategic_state.public_knowledge.update_fingerprint
    )


def test_strategic_policy_exposes_typed_risk_posture_derivation():
    parsed = _actionable()
    policy = StrategicHeuristicPolicy(
        deck=phase2.StrategicPhaseTwoTest.deck,
        cards=phase2.StrategicPhaseTwoTest.cards,
        seed=8,
        seat=0,
    )

    decision = policy.decide(parsed)
    posture = decision.diagnostics["risk_posture_decision"]

    assert decision.diagnostics["risk_posture"] == "balanced"
    assert posture["explicit_override"] is False
    assert posture["reason_codes"] == (
        "risk_posture_balanced_fail_closed",
    )
    assert "own_prize_clock_not_exact" in posture["proof_gaps"]
    assert "opponent_prize_clock_not_exact" in posture["proof_gaps"]
    assert (
        "joint_attack_survival_compatibility_unproven"
        in posture["proof_gaps"]
    )
    assert posture["own_prize_clock"] is None
    assert posture["opponent_prize_clock"] is None
    assert posture["low_risk_route_viable"] is None
    assert (
        posture["conservative_routes_preserve_plausible_win"] is None
    )
    assert policy.last_result is not None
    assert decision.diagnostics["reason_codes"] == (
        policy.last_result.reason_codes
    )


def test_public_option_rank_uses_categorical_policy_comparator():
    _, initial = _baseline()
    end_turn = next(
        assessment
        for assessment in initial.assessments
        if assessment.candidate.selected_indices == (2,)
    )
    terminal = OracleResult(
        status=OracleStatus.PROVEN_TRUE,
        fact="terminal_result",
        value={"terminal": True, "outcome": "win", "utility": 1.0},
        evidence=("cabt_complete_line_terminal_win",),
    )
    proven_line = classify_line_outcome(
        end_turn.candidate.candidate_id,
        within_class=WithinClassEvaluation(
            floor_value=-1.0,
            likely_value=-1.0,
            ceiling_value=-1.0,
            confidence=1.0,
        ),
        semantic_action_count=1,
        terminal=terminal,
    )
    _, result = _baseline(
        line_outcomes={end_turn.candidate.candidate_id: proven_line},
    )

    ranked = StrategicHeuristicPolicy._ranked_options(result)

    assert ranked[0].choice_index == 2
    assert ranked[0].score > ranked[1].score
    assert "policy_deciding_level:deterministic_outcome" in ranked[0].reason


def test_strategic_search_policy_defaults_to_heuristics_without_search():
    parsed = _search_actionable()
    heuristic_policy = StrategicHeuristicPolicy(
        deck=phase2.StrategicPhaseTwoTest.deck,
        cards=phase2.StrategicPhaseTwoTest.cards,
        seed=10,
        seat=0,
    )
    policy = StrategicSearchPolicy(
        deck=phase2.StrategicPhaseTwoTest.deck,
        cards=phase2.StrategicPhaseTwoTest.cards,
        seed=10,
        seat=0,
        opponent_prior=_fire_prior(),
        arena_factory=lambda: None,
        search_config=_config(),
    )
    # The class default is now on; this test covers the gate-off path, which
    # remains supported behaviour for taking search out of play.
    policy.search_enabled = False

    expected = heuristic_policy.decide(parsed)
    with patch(
        "pokemon_tcg_ai.policies.strategic_search.run_search_pipeline"
    ) as search_pipeline:
        decision = policy.decide(parsed)

    search_pipeline.assert_not_called()
    assert decision.selected_indices == expected.selected_indices
    assert decision.ranked_options == expected.ranked_options
    assert decision.diagnostics["search_enabled"] is False
    assert policy.last_result is not None
    assert policy.last_pipeline_result is None
    assert policy.last_fallback_trace is None


def test_strategic_search_policy_runs_injected_common_world_search_when_enabled():
    parsed = _search_actionable()
    arena = _TerminalArena(phase2.StrategicPhaseTwoTest.link_index)
    policy = StrategicSearchPolicy(
        deck=phase2.StrategicPhaseTwoTest.deck,
        cards=phase2.StrategicPhaseTwoTest.cards,
        seed=11,
        seat=0,
        opponent_prior=_fire_prior(),
        arena_factory=lambda: arena,
        search_config=_config(),
    )
    policy.search_enabled = True

    decision = policy.decide(parsed)
    prompt = parsed.actionable_prompt

    assert prompt is not None
    assert decision.selected_indices == (1,)
    assert not prompt.validate_selection(decision.selected_indices)
    assert decision.diagnostics["policy"] == "strategic_search"
    assert decision.diagnostics["search_outcome"] == "search_override"
    assert decision.diagnostics["search_override"] is True
    assert policy.last_pipeline_result is not None
    assert policy.last_result is policy.last_pipeline_result.baseline
    assert len(policy.public_knowledge.processed_observation_fingerprints) == 1
    assert arena.closed
    assert arena.live_node_count == 0


def test_strategic_search_policy_uses_heuristic_on_pipeline_exception():
    parsed = _search_actionable()
    policy = StrategicSearchPolicy(
        deck=phase2.StrategicPhaseTwoTest.deck,
        cards=phase2.StrategicPhaseTwoTest.cards,
        seed=13,
        seat=0,
        opponent_prior=_fire_prior(),
        arena_factory=lambda: None,
        search_config=_config(),
    )
    policy.search_enabled = True

    with patch(
        "pokemon_tcg_ai.policies.strategic_search.run_search_pipeline",
        side_effect=RuntimeError("injected pipeline failure"),
    ):
        decision = policy.decide(parsed)

    prompt = parsed.actionable_prompt
    assert prompt is not None
    assert not prompt.validate_selection(decision.selected_indices)
    assert decision.selected_indices == (0,)
    assert decision.diagnostics["policy"] == "strategic_search"
    assert decision.diagnostics["search_fallback"] == "pipeline_failure"
    assert decision.diagnostics["search_error_type"] == "RuntimeError"
    assert (
        decision.diagnostics["search_outcome"]
        == "fallback_after_policy_or_search_failure"
    )
    assert policy.last_fallback_trace is not None
    assert policy.last_fallback_trace.error_type == "RuntimeError"
    payload = policy.last_fallback_trace.to_payload()
    assert payload["outcome"] == "fallback_after_policy_or_search_failure"
    assert tuple(payload["fallback_reason"]) == ("pipeline_failure",)
    assert payload["root_observation_fingerprint"]
    assert policy.decision_count == 1
    assert policy.last_pipeline_result is None
    assert policy.last_result is not None
    assert len(policy.public_knowledge.processed_observation_fingerprints) == 1


def test_strategic_search_policy_falls_back_on_missing_chance_diagnostics():
    parsed = _search_actionable()
    source_policy = StrategicSearchPolicy(
        deck=phase2.StrategicPhaseTwoTest.deck,
        cards=phase2.StrategicPhaseTwoTest.cards,
        seed=15,
        seat=0,
        opponent_prior=_fire_prior(),
        arena_factory=lambda: _TerminalArena(
            phase2.StrategicPhaseTwoTest.link_index
        ),
        search_config=_config(),
    )
    source_policy.search_enabled = True
    source_policy.decide(parsed)
    pipeline_result = source_policy.last_pipeline_result
    assert pipeline_result is not None
    malformed_result = replace(
        pipeline_result,
        search=replace(
            pipeline_result.search,
            trace=SimpleNamespace(candidate_chance_analysis=None),
        ),
    )
    policy = StrategicSearchPolicy(
        deck=phase2.StrategicPhaseTwoTest.deck,
        cards=phase2.StrategicPhaseTwoTest.cards,
        seed=16,
        seat=0,
        opponent_prior=_fire_prior(),
        arena_factory=lambda: None,
        search_config=_config(),
    )
    policy.search_enabled = True

    with patch(
        "pokemon_tcg_ai.policies.strategic_search.run_search_pipeline",
        return_value=malformed_result,
    ):
        decision = policy.decide(parsed)

    prompt = parsed.actionable_prompt
    assert prompt is not None
    assert not prompt.validate_selection(decision.selected_indices)
    assert decision.selected_indices == (0,)
    assert decision.diagnostics["search_fallback"] == "pipeline_failure"
    assert decision.diagnostics["search_error_type"] == "PolicyError"
    assert "omitted candidate chance analysis" in decision.diagnostics[
        "search_error"
    ]
    assert policy.last_pipeline_result is None
    assert policy.last_fallback_trace is not None
    assert policy.last_fallback_trace.error_type == "PolicyError"
    assert policy.last_result is not None


def test_strategic_search_default_prior_is_a_broad_validated_reservoir():
    phase2.StrategicPhaseTwoTest.setUpClass()
    policy = StrategicSearchPolicy(
        deck=phase2.StrategicPhaseTwoTest.deck,
        cards=phase2.StrategicPhaseTwoTest.cards,
        seed=17,
        seat=0,
    )

    assert len(policy.opponent_prior.hypotheses) >= 100
    assert all(
        hypothesis.is_catalog_exact_list
        and not hypothesis.unknown_component
        for hypothesis in policy.opponent_prior.hypotheses
    )
    assert all(
        "configs/decks/tournaments" in hypothesis.source
        for hypothesis in policy.opponent_prior.hypotheses
    )
    assert (
        policy.opponent_prior.open_world_prior_mass
        == OPEN_WORLD_PRIOR_MASS
    )
    assert policy.opponent_prior.catalog_profiles is not None
