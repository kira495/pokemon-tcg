from __future__ import annotations

from unittest.mock import patch

from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.policies.strategic import StrategicHeuristicPolicy
from pokemon_tcg_ai.policies.strategic_search import StrategicSearchPolicy
from pokemon_tcg_ai.search.posterior import build_opponent_prior

from tests.heuristics import test_strategic_phase2 as phase2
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
    assert policy.last_result is not None
    assert (
        policy.public_knowledge.update_fingerprint
        == policy.last_result.strategic_state.public_knowledge.update_fingerprint
    )


def test_strategic_search_policy_runs_injected_common_world_search():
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
        hypothesis.unknown_component
        for hypothesis in policy.opponent_prior.hypotheses
    )
    assert all(
        "configs/decks/tournaments" in hypothesis.source
        for hypothesis in policy.opponent_prior.hypotheses
    )
