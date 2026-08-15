from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pokemon_tcg_ai.heuristics.baseline import (
    HeuristicBaselineConfig,
    run_heuristic_baseline,
)
from pokemon_tcg_ai.learning.advisors import (
    SharedCandidatePriorAdvisor,
    SharedLeafValueAdvisor,
)
from pokemon_tcg_ai.learning.contracts import (
    FEATURE_SCHEMA_VERSION,
    LearningContractError,
    SparseFeatures,
)
from pokemon_tcg_ai.learning.encoding import (
    OPPONENT_BELIEF_PROFILE_FIXED_FEATURES,
    OPPONENT_BELIEF_PROFILE_FEATURE,
    OPPONENT_BELIEF_SUMMARY_FEATURE,
    OPPONENT_BELIEF_SUMMARY_FEATURES,
    PUBLIC_HISTORY_AVAILABLE_FEATURE,
    encode_opponent_belief,
)
from pokemon_tcg_ai.learning.trace_dataset import (
    TraceDatasetError,
    validate_serving_context,
)
from pokemon_tcg_ai.learning.prior import (
    PriorTrainingConfig,
    SparseLinearPolicyPrior,
)
from pokemon_tcg_ai.learning.value import (
    SparseLinearLeafValue,
    ValueTrainingConfig,
)
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.search.posterior import BeliefSummary

from tests.heuristics import test_planners as fixtures


def _baseline_inputs():
    cards, definitions, links = fixtures._definitions()
    raw = fixtures._raw_main(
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
    # A floor-guaranteed knockout keeps the attack strictly dominant at the
    # plan-portfolio tier (the lethal invariant disables setup-first
    # preservation), which is the premise these advisor tests exercise.
    raw["current"]["players"][1]["active"][0]["hp"] = 40
    parsed = parse_observation(raw, definition_index=links)
    return cards, definitions, parsed, fixtures._profile(cards)


def test_shared_policy_prior_is_an_inspectable_optional_score_component():
    cards, definitions, parsed, profile = _baseline_inputs()
    model = SparseLinearPolicyPrior(
        weights=(("candidate.role.option_attach", 10.0),),
        training_dataset_fingerprint="training",
        training_config=PriorTrainingConfig(),
    )
    result = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        candidate_prior=SharedCandidatePriorAdvisor(model=model),
        config=HeuristicBaselineConfig(candidate_prior_weight=0.30),
    )

    # The learned prior is a residual component: it can score an option but
    # cannot override a strict authoritative plan-portfolio improvement.
    assert result.selected_indices == (0,)
    attach = next(
        assessment
        for assessment in result.assessments
        if assessment.candidate.selected_indices == (1,)
    )
    learned = next(
        component
        for component in attach.components
        if component.code == "learned_candidate_prior"
    )
    assert learned.contribution > 0
    assert "learned_candidate_prior_applied" in attach.reason_codes


def test_shared_leaf_value_adapter_uses_explicit_missingness_encoding():
    cards, _, _, profile = _baseline_inputs()
    model = SparseLinearLeafValue(
        weights=(("state.current_attack_readiness", 2.0),),
        bias=0.0,
        calibration=None,
        training_dataset_fingerprint="training",
        training_config=ValueTrainingConfig(),
    )
    advisor = SharedLeafValueAdvisor(
        model=model,
        deck_profile=profile,
    )

    prediction = advisor.evaluate(
        {
            "current_attack_readiness": 1.0,
            "deck_out_risk": 0.0,
        },
        {
            "current_attack_readiness": True,
            "deck_out_risk": False,
        },
    )

    assert math.isclose(prediction.raw_utility, math.tanh(2.0))
    assert prediction.calibrated_win_probability is None


def test_unknown_opponent_belief_is_explicitly_missing_in_v3_context():
    _, definitions, parsed, profile = _baseline_inputs()
    state = build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )

    encoded = SharedCandidatePriorAdvisor.encode_context(state)

    assert encoded.schema_version == FEATURE_SCHEMA_VERSION
    assert FEATURE_SCHEMA_VERSION == "shared-structural-features.v4"
    assert OPPONENT_BELIEF_PROFILE_FEATURE in encoded.missing
    assert OPPONENT_BELIEF_PROFILE_FIXED_FEATURES.issubset(
        encoded.missing
    )
    assert OPPONENT_BELIEF_SUMMARY_FEATURE in encoded.missing
    assert OPPONENT_BELIEF_SUMMARY_FEATURES.issubset(encoded.missing)
    assert PUBLIC_HISTORY_AVAILABLE_FEATURE in dict(encoded.values)
    validate_serving_context(encoded)


def test_known_opponent_profile_and_belief_summary_use_structural_fields():
    _, definitions, parsed, profile = _baseline_inputs()
    summary = BeliefSummary(
        evidence_fingerprint="private-evidence-fingerprint",
        prior_version="opponent-prior.v9",
        hypothesis_count=5,
        effective_hypothesis_count=2.5,
        unknown_component_weight=0.2,
        confidence=0.625,
        diagnostics=("unsupported_public_event",),
    )
    state = build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        opponent_deck_profile=profile,
        belief_summary=summary,
    )

    encoded = SharedCandidatePriorAdvisor.encode_context(state)
    values = dict(encoded.values)

    assert values[OPPONENT_BELIEF_PROFILE_FEATURE] == 1.0
    assert values["opponent_belief.deck.cards.total"] == 6.0
    assert values["opponent_belief.deck.cards.unique"] == 3.0
    assert values[OPPONENT_BELIEF_SUMMARY_FEATURE] == 1.0
    assert values["opponent_belief.summary.confidence"] == 0.625
    assert (
        values[
            "opponent_belief.summary.effective_hypothesis_count"
        ]
        == 2.5
    )
    assert values["opponent_belief.summary.hypothesis_count"] == 5.0
    assert (
        values["opponent_belief.summary.unknown_component_weight"]
        == 0.2
    )
    assert values["opponent_belief.summary.diagnostic_count"] == 1.0
    assert all(
        "fingerprint" not in name and "prior_version" not in name
        for name in (*values, *encoded.missing)
    )
    validate_serving_context(encoded)


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"confidence": True}, "finite number"),
        ({"confidence": "0.5"}, "finite number"),
        ({"confidence": -0.1}, r"\[0, 1\]"),
        ({"unknown_component_weight": 1.1}, r"\[0, 1\]"),
        ({"hypothesis_count": False}, "non-negative integer"),
        ({"hypothesis_count": "4"}, "non-negative integer"),
        ({"hypothesis_count": 4.0}, "non-negative integer"),
        (
            {"effective_hypothesis_count": "2.0"},
            "finite number",
        ),
        (
            {"effective_hypothesis_count": -0.1},
            "non-negative",
        ),
        (
            {"effective_hypothesis_count": 4.1},
            "must not exceed",
        ),
    ),
)
def test_belief_encoder_rejects_invalid_numeric_types_and_domains(
    changes,
    message,
):
    # BeliefSummary now enforces these invariants at construction.  Keep this
    # boundary test focused on malformed summary-shaped objects supplied by an
    # external caller, which the serving encoder must still reject cleanly.
    summary = SimpleNamespace(
        hypothesis_count=4,
        effective_hypothesis_count=2.0,
        unknown_component_weight=0.25,
        confidence=0.5,
        diagnostics=(),
    )
    malformed = SimpleNamespace(**{**vars(summary), **changes})

    with pytest.raises(LearningContractError, match=message):
        encode_opponent_belief(
            None,
            belief_summary=malformed,
        )


def test_belief_encoder_rejects_non_collection_diagnostics():
    summary = SimpleNamespace(
        hypothesis_count=1,
        effective_hypothesis_count=1.0,
        unknown_component_weight=0.0,
        confidence=1.0,
        diagnostics="one-diagnostic",
    )

    with pytest.raises(LearningContractError, match="not a string"):
        encode_opponent_belief(None, belief_summary=summary)


def test_leaf_value_adapter_uses_the_same_belief_and_history_schema():
    cards, definitions, links = fixtures._definitions()
    profile = fixtures._profile(cards)
    raw = fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {"type": 14},
        ]
    )
    raw["logs"] = [
        {
            "type": 6,
            "playerIndex": 1,
            "cardId": 300,
            "serial": 901,
            "fromArea": 1,
            "toArea": 2,
        }
    ]
    summary = BeliefSummary(
        evidence_fingerprint="evidence",
        prior_version="prior",
        hypothesis_count=4,
        effective_hypothesis_count=2.0,
        unknown_component_weight=0.25,
        confidence=0.5,
    )
    state = build_strategic_state(
        parse_observation(raw, definition_index=links),
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        opponent_deck_profile=profile,
        belief_summary=summary,
    )
    model = SparseLinearLeafValue(
        weights=(
            ("opponent_belief.summary.confidence", 1.0),
            ("public_history.event_count", 1.0),
        ),
        bias=0.0,
        calibration=None,
        training_dataset_fingerprint="training",
        training_config=ValueTrainingConfig(),
    )
    advisor = SharedLeafValueAdvisor(
        model=model,
        deck_profile=profile,
        opponent_deck_profile=profile,
        belief_summary=summary,
        public_knowledge=state.public_knowledge,
        perspective_player=PlayerIndex.PLAYER_0,
    )

    prediction = advisor.evaluate({}, {})

    assert math.isclose(prediction.raw_utility, math.tanh(1.5))


def test_state_aware_leaf_value_uses_public_leaf_context_only():
    cards, definitions, links = fixtures._definitions()
    profile = fixtures._profile(cards)

    def with_added_copies(source, added, suffix):
        counts = dict(source.card_counts)
        card_id = next(iter(counts))
        counts[card_id] += added
        return replace(
            source,
            deck_fingerprint=f"deck-{suffix}",
            profile_fingerprint=f"profile-{suffix}",
            card_counts=counts,
        )

    stale_controlled = with_added_copies(profile, 10, "stale-controlled")
    aggregate_opponent = with_added_copies(
        profile,
        20,
        "aggregate-opponent",
    )
    sampled_opponent = with_added_copies(
        profile,
        30,
        "sampled-opponent",
    )
    raw = fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {"type": 14},
        ]
    )
    raw["logs"] = [
        {
            "type": 6,
            "playerIndex": 1,
            "cardId": 300,
            "serial": 901,
            "fromArea": 1,
            "toArea": 2,
        }
    ]
    leaf_summary = BeliefSummary(
        evidence_fingerprint="leaf-evidence",
        prior_version="prior",
        hypothesis_count=4,
        effective_hypothesis_count=2.0,
        unknown_component_weight=0.25,
        confidence=0.5,
    )
    stale_summary = replace(leaf_summary, confidence=0.75)
    state = build_strategic_state(
        parse_observation(raw, definition_index=links),
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        opponent_deck_profile=sampled_opponent,
        belief_summary=leaf_summary,
    )

    class CapturingModel:
        encoded = None

        def evaluate(self, encoded):
            self.encoded = encoded
            return SimpleNamespace(raw_utility=0.0)

    model = CapturingModel()
    advisor = SharedLeafValueAdvisor(
        model=model,
        deck_profile=stale_controlled,
        opponent_deck_profile=aggregate_opponent,
        belief_summary=stale_summary,
        public_knowledge=None,
        perspective_player=PlayerIndex.PLAYER_1,
    )

    advisor.evaluate_state(state, {}, {})

    assert model.encoded is not None
    values = dict(model.encoded.values)
    assert values["deck.cards.total"] == sum(profile.card_counts.values())
    assert values["opponent_belief.deck.cards.total"] == sum(
        aggregate_opponent.card_counts.values()
    )
    assert values["opponent_belief.deck.cards.total"] != sum(
        sampled_opponent.card_counts.values()
    )
    assert values["opponent_belief.summary.confidence"] == 0.5
    assert values["public_history.opponent_known_location_count"] == 1.0
    assert "public_history.own_known_location_count" not in values


def test_public_history_is_actor_relative_and_identity_free():
    cards, definitions, links = fixtures._definitions()
    profile = fixtures._profile(cards)
    raw = fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {"type": 14},
        ]
    )
    raw["logs"] = [
        {
            "type": 6,
            "playerIndex": 1,
            "cardId": 300,
            "serial": 900,
            "fromArea": 1,
            "toArea": 2,
        }
    ]
    parsed = parse_observation(raw, definition_index=links)
    state = build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )

    encoded = SharedCandidatePriorAdvisor.encode_context(state)
    values = dict(encoded.values)

    assert values["public_history.event_count"] == 1.0
    assert values["public_history.known_location_count"] == 1.0
    assert (
        values["public_history.opponent_known_location_count"] == 1.0
    )
    assert (
        values[
            "public_history.opponent_known_search_result_count"
        ]
        == 1.0
    )
    assert "public_history.own_known_location_count" not in values
    assert all(
        "card_id" not in name
        and "serial" not in name
        and "match_identity" not in name
        for name in (*values, *encoded.missing)
    )
    validate_serving_context(encoded)

    opponent_raw = fixtures._raw_main(
        [
            {"type": 13, "attackId": 2000},
            {"type": 14},
        ]
    )
    opponent_raw["current"]["yourIndex"] = 1
    opponent_raw["current"]["players"][0]["hand"] = None
    opponent_raw["current"]["players"][0]["handCount"] = 1
    opponent_raw["current"]["players"][1]["hand"] = [
        fixtures._card(300, 901, player=1)
    ]
    opponent_raw["current"]["players"][1]["handCount"] = 1
    opponent_raw["logs"] = [
        {
            "type": 6,
            "playerIndex": 1,
            "cardId": 300,
            "serial": 901,
            "fromArea": 1,
            "toArea": 2,
        }
    ]
    opponent_state = build_strategic_state(
        parse_observation(opponent_raw, definition_index=links),
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_1,
    )
    opponent_values = dict(
        SharedCandidatePriorAdvisor.encode_context(
            opponent_state
        ).values
    )
    assert (
        opponent_values["public_history.own_known_location_count"]
        == 1.0
    )
    assert (
        "public_history.opponent_known_location_count"
        not in opponent_values
    )


@pytest.mark.parametrize(
    "feature_name",
    (
        "opponent_belief.deck.category.unfrozen_archetype",
        "opponent_belief.summary.posterior_entropy",
        "public_history.card_id",
    ),
)
def test_serving_validator_rejects_unfrozen_belief_and_history_features(
    feature_name,
):
    _, definitions, parsed, profile = _baseline_inputs()
    state = build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    valid = SharedCandidatePriorAdvisor.encode_context(state)
    forged = valid.combine(
        SparseFeatures.from_mapping({feature_name: 1.0})
    )

    with pytest.raises(
        TraceDatasetError,
        match="outside the serving schema|identity/target leakage",
    ):
        validate_serving_context(forged)


def test_online_candidate_prior_rejects_unfrozen_context_tokens():
    _, definitions, parsed, profile = _baseline_inputs()
    state = build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    forged_state = replace(
        state,
        uncertainty=(
            *state.uncertainty,
            SimpleNamespace(code="unfrozen_runtime_token"),
        ),
    )
    advisor = SharedCandidatePriorAdvisor(
        model=SparseLinearPolicyPrior(
            weights=(),
            training_dataset_fingerprint="training",
            training_config=PriorTrainingConfig(),
        )
    )

    with pytest.raises(TraceDatasetError, match="outside the serving schema"):
        advisor.score_candidates(forged_state, (), ())


def test_runtime_rejects_legacy_v1_sparse_features():
    with pytest.raises(
        LearningContractError,
        match=r"legacy v1.*re-encode",
    ):
        SparseFeatures(
            schema_version="shared-structural-features.v1"
        )


def test_serving_validator_requires_complete_missing_family_masks():
    _, definitions, parsed, profile = _baseline_inputs()
    state = build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    valid = SharedCandidatePriorAdvisor.encode_context(state)
    incomplete = SparseFeatures(
        values=valid.values,
        missing=tuple(
            name
            for name in valid.missing
            if name != "opponent_belief.deck.cards.total"
        ),
    )

    with pytest.raises(
        TraceDatasetError,
        match="(?:explicit|frozen) fixed masks",
    ):
        validate_serving_context(incomplete)


def test_opponent_prior_context_ignores_root_hidden_deck_profile():
    cards, definitions, _, root_profile = _baseline_inputs()
    _, _, links = fixtures._definitions()
    raw = fixtures._raw_main(
        [
            {"type": 13, "attackId": 2000},
            {"type": 14},
        ]
    )
    raw["current"]["yourIndex"] = 1
    raw["current"]["players"][0]["hand"] = None
    raw["current"]["players"][0]["handCount"] = 1
    raw["current"]["players"][1]["hand"] = [
        fixtures._card(300, 30, player=1)
    ]
    raw["current"]["players"][1]["handCount"] = 1
    parsed = parse_observation(raw, definition_index=links)
    changed_root_profile = replace(
        root_profile,
        deck_fingerprint="different-hidden-root-deck",
        profile_fingerprint="different-hidden-root-profile",
        card_counts={
            **root_profile.card_counts,
            300: root_profile.card_counts[300] + 3,
        },
    )
    states = tuple(
        build_strategic_state(
            parsed,
            definitions=definitions,
            controlled_deck_profile=controlled,
            root_player=PlayerIndex.PLAYER_0,
            actor_deck_profile=root_profile,
        )
        for controlled in (root_profile, changed_root_profile)
    )

    encoded = tuple(
        SharedCandidatePriorAdvisor.encode_context(state)
        for state in states
    )

    assert encoded[0] == encoded[1]
    # In this deliberately mismatched root/decision state,
    # state.opponent_deck_profile is player 1's own profile.  It must never be
    # misencoded as player 1's belief about player 0, and root-observer
    # history must not cross the perspective boundary.
    assert OPPONENT_BELIEF_PROFILE_FEATURE in encoded[0].missing
    assert PUBLIC_HISTORY_AVAILABLE_FEATURE in encoded[0].missing
    assert not any(
        name.startswith("opponent_belief.deck.")
        for name, _ in encoded[0].values
    )


def test_opponent_prior_context_requires_an_actor_profile():
    """No actor profile for a non-root decision must raise, never fall back
    to the root's hidden deck profile (a wrong-perspective D_self)."""

    cards, definitions, _, root_profile = _baseline_inputs()
    _, _, links = fixtures._definitions()
    raw = fixtures._raw_main(
        [
            {"type": 13, "attackId": 2000},
            {"type": 14},
        ]
    )
    raw["current"]["yourIndex"] = 1
    raw["current"]["players"][0]["hand"] = None
    raw["current"]["players"][0]["handCount"] = 1
    raw["current"]["players"][1]["hand"] = [
        fixtures._card(300, 30, player=1)
    ]
    raw["current"]["players"][1]["handCount"] = 1
    parsed = parse_observation(raw, definition_index=links)
    state = build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=root_profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    assert state.actor_deck_profile is None

    with pytest.raises(ValueError, match="actor deck profile"):
        SharedCandidatePriorAdvisor.encode_context(state)
