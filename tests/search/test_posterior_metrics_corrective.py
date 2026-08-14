from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.heuristics.knowledge import PublicKnowledgeState
from pokemon_tcg_ai.learning.encoding import encode_opponent_belief
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.search.posterior import (
    BeliefSummary,
    build_opponent_prior,
    condition_belief,
)

import tests.heuristics.test_strategic_phase2 as phase2
from tests import ROOT


@pytest.fixture(scope="module")
def project_data() -> SimpleNamespace:
    phase2.StrategicPhaseTwoTest.setUpClass()
    return SimpleNamespace(
        definitions=phase2.StrategicPhaseTwoTest.cards,
        link_index=phase2.StrategicPhaseTwoTest.link_index,
        fire=tuple(load_deck(ROOT / "configs" / "decks" / "fire_test.csv")),
        grass=tuple(load_deck(ROOT / "configs" / "decks" / "grass_test.csv")),
    )


def _parsed(project_data: SimpleNamespace, *, reveal_opponent: bool):
    raw = phase2._raw_observation()
    raw["current"]["players"][0]["deckCount"] = 54
    opponent = raw["current"]["players"][1]
    if reveal_opponent:
        opponent["deckCount"] = 53
    else:
        opponent["active"] = []
        opponent["deckCount"] = 54
    parsed = parse_observation(raw, definition_index=project_data.link_index)
    assert parsed.snapshot is not None
    return parsed


def _condition(project_data: SimpleNamespace, prior, *, reveal_opponent: bool):
    parsed = _parsed(project_data, reveal_opponent=reveal_opponent)
    assert parsed.snapshot is not None
    return condition_belief(
        snapshot=parsed.snapshot,
        own_deck=project_data.fire,
        own_player=PlayerIndex.PLAYER_0,
        prior=prior,
        public_knowledge=PublicKnowledgeState.empty("posterior-metrics"),
    )


def test_source_atoms_stay_distinct_while_exact_identity_is_aggregated(
    project_data: SimpleNamespace,
) -> None:
    prior = build_opponent_prior(
        known_hypotheses=((project_data.fire, 1.0, "known", "known-fire"),),
        unknown_library=((project_data.fire, 1.0, "catalog", "catalog-fire"),),
        unknown_mass=0.25,
        open_world_prior_mass=0.0,
    )
    belief = _condition(project_data, prior, reveal_opponent=True)
    summary = belief.summary

    assert len(belief.opponent_list_hypotheses) == 2
    assert len({item.hypothesis_id for item in belief.opponent_list_hypotheses}) == 2
    assert len({item.deck_fingerprint for item in belief.opponent_list_hypotheses}) == 1
    assert summary.hypothesis_count == 2
    assert summary.materialized_hypothesis_count == 2
    assert summary.effective_hypothesis_count == pytest.approx(1.6)
    assert summary.materialized_effective_sample_size == pytest.approx(1.6)
    assert summary.total_component_effective_sample_size == pytest.approx(1.6)
    assert summary.posterior_entropy == pytest.approx(
        -0.75 * math.log(0.75) - 0.25 * math.log(0.25)
    )
    assert summary.normalized_entropy == pytest.approx(
        summary.posterior_entropy / math.log(2)
    )

    # Exact identity is a separate question from provenance.  Both source
    # atoms describe the same complete list, so their absolute masses combine.
    assert summary.exact_list_concentration == pytest.approx(1.0)
    assert summary.confidence == pytest.approx(1.0)
    assert summary.exact_list_entropy == pytest.approx(0.0)
    assert summary.exact_list_normalized_entropy == pytest.approx(0.0)
    assert summary.effective_exact_list_count == pytest.approx(1.0)


def test_unresolved_mass_has_its_own_ess_without_polluting_materialized_ess(
    project_data: SimpleNamespace,
) -> None:
    prior = build_opponent_prior(
        unknown_library=((project_data.fire, 1.0, "catalog", "fire"),),
        unknown_mass=1.0,
        open_world_prior_mass=0.10,
    )
    summary = _condition(
        project_data,
        prior,
        reveal_opponent=False,
    ).summary

    assert summary.hypothesis_count == 1
    assert summary.effective_hypothesis_count == pytest.approx(1.0)
    assert summary.effective_hypothesis_count <= summary.hypothesis_count
    assert summary.total_component_effective_sample_size == pytest.approx(
        1.0 / (0.90**2 + 0.10**2)
    )
    assert summary.open_world_probability == pytest.approx(0.10)
    assert summary.unresolved_open_world_probability == pytest.approx(0.10)
    assert summary.exact_list_concentration == pytest.approx(0.90)
    assert summary.exact_list_entropy == pytest.approx(0.0)
    assert summary.effective_exact_list_count == pytest.approx(1.0)


def test_real_all_open_conditioning_never_reports_more_legacy_ess_than_atoms(
    project_data: SimpleNamespace,
) -> None:
    prior = build_opponent_prior(
        unknown_library=((project_data.grass, 1.0, "catalog", "grass"),),
        unknown_mass=1.0,
        open_world_prior_mass=0.10,
    )
    belief = _condition(project_data, prior, reveal_opponent=True)
    summary = belief.summary
    materialized_mass = sum(belief.posterior_weights.values())
    unresolved_mass = belief.unresolved_open_world_probability

    assert len(belief.opponent_list_hypotheses) == 1
    assert belief.opponent_list_hypotheses[0].is_open_world_residual
    assert materialized_mass + unresolved_mass == pytest.approx(1.0)
    assert summary.hypothesis_count == 1
    assert summary.effective_hypothesis_count == pytest.approx(1.0)
    assert summary.effective_hypothesis_count <= summary.hypothesis_count
    assert summary.total_component_effective_sample_size == pytest.approx(
        1.0 / (materialized_mass**2 + unresolved_mass**2)
    )
    assert summary.total_component_effective_sample_size > summary.hypothesis_count
    assert summary.open_world_probability == pytest.approx(1.0)
    assert summary.exact_list_concentration == pytest.approx(0.0)
    assert summary.confidence == pytest.approx(0.0)
    assert summary.exact_list_entropy == pytest.approx(0.0)
    assert summary.exact_list_normalized_entropy == pytest.approx(0.0)
    assert summary.effective_exact_list_count == pytest.approx(0.0)


def test_exact_metrics_and_probability_mass_ignore_library_permutation(
    project_data: SimpleNamespace,
) -> None:
    entries = (
        (project_data.fire, 1.0, "catalog", "fire"),
        (project_data.grass, 2.0, "catalog", "grass"),
    )
    summaries = []
    beliefs = []
    for library in (entries, tuple(reversed(entries))):
        prior = build_opponent_prior(
            unknown_library=library,
            unknown_mass=1.0,
            open_world_prior_mass=0.10,
        )
        belief = _condition(project_data, prior, reveal_opponent=False)
        beliefs.append(belief)
        summaries.append(belief.summary)

    for belief in beliefs:
        assert (
            sum(belief.posterior_weights.values())
            + belief.unresolved_open_world_probability
        ) == pytest.approx(1.0)
    left, right = summaries
    assert left.hypothesis_count == right.hypothesis_count == 2
    assert left.exact_list_concentration == pytest.approx(0.60)
    assert left.exact_list_concentration == pytest.approx(
        right.exact_list_concentration
    )
    assert left.exact_list_entropy == pytest.approx(right.exact_list_entropy)
    assert left.exact_list_normalized_entropy == pytest.approx(
        right.exact_list_normalized_entropy
    )
    assert left.effective_exact_list_count == pytest.approx(1.8)
    assert left.effective_exact_list_count == pytest.approx(
        right.effective_exact_list_count
    )
    assert left.total_component_effective_sample_size == pytest.approx(
        right.total_component_effective_sample_size
    )


def test_uniform_materialized_ess_stays_within_the_learning_contract(
    project_data: SimpleNamespace,
) -> None:
    replacement_index = next(
        index
        for index, card_id in enumerate(project_data.fire)
        if card_id != 46
    )
    variants = []
    for index in range(19):
        deck = list(project_data.fire)
        deck[replacement_index] = 10_000 + index
        variants.append(
            (tuple(deck), 1.0, f"catalog-{index}", f"variant-{index}")
        )
    prior = build_opponent_prior(
        unknown_library=tuple(variants),
        unknown_mass=1.0,
        open_world_prior_mass=0.0,
    )
    summary = _condition(
        project_data,
        prior,
        reveal_opponent=False,
    ).summary

    assert summary.hypothesis_count == 19
    assert summary.normalized_entropy == 1.0
    assert summary.effective_hypothesis_count == 19.0
    assert summary.effective_hypothesis_count <= summary.hypothesis_count

    # Cross the real serving boundary: this validator is intentionally strict,
    # so an ulp above 19 would still fail even though BeliefSummary has a small
    # construction tolerance.
    encoded = encode_opponent_belief(None, belief_summary=summary)
    assert dict(encoded.values)[
        "opponent_belief.summary.effective_hypothesis_count"
    ] == 19.0


def test_tiny_nonzero_exact_mass_is_not_rounded_into_all_open_world(
    project_data: SimpleNamespace,
) -> None:
    prior = build_opponent_prior(
        unknown_library=((project_data.fire, 1.0, "catalog", "fire"),),
        unknown_mass=1.0,
        open_world_prior_mass=1.0 - 5e-13,
    )
    belief = _condition(
        project_data,
        prior,
        reveal_opponent=False,
    )
    summary = belief.summary
    exact_mass = sum(belief.posterior_weights.values())

    assert 0.0 < exact_mass < 1e-12
    assert summary.open_world_probability < 1.0
    assert summary.exact_list_concentration > 0.0
    assert summary.exact_list_concentration == pytest.approx(exact_mass)
    assert summary.effective_exact_list_count == 1.0


def test_summary_validation_uses_actual_zero_not_near_zero_exact_mass() -> None:
    tiny_exact_mass = 5e-13
    summary = BeliefSummary(
        evidence_fingerprint="evidence",
        prior_version="prior",
        hypothesis_count=1,
        effective_hypothesis_count=1.0,
        unknown_component_weight=1.0 - tiny_exact_mass,
        confidence=tiny_exact_mass,
        exact_list_concentration=tiny_exact_mass,
        effective_exact_list_count=1.0,
        open_world_probability=1.0 - tiny_exact_mass,
        unresolved_open_world_probability=1.0 - tiny_exact_mass,
    )

    assert summary.exact_list_concentration > 0.0
    assert summary.effective_exact_list_count == 1.0


@pytest.mark.parametrize(
    "changes",
    (
        {"effective_hypothesis_count": 1.01},
        {"total_component_effective_sample_size": 0.5},
        {"normalized_entropy": 1.01},
        {"open_world_probability": 0.25, "exact_list_concentration": 0.8},
        {"exact_list_entropy": 0.1},
        {"open_world_probability": 1.0, "effective_exact_list_count": 1.0},
        {"open_world_probability": 1.0, "exact_list_concentration": 5e-13},
        {"open_world_probability": 1.0, "confidence": 5e-13},
        {"family_posterior_weights": {"family:a": 0.6, "family:b": 0.5}},
        {"confidence": math.nan},
    ),
)
def test_belief_summary_rejects_internally_inconsistent_metrics(changes) -> None:
    values = {
        "evidence_fingerprint": "evidence",
        "prior_version": "prior",
        "hypothesis_count": 1,
        "effective_hypothesis_count": 1.0,
        "unknown_component_weight": 0.0,
        "confidence": 0.0,
    }
    with pytest.raises(ValueError):
        BeliefSummary(**{**values, **changes})


@pytest.mark.parametrize(
    ("deck_name", "expected"),
    (
        ("061_dudunsparce-control.csv", False),
        ("049_hop-zacian.csv", False),
        ("127_raging-bolt-ex.csv", True),
    ),
)
def test_conditioned_energy_acceleration_capability_uses_real_card_semantics(
    project_data: SimpleNamespace,
    deck_name: str,
    expected: bool,
) -> None:
    deck = tuple(
        load_deck(ROOT / "configs" / "decks" / "tournaments" / deck_name)
    )
    prior = build_opponent_prior(
        unknown_library=((deck, 1.0, "catalog", deck_name),),
        unknown_mass=1.0,
        open_world_prior_mass=0.0,
        definitions=project_data.definitions,
    )
    summary = _condition(
        project_data,
        prior,
        reveal_opponent=False,
    ).summary
    interval = summary.capability_probabilities.get("energy_acceleration")

    if expected:
        assert interval is not None
        assert interval.lower_probability == pytest.approx(1.0)
        assert interval.upper_probability == pytest.approx(1.0)
    else:
        assert interval is None
