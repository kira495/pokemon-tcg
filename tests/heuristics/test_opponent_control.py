from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace

import pytest

from pokemon_tcg_ai.heuristics import (
    ControlProjection,
    OpponentScenario,
    OpponentScenarioSet,
    ThreatEnvelope,
    build_control_projection,
    build_opponent_scenario_set,
    build_threat_envelopes,
    control_horizon,
)
from pokemon_tcg_ai.models import PlayerIndex


def _deck(card_id: int) -> tuple[int, ...]:
    return tuple([card_id] * 60)


def _profile(family: str, fingerprint: str, *capabilities: str):
    return SimpleNamespace(
        family_id=family,
        archetype_id=f"archetype:{family}",
        role_capabilities=frozenset(capabilities),
        primary_attacker_ids=(100 + len(family),),
        backup_attacker_ids=(),
        energy_types=frozenset({"fire"}),
        prize_values=(1, 2),
        maximum_stage=2,
        damage_band=3,
        setup_turn_floor=1,
        fingerprint=fingerprint,
    )


def _belief():
    exact = (
        ("a1", 1, 0.40, "family:a"),
        ("a2", 2, 0.12, "family:a"),
        ("b1", 3, 0.025, "family:b"),
        ("c1", 4, 0.015, "family:c"),
        ("d1", 5, 0.30, "family:d"),
    )
    hypotheses = [
        SimpleNamespace(
            hypothesis_id=identifier,
            deck=_deck(card_id),
            deck_fingerprint=f"deck:{identifier}",
            is_catalog_exact_list=True,
        )
        for identifier, card_id, _weight, _family in exact
    ]
    hypotheses.append(
        SimpleNamespace(
            hypothesis_id="open:1",
            deck=_deck(9),
            deck_fingerprint="deck:open",
            is_catalog_exact_list=False,
        )
    )
    weights = {identifier: weight for identifier, _card, weight, _family in exact}
    weights["open:1"] = 0.08
    profiles = {
        identifier: _profile(family, f"profile:{identifier}", "draw_search")
        for identifier, _card, _weight, family in exact
    }
    return SimpleNamespace(
        opponent_list_hypotheses=tuple(hypotheses),
        posterior_weights=weights,
        hypothesis_profiles=profiles,
        unresolved_open_world_probability=0.06,
        fingerprint="belief:test",
        prior_version="prior:test",
    )


def test_scenario_selection_is_family_diverse_and_covers_materialized_mass() -> None:
    scenarios = build_opponent_scenario_set(_belief())
    assert len(scenarios.scenarios) == 4
    assert {item.family_id for item in scenarios.scenarios} >= {
        "family:a",
        "family:b",
        "family:d",
    }
    assert scenarios.achieved_materialized_coverage >= 0.90
    assert scenarios.selected_mass == pytest.approx(0.845)
    assert scenarios.omitted_mass == pytest.approx(0.015)
    assert scenarios.open_world_mass == pytest.approx(0.14)
    assert all(
        item.exact_deck_multiset == tuple(sorted(item.exact_deck_multiset))
        for item in scenarios.scenarios
    )


def test_scenario_cap_reports_tail_instead_of_renormalizing() -> None:
    scenarios = build_opponent_scenario_set(
        _belief(),
        maximum_scenarios=3,
    )
    assert scenarios.selected_mass == pytest.approx(0.725)
    assert scenarios.omitted_mass == pytest.approx(0.135)
    assert "scenario_materialized_coverage_below_target" in scenarios.diagnostics


def test_scenario_contract_has_no_hidden_zone_allocation_fields() -> None:
    names = {
        field.name
        for contract in (OpponentScenario, OpponentScenarioSet)
        for field in fields(contract)
    }
    forbidden = {"hand", "prizes", "prize_cards", "deck_order", "hidden_zones"}
    assert names.isdisjoint(forbidden)


def test_control_projection_uses_minimum_value_and_explicit_tail_penalties() -> None:
    scenarios = build_opponent_scenario_set(_belief())
    envelopes = build_threat_envelopes(
        scenarios,
        productive_route_overrides={
            scenario.scenario_id: False for scenario in scenarios.scenarios
        },
    )
    projection = build_control_projection(
        PlayerIndex.PLAYER_0,
        scenarios,
        envelopes,
        own_survival_route=True,
        control_source_persists=True,
    )
    assert projection.horizon == control_horizon()
    assert projection.control_lower_bound == pytest.approx(0.845)
    assert projection.confidence == pytest.approx(0.845)
    assert projection.resource_exhaustion_success
    assert not projection.categorical
    assert "control_open_world_mass_penalty" in projection.diagnostics


def test_zero_tail_and_no_productive_route_can_certify_resource_exhaustion() -> None:
    belief = SimpleNamespace(
        opponent_list_hypotheses=(
            SimpleNamespace(
                hypothesis_id="only",
                deck=_deck(7),
                deck_fingerprint="deck:only",
                is_catalog_exact_list=True,
            ),
        ),
        posterior_weights={"only": 1.0},
        hypothesis_profiles={
            "only": _profile("family:only", "profile:only")
        },
        unresolved_open_world_probability=0.0,
        fingerprint="belief:only",
        prior_version="prior:test",
    )
    scenarios = build_opponent_scenario_set(belief)
    scenario = scenarios.scenarios[0]
    envelopes = build_threat_envelopes(
        scenarios,
        productive_route_overrides={scenario.scenario_id: False},
    )
    projection = build_control_projection(
        PlayerIndex.PLAYER_0,
        scenarios,
        envelopes,
        own_survival_route=True,
        control_source_persists=True,
    )
    assert projection.control_lower_bound == 1.0
    assert projection.confidence == 1.0
    assert projection.resource_exhaustion_success
    assert projection.categorical


def test_visible_productive_attack_is_the_strongest_counter_response() -> None:
    scenarios = build_opponent_scenario_set(_belief())
    envelopes = build_threat_envelopes(
        scenarios,
        visible_attack_route_ids=("visible:attack",),
    )
    projection = build_control_projection(
        PlayerIndex.PLAYER_0,
        scenarios,
        envelopes,
        own_survival_route=True,
        control_source_persists=True,
    )
    assert all(
        item.strongest_counter_response == "visible_productive_attack"
        for item in projection.scenario_values
    )
    assert projection.control_lower_bound == -1.0
    assert not projection.resource_exhaustion_success


def test_control_contracts_also_avoid_hidden_zone_fields() -> None:
    names = {
        field.name
        for contract in (ThreatEnvelope, ControlProjection)
        for field in fields(contract)
    }
    assert not any(
        token in name
        for name in names
        for token in ("hand", "prize_allocation", "deck_order")
    )
