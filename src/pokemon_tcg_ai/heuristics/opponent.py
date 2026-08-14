"""Posterior exact-list scenarios and conservative control projections.

These contracts intentionally stop at list-level hypotheses.  They never
materialize or expose an inferred hand, Prize allocation, deck order, legal
target, or other hidden-zone assignment.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ..models import PlayerIndex
from .plans import RelativeTurnPhase, RelativeTurnPoint


OPPONENT_SCENARIO_VERSION = "opponent-scenarios.v1"
THREAT_ENVELOPE_VERSION = "threat-envelope.v1"
CONTROL_PROJECTION_VERSION = "control-projection.v1"


def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, kw_only=True)
class StructuralOpponentProfile:
    """List-level structure safe to use as hypothetical capability evidence."""

    family_id: str
    archetype_id: str
    role_capabilities: tuple[str, ...]
    primary_attacker_ids: tuple[int, ...]
    backup_attacker_ids: tuple[int, ...]
    energy_types: tuple[str, ...]
    prize_values: tuple[int, ...]
    maximum_stage: int
    damage_band: int
    setup_turn_floor: int
    source_profile_fingerprint: str

    def __post_init__(self) -> None:
        if not self.family_id or not self.archetype_id:
            raise ValueError("opponent structural profiles need hierarchy IDs")
        if not self.source_profile_fingerprint:
            raise ValueError("opponent structural profiles need provenance")
        for name in (
            "role_capabilities",
            "primary_attacker_ids",
            "backup_attacker_ids",
            "energy_types",
            "prize_values",
        ):
            object.__setattr__(
                self,
                name,
                tuple(sorted(set(getattr(self, name)))),
            )
        if min(self.maximum_stage, self.damage_band, self.setup_turn_floor) < 0:
            raise ValueError("opponent structural profile bands are non-negative")


@dataclass(frozen=True, kw_only=True)
class OpponentScenario:
    scenario_id: str
    hypothesis_ids: tuple[str, ...]
    exact_deck_multiset: tuple[int, ...]
    raw_posterior_weight: float
    structural_profile: StructuralOpponentProfile
    deck_fingerprint: str
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.scenario_id or not self.hypothesis_ids:
            raise ValueError("opponent scenarios need stable hypothesis identity")
        if len(self.exact_deck_multiset) != 60:
            raise ValueError("opponent exact-list scenarios contain 60 cards")
        if any(type(card_id) is not int for card_id in self.exact_deck_multiset):
            raise ValueError("opponent exact-list card IDs must be integers")
        if tuple(sorted(self.exact_deck_multiset)) != self.exact_deck_multiset:
            raise ValueError("opponent scenarios store a multiset, never deck order")
        if (
            not math.isfinite(self.raw_posterior_weight)
            or self.raw_posterior_weight <= 0.0
        ):
            raise ValueError("opponent scenario weights must be positive")
        object.__setattr__(
            self,
            "hypothesis_ids",
            tuple(sorted(set(self.hypothesis_ids))),
        )
        object.__setattr__(self, "provenance", tuple(dict.fromkeys(self.provenance)))

    @property
    def family_id(self) -> str:
        return self.structural_profile.family_id


@dataclass(frozen=True, kw_only=True)
class OpponentScenarioSet:
    scenarios: tuple[OpponentScenario, ...]
    exact_materialized_mass: float
    selected_mass: float
    omitted_mass: float
    open_world_mass: float
    target_materialized_coverage: float
    maximum_scenarios: int
    provenance: tuple[str, ...]
    diagnostics: tuple[str, ...] = ()
    version: str = OPPONENT_SCENARIO_VERSION

    def __post_init__(self) -> None:
        if self.version != OPPONENT_SCENARIO_VERSION:
            raise ValueError("unsupported opponent scenario version")
        if self.maximum_scenarios < 1:
            raise ValueError("opponent scenario cap must be positive")
        if len(self.scenarios) > self.maximum_scenarios:
            raise ValueError("opponent scenario cap exceeded")
        masses = (
            self.exact_materialized_mass,
            self.selected_mass,
            self.omitted_mass,
            self.open_world_mass,
            self.target_materialized_coverage,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in masses):
            raise ValueError("opponent scenario masses must be finite and non-negative")
        if not 0.0 < self.target_materialized_coverage <= 1.0:
            raise ValueError("scenario materialized coverage target must be in (0, 1]")
        if not math.isclose(
            self.selected_mass + self.omitted_mass,
            self.exact_materialized_mass,
            abs_tol=1e-9,
        ):
            raise ValueError("selected and omitted exact-list mass must reconcile")
        if self.selected_mass > self.exact_materialized_mass + 1e-9:
            raise ValueError("selected opponent mass exceeds exact materialized mass")
        if self.exact_materialized_mass + self.open_world_mass > 1.0 + 1e-9:
            raise ValueError("opponent scenario posterior mass exceeds one")
        if not math.isclose(
            sum(item.raw_posterior_weight for item in self.scenarios),
            self.selected_mass,
            abs_tol=1e-9,
        ):
            raise ValueError("opponent scenario weights and selected mass differ")
        object.__setattr__(self, "provenance", tuple(dict.fromkeys(self.provenance)))
        object.__setattr__(self, "diagnostics", tuple(dict.fromkeys(self.diagnostics)))

    @property
    def achieved_materialized_coverage(self) -> float:
        if self.exact_materialized_mass <= 0.0:
            return 0.0
        return self.selected_mass / self.exact_materialized_mass


def _structural_profile(value: object) -> StructuralOpponentProfile | None:
    if value is None:
        return None
    required = (
        "family_id",
        "archetype_id",
        "role_capabilities",
        "primary_attacker_ids",
        "backup_attacker_ids",
        "energy_types",
        "prize_values",
        "maximum_stage",
        "damage_band",
        "setup_turn_floor",
        "fingerprint",
    )
    if any(not hasattr(value, name) for name in required):
        return None
    return StructuralOpponentProfile(
        family_id=str(getattr(value, "family_id")),
        archetype_id=str(getattr(value, "archetype_id")),
        role_capabilities=tuple(
            str(item) for item in getattr(value, "role_capabilities")
        ),
        primary_attacker_ids=tuple(getattr(value, "primary_attacker_ids")),
        backup_attacker_ids=tuple(getattr(value, "backup_attacker_ids")),
        energy_types=tuple(str(item) for item in getattr(value, "energy_types")),
        prize_values=tuple(getattr(value, "prize_values")),
        maximum_stage=int(getattr(value, "maximum_stage")),
        damage_band=int(getattr(value, "damage_band")),
        setup_turn_floor=int(getattr(value, "setup_turn_floor")),
        source_profile_fingerprint=str(getattr(value, "fingerprint")),
    )


def build_opponent_scenario_set(
    belief: object,
    *,
    family_mass_floor: float = 0.02,
    materialized_coverage: float = 0.90,
    maximum_scenarios: int = 32,
) -> OpponentScenarioSet:
    """Select raw-weight exact-list scenarios from a posterior-like object."""

    if not 0.0 <= family_mass_floor <= 1.0:
        raise ValueError("family mass floor must be in [0, 1]")
    if not 0.0 < materialized_coverage <= 1.0:
        raise ValueError("materialized coverage must be in (0, 1]")
    if maximum_scenarios < 1:
        raise ValueError("maximum_scenarios must be positive")
    hypotheses = tuple(getattr(belief, "opponent_list_hypotheses", ()))
    weights = dict(getattr(belief, "posterior_weights", {}))
    profiles = dict(getattr(belief, "hypothesis_profiles", {}))
    unresolved_open = float(
        getattr(belief, "unresolved_open_world_probability", 0.0)
    )

    grouped: dict[str, dict[str, Any]] = {}
    open_world_mass = unresolved_open
    diagnostics: list[str] = []
    for hypothesis in hypotheses:
        hypothesis_id = str(getattr(hypothesis, "hypothesis_id", ""))
        weight = float(weights.get(hypothesis_id, 0.0))
        if weight <= 0.0:
            continue
        is_exact = bool(getattr(hypothesis, "is_catalog_exact_list", False))
        if not is_exact:
            open_world_mass += weight
            continue
        deck = tuple(sorted(tuple(getattr(hypothesis, "deck", ()))))
        deck_fingerprint = str(getattr(hypothesis, "deck_fingerprint", ""))
        profile = _structural_profile(profiles.get(hypothesis_id))
        if profile is None:
            diagnostics.append(f"scenario_profile_missing:{hypothesis_id}")
            # Without a structural profile this exact list cannot support the
            # required family-diverse capability reasoning.  Its raw mass is
            # retained as omitted exact-list mass below.
            grouped.setdefault(
                deck_fingerprint or _fingerprint(deck),
                {
                    "deck": deck,
                    "weight": 0.0,
                    "hypothesis_ids": [],
                    "profile": None,
                },
            )
            grouped[deck_fingerprint or _fingerprint(deck)]["weight"] += weight
            grouped[deck_fingerprint or _fingerprint(deck)][
                "hypothesis_ids"
            ].append(hypothesis_id)
            continue
        key = deck_fingerprint or _fingerprint(deck)
        entry = grouped.setdefault(
            key,
            {
                "deck": deck,
                "weight": 0.0,
                "hypothesis_ids": [],
                "profile": profile,
            },
        )
        if entry["profile"] is None:
            entry["profile"] = profile
        entry["weight"] += weight
        entry["hypothesis_ids"].append(hypothesis_id)

    exact_materialized_mass = sum(float(item["weight"]) for item in grouped.values())
    candidates: list[OpponentScenario] = []
    for deck_fingerprint, item in grouped.items():
        profile = item["profile"]
        if profile is None:
            continue
        candidates.append(
            OpponentScenario(
                scenario_id="scenario:" + _fingerprint(
                    {
                        "deck": deck_fingerprint,
                        "hypotheses": sorted(item["hypothesis_ids"]),
                    }
                ),
                hypothesis_ids=tuple(item["hypothesis_ids"]),
                exact_deck_multiset=tuple(item["deck"]),
                raw_posterior_weight=float(item["weight"]),
                structural_profile=profile,
                deck_fingerprint=deck_fingerprint,
                provenance=(
                    str(getattr(belief, "fingerprint", "posterior")),
                    "posterior_exact_list_atom",
                ),
            )
        )
    candidates.sort(
        key=lambda item: (-item.raw_posterior_weight, item.scenario_id)
    )

    family_mass: defaultdict[str, float] = defaultdict(float)
    for candidate in candidates:
        family_mass[candidate.family_id] += candidate.raw_posterior_weight
    selected: list[OpponentScenario] = []
    selected_ids: set[str] = set()
    for family_id in sorted(
        family
        for family, mass in family_mass.items()
        if mass >= family_mass_floor
    ):
        representative = next(
            item for item in candidates if item.family_id == family_id
        )
        if len(selected) >= maximum_scenarios:
            diagnostics.append("scenario_family_coverage_cap_exhausted")
            break
        selected.append(representative)
        selected_ids.add(representative.scenario_id)

    target_mass = materialized_coverage * exact_materialized_mass
    selected_mass = sum(item.raw_posterior_weight for item in selected)
    for candidate in candidates:
        if selected_mass >= target_mass - 1e-12:
            break
        if candidate.scenario_id in selected_ids:
            continue
        if len(selected) >= maximum_scenarios:
            diagnostics.append("scenario_materialized_coverage_cap_exhausted")
            break
        selected.append(candidate)
        selected_ids.add(candidate.scenario_id)
        selected_mass += candidate.raw_posterior_weight
    selected.sort(key=lambda item: (-item.raw_posterior_weight, item.scenario_id))
    selected_mass = sum(item.raw_posterior_weight for item in selected)
    omitted_mass = max(0.0, exact_materialized_mass - selected_mass)
    if exact_materialized_mass > 0.0 and (
        selected_mass / exact_materialized_mass
        < materialized_coverage - 1e-9
    ):
        diagnostics.append("scenario_materialized_coverage_below_target")
    return OpponentScenarioSet(
        scenarios=tuple(selected),
        exact_materialized_mass=exact_materialized_mass,
        selected_mass=selected_mass,
        omitted_mass=omitted_mass,
        open_world_mass=open_world_mass,
        target_materialized_coverage=materialized_coverage,
        maximum_scenarios=maximum_scenarios,
        provenance=(
            str(getattr(belief, "fingerprint", "posterior")),
            str(getattr(belief, "prior_version", "unknown-prior")),
        ),
        diagnostics=tuple(diagnostics),
    )


def control_horizon() -> tuple[RelativeTurnPoint, ...]:
    return (
        RelativeTurnPoint.actor_turn(0, RelativeTurnPhase.MAIN),
        RelativeTurnPoint.opponent_reply(1, RelativeTurnPhase.ATTACK),
        RelativeTurnPoint.actor_turn(1, RelativeTurnPhase.MAIN),
        RelativeTurnPoint.opponent_reply(2, RelativeTurnPhase.ATTACK),
        RelativeTurnPoint.actor_turn(2, RelativeTurnPhase.MAIN),
    )


@dataclass(frozen=True, kw_only=True)
class ThreatEnvelope:
    scenario_id: str
    visible_attack_route_ids: tuple[str, ...]
    hypothetical_attacker_ids: tuple[int, ...]
    energy_attachment_routes: tuple[str, ...]
    movement_outs: tuple[str, ...]
    recovery_outs: tuple[str, ...]
    draw_search_outs: tuple[str, ...]
    strongest_counter_response: str
    productive_route_through_horizon: bool | None
    resource_clock: tuple[tuple[RelativeTurnPoint, str], ...]
    lock_persistence_turns: int | None
    cards_remaining: int | None
    conservative_value: float
    confidence: float
    evidence: tuple[str, ...] = ()
    version: str = THREAT_ENVELOPE_VERSION

    def __post_init__(self) -> None:
        if not self.scenario_id or not self.strongest_counter_response:
            raise ValueError("threat envelopes need scenario and response identity")
        if self.productive_route_through_horizon is not None and type(
            self.productive_route_through_horizon
        ) is not bool:
            raise ValueError("productive-route projection must be bool or None")
        if not -1.0 <= self.conservative_value <= 1.0:
            raise ValueError("threat-envelope values must be in [-1, 1]")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("threat-envelope confidence must be in [0, 1]")
        for name in (
            "visible_attack_route_ids",
            "hypothetical_attacker_ids",
            "energy_attachment_routes",
            "movement_outs",
            "recovery_outs",
            "draw_search_outs",
        ):
            object.__setattr__(self, name, tuple(sorted(set(getattr(self, name)))))
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class ScenarioControlValue:
    scenario_id: str
    raw_posterior_weight: float
    value: float
    strongest_counter_response: str
    productive_route_through_horizon: bool | None
    confidence: float
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.scenario_id or not self.strongest_counter_response:
            raise ValueError("scenario control values need stable identity")
        if not 0.0 < self.raw_posterior_weight <= 1.0:
            raise ValueError("scenario control weights must be in (0, 1]")
        if not -1.0 <= self.value <= 1.0:
            raise ValueError("scenario control values must be in [-1, 1]")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("scenario control confidence must be in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class ControlProjection:
    actor: PlayerIndex
    horizon: tuple[RelativeTurnPoint, ...]
    scenario_values: tuple[ScenarioControlValue, ...]
    selected_mass: float
    omitted_mass: float
    open_world_mass: float
    control_lower_bound: float
    confidence: float
    own_survival_route: bool | None
    control_source_persists: bool | None
    resource_exhaustion_success: bool
    categorical: bool
    diagnostics: tuple[str, ...] = ()
    version: str = CONTROL_PROJECTION_VERSION

    def __post_init__(self) -> None:
        if self.version != CONTROL_PROJECTION_VERSION:
            raise ValueError("unsupported control projection version")
        if self.horizon != control_horizon():
            raise ValueError("control projection must cover the five-ply horizon")
        if not -1.0 <= self.control_lower_bound <= 1.0:
            raise ValueError("control lower bound must be in [-1, 1]")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("control confidence must be in [0, 1]")
        tail = self.omitted_mass + self.open_world_mass
        if self.confidence > 1.0 - tail + 1e-9:
            raise ValueError("control confidence exceeds represented posterior mass")
        if tail > 1e-12 and self.categorical:
            raise ValueError("posterior tail mass prevents categorical control")
        if self.resource_exhaustion_success and not (
            self.own_survival_route is True
            and self.control_source_persists is True
            and self.scenario_values
            and all(
                item.productive_route_through_horizon is False
                for item in self.scenario_values
            )
        ):
            raise ValueError("resource exhaustion needs route denial and own survival")
        object.__setattr__(self, "diagnostics", tuple(dict.fromkeys(self.diagnostics)))


def build_threat_envelopes(
    scenarios: OpponentScenarioSet,
    *,
    visible_attack_route_ids: Sequence[str] = (),
    opponent_cards_remaining: int | None = None,
    lock_persistence_turns: int | None = None,
    productive_route_overrides: Mapping[str, bool | None] | None = None,
) -> tuple[ThreatEnvelope, ...]:
    """Build scenario-conditioned capabilities without hidden allocations."""

    overrides = dict(productive_route_overrides or {})
    visible = tuple(sorted(set(visible_attack_route_ids)))
    envelopes: list[ThreatEnvelope] = []
    for scenario in scenarios.scenarios:
        profile = scenario.structural_profile
        capabilities = set(profile.role_capabilities)
        energy = (
            ("scenario:energy_acceleration",)
            if "energy_acceleration" in capabilities
            else ()
        )
        movement = (
            ("scenario:mobility",) if "mobility" in capabilities else ()
        )
        recovery = (
            ("scenario:recovery",) if "recovery" in capabilities else ()
        )
        draw_search = (
            ("scenario:draw_search",) if "draw_search" in capabilities else ()
        )
        hypothetical_attackers = (
            *profile.primary_attacker_ids,
            *profile.backup_attacker_ids,
        )
        projected = overrides.get(scenario.scenario_id)
        if visible:
            projected = True
            response = "visible_productive_attack"
            value = -1.0
        elif projected is True:
            response = "scenario_supported_productive_route"
            value = -0.75
        elif projected is False:
            response = "no_productive_route_through_horizon"
            value = 1.0
        elif hypothetical_attackers and (energy or movement or draw_search or recovery):
            response = "hypothetical_counterplay_capability"
            value = -0.5
        elif hypothetical_attackers:
            response = "hypothetical_attacker_without_reachability_proof"
            value = -0.25
        else:
            response = "productive_route_unresolved"
            value = 0.0
        clocks: list[tuple[RelativeTurnPoint, str]] = []
        if energy:
            clocks.append((control_horizon()[1], "energy_attachment_route"))
        if movement:
            clocks.append((control_horizon()[1], "movement_out"))
        if recovery:
            clocks.append((control_horizon()[3], "recovery_out"))
        if draw_search:
            clocks.append((control_horizon()[1], "draw_search_replenishment"))
        envelopes.append(
            ThreatEnvelope(
                scenario_id=scenario.scenario_id,
                visible_attack_route_ids=visible,
                hypothetical_attacker_ids=tuple(hypothetical_attackers),
                energy_attachment_routes=energy,
                movement_outs=movement,
                recovery_outs=recovery,
                draw_search_outs=draw_search,
                strongest_counter_response=response,
                productive_route_through_horizon=projected,
                resource_clock=tuple(clocks),
                lock_persistence_turns=lock_persistence_turns,
                cards_remaining=opponent_cards_remaining,
                conservative_value=value,
                confidence=min(
                    1.0,
                    max(0.0, 1.0 - scenarios.omitted_mass - scenarios.open_world_mass),
                ),
                evidence=(
                    "posterior_exact_list_hypothesis",
                    "hypothetical_capabilities_not_observed_facts",
                ),
            )
        )
    return tuple(envelopes)


def build_control_projection(
    actor: PlayerIndex,
    scenarios: OpponentScenarioSet,
    envelopes: Sequence[ThreatEnvelope],
    *,
    own_survival_route: bool | None,
    control_source_persists: bool | None,
) -> ControlProjection:
    """Aggregate the strongest selected response with explicit tail penalties."""

    by_id = {envelope.scenario_id: envelope for envelope in envelopes}
    if set(by_id) != {scenario.scenario_id for scenario in scenarios.scenarios}:
        raise ValueError("threat envelopes must cover every selected scenario once")
    values = tuple(
        ScenarioControlValue(
            scenario_id=scenario.scenario_id,
            raw_posterior_weight=scenario.raw_posterior_weight,
            value=by_id[scenario.scenario_id].conservative_value,
            strongest_counter_response=(
                by_id[scenario.scenario_id].strongest_counter_response
            ),
            productive_route_through_horizon=(
                by_id[scenario.scenario_id].productive_route_through_horizon
            ),
            confidence=by_id[scenario.scenario_id].confidence,
            evidence=by_id[scenario.scenario_id].evidence,
        )
        for scenario in scenarios.scenarios
    )
    tail = scenarios.omitted_mass + scenarios.open_world_mass
    minimum = min((item.value for item in values), default=-1.0)
    lower_bound = min(1.0, max(-1.0, minimum - tail))
    confidence_cap = max(0.0, 1.0 - tail)
    confidence = min(
        confidence_cap,
        min((item.confidence for item in values), default=0.0),
    )
    exhaustion = bool(
        values
        and own_survival_route is True
        and control_source_persists is True
        and all(
            item.productive_route_through_horizon is False
            for item in values
        )
    )
    categorical = bool(exhaustion and tail <= 1e-12 and confidence == 1.0)
    diagnostics = []
    if scenarios.omitted_mass > 0.0:
        diagnostics.append("control_omitted_exact_list_mass_penalty")
    if scenarios.open_world_mass > 0.0:
        diagnostics.append("control_open_world_mass_penalty")
    if any(
        item.productive_route_through_horizon is None for item in values
    ):
        diagnostics.append("control_productive_route_unresolved")
    return ControlProjection(
        actor=actor,
        horizon=control_horizon(),
        scenario_values=values,
        selected_mass=scenarios.selected_mass,
        omitted_mass=scenarios.omitted_mass,
        open_world_mass=scenarios.open_world_mass,
        control_lower_bound=lower_bound,
        confidence=confidence,
        own_survival_route=own_survival_route,
        control_source_persists=control_source_persists,
        resource_exhaustion_success=exhaustion,
        categorical=categorical,
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "CONTROL_PROJECTION_VERSION",
    "OPPONENT_SCENARIO_VERSION",
    "THREAT_ENVELOPE_VERSION",
    "ControlProjection",
    "OpponentScenario",
    "OpponentScenarioSet",
    "ScenarioControlValue",
    "StructuralOpponentProfile",
    "ThreatEnvelope",
    "build_control_projection",
    "build_opponent_scenario_set",
    "build_threat_envelopes",
    "control_horizon",
]
