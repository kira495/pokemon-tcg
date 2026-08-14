"""Lightweight catalog-level deck hierarchy and capability signatures.

These profiles sit above the exact, richer :class:`DeckProfile`.  They are
cheap enough to compile for an opponent-list catalog and deliberately make no
claim that a capability is currently legal or reachable from a runtime state.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from types import MappingProxyType

from ..component_identity import ComponentKind, ComponentReference
from ..heuristics.contracts import MechanicRole
from ..heuristics.roles import extract_card_roles
from ..models import (
    AttackDefinition,
    CardDefinition,
    EnergyType,
    PrintedDamageKind,
)


DECK_VARIANT_PROFILE_VERSION = "deck-variant-profile.v8"
CATALOG_PROFILE_VERSION = "opponent-catalog-profile.v8"

_ROLE_GROUPS: tuple[tuple[str, frozenset[MechanicRole]], ...] = (
    (
        "spread",
        frozenset(
            {
                MechanicRole.SPREAD_DAMAGE,
                MechanicRole.DAMAGE_COUNTER_PLACEMENT,
            }
        ),
    ),
    (
        "energy_acceleration",
        frozenset({MechanicRole.ENERGY_ACCELERATION}),
    ),
    (
        "control",
        frozenset(
            {
                MechanicRole.HAND_DISRUPTION,
                MechanicRole.DECK_DISRUPTION,
                MechanicRole.RESOURCE_DENIAL,
                MechanicRole.ATTACK_LOCK,
                MechanicRole.ABILITY_LOCK,
                MechanicRole.MOVEMENT_LOCK,
            }
        ),
    ),
    (
        "prevention",
        frozenset({MechanicRole.DAMAGE_PREVENTION}),
    ),
    (
        "recovery",
        frozenset(
            {
                MechanicRole.ENERGY_RECOVERY,
                MechanicRole.POKEMON_RECOVERY,
                MechanicRole.GENERAL_RECOVERY,
            }
        ),
    ),
    (
        "mobility",
        frozenset(
            {
                MechanicRole.GUST,
                MechanicRole.SWITCH_SELF,
                MechanicRole.RETREAT_SUPPORT,
            }
        ),
    ),
    (
        "alternate_prize",
        frozenset(
            {
                MechanicRole.DIRECT_KNOCKOUT,
                MechanicRole.PRIZE_MODIFICATION,
                MechanicRole.ALTERNATE_WIN,
            }
        ),
    ),
    (
        "draw_search",
        frozenset(
            {
                MechanicRole.DRAW,
                MechanicRole.TUTOR,
                MechanicRole.LOOK_OR_REORDER,
            }
        ),
    ),
    (
        "bench_engine",
        frozenset(
            {
                MechanicRole.BENCH_DEVELOPMENT,
                MechanicRole.EVOLUTION_SUPPORT,
            }
        ),
    ),
    (
        "stadium_tool",
        frozenset(
            {
                MechanicRole.STADIUM_SUPPORT,
                MechanicRole.TOOL_SUPPORT,
            }
        ),
    ),
)

DECK_CAPABILITY_LABELS = frozenset(label for label, _ in _ROLE_GROUPS)

_OFFENSIVE_ROLES = frozenset(
    {
        MechanicRole.ATTACK_DAMAGE,
        MechanicRole.ATTACK_SCALING,
        MechanicRole.SPREAD_DAMAGE,
        MechanicRole.DAMAGE_COUNTER_PLACEMENT,
        MechanicRole.DIRECT_KNOCKOUT,
    }
)

_STRATEGY_DEFINING_ATTACK_ROLES = frozenset(
    {
        MechanicRole.ATTACK_SCALING,
        MechanicRole.SPREAD_DAMAGE,
        MechanicRole.DAMAGE_COUNTER_PLACEMENT,
        MechanicRole.DIRECT_KNOCKOUT,
    }
)

_DECISIVE_ANCHOR_ROLES = frozenset(
    {
        MechanicRole.SPREAD_DAMAGE,
        MechanicRole.DAMAGE_COUNTER_PLACEMENT,
        MechanicRole.DIRECT_KNOCKOUT,
    }
)

_HARD_CONTROL_ROLES = frozenset(
    {
        MechanicRole.RESOURCE_DENIAL,
        MechanicRole.ATTACK_LOCK,
        MechanicRole.ABILITY_LOCK,
        MechanicRole.MOVEMENT_LOCK,
    }
)

_CATALOG_DEFINING_ATTACK_ROLES = frozenset(
    {
        MechanicRole.SPREAD_DAMAGE,
        MechanicRole.DAMAGE_COUNTER_PLACEMENT,
        MechanicRole.DIRECT_KNOCKOUT,
    }
) | _HARD_CONTROL_ROLES

_HIGH_IMPACT_CAPABILITIES = (
    "spread",
    "control",
    "prevention",
    "alternate_prize",
    "energy_acceleration",
)

def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return normalized or "unknown"


@lru_cache(maxsize=4096)
def _positive_roles(card: CardDefinition) -> frozenset[MechanicRole]:
    return frozenset(
        evidence.role
        for evidence in extract_card_roles(card)
        if evidence.is_positive_capability
        and evidence.role != MechanicRole.UNKNOWN_EFFECT
    )


@lru_cache(maxsize=4096)
def _positive_attack_roles(card: CardDefinition) -> frozenset[MechanicRole]:
    """Return positive roles sourced by attacks, excluding support abilities."""

    return frozenset(
        evidence.role
        for evidence in extract_card_roles(card)
        if evidence.is_positive_capability
        and evidence.role != MechanicRole.UNKNOWN_EFFECT
        and evidence.source_component.kind == ComponentKind.ATTACK
    )


@lru_cache(maxsize=4096)
def _has_energy_engine_semantics(card: CardDefinition) -> bool:
    """Return whether positive IR proves real Energy supply or movement.

    Attack-cost discounts are efficiency effects, not acceleration.  An
    ambiguous attachment move is also insufficient: the evidence must name a
    self-owned source/destination (or the source Pokémon) before it can define
    an Energy engine package.
    """

    # Energy cards describe the supply they provide while attached.  That is
    # deck composition, not proof that the deck can accelerate an attachment.
    if card.is_energy:
        return False

    for evidence in extract_card_roles(card):
        if (
            not evidence.is_positive_capability
            or evidence.role != MechanicRole.ENERGY_ACCELERATION
        ):
            continue
        parameters = dict(evidence.parameters)
        semantic_name = parameters.get("semantic_name")
        if (
            semantic_name == "attach_card"
            and parameters.get("resource_kind") == "energy"
            and parameters.get("target_owner") == "self"
        ):
            return True
        if (
            semantic_name == "modify_property"
            and parameters.get("mode") == "energy_provided"
            and parameters.get("target_owner") == "self"
        ):
            return True
        if semantic_name == "move_attachment":
            source = parameters.get("source", "")
            destination = parameters.get("destination", "")
            if (
                source.startswith("self_")
                or source.startswith("all_self_")
                or source.startswith("another_self_")
                or source == "source_pokemon_attachments"
                or destination.startswith("self_")
                or destination.startswith("another_self_")
                or destination == "source_pokemon"
            ):
                return True
    return False


@lru_cache(maxsize=4096)
def catalog_capability_roles(
    card: CardDefinition,
) -> frozenset[MechanicRole]:
    """Return roles safe to use as catalog-level deck capabilities.

    Role extraction intentionally remains unchanged for runtime consumers.
    Only the catalog's overloaded Energy-acceleration label needs stricter
    evidence: ordinary Energy supply, attack-cost reduction, and ambiguous or
    opponent-owned movement must not become an engine package or threat band.
    """

    roles = _positive_roles(card)
    if (
        MechanicRole.ENERGY_ACCELERATION in roles
        and not _has_energy_engine_semantics(card)
    ):
        return roles - frozenset({MechanicRole.ENERGY_ACCELERATION})
    return roles


@dataclass(frozen=True, kw_only=True)
class DeckVariantProfile:
    deck_fingerprint: str
    family_id: str
    archetype_id: str
    secondary_affinities: tuple[str, ...]
    package_ids: tuple[str, ...]
    primary_attacker_ids: tuple[int, ...]
    backup_attacker_ids: tuple[int, ...]
    strategic_core_attacker_ids: tuple[int, ...]
    committed_evolution_line_ids: tuple[int, ...]
    core_card_ids: tuple[int, ...]
    energy_card_ids: tuple[int, ...]
    evolution_card_ids: tuple[int, ...]
    basic_pokemon_ids: tuple[int, ...]
    role_capabilities: frozenset[str]
    energy_types: frozenset[str]
    primary_energy_types: frozenset[str]
    prize_values: tuple[int, ...]
    maximum_stage: int
    primary_stage: int
    damage_band: int
    setup_turn_floor: int
    capability_strengths: Mapping[str, float]
    fingerprint: str
    version: str = DECK_VARIANT_PROFILE_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "capability_strengths",
            MappingProxyType(dict(sorted(self.capability_strengths.items()))),
        )
        if not self.deck_fingerprint or not self.fingerprint:
            raise ValueError("deck-variant fingerprints must not be empty")
        if not self.family_id or not self.archetype_id:
            raise ValueError("deck hierarchy IDs must not be empty")
        if not 0 <= self.damage_band <= 4:
            raise ValueError("deck damage band must lie in [0, 4]")
        if (
            self.maximum_stage < 0
            or self.primary_stage < 0
            or self.setup_turn_floor < 0
        ):
            raise ValueError("deck setup fields must be non-negative")
        if self.primary_stage > self.maximum_stage:
            raise ValueError("primary stage exceeds deck evolution depth")
        if any(
            not math.isfinite(value) or not 0.0 <= value <= 1.0
            for value in self.capability_strengths.values()
        ):
            raise ValueError("capability strengths must lie in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class CatalogProfileIndex:
    profiles_by_deck_fingerprint: Mapping[str, DeckVariantProfile]
    family_members: Mapping[str, tuple[str, ...]]
    archetype_members: Mapping[str, tuple[str, ...]]
    card_document_frequency: Mapping[int, int]
    deck_count: int
    fingerprint: str
    version: str = CATALOG_PROFILE_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "profiles_by_deck_fingerprint",
            MappingProxyType(
                dict(sorted(self.profiles_by_deck_fingerprint.items()))
            ),
        )
        object.__setattr__(
            self,
            "family_members",
            MappingProxyType(
                {
                    key: tuple(sorted(values))
                    for key, values in sorted(self.family_members.items())
                }
            ),
        )
        object.__setattr__(
            self,
            "archetype_members",
            MappingProxyType(
                {
                    key: tuple(sorted(values))
                    for key, values in sorted(self.archetype_members.items())
                }
            ),
        )
        object.__setattr__(
            self,
            "card_document_frequency",
            MappingProxyType(dict(sorted(self.card_document_frequency.items()))),
        )
        if self.deck_count != len(self.profiles_by_deck_fingerprint):
            raise ValueError("catalog deck count must equal its unique profiles")
        if any(
            key != profile.deck_fingerprint
            for key, profile in self.profiles_by_deck_fingerprint.items()
        ):
            raise ValueError("catalog profile keys must match deck fingerprints")
        if any(
            frequency < 0 or frequency > self.deck_count
            for frequency in self.card_document_frequency.values()
        ):
            raise ValueError("catalog document frequencies are out of range")

    def profile_for(self, deck_fingerprint: str) -> DeckVariantProfile | None:
        return self.profiles_by_deck_fingerprint.get(deck_fingerprint)


def _jaccard(left: frozenset[object], right: frozenset[object]) -> float:
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def capability_profile_distance(
    left: DeckVariantProfile,
    right: DeckVariantProfile,
) -> float:
    """Return a deterministic broad strategic distance in ``[0, 1]``."""

    threat_distance = sum(
        abs(
            left.capability_strengths.get(label, 0.0)
            - right.capability_strengths.get(label, 0.0)
        )
        for label in _HIGH_IMPACT_CAPABILITIES
    ) / len(_HIGH_IMPACT_CAPABILITIES)
    energy_similarity = _jaccard(
        frozenset(left.primary_energy_types),
        frozenset(right.primary_energy_types),
    )
    attacker_similarity = _jaccard(
        frozenset(left.strategic_core_attacker_ids),
        frozenset(right.strategic_core_attacker_ids),
    )
    structural_distance = (
        min(1.0, abs(left.primary_stage - right.primary_stage) / 2.0)
        + min(1.0, abs(left.damage_band - right.damage_band) / 4.0)
        + (0.0 if left.prize_values == right.prize_values else 1.0)
    ) / 3.0
    distance = (
        threat_distance
        + (1.0 - energy_similarity)
        + (1.0 - attacker_similarity)
        + structural_distance
    ) / 4.0
    return max(0.0, min(1.0, distance))


def capability_profile_key(profile: DeckVariantProfile) -> str:
    def threat_band(label: str) -> int:
        strength = profile.capability_strengths.get(label, 0.0)
        if strength <= 0.0:
            return 0
        if strength < 0.75:
            return 1
        return 2

    payload = {
        "high_impact_threat_bands": [
            [label, threat_band(label)]
            for label in _HIGH_IMPACT_CAPABILITIES
        ],
    }
    return _fingerprint(payload)[:20]


def _family_id(
    *,
    primary_role_groups: frozenset[str],
    hard_control_copies: int,
    prize_values: tuple[int, ...],
    maximum_stage: int,
    maximum_damage: int,
) -> str:
    # The primary attacker defines the broad strategy before optional support
    # packages do.  In particular, a small denial package must not move a
    # spread-pressure variant into the control family.
    if "spread" in primary_role_groups:
        return "family:spread-pressure"
    if "alternate_prize" in primary_role_groups:
        return "family:alternate-prize"
    if "control" in primary_role_groups and maximum_damage < 180:
        return "family:control"
    if hard_control_copies >= 8 and maximum_damage < 180:
        return "family:control"
    if len(prize_values) > 1:
        prize_plan = "mixed-prize"
    elif prize_values and max(prize_values) > 1:
        prize_plan = "multi-prize"
    else:
        prize_plan = "single-prize"
    development = "evolution" if maximum_stage > 0 else "basic"
    return f"family:{prize_plan}-{development}"


def _attack_potential(card: CardDefinition) -> tuple[int, int]:
    """Estimate a static damage band and its cheapest matching attack cost.

    Multiplier attacks have no exact state-free damage.  Three printed units
    is used only as a bounded catalog signature; CABT remains authoritative at
    runtime.  Direct-KO text receives a high band so a zero-damage printed
    attack is not mistaken for a non-attacker.
    """

    candidates: list[tuple[int, int]] = []
    for attack in card.attacks:
        printed = attack.printed_damage
        damage = attack.base_damage
        if printed.amount is not None:
            if printed.kind == PrintedDamageKind.MULTIPLIER:
                damage = max(damage, min(360, printed.amount * 3))
            else:
                damage = max(damage, printed.amount)
        candidates.append((damage, attack.energy_cost.total))
    attack_roles = _positive_attack_roles(card)
    if MechanicRole.DAMAGE_COUNTER_PLACEMENT in attack_roles:
        candidates.append(
            (
                160,
                min(
                    (attack.energy_cost.total for attack in card.attacks),
                    default=0,
                ),
            )
        )
    elif MechanicRole.SPREAD_DAMAGE in attack_roles:
        candidates.append(
            (
                140,
                min(
                    (attack.energy_cost.total for attack in card.attacks),
                    default=0,
                ),
            )
        )
    if MechanicRole.DIRECT_KNOCKOUT in attack_roles:
        candidates.append(
            (
                240,
                min(
                    (attack.energy_cost.total for attack in card.attacks),
                    default=0,
                ),
            )
        )
    if not candidates:
        return 0, 0
    maximum = max(damage for damage, _ in candidates)
    minimum_cost = min(
        cost
        for damage, cost in candidates
        if damage == maximum
    )
    return maximum, minimum_cost


def _fixed_attack_damage(card: CardDefinition) -> int:
    """Return damage positively identified as printed, state-free damage."""

    return max(
        (
            max(attack.base_damage, attack.printed_damage.amount or 0)
            for attack in card.attacks
            if attack.printed_damage.kind == PrintedDamageKind.FIXED
        ),
        default=0,
    )


def _attack_reference(
    card_id: int,
    attack: AttackDefinition,
) -> ComponentReference:
    return attack.component_reference or ComponentReference(
        card_id=card_id,
        kind=ComponentKind.ATTACK,
        component_index=attack.component_index,
        attack_id=attack.attack_id,
    )


def _attack_roles(
    card: CardDefinition,
    attack: AttackDefinition,
) -> frozenset[MechanicRole]:
    reference = _attack_reference(card.card_id, attack)
    catalog_roles = catalog_capability_roles(card)
    return frozenset(
        evidence.role
        for evidence in extract_card_roles(card)
        if evidence.is_positive_capability
        and evidence.role != MechanicRole.UNKNOWN_EFFECT
        and evidence.source_component == reference
        and evidence.role in catalog_roles
    )


def _single_attack_potential(
    attack: AttackDefinition,
    roles: frozenset[MechanicRole],
) -> int:
    damage = attack.base_damage
    printed = attack.printed_damage
    if printed.amount is not None:
        if printed.kind == PrintedDamageKind.MULTIPLIER:
            damage = max(damage, min(360, printed.amount * 3))
        else:
            damage = max(damage, printed.amount)
    if MechanicRole.DAMAGE_COUNTER_PLACEMENT in roles:
        damage = max(damage, 160)
    elif MechanicRole.SPREAD_DAMAGE in roles:
        damage = max(damage, 140)
    if MechanicRole.DIRECT_KNOCKOUT in roles:
        damage = max(damage, 240)
    return damage


def _physical_energy_sources(
    counts: Mapping[int, int],
    definitions: Mapping[int, CardDefinition],
) -> tuple[EnergyType, ...]:
    return tuple(
        (
            EnergyType.COLORLESS
            if definitions[card_id].is_special_energy
            and definitions[card_id].energy_type
            in {EnergyType.ANY, EnergyType.PSYCHIC_DARKNESS}
            else definitions[card_id].energy_type
        )
        for card_id, copies in sorted(counts.items())
        if definitions[card_id].is_energy
        and definitions[card_id].energy_type != EnergyType.UNKNOWN
        for _ in range(copies)
    )


def _energy_source_matches_requirement(
    source: EnergyType,
    requirement: EnergyType,
) -> bool:
    if requirement == EnergyType.COLORLESS:
        return source != EnergyType.UNKNOWN
    if requirement == EnergyType.ANY:
        return source != EnergyType.UNKNOWN
    if requirement == EnergyType.PSYCHIC_DARKNESS:
        return source in {
            EnergyType.PSYCHIC,
            EnergyType.DARKNESS,
            EnergyType.PSYCHIC_DARKNESS,
            EnergyType.ANY,
        }
    if source == EnergyType.PSYCHIC_DARKNESS:
        return requirement in {EnergyType.PSYCHIC, EnergyType.DARKNESS}
    return source == requirement or source == EnergyType.ANY


def _attack_energy_is_supplied(
    attack: AttackDefinition,
    energy_sources: tuple[EnergyType, ...],
) -> bool:
    """Assign distinct printed Energy cards to every printed cost symbol.

    Conditional multi-unit special Energy and acceleration are deliberately
    not credited without target/stage proof, so this check can reject an
    uncertain plan but cannot create a false core by reusing one source.
    """

    requirements = tuple(
        item
        for item in attack.energy_cost.units
        if isinstance(item, EnergyType)
    )
    if len(requirements) != attack.energy_cost.total:
        return False
    if len(requirements) > len(energy_sources):
        return False
    ordered_requirements = tuple(
        sorted(
            requirements,
            key=lambda requirement: (
                sum(
                    _energy_source_matches_requirement(source, requirement)
                    for source in energy_sources
                ),
                requirement.value,
            ),
        )
    )

    def assign(index: int, available: tuple[EnergyType, ...]) -> bool:
        if index == len(ordered_requirements):
            return True
        requirement = ordered_requirements[index]
        for source_index, source in enumerate(available):
            if not _energy_source_matches_requirement(source, requirement):
                continue
            if assign(
                index + 1,
                available[:source_index] + available[source_index + 1 :],
            ):
                return True
        return False

    return assign(0, energy_sources)


@dataclass(frozen=True, kw_only=True)
class _AttackerCommitment:
    card_id: int
    printed_copies: int
    stage: int
    complete_line: bool
    commitment_units: int
    commitment_tier: int
    lineage_names: frozenset[str]
    damage: int
    fixed_damage: int
    attack_cost: int
    attack_roles: frozenset[MechanicRole]
    required_energy_types: frozenset[EnergyType]
    semantic_scaling: bool
    meaningful: bool


def _evolution_commitment(
    *,
    card_id: int,
    counts: Mapping[int, int],
    definitions: Mapping[int, CardDefinition],
) -> tuple[int, bool, frozenset[str]]:
    card = definitions[card_id]
    printed_copies = counts[card_id]
    stage = card.stage_level or 0
    commitment_units = printed_copies
    lineage_names = {card.name}
    parent_name = card.evolves_from
    complete = True
    for _ in range(stage):
        parents = tuple(
            sorted(
                (
                    (parent_id, definitions[parent_id])
                    for parent_id in counts
                    if definitions[parent_id].can_be_pokemon_in_play
                    and definitions[parent_id].name == parent_name
                ),
                key=lambda item: (-counts[item[0]], item[0]),
            )
        )
        if not parents:
            complete = False
            catalog_parents = tuple(
                sorted(
                    (
                        candidate
                        for candidate in definitions.values()
                        if candidate.can_be_pokemon_in_play
                        and candidate.name == parent_name
                    ),
                    key=lambda item: item.card_id,
                )
            )
            if not catalog_parents:
                break
            parent = catalog_parents[0]
            lineage_names.add(parent.name)
            parent_name = parent.evolves_from
            continue
        parent_id, parent = parents[0]
        commitment_units += min(printed_copies, counts[parent_id])
        lineage_names.add(parent.name)
        parent_name = parent.evolves_from
    return commitment_units, complete, frozenset(lineage_names)


def _best_compatible_attack(
    *,
    card_id: int,
    card: CardDefinition,
    energy_sources: tuple[EnergyType, ...],
) -> tuple[
    int,
    int,
    frozenset[MechanicRole],
    frozenset[EnergyType],
    bool,
    bool,
] | None:
    candidates: list[
        tuple[
            int,
            int,
            int,
            frozenset[MechanicRole],
            frozenset[EnergyType],
            bool,
        ]
    ] = []
    for attack in card.attacks:
        required = frozenset(attack.energy_cost.typed)
        if not _attack_energy_is_supplied(attack, energy_sources):
            continue
        roles = _attack_roles(card, attack)
        damage = _single_attack_potential(attack, roles)
        defining = bool(roles & _CATALOG_DEFINING_ATTACK_ROLES)
        semantic_scaling = (
            MechanicRole.ATTACK_SCALING in roles
            and any(
                evidence.effect_ids
                for evidence in extract_card_roles(card)
                if evidence.is_positive_capability
                and evidence.role == MechanicRole.ATTACK_SCALING
                and evidence.source_component
                == _attack_reference(card_id, attack)
                and dict(evidence.parameters).get("expression")
                == "modify_printed_attack_damage"
            )
        )
        explicit_printed_scaling = attack.printed_damage.kind in {
            PrintedDamageKind.MULTIPLIER,
            PrintedDamageKind.PLUS,
            PrintedDamageKind.MINUS,
        }
        meaningful = (
            damage >= 120
            or defining
            or semantic_scaling
            or explicit_printed_scaling
        )
        candidates.append(
            (
                int(meaningful),
                damage,
                -attack.energy_cost.total,
                roles,
                required,
                semantic_scaling or explicit_printed_scaling,
            )
        )
    if not candidates:
        return None
    meaningful, damage, negative_cost, roles, required, scaling = max(
        candidates,
        key=lambda item: (
            item[0],
            item[1],
            item[2],
            tuple(sorted(role.value for role in item[3])),
            tuple(sorted(energy.value for energy in item[4])),
        ),
    )
    return (
        damage,
        -negative_cost,
        roles,
        required,
        scaling,
        bool(meaningful),
    )


def _commitment_rank(
    commitment: _AttackerCommitment,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    return (
        int(commitment.meaningful),
        int(commitment.complete_line),
        int(bool(commitment.required_energy_types) or commitment.stage > 0),
        commitment.commitment_tier,
        commitment.commitment_units,
        commitment.printed_copies,
        commitment.damage,
        int(
            bool(
                commitment.attack_roles
                & _CATALOG_DEFINING_ATTACK_ROLES
            )
        ),
        -commitment.attack_cost,
    )


def _profile_payload(profile: DeckVariantProfile) -> dict[str, object]:
    return {
        "version": profile.version,
        "deck": profile.deck_fingerprint,
        "family": profile.family_id,
        "archetype": profile.archetype_id,
        "affinities": profile.secondary_affinities,
        "packages": profile.package_ids,
        "primary": profile.primary_attacker_ids,
        "backup": profile.backup_attacker_ids,
        "strategic_core": profile.strategic_core_attacker_ids,
        "committed_evolution_lines": profile.committed_evolution_line_ids,
        "core": profile.core_card_ids,
        "energy_cards": profile.energy_card_ids,
        "evolution_cards": profile.evolution_card_ids,
        "basics": profile.basic_pokemon_ids,
        "roles": sorted(profile.role_capabilities),
        "energy_types": sorted(profile.energy_types),
        "primary_energy_types": sorted(profile.primary_energy_types),
        "prizes": profile.prize_values,
        "stage": profile.maximum_stage,
        "primary_stage": profile.primary_stage,
        "damage": profile.damage_band,
        "setup": profile.setup_turn_floor,
        "strengths": dict(profile.capability_strengths),
    }


def build_deck_variant_profile(
    deck: Sequence[int],
    definitions: Mapping[int, CardDefinition],
    *,
    deck_fingerprint: str,
) -> DeckVariantProfile:
    """Compile broad catalog facts without constructing a full DeckProfile."""

    counts = Counter(deck)
    missing = tuple(sorted(card_id for card_id in counts if card_id not in definitions))
    if missing:
        raise ValueError(f"deck profile card IDs are undefined: {missing}")
    roles_by_card: dict[int, frozenset[MechanicRole]] = {}
    all_roles: set[MechanicRole] = set()
    role_copy_counts: Counter[str] = Counter()
    energy_copy_counts: Counter[str] = Counter()
    for card_id, printed_copies in counts.items():
        if definitions[card_id].is_energy:
            energy_copy_counts[definitions[card_id].energy_type.value] += (
                printed_copies
            )
    meaningful_energy_types = frozenset(
        energy_type
        for energy_type, printed_copies in energy_copy_counts.items()
        if printed_copies >= 2
    )
    energy_sources = _physical_energy_sources(
        counts,
        definitions,
    )
    hard_control_copies = 0
    energy_card_ids: list[int] = []
    evolution_card_ids: list[int] = []
    basic_pokemon_ids: list[int] = []
    prize_values: set[int] = set()
    energy_types: set[str] = set()
    maximum_stage = 0
    maximum_damage = 0
    attacker_commitments: list[_AttackerCommitment] = []
    attack_cost_by_card: dict[int, int] = {}
    required_energy_by_card: dict[int, frozenset[EnergyType]] = {}

    for card_id, printed_copies in counts.items():
        card = definitions[card_id]
        roles = catalog_capability_roles(card)
        roles_by_card[card_id] = roles
        all_roles.update(roles)
        if roles & _HARD_CONTROL_ROLES:
            hard_control_copies += printed_copies
        for label, grouped_roles in _ROLE_GROUPS:
            if roles & grouped_roles:
                role_copy_counts[label] += printed_copies
        if card.is_energy:
            energy_card_ids.append(card_id)
            energy_types.add(card.energy_type.value)
        if not card.can_be_pokemon_in_play:
            continue
        prize_values.add(card.prize_worth)
        stage = card.stage_level or 0
        maximum_stage = max(maximum_stage, stage)
        if stage > 0:
            evolution_card_ids.append(card_id)
        else:
            basic_pokemon_ids.append(card_id)
        damage, _ = _attack_potential(card)
        maximum_damage = max(maximum_damage, damage)
        # Pre-evolutions are development resources, not independent strategic
        # attackers.  Alternative final evolutions remain separate candidates.
        is_evolution_material = any(
            other_id != card_id
            and definitions[other_id].can_be_pokemon_in_play
            and definitions[other_id].evolves_from == card.name
            for other_id in counts
        )
        compatible_attack = _best_compatible_attack(
            card_id=card_id,
            card=card,
            energy_sources=energy_sources,
        )
        if is_evolution_material or compatible_attack is None:
            continue
        (
            attack_damage,
            attack_cost,
            attack_roles,
            required_energy,
            semantic_scaling,
            meaningful,
        ) = compatible_attack
        commitment_units, complete_line, lineage_names = (
            _evolution_commitment(
                card_id=card_id,
                counts=counts,
                definitions=definitions,
            )
        )
        fully_supported_pair_line = (
            stage > 0
            and complete_line
            and printed_copies >= 2
            and commitment_units == printed_copies * (stage + 1)
        )
        line_supported = stage == 0 or complete_line
        commitment_tier = (
            2
            if line_supported
            and (printed_copies >= 3 or fully_supported_pair_line)
            else 1
            if line_supported and printed_copies >= 2
            else 0
        )
        attack_cost_by_card[card_id] = attack_cost
        required_energy_by_card[card_id] = required_energy
        attacker_commitments.append(
            _AttackerCommitment(
                card_id=card_id,
                printed_copies=printed_copies,
                stage=stage,
                complete_line=complete_line,
                commitment_units=commitment_units,
                commitment_tier=commitment_tier,
                lineage_names=lineage_names,
                damage=attack_damage,
                fixed_damage=_fixed_attack_damage(card),
                attack_cost=attack_cost,
                attack_roles=attack_roles,
                required_energy_types=required_energy,
                semantic_scaling=semantic_scaling,
                meaningful=meaningful,
            )
        )

    all_attacker_commitments = tuple(attacker_commitments)
    if any(item.meaningful for item in attacker_commitments):
        attacker_commitments = [
            item for item in attacker_commitments if item.meaningful
        ]
    attacker_commitments.sort(
        key=lambda item: (
            *(-value for value in _commitment_rank(item)),
            _slug(definitions[item.card_id].name),
            item.card_id,
        )
    )
    primary_attackers = tuple(
        item.card_id for item in attacker_commitments[:2]
    )
    backup_attackers = tuple(
        item.card_id for item in attacker_commitments[2:5]
    )
    core_card_ids = tuple(
        item.card_id for item in attacker_commitments[:3]
    )
    primary_stage = max(
        (
            definitions[card_id].stage_level or 0
            for card_id in primary_attackers
        ),
        default=0,
    )
    role_groups = frozenset(
        label
        for label, grouped_roles in _ROLE_GROUPS
        if all_roles & grouped_roles
    )
    primary_energy_types = {
        energy_type
        for energy_type, copies in energy_copy_counts.items()
        if copies >= max(2, math.ceil(sum(energy_copy_counts.values()) * 0.20))
    }
    for card_id in primary_attackers:
        primary_energy_types.update(
            energy.value
            for energy in required_energy_by_card.get(
                card_id,
                frozenset(),
            )
        )
    if not primary_energy_types:
        primary_energy_types.update(energy_types)
    prize_signature = tuple(sorted(prize_values))
    # One dominant committed attacker defines the parent core.  A second
    # independently supplied plan is retained only when it is not dominated
    # by that plan.  A repeatable, high fixed-damage anchor instead treats
    # lesser attackers as packages; this keeps same-core tech variants stable.
    strategic_core_attackers: list[int] = []
    decisive_anchor = False
    if attacker_commitments:
        dominant = attacker_commitments[0]
        strategic_core_attackers.append(dominant.card_id)
        decisive_anchor = (
            dominant.commitment_tier >= 1
            and dominant.fixed_damage >= 180
        )
        if dominant.commitment_tier > 0:
            for candidate in attacker_commitments[1:]:
                supported_distinct_plan = (
                    candidate.complete_line
                    and candidate.commitment_tier > 0
                    and (
                        candidate.semantic_scaling
                        or (
                            candidate.fixed_damage >= 160
                            and candidate.commitment_units * 4
                            >= dominant.commitment_units * 3
                            and candidate.required_energy_types
                            != dominant.required_energy_types
                            and (
                                not dominant.attack_roles
                                & _DECISIVE_ANCHOR_ROLES
                                or candidate.damage
                                >= dominant.damage + 60
                            )
                        )
                    )
                )
                independently_strategic = (
                    candidate.printed_copies >= 2
                    and (not decisive_anchor or supported_distinct_plan)
                    and (
                        bool(candidate.required_energy_types)
                        or candidate.semantic_scaling
                        or bool(
                            candidate.attack_roles
                            & _CATALOG_DEFINING_ATTACK_ROLES
                        )
                    )
                )
                dominant_dominates = (
                    dominant.commitment_units
                    >= candidate.commitment_units
                    and dominant.printed_copies
                    >= candidate.printed_copies
                    and dominant.damage >= candidate.damage
                    and (
                        dominant.commitment_units
                        > candidate.commitment_units
                        or dominant.printed_copies
                        > candidate.printed_copies
                        or dominant.damage > candidate.damage
                    )
                )
                if (
                    independently_strategic
                    and (
                        not dominant_dominates
                        or supported_distinct_plan
                    )
                    and candidate.lineage_names.isdisjoint(
                        dominant.lineage_names
                    )
                ):
                    strategic_core_attackers.append(candidate.card_id)
                    break
    strategic_core_attackers.sort()

    # A family describes the deck's supported strategic attack plan, not every
    # one-copy attacker or evolution included as utility.  Prefer committed
    # strategic-core attackers, then other meaningfully committed attackers.
    # Only a deck with no such commitment falls back to its dominant attacker.
    commitments_by_id = {
        item.card_id: item for item in attacker_commitments
    }
    supported_commitments = tuple(
        item
        for item in attacker_commitments
        if item.commitment_tier > 0
    )
    family_core = tuple(
        commitments_by_id[card_id]
        for card_id in strategic_core_attackers
        if card_id in commitments_by_id
        and commitments_by_id[card_id].commitment_tier > 0
    )
    if not family_core:
        family_core = supported_commitments[:2]
    if not family_core and attacker_commitments:
        family_core = (attacker_commitments[0],)

    family_role_groups = frozenset(
        label
        for label, grouped_roles in _ROLE_GROUPS
        if any(
            item.attack_roles & grouped_roles
            for item in family_core
        )
    )
    family_prize_signature = tuple(
        sorted(
            {
                definitions[item.card_id].prize_worth
                for item in family_core
            }
        )
    )
    family_id = _family_id(
        primary_role_groups=family_role_groups,
        # Control is often supplied by Trainers or utility Pokémon rather
        # than the primary attacker, so its existing whole-deck threshold is
        # intentionally preserved.  Its damage guard is family-scoped.
        hard_control_copies=hard_control_copies,
        prize_values=family_prize_signature,
        maximum_stage=max(
            (item.stage for item in family_core),
            default=0,
        ),
        maximum_damage=max(
            (item.damage for item in family_core),
            default=0,
        ),
    )

    committed_evolution_line_ids = tuple(
        sorted(
            card_id
            for card_id, printed_copies in counts.items()
            if printed_copies >= 2
            and definitions[card_id].can_be_pokemon_in_play
            and (definitions[card_id].stage_level or 0) > 0
            and not any(
                other_id != card_id
                and definitions[other_id].can_be_pokemon_in_play
                and definitions[other_id].evolves_from
                == definitions[card_id].name
                for other_id in counts
            )
            and _evolution_commitment(
                card_id=card_id,
                counts=counts,
                definitions=definitions,
            )[0]
            > printed_copies
        )
    )

    # If the dominant plan is not a decisive repeatable attacker, retain one
    # committed child context.  This is deliberately more specific: distinct
    # draw, damage, and evolution shells may share a broad parent attacker
    # without being treated as one archetype/world.
    archetype_context_attackers: list[int] = []
    if (
        attacker_commitments
        and not decisive_anchor
        and len(strategic_core_attackers) == 1
    ):
        strategic_set = frozenset(strategic_core_attackers)
        context_candidates = tuple(
            sorted(
                (
                    item
                    for item in all_attacker_commitments
                    if item.card_id not in strategic_set
                    and item.commitment_tier > 0
                    and (
                        item.attack_roles
                        - frozenset({MechanicRole.ATTACK_DAMAGE})
                        or roles_by_card.get(item.card_id, frozenset())
                        - frozenset({MechanicRole.ATTACK_DAMAGE})
                    )
                ),
                key=lambda item: (
                    *(-value for value in _commitment_rank(item)),
                    _slug(definitions[item.card_id].name),
                    item.card_id,
                ),
            )
        )
        if context_candidates:
            archetype_context_attackers.append(
                context_candidates[0].card_id
            )

    archetype_identity_ids = tuple(
        sorted(
            set(strategic_core_attackers)
            | set(archetype_context_attackers)
        )
    )
    archetype_core = tuple(
        _slug(definitions[card_id].name)
        for card_id in archetype_identity_ids
    )
    archetype_payload = {
        "strategic_core_attacker_names": tuple(
            _slug(definitions[card_id].name)
            for card_id in strategic_core_attackers
        ),
        "ambiguous_context_names": tuple(
            _slug(definitions[card_id].name)
            for card_id in archetype_context_attackers
        ),
        "strategic_core_line_support": tuple(
            (
                _slug(definitions[card_id].name),
                next(
                    item.complete_line
                    for item in all_attacker_commitments
                    if item.card_id == card_id
                ),
            )
            for card_id in strategic_core_attackers
        ),
    }
    archetype_digest = _fingerprint(archetype_payload)[:16]
    archetype_label = "-".join(archetype_core) or "unknown"
    archetype_id = f"archetype:{archetype_label}:{archetype_digest}"

    secondary_affinities = set(role_groups)
    secondary_affinities.update(
        f"energy:{energy_type}" for energy_type in energy_types
    )
    if len(meaningful_energy_types) > 1:
        secondary_affinities.add("mixed-energy-supply")
    secondary_affinities.add(
        "evolution" if maximum_stage > 0 else "basic-focused"
    )
    if len(prize_signature) > 1:
        secondary_affinities.add("mixed-prize")
    elif prize_signature and max(prize_signature) > 1:
        secondary_affinities.add("multi-prize")
    else:
        secondary_affinities.add("single-prize")

    package_ids: set[str] = set()
    primary_set = frozenset(primary_attackers)
    pokemon_role_packages: dict[str, set[int]] = defaultdict(set)
    trainer_role_packages: dict[str, set[int]] = defaultdict(set)
    trainer_role_copies: Counter[str] = Counter()
    special_energy_ids: set[int] = set()
    for card_id, printed_copies in counts.items():
        if card_id in primary_set or printed_copies <= 0:
            continue
        card = definitions[card_id]
        grouped = tuple(
            label
            for label, role_set in _ROLE_GROUPS
            if roles_by_card[card_id] & role_set
        )
        if card.can_be_pokemon_in_play:
            for label in grouped:
                pokemon_role_packages[label].add(card_id)
        elif card.is_trainer:
            for label in grouped:
                trainer_role_packages[label].add(card_id)
                trainer_role_copies[label] += printed_copies
        elif card.is_special_energy:
            special_energy_ids.add(card_id)

    for label, card_ids in sorted(pokemon_role_packages.items()):
        package_ids.add(
            f"package:pokemon:{label}:"
            f"{_fingerprint(sorted(card_ids))[:10]}"
        )
    for label, card_ids in sorted(trainer_role_packages.items()):
        threshold = 8 if label == "draw_search" else 2
        if trainer_role_copies[label] < threshold:
            continue
        package_ids.add(
            f"package:trainer:{label}:"
            f"{_fingerprint(sorted(card_ids))[:10]}"
        )
    energy_engine_provider_ids = tuple(
        sorted(
            card_id
            for card_id, roles in roles_by_card.items()
            if MechanicRole.ENERGY_ACCELERATION in roles
        )
    )
    if energy_engine_provider_ids:
        package_ids.add(
            "package:energy:acceleration:"
            + _fingerprint(energy_engine_provider_ids)[:10]
        )
    if sum(counts[card_id] for card_id in special_energy_ids) >= 2:
        package_ids.add(
            "package:energy:special:"
            + _fingerprint(sorted(special_energy_ids))[:10]
        )

    capability_strengths = {
        label: min(1.0, copies / 4.0)
        for label, copies in sorted(role_copy_counts.items())
    }
    capability_strengths.update(
        {
            "damage_band": min(1.0, maximum_damage / 240.0),
            "evolution_depth": min(1.0, maximum_stage / 2.0),
            "multi_prize_structure": (
                1.0 if prize_signature and max(prize_signature) > 1 else 0.0
            ),
        }
    )
    setup_turn_floor = max(
        primary_stage,
        min(
            (
                attack_cost_by_card[card_id]
                for card_id in primary_attackers
                if attack_cost_by_card[card_id] > 0
            ),
            default=0,
        ),
    )

    provisional = DeckVariantProfile(
        deck_fingerprint=deck_fingerprint,
        family_id=family_id,
        archetype_id=archetype_id,
        secondary_affinities=tuple(sorted(secondary_affinities)),
        package_ids=tuple(sorted(package_ids)),
        primary_attacker_ids=primary_attackers,
        backup_attacker_ids=backup_attackers,
        strategic_core_attacker_ids=tuple(strategic_core_attackers),
        committed_evolution_line_ids=committed_evolution_line_ids,
        core_card_ids=core_card_ids,
        energy_card_ids=tuple(sorted(energy_card_ids)),
        evolution_card_ids=tuple(sorted(evolution_card_ids)),
        basic_pokemon_ids=tuple(sorted(basic_pokemon_ids)),
        role_capabilities=role_groups,
        energy_types=frozenset(energy_types),
        primary_energy_types=frozenset(primary_energy_types),
        prize_values=prize_signature,
        maximum_stage=maximum_stage,
        primary_stage=primary_stage,
        damage_band=min(4, maximum_damage // 60),
        setup_turn_floor=setup_turn_floor,
        capability_strengths=capability_strengths,
        fingerprint="pending",
    )
    return replace(
        provisional,
        fingerprint=_fingerprint(_profile_payload(provisional)),
    )


def build_catalog_profile_index(
    decks: Mapping[str, Sequence[int]],
    definitions: Mapping[int, CardDefinition],
) -> CatalogProfileIndex:
    """Build one deterministic hierarchy over unique deck fingerprints."""

    canonical = {
        fingerprint: tuple(deck)
        for fingerprint, deck in sorted(decks.items())
    }
    document_frequency: Counter[int] = Counter()
    for deck in canonical.values():
        document_frequency.update(set(deck))
    profiles = {
        fingerprint: build_deck_variant_profile(
            deck,
            definitions,
            deck_fingerprint=fingerprint,
        )
        for fingerprint, deck in canonical.items()
    }
    families: dict[str, list[str]] = defaultdict(list)
    archetypes: dict[str, list[str]] = defaultdict(list)
    for fingerprint, profile in profiles.items():
        families[profile.family_id].append(fingerprint)
        archetypes[profile.archetype_id].append(fingerprint)
    payload = {
        "version": CATALOG_PROFILE_VERSION,
        "profiles": [
            [fingerprint, profile.fingerprint]
            for fingerprint, profile in sorted(profiles.items())
        ],
        "document_frequency": sorted(document_frequency.items()),
    }
    return CatalogProfileIndex(
        profiles_by_deck_fingerprint=profiles,
        family_members={key: tuple(values) for key, values in families.items()},
        archetype_members={
            key: tuple(values) for key, values in archetypes.items()
        },
        card_document_frequency=document_frequency,
        deck_count=len(profiles),
        fingerprint=_fingerprint(payload),
    )


__all__ = [
    "CATALOG_PROFILE_VERSION",
    "DECK_CAPABILITY_LABELS",
    "DECK_VARIANT_PROFILE_VERSION",
    "CatalogProfileIndex",
    "DeckVariantProfile",
    "build_catalog_profile_index",
    "build_deck_variant_profile",
    "catalog_capability_roles",
    "capability_profile_distance",
    "capability_profile_key",
]
