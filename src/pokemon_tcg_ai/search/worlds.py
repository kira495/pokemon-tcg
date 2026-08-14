"""Evidence-consistent determinized-world sampling."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from math import isfinite
from random import Random

from ..decks import validate_deck
from ..effects.ir import InvokeReferencedEffectNode, walk_nodes
from ..heuristics.contracts import DeckProfile, MechanicRole
from ..heuristics.deck_profile import DeckProfileBuildError, build_deck_profile
from ..models import CardDefinition, PlayerIndex
from ..observation import ParsedObservation
from .belief import HiddenWorld, condition_known_cards_in_zone
from .deck_profiles import (
    DeckVariantProfile,
    catalog_capability_roles,
    capability_profile_distance,
    capability_profile_key,
)
from .posterior import BeliefState, DeckHypothesis


WORLD_SAMPLER_VERSION = "determinized-worlds.v12"
CAPABILITY_STRATIFIER_VERSION = "contextual-deck-capabilities.v5"

_HIGH_IMPACT_RESPONSE_CAPABILITIES = frozenset(
    {
        "spread",
        "control",
        "prevention",
        "alternate_prize",
        "energy_acceleration",
    }
)


class WorldSelectionKind(str, Enum):
    """Why a posterior representative was admitted to the world budget."""

    MAJOR_ARCHETYPE = "major_archetype"
    OPEN_WORLD_WITNESS = "open_world_witness"
    CAPABILITY_STRESS_TAIL = "capability_stress_tail"
    CAPABILITY_DIVERSE_FILL = "capability_diverse_fill"
    HIDDEN_STATE_VARIANT = "hidden_state_variant"


@dataclass(frozen=True, kw_only=True)
class WorldSelectionContext:
    """Small decision-specific input to representative-world selection.

    The flags are evidence about which opponent capabilities or hidden zones
    can change the current ordering.  They do not claim a particular reply is
    legal and deliberately avoid embedding the full heuristic baseline.
    """

    baseline_candidate_id: str
    relevant_capabilities: frozenset[str] = frozenset()
    hidden_zone_dependencies: frozenset[str] = frozenset()
    irreversible: bool = False
    prize_relevant: bool = False
    opponent_dependent: bool = False

    def __post_init__(self) -> None:
        if not self.baseline_candidate_id:
            raise ValueError("world-selection context needs a baseline ID")
        object.__setattr__(
            self,
            "relevant_capabilities",
            frozenset(self.relevant_capabilities),
        )
        object.__setattr__(
            self,
            "hidden_zone_dependencies",
            frozenset(self.hidden_zone_dependencies),
        )


def _selection_context_fingerprint(
    context: WorldSelectionContext | None,
) -> str:
    """Return a stable identity for every input that can affect scheduling."""

    payload = (
        {"context": None}
        if context is None
        else {
            "baseline_candidate_id": context.baseline_candidate_id,
            "relevant_capabilities": sorted(context.relevant_capabilities),
            "hidden_zone_dependencies": sorted(
                context.hidden_zone_dependencies
            ),
            "irreversible": context.irreversible,
            "prize_relevant": context.prize_relevant,
            "opponent_dependent": context.opponent_dependent,
        }
    )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()[:20]

_CAPABILITY_ROLE_GROUPS = (
    (
        "spread",
        frozenset(
            {
                MechanicRole.SPREAD_DAMAGE,
                MechanicRole.DAMAGE_COUNTER_PLACEMENT,
            }
        ),
    ),
    ("energy_acceleration", frozenset({MechanicRole.ENERGY_ACCELERATION})),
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
    ("prevention", frozenset({MechanicRole.DAMAGE_PREVENTION})),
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
        "alternate_prize",
        frozenset(
            {
                MechanicRole.DIRECT_KNOCKOUT,
                MechanicRole.PRIZE_MODIFICATION,
                MechanicRole.ALTERNATE_WIN,
            }
        ),
    ),
)


@dataclass(frozen=True, kw_only=True)
class DeterminizedWorld:
    world_id: str
    sample_weight: float
    represented_mass: float
    validation_mass: float
    atomic_hypothesis_mass: float
    controlled_player: PlayerIndex
    own_deck_order: tuple[int, ...] | None
    own_prize_assignment: tuple[int, ...]
    opponent_deck_profile: DeckProfile | None
    opponent_deck_fingerprint: str
    opponent_deck_order: tuple[int, ...]
    opponent_prize_assignment: tuple[int, ...]
    opponent_hand: tuple[int, ...]
    opponent_hidden_active: tuple[int, ...]
    evidence_fingerprint: str
    sampler_version: str
    evaluation_schedule_group: str
    capability_stratum: str | None = None
    archetype_id: str | None = None
    stratum_id: str | None = None
    stratum_members: tuple[str, ...] = ()
    selection_kind: WorldSelectionKind = (
        WorldSelectionKind.CAPABILITY_DIVERSE_FILL
    )
    selection_reason: str = "capability_diverse_fill"
    open_world_witness: bool = False
    stress_tail: bool = False
    representation_is_certified: bool = False
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if any(
            not isfinite(value)
            or value < 0
            or value > 1.0 + 1e-9
            for value in (
                self.sample_weight,
                self.represented_mass,
                self.validation_mass,
                self.atomic_hypothesis_mass,
            )
        ):
            raise ValueError(
                "world masses must be finite and lie in [0, 1]"
            )
        if self.validation_mass > self.represented_mass + 1e-9:
            raise ValueError(
                "validated world mass cannot exceed represented mass"
            )
        if self.representation_is_certified and (
            abs(self.validation_mass - self.represented_mass) > 1e-9
        ):
            raise ValueError(
                "a certified representative must validate its represented mass"
            )

    @property
    def posterior_weight(self) -> float:
        """Compatibility alias for the quadrature weight, never coverage."""

        return self.sample_weight

    @property
    def redacted_summary(self) -> Mapping[str, object]:
        return {
            "world_id": self.world_id,
            "sample_weight": self.sample_weight,
            "represented_mass": self.represented_mass,
            "validation_mass": self.validation_mass,
            "atomic_hypothesis_mass": self.atomic_hypothesis_mass,
            "opponent_deck_fingerprint": self.opponent_deck_fingerprint,
            "zone_lengths": {
                "own_deck": (
                    None
                    if self.own_deck_order is None
                    else len(self.own_deck_order)
                ),
                "own_prize": len(self.own_prize_assignment),
                "opponent_deck": len(self.opponent_deck_order),
                "opponent_prize": len(self.opponent_prize_assignment),
                "opponent_hand": len(self.opponent_hand),
                "opponent_active": len(self.opponent_hidden_active),
            },
            "evidence_fingerprint": self.evidence_fingerprint,
            "sampler_version": self.sampler_version,
            "evaluation_schedule_group": self.evaluation_schedule_group,
            "capability_stratum": self.capability_stratum,
            "archetype_id": self.archetype_id,
            "stratum_id": self.stratum_id,
            "selection_kind": self.selection_kind.value,
            "selection_reason": self.selection_reason,
            "open_world_witness": self.open_world_witness,
            "stress_tail": self.stress_tail,
            "representation_is_certified": self.representation_is_certified,
            "diagnostics": self.diagnostics,
        }


@dataclass(frozen=True, kw_only=True)
class WorldBatch:
    worlds: tuple[DeterminizedWorld, ...]
    requested_worlds: int
    rejected_samples: int
    sample_weight: float
    represented_mass: float
    completed_mass: float
    evidence_fingerprint: str
    sampler_version: str
    fingerprint: str
    capability_posterior_masses: tuple[tuple[str, float], ...] = ()
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if any(
            not isfinite(value)
            or value < 0
            or value > 1.0 + 1e-9
            for value in (
                self.sample_weight,
                self.represented_mass,
                self.completed_mass,
            )
        ):
            raise ValueError(
                "world-batch masses must be finite and lie in [0, 1]"
            )
        if self.completed_mass > self.represented_mass + 1e-9:
            raise ValueError("completed mass cannot exceed represented mass")
        if any(
            not stratum
            or not isfinite(mass)
            or mass < 0
            for stratum, mass in self.capability_posterior_masses
        ):
            raise ValueError("capability masses must be named and non-negative")
        if sum(mass for _, mass in self.capability_posterior_masses) > 1.0 + 1e-9:
            raise ValueError("absolute capability masses cannot exceed one")

    @property
    def is_usable(self) -> bool:
        return bool(self.worlds) and not any(
            diagnostic.startswith("systemic:")
            for diagnostic in self.diagnostics
        )

    @property
    def capability_concentration(self) -> float:
        return max(
            (mass for _, mass in self.capability_posterior_masses),
            default=0.0,
        )

    @property
    def opponent_profile_validated_mass(self) -> float:
        return sum(
            world.validation_mass
            for world in self.worlds
            if world.opponent_deck_profile is not None
        )

    @property
    def opponent_profile_coverage(self) -> float:
        """Compatibility alias for profile-backed validation mass."""

        return self.opponent_profile_validated_mass

    @property
    def posterior_weight_covered(self) -> float:
        """Compatibility alias for completed represented mass.

        This value is not direct posterior validation and new callers should
        use the explicitly named mass fields.
        """

        return self.completed_mass

    @property
    def represented_capability_strata(self) -> frozenset[str]:
        return frozenset(
            world.capability_stratum
            for world in self.worlds
            if world.capability_stratum is not None
        )


def _derived_seed(*parts: object) -> int:
    digest = hashlib.sha256(
        json.dumps(parts, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _coarse_capability_payload(
    deck: Sequence[int],
    definitions: Mapping[int, CardDefinition],
) -> object:
    """Return the semantic inputs for one coarse strategic stratum.

    Card roles deliberately come from the catalog profile's stricter semantic
    filter.  In particular, ordinary Energy supply, attack-cost discounts, and
    opponent-owned movement cannot become an Energy-acceleration stratum.
    """

    counts = Counter(deck)
    missing = tuple(
        sorted(card_id for card_id in counts if card_id not in definitions)
    )
    if missing:
        return {"unprofiled_missing_ids": missing}

    roles: set[MechanicRole] = set()
    energy_types: set[str] = set()
    prize_values: set[int] = set()
    maximum_stage = 0
    maximum_damage = 0
    for card_id in counts:
        card = definitions[card_id]
        roles.update(catalog_capability_roles(card))
        if card.is_energy:
            energy_types.add(card.energy_type.value)
        if not card.can_be_pokemon_in_play:
            continue
        prize_values.add(card.prize_worth)
        maximum_stage = max(maximum_stage, card.stage_level or 0)
        maximum_damage = max(
            maximum_damage,
            max(
                (attack.base_damage for attack in card.attacks),
                default=0,
            ),
        )
    return {
        "role_groups": [
            label
            for label, grouped_roles in _CAPABILITY_ROLE_GROUPS
            if roles & grouped_roles
        ],
        "energy_types": sorted(energy_types),
        "prize_values": sorted(prize_values),
        "maximum_stage": maximum_stage,
        "damage_band": min(4, maximum_damage // 60),
    }


def _coarse_capability_key(
    deck: Sequence[int],
    definitions: Mapping[int, CardDefinition],
) -> str:
    """Return a coarse strategic stratum, never an archetype prediction.

    The key intentionally uses only broad DeckProfile inputs: selected mechanic
    families, supplied Energy types, evolution depth, printed damage band, and
    Prize structure.  It groups near-identical list variants while avoiding
    claims about exact lines or current capability feasibility.
    """

    payload = _coarse_capability_payload(deck, definitions)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()[:20]


@dataclass(frozen=True, kw_only=True)
class _WorldStratum:
    stratum_id: str
    members: tuple[DeckHypothesis, ...]
    representative: DeckHypothesis
    profile: DeckVariantProfile | None
    represented_mass: float
    validation_mass: float
    capability_key: str | None
    archetype_id: str | None


@dataclass(frozen=True, kw_only=True)
class _ScheduledStratum:
    stratum: _WorldStratum
    selection_kind: WorldSelectionKind
    selection_reason: str
    occurrence: int
    occurrence_count: int


def _profile_distance(
    left: DeckVariantProfile | None,
    right: DeckVariantProfile | None,
) -> float:
    if left is None or right is None:
        return 1.0
    return capability_profile_distance(left, right)


def _capability_strength_band(
    profile: DeckVariantProfile,
    capability: str,
) -> int:
    """Match the absent/incidental/committed bands used by the coarse key."""

    strength = profile.capability_strengths.get(capability, 0.0)
    if strength <= 0.0:
        return 0
    if strength < 0.75:
        return 1
    return 2


def _package_capability(package_id: str) -> str | None:
    """Recover the semantic capability named by a committed package ID."""

    parts = package_id.split(":")
    if len(parts) != 4 or parts[0] != "package":
        return None
    if parts[1] in {"pokemon", "trainer"}:
        return parts[2]
    if parts[1:3] == ["energy", "acceleration"]:
        return "energy_acceleration"
    return None


@lru_cache(maxsize=4096)
def _has_referenced_attack_engine(card: CardDefinition) -> bool:
    """Return whether one immutable definition invokes another attack effect.

    The cache is keyed by the full frozen ``CardDefinition``, not ``card_id``:
    tests and future catalogs may legitimately bind the same numeric identity
    to a different definition.
    """

    return any(
        isinstance(node, InvokeReferencedEffectNode)
        for attack in card.attacks
        for effect in attack.semantic_effects
        for node in walk_nodes(effect.body)
    )


def _response_profile_key(
    profile: DeckVariantProfile,
    context: WorldSelectionContext | None = None,
    *,
    definitions: Mapping[int, CardDefinition] | None = None,
) -> str:
    """Describe structural engines plus decision-relevant response details.

    The archetype is still a separate stratum component, but repeating the
    strategic core here makes the response contract explicit and keeps a
    hand-constructed profile from silently collapsing a different engine.
    Only committed evolution endpoints that are themselves strategic-core
    attackers are structural.  Generic draw, mobility, recovery, and other
    support evolutions therefore do not rebuild an almost exact-list key.

    Static high-impact capability *bands* are carried by
    ``capability_profile_key``.  Committed high-impact package identity is
    always structural response evidence; ordinary package identity and
    non-high-impact bands remain decision-contextual.

    Supplying ``definitions`` selects the richer keying mode that can inspect
    referenced Effect IR.  Callers must use one mode consistently within a
    grouping operation; omitting definitions intentionally yields a coarser
    key rather than pretending those attack links were disproven.
    """

    relevant_capabilities = tuple(
        sorted(
            context.relevant_capabilities
            if context is not None
            else frozenset()
        )
    )
    contextual_band_capabilities = tuple(
        sorted(
            frozenset(relevant_capabilities)
            - _HIGH_IMPACT_RESPONSE_CAPABILITIES
        )
    )
    strategic_core = tuple(sorted(set(profile.strategic_core_attacker_ids)))
    referenced_attack_engines: set[int] = set()
    if definitions is not None:
        for card_id in profile.committed_evolution_line_ids:
            card = definitions.get(card_id)
            if card is None:
                continue
            if _has_referenced_attack_engine(card):
                referenced_attack_engines.add(card_id)
    attacker_linked_evolution_engines = tuple(
        sorted(
            (
                set(profile.committed_evolution_line_ids)
                & set(strategic_core)
            )
            | referenced_attack_engines
        )
    )
    payload = {
        "strategic_core_attacker_ids": strategic_core,
        "attacker_linked_committed_evolution_ids": (
            attacker_linked_evolution_engines
        ),
        "contextual_bands": [
            [capability, _capability_strength_band(profile, capability)]
            for capability in contextual_band_capabilities
        ],
        "contextual_packages": sorted(
            package_id
            for package_id in profile.package_ids
            if (
                _package_capability(package_id)
                in _HIGH_IMPACT_RESPONSE_CAPABILITIES
                or _package_capability(package_id) in relevant_capabilities
            )
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()[:20]


def _build_world_strata(
    belief: BeliefState,
    definitions: Mapping[int, CardDefinition] | None,
    *,
    context: WorldSelectionContext | None = None,
) -> tuple[_WorldStratum, ...]:
    context_fingerprint = _selection_context_fingerprint(context)
    grouped: dict[tuple[str, ...], list[DeckHypothesis]] = {}
    resolved_keys: dict[
        str,
        tuple[str | None, str | None, str],
    ] = {}
    profile_keys: dict[
        int,
        tuple[DeckVariantProfile, tuple[str, str, str]],
    ] = {}
    coarse_keys: dict[str, str] = {}
    for hypothesis in belief.opponent_list_hypotheses:
        profile = belief.hypothesis_profiles.get(hypothesis.hypothesis_id)
        if profile is not None:
            cached_entry = profile_keys.get(id(profile))
            cached = (
                cached_entry[1]
                if cached_entry is not None and cached_entry[0] is profile
                else None
            )
            if cached is None:
                cached = (
                    capability_profile_key(profile),
                    profile.archetype_id,
                    _response_profile_key(
                        profile,
                        context,
                        definitions=definitions,
                    ),
                )
                profile_keys[id(profile)] = (profile, cached)
            capability_key, archetype_id, response_key = cached
        elif definitions is not None:
            capability_key = coarse_keys.get(hypothesis.deck_fingerprint)
            if capability_key is None:
                capability_key = _coarse_capability_key(
                    hypothesis.deck,
                    definitions,
                )
                coarse_keys[hypothesis.deck_fingerprint] = capability_key
            archetype_id = None
            # A missing catalog profile cannot justify strategic response
            # equivalence, but byte-for-byte equal 60-card lists already have
            # an authoritative identity.  Preserve that exact deduplication
            # while keeping every distinct unprofiled list separate.
            response_key = hypothesis.deck_fingerprint
        else:
            capability_key = None
            archetype_id = None
            response_key = hypothesis.deck_fingerprint
        resolved_keys[hypothesis.hypothesis_id] = (
            capability_key,
            archetype_id,
            response_key,
        )
        # A residual is a materialized open-world witness, not a member of a
        # certified exact-list cluster even when its static signature matches.
        key = (
            "open",
            context_fingerprint,
            hypothesis.hypothesis_id,
        ) if hypothesis.is_open_world_residual else (
            "exact",
            context_fingerprint,
            archetype_id or "unclassified",
            capability_key or hypothesis.hypothesis_id,
            response_key,
        )
        grouped.setdefault(key, []).append(hypothesis)

    strata: list[_WorldStratum] = []
    for key, raw_members in sorted(grouped.items()):
        members = tuple(sorted(raw_members, key=lambda item: item.hypothesis_id))
        representative = max(
            members,
            key=lambda item: (
                belief.posterior_weights.get(item.hypothesis_id, 0.0),
                item.hypothesis_id,
            ),
        )
        profile = belief.hypothesis_profiles.get(
            representative.hypothesis_id
        )
        represented_mass = sum(
            belief.posterior_weights.get(item.hypothesis_id, 0.0)
            for item in members
        )
        # Only identical exact list atoms are directly validated by one
        # materialization.  Sharing an archetype/capability signature is an
        # explicit approximation, never an equivalence proof.
        validation_mass = sum(
            belief.posterior_weights.get(item.hypothesis_id, 0.0)
            for item in members
            if not item.is_open_world_residual
            and item.deck_fingerprint == representative.deck_fingerprint
        )
        capability_key, archetype_id, _response_key = resolved_keys[
            representative.hypothesis_id
        ]
        stratum_payload = {
            "members": [item.hypothesis_id for item in members],
            "capability": capability_key,
            "archetype": archetype_id,
            "open": representative.is_open_world_residual,
            "context": context_fingerprint,
        }
        stratum_id = hashlib.sha256(
            json.dumps(
                stratum_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:24]
        strata.append(
            _WorldStratum(
                stratum_id=stratum_id,
                members=members,
                representative=representative,
                profile=profile,
                represented_mass=represented_mass,
                validation_mass=validation_mass,
                capability_key=capability_key,
                archetype_id=archetype_id,
            )
        )
    return tuple(strata)


def _select_world_strata(
    strata: tuple[_WorldStratum, ...],
    *,
    world_count: int,
    context: WorldSelectionContext | None,
    major_archetype_threshold: float,
    open_world_threshold: float,
) -> tuple[tuple[_ScheduledStratum, ...], tuple[str, ...]]:
    if world_count <= 0 or not strata:
        return (), ()
    selected: list[tuple[_WorldStratum, WorldSelectionKind, str]] = []
    selected_ids: set[str] = set()

    def admit(
        stratum: _WorldStratum,
        kind: WorldSelectionKind,
        reason: str,
    ) -> None:
        if len(selected) >= world_count or stratum.stratum_id in selected_ids:
            return
        selected.append((stratum, kind, reason))
        selected_ids.add(stratum.stratum_id)

    exact = tuple(
        item
        for item in strata
        if not item.representative.is_open_world_residual
    )
    opened = tuple(
        item
        for item in strata
        if item.representative.is_open_world_residual
    )
    archetype_masses: Counter[str] = Counter()
    for item in exact:
        if item.archetype_id is not None:
            archetype_masses[item.archetype_id] += item.represented_mass
    for archetype_id, mass in sorted(
        archetype_masses.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        if mass < major_archetype_threshold:
            continue
        representative = max(
            (item for item in exact if item.archetype_id == archetype_id),
            key=lambda item: (item.represented_mass, item.stratum_id),
        )
        admit(
            representative,
            WorldSelectionKind.MAJOR_ARCHETYPE,
            f"major_archetype_mass={mass:.12g}",
        )

    open_mass = sum(item.represented_mass for item in opened)
    if opened and open_mass >= open_world_threshold:
        admit(
            max(opened, key=lambda item: (item.represented_mass, item.stratum_id)),
            WorldSelectionKind.OPEN_WORLD_WITNESS,
            f"open_world_mass={open_mass:.12g}",
        )

    stress_relevant = (
        context is not None
        and context.opponent_dependent
        and (context.irreversible or context.prize_relevant)
    )
    if stress_relevant and len(selected) < world_count:
        unselected = tuple(
            item for item in exact if item.stratum_id not in selected_ids
        )
        if unselected:
            anchors = tuple(item[0] for item in selected)

            def stress_key(item: _WorldStratum) -> tuple[float, float, float, str]:
                relevant_strength = (
                    sum(
                        item.profile.capability_strengths.get(capability, 0.0)
                        for capability in context.relevant_capabilities
                    )
                    if item.profile is not None
                    else 0.0
                )
                separation = min(
                    (
                        _profile_distance(item.profile, anchor.profile)
                        for anchor in anchors
                    ),
                    default=1.0,
                )
                return (
                    relevant_strength,
                    separation,
                    item.represented_mass,
                    item.stratum_id,
                )

            stress = max(unselected, key=stress_key)
            admit(
                stress,
                WorldSelectionKind.CAPABILITY_STRESS_TAIL,
                "decision_relevant_capability_stress_tail",
            )

    while len(selected) < world_count:
        unselected = tuple(
            item for item in strata if item.stratum_id not in selected_ids
        )
        if not unselected:
            break
        anchors = tuple(item[0] for item in selected)

        def medoid_key(item: _WorldStratum) -> tuple[float, float, str]:
            separation = min(
                (
                    _profile_distance(item.profile, anchor.profile)
                    for anchor in anchors
                ),
                default=1.0,
            )
            return (
                separation * item.represented_mass,
                item.represented_mass,
                item.stratum_id,
            )

        admit(
            max(unselected, key=medoid_key),
            WorldSelectionKind.CAPABILITY_DIVERSE_FILL,
            "weighted_farthest_first_capability_fill",
        )

    # Standalone callers without a decision context preserve hidden-allocation
    # sampling.  Runtime callers repeat only when the current decision can
    # actually observe or depend on a hidden zone.
    repeat_hidden = context is None or bool(context.hidden_zone_dependencies)
    scheduled = list(selected)
    if repeat_hidden and selected:
        repeat_index = 0
        while len(scheduled) < world_count:
            item, _, _ = selected[repeat_index % len(selected)]
            scheduled.append(
                (
                    item,
                    WorldSelectionKind.HIDDEN_STATE_VARIANT,
                    "decision_relevant_hidden_state_variant",
                )
            )
            repeat_index += 1

    counts = Counter(item.stratum_id for item, _, _ in scheduled)
    occurrences: Counter[str] = Counter()
    result: list[_ScheduledStratum] = []
    for item, kind, reason in scheduled:
        occurrence = occurrences[item.stratum_id]
        occurrences[item.stratum_id] += 1
        result.append(
            _ScheduledStratum(
                stratum=item,
                selection_kind=kind,
                selection_reason=reason,
                occurrence=occurrence,
                occurrence_count=counts[item.stratum_id],
            )
        )
    diagnostics = (
        f"archetypes_available={len(archetype_masses)}",
        "major_archetypes_selected="
        + str(
            sum(
                kind == WorldSelectionKind.MAJOR_ARCHETYPE
                for _, kind, _ in selected
            )
        ),
        f"materialized_open_world_mass={open_mass:.12g}",
        "open_world_reserved="
        + str(
            any(
                kind == WorldSelectionKind.OPEN_WORLD_WITNESS
                for _, kind, _ in selected
            )
        ).lower(),
        "stress_tail_reserved="
        + str(
            any(
                kind == WorldSelectionKind.CAPABILITY_STRESS_TAIL
                for _, kind, _ in selected
            )
        ).lower(),
    )
    return tuple(result), diagnostics


def _zone(
    world: HiddenWorld,
    name: str,
) -> tuple[int, ...]:
    return tuple(world.cards_by_zone.get(name, ()))


def _shape_requirements(
    parsed: ParsedObservation,
    controlled_player: PlayerIndex,
) -> Mapping[str, int | None]:
    snapshot = parsed.snapshot
    if snapshot is None:
        return {}
    own = snapshot.player(controlled_player)
    opponent = snapshot.player(PlayerIndex(1 - controlled_player))
    prompt = parsed.actionable_prompt
    return {
        "own_deck": (
            None
            if prompt is not None and prompt.deck is not None
            else own.deck_count
        ),
        "own_prize": len(own.prize),
        "opponent_deck": opponent.deck_count,
        "opponent_prize": len(opponent.prize),
        "opponent_hand": opponent.hand_count,
        "opponent_active": (
            1
            if len(opponent.active_slots) == 1
            and opponent.active_slots[0] is None
            else 0
        ),
    }


def _validate_shape(
    *,
    requirements: Mapping[str, int | None],
    own_deck: tuple[int, ...] | None,
    own_prize: tuple[int, ...],
    opponent_deck: tuple[int, ...],
    opponent_prize: tuple[int, ...],
    opponent_hand: tuple[int, ...],
    opponent_active: tuple[int, ...],
) -> tuple[str, ...]:
    values = {
        "own_deck": own_deck,
        "own_prize": own_prize,
        "opponent_deck": opponent_deck,
        "opponent_prize": opponent_prize,
        "opponent_hand": opponent_hand,
        "opponent_active": opponent_active,
    }
    diagnostics: list[str] = []
    for name, expected in requirements.items():
        value = values[name]
        if expected is None:
            if value is not None:
                diagnostics.append(
                    f"{name}_must_be_not_applicable"
                )
            continue
        if value is None or len(value) != expected:
            diagnostics.append(
                f"{name}_length:{None if value is None else len(value)}:"
                f"expected:{expected}"
            )
    return tuple(diagnostics)


def _profile_builder(
    definitions: Mapping[int, CardDefinition] | None,
    cache: MutableMapping[
        str,
        tuple[DeckProfile | None, tuple[str, ...]],
    ]
    | None = None,
) -> Callable[
    [Sequence[int]],
    tuple[DeckProfile | None, tuple[str, ...]],
]:
    if definitions is None:
        return lambda _: (None, ())

    profiles = cache if cache is not None else {}
    # The runtime CardDefinitionIndex exposes an immutable mapping, for which
    # object identity gives an O(1) process-local namespace.  The public helper
    # also accepts a mutable Mapping, so fingerprint its frozen definitions to
    # invalidate a shared cache after an in-place catalog replacement.
    definition_namespace = (
        f"mutable:{len(definitions)}:"
        + str(
            hash(
                tuple(
                    (card_id, definitions[card_id])
                    for card_id in sorted(definitions)
                )
            )
        )
        if isinstance(definitions, MutableMapping)
        else f"immutable:{id(definitions)}"
    )

    def build(
        deck: Sequence[int],
    ) -> tuple[DeckProfile | None, tuple[str, ...]]:
        deck_fingerprint = hashlib.sha256(
            json.dumps(
                sorted(Counter(deck).items()),
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        fingerprint = f"{definition_namespace}:{deck_fingerprint}"
        if fingerprint not in profiles:
            try:
                profiles[fingerprint] = (
                    build_deck_profile(deck, definitions),
                    (),
                )
            except DeckProfileBuildError as exc:
                profiles[fingerprint] = (None, exc.errors)
        return profiles[fingerprint]

    return build


def _exposed_deck_ids(parsed: ParsedObservation) -> tuple[int, ...] | None:
    prompt = parsed.actionable_prompt
    if prompt is None or prompt.deck is None:
        return ()
    card_ids: list[int] = []
    for item in prompt.deck:
        if not isinstance(item, Mapping):
            return None
        card_id = item.get("id")
        if (
            isinstance(card_id, bool)
            or not isinstance(card_id, int)
        ):
            return None
        card_ids.append(card_id)
    return tuple(card_ids)


def _definition_diagnostics(
    *,
    definitions: Mapping[int, CardDefinition] | None,
    arrays: Mapping[str, Sequence[int]],
    valid_hidden_active_ids: frozenset[int] | None,
) -> tuple[str, ...]:
    if definitions is None:
        return ()
    valid_ids = definitions.keys()
    diagnostics: list[str] = []
    for name, values in arrays.items():
        for card_id in values:
            if card_id not in valid_ids:
                diagnostics.append(f"{name}_unknown_card_id:{card_id}")
    for card_id in arrays.get("opponent_active", ()):
        if (
            valid_hidden_active_ids is not None
            and card_id not in valid_hidden_active_ids
        ):
            diagnostics.append(
                f"opponent_active_ineligible_card_id:{card_id}"
            )
    return tuple(diagnostics)


def sample_determinized_worlds(
    parsed: ParsedObservation,
    *,
    belief: BeliefState,
    controlled_player: PlayerIndex,
    world_count: int,
    seed: int,
    definitions: Mapping[int, CardDefinition] | None = None,
    opponent_profile_cache: MutableMapping[
        str,
        tuple[DeckProfile | None, tuple[str, ...]],
    ]
    | None = None,
    selection_context: WorldSelectionContext | None = None,
    major_archetype_threshold: float = 0.15,
    open_world_threshold: float = 0.05,
) -> WorldBatch:
    """Materialize a bounded decision-oriented posterior representation.

    Sample/quadrature weight, represented cluster mass, and directly
    validatable exact-list mass remain separate.  Static capability neighbors
    may be represented by one medoid, but they are never silently promoted to
    validated decision-equivalent mass.
    """

    if world_count < 0:
        raise ValueError("world_count must be non-negative")
    for name, value in (
        ("major_archetype_threshold", major_archetype_threshold),
        ("open_world_threshold", open_world_threshold),
    ):
        if not isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be finite and lie in [0, 1]")
    context_fingerprint = _selection_context_fingerprint(selection_context)
    if parsed.snapshot is None:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:snapshot_missing",),
            context_fingerprint=context_fingerprint,
        )
    own_constraint = belief.own_hidden_zone_constraints
    if not belief.is_supported:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:belief_unsupported",),
            context_fingerprint=context_fingerprint,
        )
    if own_constraint is None or not own_constraint.is_consistent:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:own_hidden_constraints_inconsistent",),
            context_fingerprint=context_fingerprint,
        )
    if not belief.opponent_list_hypotheses:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:no_supported_opponent_hypothesis",),
            context_fingerprint=context_fingerprint,
        )
    decision_player = parsed.snapshot.decision_player_index
    if (
        decision_player not in (0, 1)
        or int(decision_player) != int(controlled_player)
    ):
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:controlled_player_orientation_mismatch",),
            context_fingerprint=context_fingerprint,
        )

    exposed_deck_ids = _exposed_deck_ids(parsed)
    if exposed_deck_ids is None:
        return _empty_batch(
            belief,
            world_count,
            diagnostics=("systemic:malformed_exposed_deck",),
            context_fingerprint=context_fingerprint,
        )
    if exposed_deck_ids:
        own_constraint = condition_known_cards_in_zone(
            own_constraint,
            zone="deck",
            card_ids=exposed_deck_ids,
            # An identity already fixed in the deck by public knowledge is by
            # definition among the physically exposed copies of that
            # definition, so existing fixed copies satisfy the exposed lower
            # bound first.  Treating the exposed list as strictly additional
            # copies would exceed the printed count and reject the entire
            # batch exactly on deck-exposing (tutor) prompts.  Merging is the
            # conservative bound: it never claims more copies than either
            # evidence source proves.
            additional_copies=False,
        )
        if not own_constraint.is_consistent:
            return _empty_batch(
                belief,
                world_count,
                diagnostics=tuple(
                    f"systemic:exposed_deck:{item.code}"
                    for item in own_constraint.diagnostics
                ),
                context_fingerprint=context_fingerprint,
            )

    hidden_active_count = _shape_requirements(
        parsed,
        controlled_player,
    ).get("opponent_active", 0)
    valid_hidden_active_ids: frozenset[int] | None = None
    if hidden_active_count:
        if definitions is None:
            return _empty_batch(
                belief,
                world_count,
                diagnostics=(
                    "systemic:hidden_active_requires_definitions",
                ),
                context_fingerprint=context_fingerprint,
            )
        valid_hidden_active_ids = frozenset(
            card_id
            for card_id, definition in definitions.items()
            if definition.can_be_pokemon_in_play
        )
        if not valid_hidden_active_ids:
            return _empty_batch(
                belief,
                world_count,
                diagnostics=("systemic:no_hidden_active_definitions",),
                context_fingerprint=context_fingerprint,
            )

    strata = _build_world_strata(
        belief,
        definitions,
        context=selection_context,
    )
    scheduled, selection_diagnostics = _select_world_strata(
        strata,
        world_count=world_count,
        context=selection_context,
        major_archetype_threshold=major_archetype_threshold,
        open_world_threshold=open_world_threshold,
    )
    unique_selected = {
        item.stratum.stratum_id: item.stratum for item in scheduled
    }
    represented_mass = sum(
        item.represented_mass for item in unique_selected.values()
    )
    capability_masses: Counter[str] = Counter()
    for stratum in strata:
        if stratum.capability_key is None:
            continue
        exact_mass = sum(
            belief.posterior_weights.get(hypothesis.hypothesis_id, 0.0)
            for hypothesis in stratum.members
            if not hypothesis.is_open_world_residual
        )
        if exact_mass > 0.0:
            capability_masses[stratum.capability_key] += exact_mass
    requirements = _shape_requirements(parsed, controlled_player)
    build_profile = _profile_builder(definitions, opponent_profile_cache)
    group = hashlib.sha256(
        (
            f"{belief.evidence_fingerprint}:{seed}:{world_count}:"
            f"{WORLD_SAMPLER_VERSION}:{context_fingerprint}"
        ).encode("utf-8")
    ).hexdigest()[:20]

    worlds: list[DeterminizedWorld] = []
    rejected = 0
    available_capability_keys = set(capability_masses)
    selected_capability_count = len(
        {
            item.capability_key
            for item in unique_selected.values()
            if item.capability_key is not None
            and not item.representative.is_open_world_residual
        }
    )
    diagnostics: list[str] = [
        f"capability_stratifier={CAPABILITY_STRATIFIER_VERSION}",
        f"capability_strata_available={len(available_capability_keys)}",
        f"capability_strata_selected={selected_capability_count}",
        f"represented_mass={represented_mass:.12g}",
        f"selection_context={context_fingerprint}",
        "unresolved_open_world_mass="
        f"{belief.unresolved_open_world_probability:.12g}",
        *selection_diagnostics,
    ]
    completed_capability_keys: set[str] = set()
    for schedule_index, scheduled_item in enumerate(scheduled):
        stratum = scheduled_item.stratum
        hypothesis = stratum.representative
        occurrence = scheduled_item.occurrence
        if definitions is not None:
            deck_errors = validate_deck(hypothesis.deck, definitions)
            if deck_errors:
                rejected += 1
                prefix = (
                    "open_world_residual_deck_invalid"
                    if hypothesis.is_open_world_residual
                    else "hypothesis_deck_invalid"
                )
                if occurrence == 0:
                    diagnostics.extend(
                        f"{prefix}:{hypothesis.hypothesis_id}:{error}"
                        for error in deck_errors
                    )
                continue
        opponent_constraint = belief.opponent_hidden_zone_constraints.get(
            hypothesis.hypothesis_id
        )
        if opponent_constraint is None or not opponent_constraint.is_consistent:
            rejected += 1
            diagnostics.append(
                f"opponent_constraint_missing:{hypothesis.hypothesis_id}"
            )
            continue
        sample_seed = _derived_seed(
            WORLD_SAMPLER_VERSION,
            seed,
            belief.evidence_fingerprint,
            hypothesis.hypothesis_id,
            occurrence,
        )
        own_world = own_constraint.sample(rng=Random(sample_seed))
        opponent_world = opponent_constraint.sample(
            rng=Random(sample_seed ^ 0x9E3779B97F4A7C15),
            allowed_card_ids_by_zone=(
                {"active": valid_hidden_active_ids}
                if hidden_active_count
                and valid_hidden_active_ids is not None
                else None
            ),
        )
        if own_world is None or opponent_world is None:
            rejected += 1
            diagnostics.append(
                f"allocation_failed:{hypothesis.hypothesis_id}"
            )
            continue

        own_deck = (
            None
            if requirements.get("own_deck") is None
            else _zone(own_world, "deck")
        )
        own_prize = _zone(own_world, "prize")
        opponent_deck = _zone(opponent_world, "deck")
        opponent_prize = _zone(opponent_world, "prize")
        opponent_hand = _zone(opponent_world, "hand")
        opponent_active = _zone(opponent_world, "active")
        shape_diagnostics = _validate_shape(
            requirements=requirements,
            own_deck=own_deck,
            own_prize=own_prize,
            opponent_deck=opponent_deck,
            opponent_prize=opponent_prize,
            opponent_hand=opponent_hand,
            opponent_active=opponent_active,
        )
        definition_diagnostics = _definition_diagnostics(
            definitions=definitions,
            arrays={
                "own_deck": own_deck or (),
                "own_prize": own_prize,
                "opponent_deck": opponent_deck,
                "opponent_prize": opponent_prize,
                "opponent_hand": opponent_hand,
                "opponent_active": opponent_active,
            },
            valid_hidden_active_ids=valid_hidden_active_ids,
        )
        shape_diagnostics = (
            *shape_diagnostics,
            *definition_diagnostics,
        )
        if shape_diagnostics:
            rejected += 1
            diagnostics.extend(
                f"shape:{hypothesis.hypothesis_id}:{item}"
                for item in shape_diagnostics
            )
            continue

        opponent_profile, profile_errors = build_profile(hypothesis.deck)
        profile_diagnostics = tuple(
            (
                "open_world_residual_profile_unavailable:"
                if hypothesis.is_open_world_residual
                else "opponent_profile_unavailable:"
            )
            + error
            for error in profile_errors
        )
        if profile_diagnostics and occurrence == 0:
            diagnostics.extend(
                f"{hypothesis.hypothesis_id}:{item}"
                for item in profile_diagnostics
            )

        world_payload = {
            "sampler": WORLD_SAMPLER_VERSION,
            "evidence": belief.evidence_fingerprint,
            "hypothesis": hypothesis.deck_fingerprint,
            "own_deck": own_deck,
            "own_prize": own_prize,
            "opponent_deck": opponent_deck,
            "opponent_prize": opponent_prize,
            "opponent_hand": opponent_hand,
            "opponent_active": opponent_active,
            "occurrence": occurrence,
        }
        world_id = hashlib.sha256(
            json.dumps(
                world_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        sample_weight = (
            stratum.represented_mass
            / represented_mass
            / scheduled_item.occurrence_count
            if represented_mass > 0
            else 0.0
        )
        represented_share = (
            stratum.represented_mass / scheduled_item.occurrence_count
        )
        validation_share = (
            stratum.validation_mass / scheduled_item.occurrence_count
        )
        capability_key = (
            stratum.capability_key
            if not hypothesis.is_open_world_residual
            else None
        )
        if capability_key is not None:
            completed_capability_keys.add(capability_key)
        worlds.append(
            DeterminizedWorld(
                world_id=world_id,
                sample_weight=sample_weight,
                represented_mass=represented_share,
                validation_mass=validation_share,
                atomic_hypothesis_mass=belief.posterior_weights[
                    hypothesis.hypothesis_id
                ],
                controlled_player=controlled_player,
                own_deck_order=own_deck,
                own_prize_assignment=own_prize,
                opponent_deck_profile=opponent_profile,
                opponent_deck_fingerprint=hypothesis.deck_fingerprint,
                opponent_deck_order=opponent_deck,
                opponent_prize_assignment=opponent_prize,
                opponent_hand=opponent_hand,
                opponent_hidden_active=opponent_active,
                evidence_fingerprint=belief.evidence_fingerprint,
                sampler_version=WORLD_SAMPLER_VERSION,
                evaluation_schedule_group=group,
                capability_stratum=(
                    capability_key if capability_key else None
                ),
                archetype_id=stratum.archetype_id,
                stratum_id=stratum.stratum_id,
                stratum_members=tuple(
                    item.hypothesis_id for item in stratum.members
                ),
                selection_kind=scheduled_item.selection_kind,
                selection_reason=scheduled_item.selection_reason,
                open_world_witness=hypothesis.is_open_world_residual,
                stress_tail=(
                    scheduled_item.selection_kind
                    == WorldSelectionKind.CAPABILITY_STRESS_TAIL
                ),
                representation_is_certified=(
                    abs(stratum.validation_mass - stratum.represented_mass)
                    <= 1e-9
                ),
                diagnostics=(
                    f"schedule_index={schedule_index}",
                    f"hypothesis={hypothesis.hypothesis_id}",
                    "atomic_hypothesis_mass="
                    f"{belief.posterior_weights[hypothesis.hypothesis_id]}",
                    f"sample_weight={sample_weight}",
                    f"represented_mass={represented_share}",
                    f"validation_mass={validation_share}",
                    f"stratum_id={stratum.stratum_id}",
                    f"selection_kind={scheduled_item.selection_kind.value}",
                    f"selection_reason={scheduled_item.selection_reason}",
                    "capability_stratum="
                    f"{capability_key or 'open_world_unclassified'}",
                    *profile_diagnostics,
                ),
            )
        )

    diagnostics.append(
        "capability_strata_completed="
        f"{len(completed_capability_keys - {''})}"
    )
    completed_mass = sum(world.represented_mass for world in worlds)
    materialized_sample_weight = sum(world.sample_weight for world in worlds)
    payload = {
        "version": WORLD_SAMPLER_VERSION,
        "evidence": belief.evidence_fingerprint,
        "context": context_fingerprint,
        "worlds": [
            [
                world.world_id,
                world.sample_weight,
                world.represented_mass,
                world.validation_mass,
            ]
            for world in worlds
        ],
        "requested": world_count,
        "rejected": rejected,
        "diagnostics": diagnostics,
        "capability_masses": sorted(capability_masses.items()),
        "represented_mass": represented_mass,
        "completed_mass": completed_mass,
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return WorldBatch(
        worlds=tuple(worlds),
        requested_worlds=world_count,
        rejected_samples=rejected,
        sample_weight=materialized_sample_weight,
        represented_mass=represented_mass,
        completed_mass=completed_mass,
        evidence_fingerprint=belief.evidence_fingerprint,
        sampler_version=WORLD_SAMPLER_VERSION,
        fingerprint=fingerprint,
        capability_posterior_masses=tuple(sorted(capability_masses.items())),
        diagnostics=tuple(diagnostics),
    )


def _empty_batch(
    belief: BeliefState,
    requested: int,
    *,
    diagnostics: tuple[str, ...],
    context_fingerprint: str,
) -> WorldBatch:
    payload = {
        "version": WORLD_SAMPLER_VERSION,
        "evidence": belief.evidence_fingerprint,
        "context": context_fingerprint,
        "requested": requested,
        "diagnostics": diagnostics,
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return WorldBatch(
        worlds=(),
        requested_worlds=requested,
        rejected_samples=0,
        sample_weight=0.0,
        represented_mass=0.0,
        completed_mass=0.0,
        evidence_fingerprint=belief.evidence_fingerprint,
        sampler_version=WORLD_SAMPLER_VERSION,
        fingerprint=fingerprint,
        diagnostics=(*diagnostics, f"selection_context={context_fingerprint}"),
    )


__all__ = [
    "CAPABILITY_STRATIFIER_VERSION",
    "WORLD_SAMPLER_VERSION",
    "DeterminizedWorld",
    "WorldBatch",
    "WorldSelectionContext",
    "WorldSelectionKind",
    "sample_determinized_worlds",
]
