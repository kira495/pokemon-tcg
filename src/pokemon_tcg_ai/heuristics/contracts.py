"""Immutable contracts for the shared deck-conditioned heuristic layer.

Phase 1 intentionally defines only static mechanic and deck-profile contracts.
Runtime plans, candidates, scores, and search nodes belong to later phases.
The objects here never claim legality or execute Effect IR.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

from ..component_identity import ComponentReference
from ..effects.ir import TriggerKind
from ..models import (
    CardDefinition,
    EnergyKind,
    EnergyType,
    PrintedDamage,
    WireEnergyType,
)


if TYPE_CHECKING:
    from .transitions import SemanticActionTemplate


HEURISTIC_CONTRACTS_VERSION = "heuristic-contracts.v2"
DECK_PROFILE_SCHEMA_VERSION = "deck-profile.v3"

# Versions the doc's confidence-combination policy (conjunctions take the
# minimum, independently sufficient alternatives take the maximum, values
# are never multiplied as independent probabilities or renormalized).  Any
# change to that composition requires bumping this constant so recorded
# traces keep their meaning.
CONFIDENCE_POLICY_VERSION = "confidence-composition.v1"


class MechanicRole(str, Enum):
    ATTACK_DAMAGE = "attack_damage"
    SPREAD_DAMAGE = "spread_damage"
    DAMAGE_COUNTER_PLACEMENT = "damage_counter_placement"
    ATTACK_SCALING = "attack_scaling"
    DIRECT_KNOCKOUT = "direct_knockout"
    DRAW = "draw"
    TUTOR = "tutor"
    LOOK_OR_REORDER = "look_or_reorder"
    DISCARD_COST = "discard_cost"
    DISCARD_EFFECT = "discard_effect"
    ENERGY_ACCELERATION = "energy_acceleration"
    ENERGY_RECOVERY = "energy_recovery"
    POKEMON_RECOVERY = "pokemon_recovery"
    GENERAL_RECOVERY = "general_recovery"
    GUST = "gust"
    SWITCH_SELF = "switch_self"
    RETREAT_SUPPORT = "retreat_support"
    HEAL = "heal"
    STATUS = "status"
    STATUS_RECOVERY = "status_recovery"
    EVOLUTION_SUPPORT = "evolution_support"
    DEVOLUTION = "devolution"
    BENCH_DEVELOPMENT = "bench_development"
    HAND_DISRUPTION = "hand_disruption"
    DECK_DISRUPTION = "deck_disruption"
    TOOL_SUPPORT = "tool_support"
    STADIUM_SUPPORT = "stadium_support"
    DAMAGE_MODIFICATION = "damage_modification"
    DAMAGE_PREVENTION = "damage_prevention"
    ATTACK_LOCK = "attack_lock"
    ABILITY_LOCK = "ability_lock"
    MOVEMENT_LOCK = "movement_lock"
    RESOURCE_DENIAL = "resource_denial"
    PRIZE_MODIFICATION = "prize_modification"
    ALTERNATE_WIN = "alternate_win"
    UNKNOWN_EFFECT = "unknown_effect"


class RolePolarity(str, Enum):
    """Whose plan a semantic role normally advances.

    The same mechanic can be a capability or a drawback.  Polarity prevents a
    self-restriction from being treated as an opponent-facing lock.
    """

    BENEFICIAL = "beneficial"
    OPPONENT_PRESSURE = "opponent_pressure"
    SELF_COST = "self_cost"
    SYMMETRIC = "symmetric"
    UNKNOWN = "unknown"


class SemanticSupport(str, Enum):
    EXACT = "exact"
    PARTIAL = "partial"
    OPAQUE = "opaque"
    SCHEMA_ERROR = "schema_error"
    UNASSESSED = "unassessed"


class DiagnosticSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, kw_only=True)
class DeckProfileDiagnostic:
    code: str
    message: str
    severity: DiagnosticSeverity = DiagnosticSeverity.WARNING
    path: tuple[str | int, ...] = ()


@dataclass(frozen=True, kw_only=True)
class MechanicRoleEvidence:
    """One inspectable mechanic interpretation of a definition component."""

    role: MechanicRole
    source_component: ComponentReference
    effect_ids: tuple[str, ...]
    semantic_status: SemanticSupport
    confidence: float
    polarity: RolePolarity
    ontology_version: str
    parameters: tuple[tuple[str, str], ...] = ()
    unresolved_parameters: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise ValueError("role confidence must be a number in [0, 1]")
        if not self.ontology_version:
            raise ValueError("ontology_version must not be empty")
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(
            self,
            "effect_ids",
            tuple(sorted(set(self.effect_ids))),
        )
        object.__setattr__(
            self,
            "parameters",
            tuple(sorted(set(self.parameters))),
        )
        object.__setattr__(
            self,
            "unresolved_parameters",
            tuple(sorted(set(self.unresolved_parameters))),
        )

    @property
    def is_unknown(self) -> bool:
        return self.role == MechanicRole.UNKNOWN_EFFECT

    @property
    def is_positive_capability(self) -> bool:
        return self.polarity in {
            RolePolarity.BENEFICIAL,
            RolePolarity.OPPONENT_PRESSURE,
        }


@dataclass(frozen=True, kw_only=True)
class DeckEvolutionEdge:
    parent_card_id: int
    child_card_id: int
    parent_name: str
    child_name: str
    ambiguous_name_match: bool = False


@dataclass(frozen=True, kw_only=True)
class DeckEvolutionGraph:
    edges: tuple[DeckEvolutionEdge, ...]
    paths_by_target: Mapping[int, tuple[tuple[int, ...], ...]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "paths_by_target",
            MappingProxyType(
                {
                    card_id: tuple(sorted(set(paths)))
                    for card_id, paths in sorted(self.paths_by_target.items())
                }
            ),
        )

    def paths_to(self, card_id: int) -> tuple[tuple[int, ...], ...]:
        return self.paths_by_target.get(card_id, ())


@dataclass(frozen=True, kw_only=True)
class AttackBlueprint:
    source_component: ComponentReference
    source_card_id: int
    printed_copies: int
    attack_id: int | None
    attack_name: str
    evolution_path_options: tuple[tuple[int, ...], ...]
    printed_energy_cost: tuple[WireEnergyType, ...]
    printed_damage: PrintedDamage
    base_damage: int
    role_evidence: tuple[MechanicRoleEvidence, ...]
    setup_requirements: tuple[str, ...]
    self_costs: tuple[MechanicRoleEvidence, ...]
    prize_worth_when_exposed: int
    semantic_confidence: float
    has_unknown_semantics: bool

    @property
    def mechanic_roles(self) -> frozenset[MechanicRole]:
        return frozenset(evidence.role for evidence in self.role_evidence)

    @property
    def activation_hints(self) -> tuple[str, ...]:
        """Compatibility/readability alias for setup requirements."""

        return self.setup_requirements


@dataclass(frozen=True, kw_only=True)
class CapabilitySource:
    role: MechanicRole
    source_component: ComponentReference
    card_id: int
    printed_copies: int
    effect_ids: tuple[str, ...]
    activation_windows: tuple[TriggerKind, ...]
    usage_scopes: tuple[str, ...]
    inferred_cost_roles: tuple[MechanicRole, ...]
    target_constraints: tuple[str, ...]
    confidence: float
    polarity: RolePolarity
    has_unknown_semantics: bool

    @property
    def is_positive_capability(self) -> bool:
        return self.polarity in {
            RolePolarity.BENEFICIAL,
            RolePolarity.OPPONENT_PRESSURE,
        }


@dataclass(frozen=True, kw_only=True)
class EnergySupplyEntry:
    card_id: int
    printed_copies: int
    energy_type: EnergyType
    energy_kind: EnergyKind
    role_evidence: tuple[MechanicRoleEvidence, ...] = ()


@dataclass(frozen=True, kw_only=True)
class CapabilityAccess:
    role: MechanicRole
    source_components: tuple[ComponentReference, ...]
    total_printed_copies: int
    confidence: float


@dataclass(frozen=True, kw_only=True)
class PrizeLiability:
    card_id: int
    printed_copies: int
    prizes_each: int

    @property
    def total_printed_prizes(self) -> int:
        return self.printed_copies * self.prizes_each


@dataclass(frozen=True, kw_only=True)
class DeckProfile:
    schema_version: str
    deck_fingerprint: str
    profile_fingerprint: str
    definition_fingerprint: str
    ontology_version: str
    card_counts: Mapping[int, int]
    cards: tuple[CardDefinition, ...]
    evolution_graph: DeckEvolutionGraph
    attack_blueprints: tuple[AttackBlueprint, ...]
    role_evidence: tuple[MechanicRoleEvidence, ...]
    capability_sources: tuple[CapabilitySource, ...]
    energy_supply: tuple[EnergySupplyEntry, ...]
    search_access: tuple[CapabilityAccess, ...]
    recovery_access: tuple[CapabilityAccess, ...]
    prize_liabilities: tuple[PrizeLiability, ...]
    unknown_capabilities: tuple[MechanicRoleEvidence, ...]
    action_templates: tuple[SemanticActionTemplate, ...] = ()
    diagnostics: tuple[DeckProfileDiagnostic, ...] = ()
    contracts_version: str = HEURISTIC_CONTRACTS_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "card_counts",
            MappingProxyType(dict(sorted(self.card_counts.items()))),
        )
        if not self.deck_fingerprint:
            raise ValueError("deck_fingerprint must not be empty")
        if not self.profile_fingerprint:
            raise ValueError("profile_fingerprint must not be empty")
        if not self.definition_fingerprint:
            raise ValueError("definition_fingerprint must not be empty")

    @property
    def roles(self) -> frozenset[MechanicRole]:
        return frozenset(source.role for source in self.capability_sources)

    @property
    def has_unknown_capabilities(self) -> bool:
        return bool(self.unknown_capabilities)

    @property
    def semantics_complete(self) -> bool:
        return not self.unknown_capabilities

    def sources_for_role(
        self,
        role: MechanicRole,
        *,
        positive_only: bool = False,
    ) -> tuple[CapabilitySource, ...]:
        return tuple(
            source
            for source in self.capability_sources
            if source.role == role
            and (not positive_only or source.is_positive_capability)
        )

    def component_semantics_complete(
        self,
        reference: ComponentReference,
    ) -> bool:
        """Whether static semantics are complete enough for later pruning.

        This does not itself prove that pruning is safe.  A false result is a
        hard stop: an unknown component must remain available to later
        candidate generation unless another independent proof dominates it.
        """

        return not any(
            evidence.source_component == reference
            for evidence in self.unknown_capabilities
        )


__all__ = [
    "AttackBlueprint",
    "CapabilityAccess",
    "CapabilitySource",
    "DECK_PROFILE_SCHEMA_VERSION",
    "DeckEvolutionEdge",
    "DeckEvolutionGraph",
    "DeckProfile",
    "DeckProfileDiagnostic",
    "DiagnosticSeverity",
    "EnergySupplyEntry",
    "CONFIDENCE_POLICY_VERSION",
    "HEURISTIC_CONTRACTS_VERSION",
    "MechanicRole",
    "MechanicRoleEvidence",
    "PrizeLiability",
    "RolePolarity",
    "SemanticSupport",
]
