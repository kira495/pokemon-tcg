"""Deterministic static analysis for one exact validated deck.

The resulting :class:`DeckProfile` describes construction possibilities and
mechanic sources.  It does not choose a preferred attacker, infer hidden
zones, or claim that any capability is currently legal.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from ..card_db import build_card_definition_index
from ..component_identity import ComponentKind, ComponentReference
from ..decks import validate_deck
from ..effects.ir import canonical_json
from ..links import DefinitionLinkIndex
from ..models import CardDefinition, CardDefinitionIndex, PokemonStage
from .contracts import (
    DECK_PROFILE_SCHEMA_VERSION,
    AttackBlueprint,
    CapabilityAccess,
    CapabilitySource,
    DeckEvolutionEdge,
    DeckEvolutionGraph,
    DeckProfile,
    DeckProfileDiagnostic,
    DiagnosticSeverity,
    EnergySupplyEntry,
    MechanicRole,
    MechanicRoleEvidence,
    PrizeLiability,
    RolePolarity,
    SemanticSupport,
)
from .roles import MECHANIC_ONTOLOGY_VERSION, extract_card_roles
from .transitions import SemanticActionTemplate, compile_action_templates


class DeckProfileBuildError(ValueError):
    """Raised when a deck cannot satisfy the profile input contract."""

    def __init__(self, errors: Sequence[str]):
        self.errors = tuple(errors)
        super().__init__(
            "cannot build deck profile: " + "; ".join(self.errors)
        )


def _fingerprint(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _normalize_definitions(
    definitions: (
        Mapping[int, CardDefinition]
        | CardDefinitionIndex
        | DefinitionLinkIndex
    ),
) -> tuple[CardDefinitionIndex, str]:
    if isinstance(definitions, DefinitionLinkIndex):
        return (
            definitions.definition_index,
            definitions.definition_fingerprint,
        )
    definition_index = (
        definitions
        if isinstance(definitions, CardDefinitionIndex)
        else build_card_definition_index(definitions)
    )
    definition_fingerprint = _fingerprint(
        tuple(
            definition_index.cards[card_id]
            for card_id in sorted(definition_index.cards)
        )
    )
    return definition_index, definition_fingerprint


def _evidence_sort_key(
    evidence: MechanicRoleEvidence,
) -> tuple[object, ...]:
    return (
        evidence.source_component.stable_id,
        evidence.role.value,
        evidence.polarity.value,
        evidence.effect_ids,
        evidence.parameters,
        evidence.unresolved_parameters,
    )


def _build_evolution_graph(
    cards: tuple[CardDefinition, ...],
) -> tuple[DeckEvolutionGraph, tuple[DeckProfileDiagnostic, ...]]:
    included_ids = {card.card_id for card in cards}
    cards_by_id = {card.card_id: card for card in cards}
    by_name: dict[str, list[CardDefinition]] = defaultdict(list)
    for card in cards:
        if card.can_be_pokemon_in_play:
            by_name[card.name].append(card)

    edges: list[DeckEvolutionEdge] = []
    diagnostics: list[DeckProfileDiagnostic] = []
    parents_by_child: dict[int, list[int]] = defaultdict(list)
    children_by_parent: dict[int, list[int]] = defaultdict(list)

    for child in cards:
        if not child.is_pokemon or child.pokemon_stage == PokemonStage.BASIC:
            continue
        if child.stage_level is None:
            raise DeckProfileBuildError(
                (
                    f"{child.name} ({child.card_id}) is a non-Basic "
                    "Pokémon without a stage level",
                )
            )
        expected_parent_level = child.stage_level - 1
        parents = tuple(
            sorted(
                (
                    parent
                    for parent in by_name.get(child.evolves_from, ())
                    if (
                        parent.stage_level
                        if parent.is_pokemon
                        else 0
                    )
                    == expected_parent_level
                ),
                key=lambda card: card.card_id,
            )
        )
        if not parents:
            diagnostics.append(
                DeckProfileDiagnostic(
                    code="missing_evolution_parent",
                    message=(
                        f"{child.name} ({child.card_id}) has no compatible "
                        "lower-stage card in the deck"
                    ),
                    path=("cards", child.card_id, "evolves_from"),
                )
            )
            continue
        ambiguous = len(parents) > 1
        if ambiguous:
            diagnostics.append(
                DeckProfileDiagnostic(
                    code="ambiguous_evolution_parent",
                    message=(
                        f"{child.name} ({child.card_id}) matches "
                        f"{len(parents)} included prints named "
                        f"{child.evolves_from}"
                    ),
                    severity=DiagnosticSeverity.INFO,
                    path=("cards", child.card_id, "evolves_from"),
                )
            )
        for parent in parents:
            edges.append(
                DeckEvolutionEdge(
                    parent_card_id=parent.card_id,
                    child_card_id=child.card_id,
                    parent_name=parent.name,
                    child_name=child.name,
                    ambiguous_name_match=ambiguous,
                )
            )
            parents_by_child[child.card_id].append(parent.card_id)
            children_by_parent[parent.card_id].append(child.card_id)

    paths_by_target: dict[int, tuple[tuple[int, ...], ...]] = {}

    def paths_to(
        card_id: int,
        visiting: frozenset[int] = frozenset(),
    ) -> tuple[tuple[int, ...], ...]:
        if card_id in paths_by_target:
            return paths_by_target[card_id]
        if card_id in visiting:
            diagnostics.append(
                DeckProfileDiagnostic(
                    code="evolution_cycle",
                    message=f"evolution cycle reaches card {card_id}",
                    severity=DiagnosticSeverity.ERROR,
                    path=("cards", card_id, "evolution"),
                )
            )
            return ()
        card = cards_by_id[card_id]
        if (
            not card.is_pokemon
            or card.pokemon_stage == PokemonStage.BASIC
        ):
            result = ((card_id,),)
        else:
            result = tuple(
                sorted(
                    {
                        (*parent_path, card_id)
                        for parent_id in parents_by_child.get(card_id, ())
                        for parent_path in paths_to(
                            parent_id,
                            visiting | {card_id},
                        )
                    }
                )
            )
        paths_by_target[card_id] = result
        return result

    for card in cards:
        if card.can_be_pokemon_in_play:
            paths_to(card.card_id)
            if (
                card.is_pokemon
                and card.pokemon_stage == PokemonStage.BASIC
                and not children_by_parent.get(card.card_id)
            ):
                diagnostics.append(
                    DeckProfileDiagnostic(
                        code="basic_without_included_evolution",
                        message=(
                            f"{card.name} ({card.card_id}) has no included "
                            "higher-stage card"
                        ),
                        severity=DiagnosticSeverity.INFO,
                        path=("cards", card.card_id, "evolution"),
                    )
                )

    return (
        DeckEvolutionGraph(
            edges=tuple(
                sorted(
                    edges,
                    key=lambda edge: (
                        edge.parent_card_id,
                        edge.child_card_id,
                    ),
                )
            ),
            paths_by_target={
                card_id: paths
                for card_id, paths in sorted(paths_by_target.items())
                if card_id in included_ids
            },
        ),
        tuple(diagnostics),
    )


def _setup_requirements(
    templates: tuple[SemanticActionTemplate, ...],
) -> tuple[str, ...]:
    hints: set[str] = set()
    for template in templates:
        hints.update(
            f"trigger:{trigger.value}"
            for trigger in template.activation_triggers
        )
        for requirement in template.prerequisites:
            prefix = "condition" if requirement.code == "condition" else "prerequisite"
            hints.add(prefix + ":" + canonical_json(requirement.predicate))
        if template.resource_costs:
            hints.add(
                "activation_costs:"
                + canonical_json(template.resource_costs)
            )
        if template.repeatability.maximum_uses is not None:
            hints.add(
                "usage_limit:"
                f"{template.repeatability.maximum_uses}/"
                f"{template.repeatability.reset_window}/"
                f"{template.repeatability.scope}"
            )
        hints.update(
            item
            for item in template.provenance
            if item.startswith(("random:", "referenced_effect:"))
        )
    return tuple(sorted(hints))


def _build_attack_blueprints(
    cards: tuple[CardDefinition, ...],
    card_counts: Mapping[int, int],
    evolution_graph: DeckEvolutionGraph,
    evidence_by_component: Mapping[
        ComponentReference,
        tuple[MechanicRoleEvidence, ...],
    ],
    templates_by_component: Mapping[
        ComponentReference,
        tuple[SemanticActionTemplate, ...],
    ],
) -> tuple[AttackBlueprint, ...]:
    result: list[AttackBlueprint] = []
    for card in cards:
        for attack in card.attacks:
            reference = attack.component_reference
            if reference is None:
                reference = ComponentReference(
                    card_id=card.card_id,
                    kind=ComponentKind.ATTACK,
                    component_index=attack.component_index,
                    attack_id=attack.attack_id,
                )
            evidence = evidence_by_component.get(reference, ())
            templates = templates_by_component.get(reference, ())
            has_unknown = any(
                template.unresolved_fields for template in templates
            ) or any(item.is_unknown for item in evidence)
            known_confidences = tuple(
                item.confidence for item in evidence if not item.is_unknown
            )
            semantic_confidence = (
                min(known_confidences)
                if known_confidences
                else 0.0
                if has_unknown
                else 1.0
            )
            result.append(
                AttackBlueprint(
                    source_component=reference,
                    source_card_id=card.card_id,
                    printed_copies=card_counts[card.card_id],
                    attack_id=attack.attack_id,
                    attack_name=attack.name,
                    evolution_path_options=evolution_graph.paths_to(
                        card.card_id
                    ),
                    printed_energy_cost=attack.cost_types,
                    printed_damage=attack.printed_damage,
                    base_damage=attack.base_damage,
                    role_evidence=evidence,
                    setup_requirements=_setup_requirements(
                        templates_by_component.get(reference, ())
                    ),
                    self_costs=tuple(
                        item
                        for item in evidence
                        if item.polarity == RolePolarity.SELF_COST
                        and any(
                            template.resource_costs for template in templates
                        )
                    ),
                    prize_worth_when_exposed=card.prize_worth,
                    semantic_confidence=semantic_confidence,
                    has_unknown_semantics=has_unknown,
                )
            )
    return tuple(
        sorted(
            result,
            key=lambda blueprint: blueprint.source_component.stable_id,
        )
    )


def _build_capability_sources(
    role_evidence: tuple[MechanicRoleEvidence, ...],
    card_counts: Mapping[int, int],
    templates_by_component: Mapping[
        ComponentReference,
        tuple[SemanticActionTemplate, ...],
    ],
) -> tuple[CapabilitySource, ...]:
    grouped: dict[
        tuple[MechanicRole, ComponentReference, RolePolarity],
        list[MechanicRoleEvidence],
    ] = defaultdict(list)
    evidence_by_component: dict[
        ComponentReference,
        list[MechanicRoleEvidence],
    ] = defaultdict(list)
    for evidence in role_evidence:
        grouped[
            (
                evidence.role,
                evidence.source_component,
                evidence.polarity,
            )
        ].append(evidence)
        evidence_by_component[evidence.source_component].append(evidence)

    result: list[CapabilitySource] = []
    for (role, reference, polarity), evidence_group in grouped.items():
        templates = templates_by_component.get(reference, ())
        activation_windows = tuple(
            sorted(
                {
                    trigger
                    for template in templates
                    for trigger in template.activation_triggers
                },
                key=lambda trigger: trigger.value,
            )
        )
        usage_scopes = tuple(
            sorted(
                {
                    template.repeatability.scope
                    for template in templates
                    if template.repeatability.maximum_uses is not None
                }
            )
        )
        component_evidence = evidence_by_component[reference]
        inferred_cost_roles = tuple(
            sorted(
                {
                    MechanicRole.DISCARD_COST
                    for template in templates
                    for cost in template.resource_costs
                    if "discard" in cost.code
                },
                key=lambda item: item.value,
            )
        )
        target_constraints = tuple(
            sorted(
                {
                    "target_spec=" + canonical_json(specification)
                    for template in templates
                    for specification in template.target.specifications
                }
                | {
                    f"{key}={value}"
                    for evidence in evidence_group
                    for key, value in evidence.parameters
                    if key
                    not in {
                        "origin",
                        "semantic_kind",
                        "semantic_name",
                    }
                }
            )
        )
        result.append(
            CapabilitySource(
                role=role,
                source_component=reference,
                card_id=reference.card_id,
                printed_copies=card_counts[reference.card_id],
                effect_ids=tuple(
                    sorted(
                        {
                            effect_id
                            for template in templates
                            for effect_id in template.effect_ids
                        }
                    )
                ),
                activation_windows=activation_windows,
                usage_scopes=usage_scopes,
                inferred_cost_roles=inferred_cost_roles,
                target_constraints=target_constraints,
                confidence=min(
                    evidence.confidence for evidence in evidence_group
                ),
                polarity=polarity,
                has_unknown_semantics=any(
                    template.unresolved_fields for template in templates
                ) or any(evidence.is_unknown for evidence in component_evidence),
            )
        )
    return tuple(
        sorted(
            result,
            key=lambda source: (
                source.role.value,
                source.source_component.stable_id,
                source.polarity.value,
            ),
        )
    )


def _build_access(
    capability_sources: tuple[CapabilitySource, ...],
    roles: tuple[MechanicRole, ...],
) -> tuple[CapabilityAccess, ...]:
    result: list[CapabilityAccess] = []
    for role in roles:
        sources = tuple(
            source
            for source in capability_sources
            if source.role == role and source.is_positive_capability
        )
        if not sources:
            continue
        result.append(
            CapabilityAccess(
                role=role,
                source_components=tuple(
                    sorted(
                        {
                            source.source_component for source in sources
                        },
                        key=lambda reference: reference.stable_id,
                    )
                ),
                total_printed_copies=sum(
                    source.printed_copies for source in sources
                ),
                confidence=max(source.confidence for source in sources),
            )
        )
    return tuple(result)


def deck_profile_fingerprint_payload(
    profile: DeckProfile,
) -> dict[str, object]:
    """Return the exact payload committed by ``profile_fingerprint``."""

    return {
        "schema_version": profile.schema_version,
        "deck_fingerprint": profile.deck_fingerprint,
        "definition_fingerprint": profile.definition_fingerprint,
        "ontology_version": profile.ontology_version,
        "card_counts": profile.card_counts,
        "cards": profile.cards,
        "evolution_graph": profile.evolution_graph,
        "attack_blueprints": profile.attack_blueprints,
        "role_evidence": profile.role_evidence,
        "capability_sources": profile.capability_sources,
        "energy_supply": profile.energy_supply,
        "search_access": profile.search_access,
        "recovery_access": profile.recovery_access,
        "prize_liabilities": profile.prize_liabilities,
        "unknown_capabilities": profile.unknown_capabilities,
        "action_templates": profile.action_templates,
        "diagnostics": profile.diagnostics,
    }


def recompute_deck_profile_fingerprint(profile: DeckProfile) -> str:
    """Recompute, rather than trust, one profile's content identity."""

    return _fingerprint(deck_profile_fingerprint_payload(profile))


def build_deck_profile(
    deck: Sequence[int],
    definitions: (
        Mapping[int, CardDefinition]
        | CardDefinitionIndex
        | DefinitionLinkIndex
    ),
) -> DeckProfile:
    """Compile one exact 60-card multiset into reusable strategic facts."""

    definition_index, definition_fingerprint = _normalize_definitions(
        definitions
    )
    errors = validate_deck(deck, definition_index.cards)
    if errors:
        raise DeckProfileBuildError(errors)

    card_counts = dict(sorted(Counter(deck).items()))
    cards = tuple(
        definition_index.cards[card_id] for card_id in card_counts
    )
    deck_fingerprint = _fingerprint(tuple(card_counts.items()))

    role_evidence = tuple(
        sorted(
            {
                evidence
                for card in cards
                for evidence in extract_card_roles(card)
            },
            key=_evidence_sort_key,
        )
    )
    foreign_evidence = tuple(
        evidence
        for evidence in role_evidence
        if evidence.source_component.card_id not in card_counts
    )
    if foreign_evidence:
        raise DeckProfileBuildError(
            tuple(
                "semantic component source is outside its deck definition: "
                + evidence.source_component.stable_id
                for evidence in foreign_evidence
            )
        )
    evidence_by_component: dict[
        ComponentReference,
        tuple[MechanicRoleEvidence, ...],
    ] = {}
    grouped_evidence: dict[
        ComponentReference,
        list[MechanicRoleEvidence],
    ] = defaultdict(list)
    for evidence in role_evidence:
        grouped_evidence[evidence.source_component].append(evidence)
    for reference, evidence_group in grouped_evidence.items():
        evidence_by_component[reference] = tuple(evidence_group)

    action_templates = compile_action_templates(
        cards,
        role_tags_by_component={
            reference: tuple(evidence.role.value for evidence in evidence_group)
            for reference, evidence_group in evidence_by_component.items()
        },
    )

    templates_by_component: dict[
        ComponentReference,
        tuple[SemanticActionTemplate, ...],
    ] = {}
    grouped_templates: dict[
        ComponentReference,
        list[SemanticActionTemplate],
    ] = defaultdict(list)
    for template in action_templates:
        if template.source_component is not None:
            grouped_templates[template.source_component].append(template)
    for reference, template_group in grouped_templates.items():
        templates_by_component[reference] = tuple(template_group)
    evolution_graph, evolution_diagnostics = _build_evolution_graph(cards)
    attack_blueprints = _build_attack_blueprints(
        cards,
        card_counts,
        evolution_graph,
        evidence_by_component,
        templates_by_component,
    )
    capability_sources = _build_capability_sources(
        role_evidence,
        card_counts,
        templates_by_component,
    )
    unknown_capabilities = tuple(
        evidence for evidence in role_evidence if evidence.is_unknown
    )

    diagnostics = list(evolution_diagnostics)
    for evidence in unknown_capabilities:
        diagnostics.append(
            DeckProfileDiagnostic(
                code="unknown_component_semantics",
                message=(
                    f"{evidence.source_component.stable_id} contains "
                    "semantics that the profile must preserve as unknown"
                ),
                path=(
                    "cards",
                    evidence.source_component.card_id,
                    evidence.source_component.kind.value,
                    evidence.source_component.component_index,
                ),
            )
        )
    for evidence in role_evidence:
        if evidence.role != MechanicRole.EVOLUTION_SUPPORT:
            continue
        diagnostics.append(
            DeckProfileDiagnostic(
                code=(
                    "partial_evolution_capability"
                    if evidence.semantic_status != SemanticSupport.EXACT
                    else "effect_ir_evolution_capability"
                ),
                message=(
                    f"{evidence.source_component.stable_id} provides an "
                    "Effect-IR evolution capability"
                ),
                severity=(
                    DiagnosticSeverity.WARNING
                    if evidence.semantic_status != SemanticSupport.EXACT
                    else DiagnosticSeverity.INFO
                ),
                path=(
                    "cards",
                    evidence.source_component.card_id,
                    evidence.source_component.kind.value,
                    evidence.source_component.component_index,
                ),
            )
        )

    energy_supply = tuple(
        EnergySupplyEntry(
            card_id=card.card_id,
            printed_copies=card_counts[card.card_id],
            energy_type=card.energy_type,
            energy_kind=card.energy_kind,
            role_evidence=tuple(
                evidence
                for evidence in role_evidence
                if evidence.source_component.card_id == card.card_id
            ),
        )
        for card in cards
        if card.is_energy
    )
    search_access = _build_access(
        capability_sources,
        (
            MechanicRole.TUTOR,
            MechanicRole.DRAW,
            MechanicRole.LOOK_OR_REORDER,
        ),
    )
    recovery_access = _build_access(
        capability_sources,
        (
            MechanicRole.ENERGY_RECOVERY,
            MechanicRole.POKEMON_RECOVERY,
            MechanicRole.GENERAL_RECOVERY,
        ),
    )
    prize_liabilities = tuple(
        PrizeLiability(
            card_id=card.card_id,
            printed_copies=card_counts[card.card_id],
            prizes_each=card.prize_worth,
        )
        for card in cards
        if card.can_be_pokemon_in_play
    )

    profile_payload = {
        "schema_version": DECK_PROFILE_SCHEMA_VERSION,
        "deck_fingerprint": deck_fingerprint,
        "definition_fingerprint": definition_fingerprint,
        "ontology_version": MECHANIC_ONTOLOGY_VERSION,
        "card_counts": card_counts,
        "cards": cards,
        "evolution_graph": evolution_graph,
        "attack_blueprints": attack_blueprints,
        "role_evidence": role_evidence,
        "capability_sources": capability_sources,
        "energy_supply": energy_supply,
        "search_access": search_access,
        "recovery_access": recovery_access,
        "prize_liabilities": prize_liabilities,
        "unknown_capabilities": unknown_capabilities,
        "action_templates": action_templates,
        "diagnostics": tuple(diagnostics),
    }
    return DeckProfile(
        schema_version=DECK_PROFILE_SCHEMA_VERSION,
        deck_fingerprint=deck_fingerprint,
        profile_fingerprint=_fingerprint(profile_payload),
        definition_fingerprint=definition_fingerprint,
        ontology_version=MECHANIC_ONTOLOGY_VERSION,
        card_counts=card_counts,
        cards=cards,
        evolution_graph=evolution_graph,
        attack_blueprints=attack_blueprints,
        role_evidence=role_evidence,
        capability_sources=capability_sources,
        energy_supply=energy_supply,
        search_access=search_access,
        recovery_access=recovery_access,
        prize_liabilities=prize_liabilities,
        unknown_capabilities=unknown_capabilities,
        action_templates=action_templates,
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "DeckProfileBuildError",
    "build_deck_profile",
    "deck_profile_fingerprint_payload",
    "recompute_deck_profile_fingerprint",
]
