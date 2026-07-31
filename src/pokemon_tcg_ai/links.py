"""Validated links between CABT runtime identities and static definitions.

The wire parser remains lossless and engine-shaped.  This module is the bridge
from those raw identities to the existing ``CardDefinition`` components and
their Effect IR.  It never guesses a component when CABT only identifies a
card: ambiguity is represented as a candidate set confined to that card.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Any

from .card_db import build_card_definition_index
from .actions import (
    AbilityOption,
    AttachOption,
    CardOption,
    DiscardOption,
    EnergyCardOption,
    EnergyOption,
    EvolveOption,
    LegalActionOption,
    PlayOption,
    SelectionPrompt,
    SkillOption,
    ToolCardOption,
    AttackOption,
)
from .cabt_protocol import (
    AreaType,
    OPTION_EXPLICIT_PLAYER_INDEX_TYPES,
    SelectContext,
)
from .events import (
    AttachEvent,
    AttackEvent,
    DevolveEvent,
    EvolveEvent,
    MoveAttachedEvent,
    ObservedEvent,
    PlayEvent,
)
from .effects.ir import canonical_json
from .frozen_json import freeze_json
from .models import (
    CardDefinition,
    CardDefinitionIndex,
    CardInstance,
    CardReference,
    ComponentKind,
    ComponentReference,
    GameSnapshot,
    PokemonInPlay,
    WireEnergyType,
    WirePlayerIndex,
    decode_player_index,
)


LinkPath = tuple[str | int, ...]


class LinkStatus(str, Enum):
    EXACT = "exact"
    AMBIGUOUS = "ambiguous"
    CARD_ONLY = "card_only"
    UNRESOLVED = "unresolved"
    NOT_APPLICABLE = "not_applicable"


class LinkRole(str, Enum):
    PROMPT_CONTEXT = "prompt_context"
    PROMPT_EFFECT = "prompt_effect"
    OPTION_SUBJECT = "option_subject"
    OPTION_TARGET = "option_target"
    EVENT_SOURCE = "event_source"
    EVENT_TARGET = "event_target"
    EVENT_BEFORE = "event_before"
    EVENT_AFTER = "event_after"


class LinkEvidence(str, Enum):
    ATTACK_ID = "attack_id"
    CARD_ID = "card_id"
    CARD_SERIAL = "card_serial"
    AREA_INDEX = "area_index"
    CONTEXT_CARD = "context_card"
    EFFECT_CARD = "effect_card"
    COMPONENT_ORDER = "component_order"
    EVENT_ATTACK_ID = "event_attack_id"
    EVENT_CARD = "event_card"
    EVENT_TARGET = "event_target"
    EVENT_BEFORE = "event_before"
    EVENT_AFTER = "event_after"
    ENERGY_UNIT_INDEX = "energy_unit_index"
    ENERGY_UNIT_COUNT = "energy_unit_count"


@dataclass(frozen=True, kw_only=True)
class LinkIssue:
    code: str
    message: str
    path: LinkPath
    raw_value: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_value", freeze_json(self.raw_value))


@dataclass(frozen=True)
class ComponentCandidate:
    """One existing definition component and its zero-or-more IR effects."""

    reference: ComponentReference
    name: str
    effect_ids: tuple[str, ...] = ()

    @property
    def has_semantic_effect(self) -> bool:
        return bool(self.effect_ids)


@dataclass(frozen=True, kw_only=True)
class DefinitionLink:
    role: LinkRole
    status: LinkStatus
    path: LinkPath
    runtime_card: CardReference | None = None
    definition_card_id: int | None = None
    candidates: tuple[ComponentCandidate, ...] = ()
    evidence: tuple[LinkEvidence, ...] = ()
    issues: tuple[LinkIssue, ...] = ()

    def __post_init__(self) -> None:
        if self.candidates and self.definition_card_id is None:
            raise ValueError(
                "component candidates require a definition card id"
            )
        if any(
            candidate.reference.card_id != self.definition_card_id
            for candidate in self.candidates
        ):
            raise ValueError(
                "an ambiguous link's candidates must belong to one card"
            )
        expected_status = (
            LinkStatus.EXACT
            if len(self.candidates) == 1
            else LinkStatus.AMBIGUOUS
            if len(self.candidates) > 1
            else None
        )
        if expected_status is not None and self.status != expected_status:
            raise ValueError(
                f"{len(self.candidates)} candidates require "
                f"{expected_status.value} status"
            )

    @property
    def exact_component(self) -> ComponentCandidate | None:
        return self.candidates[0] if self.status == LinkStatus.EXACT else None

    @property
    def is_component_resolved(self) -> bool:
        return self.status == LinkStatus.EXACT


@dataclass(frozen=True)
class OptionDefinitionLink:
    choice_index: int
    links: tuple[DefinitionLink, ...]
    energy_selection: EnergyUnitSelection | None = None

    def __post_init__(self) -> None:
        if not self.links:
            raise ValueError("option definition links cannot be empty")

    @property
    def link(self) -> DefinitionLink:
        """Compatibility accessor for the option's primary resolution."""

        return self.links[0]

    @property
    def subject(self) -> DefinitionLink | None:
        return self._for_role(LinkRole.OPTION_SUBJECT)

    @property
    def target(self) -> DefinitionLink | None:
        return self._for_role(LinkRole.OPTION_TARGET)

    def _for_role(self, role: LinkRole) -> DefinitionLink | None:
        return next((link for link in self.links if link.role == role), None)


@dataclass(frozen=True)
class EventDefinitionLink:
    sequence_index: int
    links: tuple[DefinitionLink, ...]

    def __post_init__(self) -> None:
        if not self.links:
            raise ValueError("event definition links cannot be empty")

    @property
    def link(self) -> DefinitionLink:
        """Compatibility accessor for the event's primary source."""

        return self.links[0]

    @property
    def source(self) -> DefinitionLink | None:
        return self._for_role(LinkRole.EVENT_SOURCE)

    @property
    def target(self) -> DefinitionLink | None:
        return self._for_role(LinkRole.EVENT_TARGET)

    @property
    def before(self) -> DefinitionLink | None:
        return self._for_role(LinkRole.EVENT_BEFORE)

    @property
    def after(self) -> DefinitionLink | None:
        return self._for_role(LinkRole.EVENT_AFTER)

    def _for_role(self, role: LinkRole) -> DefinitionLink | None:
        return next((link for link in self.links if link.role == role), None)


@dataclass(frozen=True, kw_only=True)
class EnergyUnitSelection:
    """Effective contribution supplied by one attached Energy card."""

    host: CardReference | None
    energy_index: int | None
    count: int | None
    effective_type: WireEnergyType | None
    evidence: tuple[LinkEvidence, ...] = ()
    issues: tuple[LinkIssue, ...] = ()


@dataclass(frozen=True)
class ObservationLinks:
    catalog_fingerprint: str | None
    link_fingerprint: str | None
    definition_fingerprint: str | None
    prompt_context: DefinitionLink | None
    prompt_effect: DefinitionLink | None
    options: tuple[OptionDefinitionLink, ...]
    events: tuple[EventDefinitionLink, ...]
    issues: tuple[LinkIssue, ...] = ()

    def option(self, choice_index: int) -> DefinitionLink:
        if choice_index < 0 or choice_index >= len(self.options):
            raise IndexError(choice_index)
        item = self.options[choice_index]
        if item.choice_index != choice_index:
            raise ValueError("option links are not position preserving")
        return item.link


class DefinitionLinkIndexError(ValueError):
    def __init__(self, issues: Sequence[LinkIssue]):
        self.issues = tuple(issues)
        preview = "; ".join(
            f"{issue.code}@{issue.path}" for issue in self.issues[:8]
        )
        suffix = (
            ""
            if len(self.issues) <= 8
            else f"; +{len(self.issues) - 8} more"
        )
        super().__init__(
            f"definition link index is invalid: {preview}{suffix}"
        )


@dataclass(frozen=True)
class DefinitionLinkIndex:
    """Immutable, integrity-checked lookup over existing card definitions."""

    definition_index: CardDefinitionIndex
    components_by_card: Mapping[int, tuple[ComponentCandidate, ...]]
    attacks_by_id: Mapping[int, ComponentCandidate]
    catalog_fingerprint: str
    link_fingerprint: str
    definition_fingerprint: str
    effect_count: int

    @property
    def cards(self) -> Mapping[int, CardDefinition]:
        return self.definition_index.cards

    def components(
        self,
        card_id: int,
        *,
        kinds: frozenset[ComponentKind] | None = None,
        require_effect: bool = False,
    ) -> tuple[ComponentCandidate, ...]:
        candidates = self.components_by_card.get(card_id, ())
        return tuple(
            candidate
            for candidate in candidates
            if (kinds is None or candidate.reference.kind in kinds)
            and (not require_effect or candidate.has_semantic_effect)
        )


def _link_issue(
    issues: list[LinkIssue],
    *,
    code: str,
    message: str,
    path: LinkPath,
    raw_value: Any = None,
) -> None:
    issues.append(
        LinkIssue(
            code=code,
            message=message,
            path=path,
            raw_value=raw_value,
        )
    )


def _effect_source_matches(
    effect: Any,
    reference: ComponentReference,
) -> bool:
    return effect.source.component_reference == reference


def build_definition_link_index(
    cards: Mapping[int, CardDefinition] | CardDefinitionIndex,
) -> DefinitionLinkIndex:
    """Build a strict index and prove every embedded Effect IR source link."""

    definition_index = (
        cards
        if isinstance(cards, CardDefinitionIndex)
        else build_card_definition_index(cards)
    )
    cards = definition_index.cards
    issues: list[LinkIssue] = []
    grouped: dict[int, list[ComponentCandidate]] = defaultdict(list)
    attacks_by_id: dict[int, ComponentCandidate] = {}
    seen_references: set[ComponentReference] = set()
    seen_effect_ids: set[str] = set()
    catalog_fingerprints: set[str] = set()
    effect_count = 0

    def add_candidate(candidate: ComponentCandidate) -> None:
        reference = candidate.reference
        if reference in seen_references:
            _link_issue(
                issues,
                code="duplicate_component_reference",
                message="component identity is not unique",
                path=(
                    "cards",
                    reference.card_id,
                    reference.kind.value,
                    reference.component_index,
                ),
                raw_value=reference.stable_id,
            )
            return
        seen_references.add(reference)
        grouped[reference.card_id].append(candidate)
        if reference.attack_id is not None:
            if reference.attack_id in attacks_by_id:
                _link_issue(
                    issues,
                    code="duplicate_attack_link",
                    message="attack id links to multiple components",
                    path=("attacks", reference.attack_id),
                )
            else:
                attacks_by_id[reference.attack_id] = candidate

    for mapping_card_id, card in sorted(cards.items()):
        path = ("cards", mapping_card_id)
        if mapping_card_id != card.card_id:
            _link_issue(
                issues,
                code="card_mapping_key_mismatch",
                message="card mapping key disagrees with CardDefinition.card_id",
                path=path,
                raw_value=card.card_id,
            )
            continue
        if card.cabt_identity_fingerprint:
            catalog_fingerprints.add(card.cabt_identity_fingerprint)

        for attack_index, attack in enumerate(card.attacks):
            reference = attack.component_reference
            if reference is None:
                _link_issue(
                    issues,
                    code="attack_missing_owner",
                    message="attack definition has no owning card id",
                    path=(*path, "attacks", attack_index),
                )
                continue
            if (
                reference.card_id != card.card_id
                or reference.component_index != attack_index
                or reference.kind != ComponentKind.ATTACK
                or reference.attack_id is None
            ):
                _link_issue(
                    issues,
                    code="attack_component_identity_mismatch",
                    message=(
                        "attack component identity disagrees with its "
                        "definition container"
                    ),
                    path=(*path, "attacks", attack_index),
                    raw_value=reference,
                )
            effect_ids: list[str] = []
            for effect_index, effect in enumerate(attack.semantic_effects):
                effect_count += 1
                if not _effect_source_matches(effect, reference):
                    _link_issue(
                        issues,
                        code="effect_source_mismatch",
                        message="Effect IR source does not identify its attack",
                        path=(
                            *path,
                            "attacks",
                            attack_index,
                            "semantic_effects",
                            effect_index,
                        ),
                        raw_value=effect.effect_id,
                    )
                effect_ids.append(effect.effect_id)
            add_candidate(
                ComponentCandidate(
                    reference=reference,
                    name=attack.name,
                    effect_ids=tuple(effect_ids),
                )
            )

        for skill_index, skill in enumerate(card.skills):
            reference = skill.component_reference
            if reference is None:
                _link_issue(
                    issues,
                    code="skill_missing_owner",
                    message="skill definition has no owning card id",
                    path=(*path, "skills", skill_index),
                )
                continue
            if (
                reference.card_id != card.card_id
                or reference.component_index != skill_index
                or reference.kind != skill.kind
                or reference.kind
                not in {
                    ComponentKind.ABILITY,
                    ComponentKind.PLAY_EFFECT,
                    ComponentKind.ATTACH_EFFECT,
                }
            ):
                _link_issue(
                    issues,
                    code="skill_component_identity_mismatch",
                    message=(
                        "skill component identity disagrees with exact "
                        "engine skills[] order"
                    ),
                    path=(*path, "skills", skill_index),
                    raw_value=reference,
                )
            effect_ids = []
            for effect_index, effect in enumerate(skill.semantic_effects):
                effect_count += 1
                if not _effect_source_matches(effect, reference):
                    _link_issue(
                        issues,
                        code="effect_source_mismatch",
                        message="Effect IR source does not identify its skill",
                        path=(
                            *path,
                            "skills",
                            skill_index,
                            "semantic_effects",
                            effect_index,
                        ),
                        raw_value=effect.effect_id,
                    )
                effect_ids.append(effect.effect_id)
            add_candidate(
                ComponentCandidate(
                    reference=reference,
                    name=skill.name,
                    effect_ids=tuple(effect_ids),
                )
            )

        card_rule_groups: dict[
            ComponentReference,
            list[Any],
        ] = defaultdict(list)
        for effect_index, effect in enumerate(card.semantic_effects):
            effect_count += 1
            source = effect.source
            try:
                kind = ComponentKind(source.component_kind)
            except ValueError:
                _link_issue(
                    issues,
                    code="unknown_effect_component_kind",
                    message="card-level Effect IR uses a non-canonical kind",
                    path=(*path, "semantic_effects", effect_index),
                    raw_value=source.component_kind,
                )
                continue
            reference = ComponentReference(
                card_id=source.card_id,
                kind=kind,
                component_index=source.component_index,
            )
            if (
                reference.card_id != card.card_id
                or kind
                not in {
                    ComponentKind.TERA_RULE,
                    ComponentKind.CARD_RULE,
                }
            ):
                _link_issue(
                    issues,
                    code="card_rule_component_identity_mismatch",
                    message="card-level Effect IR source is not a card rule",
                    path=(*path, "semantic_effects", effect_index),
                    raw_value=reference,
                )
            card_rule_groups[reference].append(effect)
        for reference, effects in card_rule_groups.items():
            add_candidate(
                ComponentCandidate(
                    reference=reference,
                    name=effects[0].source.component_name,
                    effect_ids=tuple(effect.effect_id for effect in effects),
                )
            )

    for card_id in cards:
        grouped.setdefault(card_id, [])
    for candidates in grouped.values():
        candidates.sort(
            key=lambda candidate: (
                candidate.reference.kind.value,
                candidate.reference.component_index,
                candidate.reference.attack_id or -1,
            )
        )
        for candidate in candidates:
            for effect_id in candidate.effect_ids:
                if effect_id in seen_effect_ids:
                    _link_issue(
                        issues,
                        code="duplicate_effect_id",
                        message="Effect IR identity is not unique",
                        path=("effects", effect_id),
                    )
                seen_effect_ids.add(effect_id)

    if len(catalog_fingerprints) != 1:
        _link_issue(
            issues,
            code="mixed_cabt_identity_fingerprints",
            message="definitions do not share one CABT identity fingerprint",
            path=("cards",),
            raw_value=sorted(catalog_fingerprints),
        )
    if issues:
        raise DefinitionLinkIndexError(issues)

    catalog_fingerprint = next(iter(catalog_fingerprints))
    fingerprint_payload = [
        {
            "card_id": candidate.reference.card_id,
            "kind": candidate.reference.kind.value,
            "component_index": candidate.reference.component_index,
            "attack_id": candidate.reference.attack_id,
            "effect_ids": list(candidate.effect_ids),
        }
        for card_id in sorted(grouped)
        for candidate in grouped[card_id]
    ]
    canonical = json.dumps(
        fingerprint_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    definition_canonical = canonical_json(
        tuple(cards[card_id] for card_id in sorted(cards))
    )
    return DefinitionLinkIndex(
        definition_index=definition_index,
        components_by_card=MappingProxyType(
            {
                card_id: tuple(candidates)
                for card_id, candidates in grouped.items()
            }
        ),
        attacks_by_id=MappingProxyType(attacks_by_id),
        catalog_fingerprint=catalog_fingerprint,
        link_fingerprint=hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest(),
        definition_fingerprint=hashlib.sha256(
            definition_canonical.encode("utf-8")
        ).hexdigest(),
        effect_count=effect_count,
    )


def _runtime_card_from_mapping(
    raw: Mapping[str, Any] | None,
    *,
    path: LinkPath,
    issues: list[LinkIssue],
) -> CardReference | None:
    if raw is None:
        return None
    card_id = raw.get("id")
    serial = raw.get("serial")
    player_index = raw.get("playerIndex")
    if isinstance(card_id, bool) or not isinstance(card_id, int):
        _link_issue(
            issues,
            code="invalid_link_card_id",
            message="runtime card link requires integer id",
            path=(*path, "id"),
            raw_value=card_id,
        )
        return None
    if serial is not None and (
        isinstance(serial, bool) or not isinstance(serial, int)
    ):
        _link_issue(
            issues,
            code="invalid_link_card_serial",
            message="runtime card serial must be an integer or null",
            path=(*path, "serial"),
            raw_value=serial,
        )
        serial = None
    if player_index is not None and (
        isinstance(player_index, bool)
        or not isinstance(player_index, int)
    ):
        _link_issue(
            issues,
            code="invalid_link_player_index",
            message="runtime card playerIndex must be an integer or null",
            path=(*path, "playerIndex"),
            raw_value=player_index,
        )
        player_index = None
    return CardReference(
        card_id=card_id,
        serial=serial,
        player_index=(
            decode_player_index(player_index)
            if player_index is not None
            else None
        ),
    )


def _reference(value: CardInstance | PokemonInPlay | None) -> CardReference | None:
    if value is None:
        return None
    if isinstance(value, PokemonInPlay):
        return CardReference(
            card_id=value.card_id,
            serial=value.serial,
            player_index=value.player_index,
        )
    return value.reference


def _player_index(
    snapshot: GameSnapshot,
    value: WirePlayerIndex | None,
    *,
    default_to_decision_player: bool,
) -> WirePlayerIndex | None:
    if value is not None:
        return value
    return (
        snapshot.decision_player_index
        if default_to_decision_player
        else None
    )


def _pokemon_at(
    snapshot: GameSnapshot,
    area: Any,
    index: int | None,
    player_index: WirePlayerIndex | None,
    *,
    default_to_decision_player: bool = False,
) -> PokemonInPlay | None:
    if index is None:
        return None
    owner = _player_index(
        snapshot,
        player_index,
        default_to_decision_player=default_to_decision_player,
    )
    if owner not in (0, 1):
        return None
    player = snapshot.player(owner)
    if area == AreaType.ACTIVE and 0 <= index < len(player.active_slots):
        return player.active_slots[index]
    if area == AreaType.BENCH and 0 <= index < len(player.bench):
        return player.bench[index]
    return None


def _card_at(
    snapshot: GameSnapshot,
    area: Any,
    index: int | None,
    player_index: WirePlayerIndex | None = None,
    *,
    default_to_decision_player: bool = False,
) -> CardReference | None:
    if index is None:
        return None
    pokemon = _pokemon_at(
        snapshot,
        area,
        index,
        player_index,
        default_to_decision_player=default_to_decision_player,
    )
    if pokemon is not None:
        return _reference(pokemon)
    owner = _player_index(
        snapshot,
        player_index,
        default_to_decision_player=default_to_decision_player,
    )
    if owner not in (0, 1):
        return None
    player = snapshot.player(owner)
    slots: Sequence[CardInstance | None] | None
    if area == AreaType.HAND:
        slots = player.hand
    elif area == AreaType.DECK:
        slots = player.deck
    elif area == AreaType.DISCARD:
        slots = player.discard
    elif area == AreaType.PRIZE:
        slots = player.prize
    elif area == AreaType.STADIUM:
        slots = snapshot.stadium
    elif area == AreaType.LOOKING:
        slots = snapshot.looking
    else:
        slots = None
    if slots is None or index < 0 or index >= len(slots):
        return None
    return _reference(slots[index])


def _attached_card_at(
    snapshot: GameSnapshot,
    *,
    area: Any,
    area_index: int | None,
    player_index: WirePlayerIndex | None,
    attachment_index: int | None,
    kind: ComponentKind,
    default_to_decision_player: bool = False,
) -> CardReference | None:
    if attachment_index is None:
        return None
    pokemon = _pokemon_at(
        snapshot,
        area,
        area_index,
        player_index,
        default_to_decision_player=default_to_decision_player,
    )
    if pokemon is None:
        return None
    slots = (
        pokemon.energy_cards
        if kind == ComponentKind.ATTACH_EFFECT
        else pokemon.tools
    )
    if attachment_index < 0 or attachment_index >= len(slots):
        return None
    return _reference(slots[attachment_index])


def _not_applicable(
    *,
    role: LinkRole,
    path: LinkPath,
) -> DefinitionLink:
    return DefinitionLink(
        role=role,
        status=LinkStatus.NOT_APPLICABLE,
        path=path,
    )


def _required_option_player_issue(
    *,
    player_index: WirePlayerIndex | None,
    path: LinkPath,
) -> LinkIssue | None:
    if player_index is None:
        return LinkIssue(
            code="missing_required_option_player_index",
            message=(
                "CABT option type requires playerIndex; positional "
                "resolution cannot default to the decision player"
            ),
            path=(*path, "playerIndex"),
        )
    if (
        isinstance(player_index, bool)
        or player_index not in (0, 1)
    ):
        return LinkIssue(
            code="invalid_option_player_index",
            message="CABT option playerIndex must identify player 0 or 1",
            path=(*path, "playerIndex"),
            raw_value=player_index,
        )
    return None


def _resolve_card_components(
    *,
    index: DefinitionLinkIndex | None,
    role: LinkRole,
    path: LinkPath,
    runtime_card: CardReference | None,
    definition_card_id: int | None = None,
    kinds: frozenset[ComponentKind] | None = None,
    require_effect: bool = False,
    component_expected: bool = False,
    include_components: bool = True,
    missing_identity_is_issue: bool = True,
    evidence: tuple[LinkEvidence, ...] = (),
    unresolved_code: str = "unresolved_component_link",
) -> DefinitionLink:
    card_id = (
        definition_card_id
        if definition_card_id is not None
        else runtime_card.card_id
        if runtime_card is not None
        else None
    )
    local_issues: list[LinkIssue] = []
    if card_id is None:
        if missing_identity_is_issue:
            _link_issue(
                local_issues,
                code="missing_link_card_identity",
                message="CABT did not expose a card identity for this link",
                path=path,
            )
        return DefinitionLink(
            role=role,
            status=LinkStatus.UNRESOLVED,
            path=path,
            runtime_card=runtime_card,
            evidence=evidence,
            issues=tuple(local_issues),
        )
    if index is None:
        return DefinitionLink(
            role=role,
            status=LinkStatus.UNRESOLVED,
            path=path,
            runtime_card=runtime_card,
            definition_card_id=card_id,
            evidence=evidence,
        )
    if card_id not in index.cards:
        _link_issue(
            local_issues,
            code="unknown_definition_card_id",
            message="runtime card id has no static CardDefinition",
            path=path,
            raw_value=card_id,
        )
        return DefinitionLink(
            role=role,
            status=LinkStatus.UNRESOLVED,
            path=path,
            runtime_card=runtime_card,
            definition_card_id=card_id,
            evidence=evidence,
            issues=tuple(local_issues),
        )
    candidates = (
        index.components(
            card_id,
            kinds=kinds,
            require_effect=require_effect,
        )
        if include_components
        else ()
    )
    if len(candidates) == 1:
        status = LinkStatus.EXACT
    elif len(candidates) > 1:
        status = LinkStatus.AMBIGUOUS
    elif component_expected:
        status = LinkStatus.UNRESOLVED
        _link_issue(
            local_issues,
            code=unresolved_code,
            message=(
                "the card is exact, but no compatible definition "
                "component exists"
            ),
            path=path,
            raw_value={
                "card_id": card_id,
                "kinds": (
                    sorted(kind.value for kind in kinds)
                    if kinds is not None
                    else None
                ),
            },
        )
    else:
        status = LinkStatus.CARD_ONLY
    return DefinitionLink(
        role=role,
        status=status,
        path=path,
        runtime_card=runtime_card,
        definition_card_id=card_id,
        candidates=candidates,
        evidence=evidence,
        issues=tuple(local_issues),
    )


def _resolve_attack(
    *,
    index: DefinitionLinkIndex | None,
    role: LinkRole,
    path: LinkPath,
    attack_id: int | None,
    runtime_card: CardReference | None,
    evidence: tuple[LinkEvidence, ...],
) -> DefinitionLink:
    local_issues: list[LinkIssue] = []
    if attack_id is None:
        _link_issue(
            local_issues,
            code="missing_attack_id",
            message="CABT attack link has no attackId",
            path=path,
        )
    elif index is not None and attack_id in index.attacks_by_id:
        candidate = index.attacks_by_id[attack_id]
        return DefinitionLink(
            role=role,
            status=LinkStatus.EXACT,
            path=path,
            runtime_card=runtime_card,
            definition_card_id=candidate.reference.card_id,
            candidates=(candidate,),
            evidence=evidence,
        )
    elif index is not None:
        _link_issue(
            local_issues,
            code="unknown_attack_id",
            message="CABT attackId has no AttackDefinition",
            path=path,
            raw_value=attack_id,
        )
    return DefinitionLink(
        role=role,
        status=LinkStatus.UNRESOLVED,
        path=path,
        runtime_card=runtime_card,
        definition_card_id=(
            runtime_card.card_id if runtime_card is not None else None
        ),
        evidence=evidence,
        issues=tuple(local_issues),
    )


def _resolve_option(
    option: LegalActionOption,
    *,
    snapshot: GameSnapshot | None,
    prompt: SelectionPrompt,
    index: DefinitionLinkIndex | None,
) -> DefinitionLink:
    path = ("select", "option", option.choice_index)
    role = LinkRole.OPTION_SUBJECT
    if isinstance(option, AttackOption):
        decision_player = (
            snapshot.decision_player if snapshot is not None else None
        )
        runtime_card = (
            _reference(decision_player.active)
            if decision_player is not None
            else None
        )
        return _resolve_attack(
            index=index,
            role=role,
            path=path,
            attack_id=option.attack_id,
            runtime_card=runtime_card,
            evidence=(
                LinkEvidence.ATTACK_ID,
                LinkEvidence.COMPONENT_ORDER,
            ),
        )
    if isinstance(option, SkillOption):
        runtime_card = CardReference(
            card_id=option.card_id,
            serial=option.serial,
        )
        return _resolve_card_components(
            index=index,
            role=role,
            path=path,
            runtime_card=runtime_card,
            kinds=frozenset(
                {
                    ComponentKind.ABILITY,
                    ComponentKind.PLAY_EFFECT,
                    ComponentKind.ATTACH_EFFECT,
                }
            ),
            component_expected=True,
            evidence=(
                LinkEvidence.CARD_ID,
                LinkEvidence.CARD_SERIAL,
                LinkEvidence.COMPONENT_ORDER,
            ),
            unresolved_code="skill_option_has_no_skill_component",
        )
    if option.option_type in OPTION_EXPLICIT_PLAYER_INDEX_TYPES:
        player_issue = _required_option_player_issue(
            player_index=getattr(option, "player_index", None),
            path=path,
        )
        if player_issue is not None:
            return DefinitionLink(
                role=LinkRole.OPTION_TARGET,
                status=LinkStatus.UNRESOLVED,
                path=path,
                issues=(player_issue,),
            )
    if (
        isinstance(option, CardOption)
        and option.area == AreaType.DECK
        and prompt.deck is not None
        and option.area_index is not None
        and 0 <= option.area_index < len(prompt.deck)
        and isinstance(prompt.deck[option.area_index], Mapping)
    ):
        deck_issues: list[LinkIssue] = []
        runtime_card = _runtime_card_from_mapping(
            prompt.deck[option.area_index],
            path=("select", "deck", option.area_index),
            issues=deck_issues,
        )
        result = _resolve_card_components(
            index=index,
            role=LinkRole.OPTION_TARGET,
            path=path,
            runtime_card=runtime_card,
            include_components=False,
            evidence=(
                LinkEvidence.AREA_INDEX,
                LinkEvidence.CARD_ID,
                LinkEvidence.CARD_SERIAL,
            ),
            missing_identity_is_issue=False,
        )
        if deck_issues:
            result = replace(
                result,
                issues=(*result.issues, *deck_issues),
            )
        return result
    if snapshot is None:
        return DefinitionLink(
            role=role,
            status=LinkStatus.UNRESOLVED,
            path=path,
        )
    if isinstance(option, AbilityOption):
        runtime_card = _card_at(
            snapshot,
            option.area,
            option.area_index,
            default_to_decision_player=True,
        )
        # CABT exposes Stadium activations through OptionType.Ability even
        # though the printed component is represented as a Trainer play
        # effect; skills[] itself exposes no SkillType to distinguish them.
        ability_kinds = (
            frozenset(
                {
                    ComponentKind.ABILITY,
                    ComponentKind.PLAY_EFFECT,
                }
            )
            if option.area == AreaType.STADIUM
            else frozenset({ComponentKind.ABILITY})
        )
        return _resolve_card_components(
            index=index,
            role=role,
            path=path,
            runtime_card=runtime_card,
            kinds=ability_kinds,
            component_expected=True,
            evidence=(
                LinkEvidence.AREA_INDEX,
                LinkEvidence.COMPONENT_ORDER,
            ),
            unresolved_code="ability_option_has_no_ability_component",
        )
    if isinstance(option, PlayOption):
        runtime_card = _card_at(
            snapshot,
            AreaType.HAND,
            option.hand_index,
            default_to_decision_player=True,
        )
        return _resolve_card_components(
            index=index,
            role=role,
            path=path,
            runtime_card=runtime_card,
            kinds=frozenset({ComponentKind.PLAY_EFFECT}),
            evidence=(
                LinkEvidence.AREA_INDEX,
                LinkEvidence.COMPONENT_ORDER,
            ),
        )
    if isinstance(option, AttachOption):
        runtime_card = _card_at(
            snapshot,
            option.card_area,
            option.card_index,
            default_to_decision_player=True,
        )
        return _resolve_card_components(
            index=index,
            role=role,
            path=path,
            runtime_card=runtime_card,
            kinds=frozenset({ComponentKind.ATTACH_EFFECT}),
            evidence=(
                LinkEvidence.AREA_INDEX,
                LinkEvidence.COMPONENT_ORDER,
            ),
        )
    if isinstance(option, EvolveOption):
        runtime_card = _card_at(
            snapshot,
            option.evolution_area,
            option.evolution_index,
            default_to_decision_player=True,
        )
        return _resolve_card_components(
            index=index,
            role=role,
            path=path,
            runtime_card=runtime_card,
            include_components=False,
            evidence=(LinkEvidence.AREA_INDEX,),
        )
    if isinstance(option, DiscardOption):
        runtime_card = _card_at(
            snapshot,
            option.area,
            option.area_index,
            default_to_decision_player=True,
        )
        return _resolve_card_components(
            index=index,
            role=role,
            path=path,
            runtime_card=runtime_card,
            include_components=False,
            evidence=(LinkEvidence.AREA_INDEX,),
        )
    if isinstance(option, ToolCardOption):
        runtime_card = _attached_card_at(
            snapshot,
            area=option.area,
            area_index=option.area_index,
            player_index=option.player_index,
            attachment_index=option.tool_index,
            kind=ComponentKind.CARD_RULE,
        )
        role = LinkRole.OPTION_TARGET
    elif isinstance(option, EnergyCardOption):
        runtime_card = _attached_card_at(
            snapshot,
            area=option.area,
            area_index=option.area_index,
            player_index=option.player_index,
            attachment_index=option.energy_index,
            kind=ComponentKind.ATTACH_EFFECT,
        )
        role = LinkRole.OPTION_TARGET
    elif isinstance(option, EnergyOption):
        runtime_card = _attached_card_at(
            snapshot,
            area=option.area,
            area_index=option.area_index,
            player_index=option.player_index,
            attachment_index=option.energy_index,
            kind=ComponentKind.ATTACH_EFFECT,
        )
        role = LinkRole.OPTION_TARGET
    elif isinstance(option, CardOption):
        runtime_card = _card_at(
            snapshot,
            option.area,
            option.area_index,
            option.player_index,
        )
        role = LinkRole.OPTION_TARGET
    else:
        return _not_applicable(role=role, path=path)
    result = _resolve_card_components(
        index=index,
        role=role,
        path=path,
        runtime_card=runtime_card,
        include_components=False,
        evidence=(LinkEvidence.AREA_INDEX,),
        missing_identity_is_issue=False,
    )
    return result


def _resolve_option_target(
    option: LegalActionOption,
    *,
    snapshot: GameSnapshot | None,
    index: DefinitionLinkIndex | None,
) -> DefinitionLink | None:
    if not isinstance(option, (AttachOption, EvolveOption)):
        return None
    path = ("select", "option", option.choice_index, "inPlayIndex")
    if snapshot is None:
        return DefinitionLink(
            role=LinkRole.OPTION_TARGET,
            status=LinkStatus.UNRESOLVED,
            path=path,
        )
    runtime_card = _card_at(
        snapshot,
        option.in_play_area,
        option.in_play_index,
        default_to_decision_player=True,
    )
    return _resolve_card_components(
        index=index,
        role=LinkRole.OPTION_TARGET,
        path=path,
        runtime_card=runtime_card,
        include_components=False,
        evidence=(LinkEvidence.AREA_INDEX,),
    )


def _energy_unit_selection(
    option: LegalActionOption,
    *,
    snapshot: GameSnapshot | None,
) -> EnergyUnitSelection | None:
    if not isinstance(option, EnergyOption):
        return None
    path = ("select", "option", option.choice_index)
    player_issue = _required_option_player_issue(
        player_index=option.player_index,
        path=path,
    )
    evidence: list[LinkEvidence] = []
    if option.energy_index is not None:
        evidence.append(LinkEvidence.ENERGY_UNIT_INDEX)
    if option.count is not None:
        evidence.append(LinkEvidence.ENERGY_UNIT_COUNT)
    if snapshot is None or player_issue is not None:
        return EnergyUnitSelection(
            host=None,
            energy_index=option.energy_index,
            count=option.count,
            effective_type=None,
            evidence=tuple(evidence),
            issues=(() if player_issue is None else (player_issue,)),
        )
    pokemon = _pokemon_at(
        snapshot,
        option.area,
        option.area_index,
        option.player_index,
    )
    host = _reference(pokemon)
    effective_type: WireEnergyType | None = None
    issues: list[LinkIssue] = []
    if pokemon is not None and option.energy_index is not None:
        if not 0 <= option.energy_index < len(pokemon.energy_cards):
            _link_issue(
                issues,
                code="invalid_attached_energy_index",
                message=(
                    "EnergyOption.energyIndex is outside the host Pokémon's "
                    "attached Energy-card list"
                ),
                path=(*path, "energyIndex"),
                raw_value={
                    "energy_index": option.energy_index,
                    "attached_energy_count": len(pokemon.energy_cards),
                },
            )
        elif len(pokemon.energies) == len(pokemon.energy_cards):
            # CABT's energyIndex counts physical attached Energy cards,
            # whereas current.energies repeats a type by its effective count.
            # Direct indexing is sound only when every card contributes one.
            effective_type = pokemon.energies[option.energy_index]
    return EnergyUnitSelection(
        host=host,
        energy_index=option.energy_index,
        count=option.count,
        effective_type=effective_type,
        evidence=(
            LinkEvidence.AREA_INDEX,
            *evidence,
        ),
        issues=tuple(issues),
    )


def _resolve_option_links(
    option: LegalActionOption,
    *,
    snapshot: GameSnapshot | None,
    prompt: SelectionPrompt,
    index: DefinitionLinkIndex | None,
) -> OptionDefinitionLink:
    primary = _resolve_option(
        option,
        snapshot=snapshot,
        prompt=prompt,
        index=index,
    )
    target = _resolve_option_target(
        option,
        snapshot=snapshot,
        index=index,
    )
    return OptionDefinitionLink(
        choice_index=option.choice_index,
        links=(primary,) if target is None else (primary, target),
        energy_selection=_energy_unit_selection(
            option,
            snapshot=snapshot,
        ),
    )


def _resolve_prompt_cards(
    prompt: SelectionPrompt | None,
    events: tuple[ObservedEvent, ...],
    *,
    index: DefinitionLinkIndex | None,
) -> tuple[DefinitionLink | None, DefinitionLink | None, list[LinkIssue]]:
    if prompt is None:
        return None, None, []
    parsing_issues: list[LinkIssue] = []
    context_card = _runtime_card_from_mapping(
        prompt.context_card,
        path=("select", "contextCard"),
        issues=parsing_issues,
    )
    effect_card = _runtime_card_from_mapping(
        prompt.effect,
        path=("select", "effect"),
        issues=parsing_issues,
    )
    context_matches_effect = (
        context_card is not None
        and effect_card is not None
        and context_card.card_id == effect_card.card_id
        and (
            context_card.serial is None
            or effect_card.serial is None
            or context_card.serial == effect_card.serial
        )
    )
    context_implies_skill_source = (
        prompt.context in {SelectContext.ACTIVATE, SelectContext.FIRST_EFFECT}
        and context_matches_effect
    )
    context_link = (
        _resolve_card_components(
            index=index,
            role=LinkRole.PROMPT_CONTEXT,
            path=("select", "contextCard"),
            runtime_card=context_card,
            kinds=(
                frozenset(
                    {
                        ComponentKind.ABILITY,
                        ComponentKind.PLAY_EFFECT,
                        ComponentKind.ATTACH_EFFECT,
                    }
                )
                if context_implies_skill_source
                else None
            ),
            require_effect=context_implies_skill_source,
            component_expected=context_implies_skill_source,
            include_components=context_implies_skill_source,
            evidence=(
                LinkEvidence.CONTEXT_CARD,
                *(
                    (LinkEvidence.EFFECT_CARD, LinkEvidence.COMPONENT_ORDER)
                    if context_implies_skill_source
                    else ()
                ),
            ),
        )
        if context_card is not None
        else None
    )

    effect_link: DefinitionLink | None = None
    if effect_card is not None:
        matching_attack = next(
            (
                event
                for event in reversed(events)
                if isinstance(event, AttackEvent)
                and event.card.card_id == effect_card.card_id
                and (
                    effect_card.serial is None
                    or event.card.serial == effect_card.serial
                )
            ),
            None,
        )
        if matching_attack is not None:
            effect_link = _resolve_attack(
                index=index,
                role=LinkRole.PROMPT_EFFECT,
                path=("select", "effect"),
                attack_id=matching_attack.attack_id,
                runtime_card=effect_card,
                evidence=(
                    LinkEvidence.EFFECT_CARD,
                    LinkEvidence.EVENT_ATTACK_ID,
                    LinkEvidence.COMPONENT_ORDER,
                ),
            )
        elif context_implies_skill_source:
            effect_link = _resolve_card_components(
                index=index,
                role=LinkRole.PROMPT_EFFECT,
                path=("select", "effect"),
                runtime_card=effect_card,
                kinds=frozenset(
                    {
                        ComponentKind.ABILITY,
                        ComponentKind.PLAY_EFFECT,
                        ComponentKind.ATTACH_EFFECT,
                    }
                ),
                require_effect=True,
                component_expected=True,
                evidence=(
                    LinkEvidence.EFFECT_CARD,
                    LinkEvidence.CONTEXT_CARD,
                    LinkEvidence.COMPONENT_ORDER,
                ),
            )
        else:
            effect_link = _resolve_card_components(
                index=index,
                role=LinkRole.PROMPT_EFFECT,
                path=("select", "effect"),
                runtime_card=effect_card,
                require_effect=True,
                component_expected=True,
                evidence=(
                    LinkEvidence.EFFECT_CARD,
                    LinkEvidence.COMPONENT_ORDER,
                ),
            )
    return context_link, effect_link, parsing_issues


def _resolve_event(
    event: ObservedEvent,
    *,
    index: DefinitionLinkIndex | None,
) -> DefinitionLink:
    path = ("logs", event.sequence_index)
    if isinstance(event, AttackEvent):
        return _resolve_attack(
            index=index,
            role=LinkRole.EVENT_SOURCE,
            path=path,
            attack_id=event.attack_id,
            runtime_card=event.card,
            evidence=(
                LinkEvidence.EVENT_CARD,
                LinkEvidence.EVENT_ATTACK_ID,
                LinkEvidence.COMPONENT_ORDER,
            ),
        )
    if isinstance(event, PlayEvent):
        return _resolve_card_components(
            index=index,
            role=LinkRole.EVENT_SOURCE,
            path=path,
            runtime_card=event.card,
            kinds=frozenset({ComponentKind.PLAY_EFFECT}),
            evidence=(
                LinkEvidence.EVENT_CARD,
                LinkEvidence.COMPONENT_ORDER,
            ),
        )
    if isinstance(event, AttachEvent):
        return _resolve_card_components(
            index=index,
            role=LinkRole.EVENT_SOURCE,
            path=path,
            runtime_card=event.card,
            kinds=frozenset({ComponentKind.ATTACH_EFFECT}),
            evidence=(
                LinkEvidence.EVENT_CARD,
                LinkEvidence.COMPONENT_ORDER,
            ),
        )
    if isinstance(event, (EvolveEvent, DevolveEvent, MoveAttachedEvent)):
        return _resolve_card_components(
            index=index,
            role=LinkRole.EVENT_SOURCE,
            path=path,
            runtime_card=event.card,
            include_components=False,
            evidence=(LinkEvidence.EVENT_CARD,),
        )
    return _not_applicable(role=LinkRole.EVENT_SOURCE, path=path)


def _resolve_event_relation(
    runtime_card: CardReference,
    *,
    sequence_index: int,
    role: LinkRole,
    evidence: LinkEvidence,
    index: DefinitionLinkIndex | None,
) -> DefinitionLink:
    return _resolve_card_components(
        index=index,
        role=role,
        path=("logs", sequence_index, role.value),
        runtime_card=runtime_card,
        include_components=False,
        evidence=(evidence,),
    )


def _resolve_event_links(
    event: ObservedEvent,
    *,
    index: DefinitionLinkIndex | None,
) -> EventDefinitionLink:
    links = [_resolve_event(event, index=index)]
    if isinstance(event, (AttachEvent, EvolveEvent, DevolveEvent)):
        links.append(
            _resolve_event_relation(
                event.target,
                sequence_index=event.sequence_index,
                role=LinkRole.EVENT_TARGET,
                evidence=LinkEvidence.EVENT_TARGET,
                index=index,
            )
        )
    elif isinstance(event, MoveAttachedEvent):
        links.extend(
            (
                _resolve_event_relation(
                    event.before,
                    sequence_index=event.sequence_index,
                    role=LinkRole.EVENT_BEFORE,
                    evidence=LinkEvidence.EVENT_BEFORE,
                    index=index,
                ),
                _resolve_event_relation(
                    event.after,
                    sequence_index=event.sequence_index,
                    role=LinkRole.EVENT_AFTER,
                    evidence=LinkEvidence.EVENT_AFTER,
                    index=index,
                ),
            )
        )
    return EventDefinitionLink(
        sequence_index=event.sequence_index,
        links=tuple(links),
    )


def resolve_observation_links(
    *,
    snapshot: GameSnapshot | None,
    prompt: SelectionPrompt | None,
    events: tuple[ObservedEvent, ...],
    definition_index: DefinitionLinkIndex | None,
) -> ObservationLinks:
    """Resolve all linkable identities without converting ambiguity to guesses."""

    context_link, effect_link, parsing_issues = _resolve_prompt_cards(
        prompt,
        events,
        index=definition_index,
    )
    options = tuple(
        _resolve_option_links(
            option,
            snapshot=snapshot,
            prompt=prompt,
            index=definition_index,
        )
        for option in (prompt.options if prompt is not None else ())
    )
    events_links = tuple(
        _resolve_event_links(
            event,
            index=definition_index,
        )
        for event in events
    )
    all_issues = list(parsing_issues)
    for link in (context_link, effect_link):
        if link is not None:
            all_issues.extend(link.issues)
    for item in options:
        for link in item.links:
            all_issues.extend(link.issues)
        if item.energy_selection is not None:
            all_issues.extend(item.energy_selection.issues)
    for item in events_links:
        for link in item.links:
            all_issues.extend(link.issues)
    return ObservationLinks(
        catalog_fingerprint=(
            definition_index.catalog_fingerprint
            if definition_index is not None
            else None
        ),
        link_fingerprint=(
            definition_index.link_fingerprint
            if definition_index is not None
            else None
        ),
        definition_fingerprint=(
            definition_index.definition_fingerprint
            if definition_index is not None
            else None
        ),
        prompt_context=context_link,
        prompt_effect=effect_link,
        options=options,
        events=events_links,
        issues=tuple(all_issues),
    )


__all__ = [
    "ComponentCandidate",
    "DefinitionLink",
    "DefinitionLinkIndex",
    "DefinitionLinkIndexError",
    "EnergyUnitSelection",
    "EventDefinitionLink",
    "LinkEvidence",
    "LinkIssue",
    "LinkRole",
    "LinkStatus",
    "ObservationLinks",
    "OptionDefinitionLink",
    "build_definition_link_index",
    "resolve_observation_links",
]
