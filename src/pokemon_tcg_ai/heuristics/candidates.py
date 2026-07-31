"""Neutral legal candidate construction for heuristic planning.

A candidate is a complete, ordered CABT selection tuple.  This module does
not score choices and does not import the retained policy package.  It joins
the canonical prompt with neutral definition links so later planners can
reason about stable subjects, targets, mechanic roles, and Effect IR IDs.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

from ..actions import (
    ActionOption,
    SelectionPrompt,
    UnknownOption,
)
from ..component_identity import ComponentReference
from ..effects.ir import canonical_json
from ..links import DefinitionLink, LinkStatus
from ..observation import ParsedObservation
from .contracts import DeckProfile, MechanicRole


CANDIDATE_SCHEMA_VERSION = "candidate-selection.v1"
CANDIDATE_GENERATOR_VERSION = "candidate-generator.v1"

# A prompt-specific proposal: a complete ordered selection tuple plus a
# stable machine-readable reason for proposing it.
SelectionProposal: TypeAlias = tuple[tuple[int, ...], str]
SelectionProposer: TypeAlias = Callable[
    ["ParsedObservation"],
    Iterable[SelectionProposal],
]


class CandidateGenerationError(ValueError):
    """Raised when a legal candidate set cannot be constructed safely."""


class CandidateGenerationMode(str, Enum):
    EXHAUSTIVE = "exhaustive"
    BOUNDED = "bounded"


@dataclass(frozen=True, kw_only=True)
class StableEntityReference:
    """Prompt-independent identity evidence for a candidate entity.

    A missing serial means the reference identifies a definition or a
    partially observed entity, not a unique physical copy.  Component
    references remain definition-level identities.
    """

    card_id: int | None
    serial: int | None
    player_index: int | None
    component_references: tuple[ComponentReference, ...] = ()
    link_status: LinkStatus = LinkStatus.UNRESOLVED

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "component_references",
            tuple(
                sorted(
                    set(self.component_references),
                    key=lambda reference: reference.stable_id,
                )
            ),
        )

    @property
    def stable_id(self) -> str:
        payload = {
            "card_id": self.card_id,
            "serial": self.serial,
            "player_index": self.player_index,
            "components": [
                reference.stable_id
                for reference in self.component_references
            ],
        }
        return hashlib.sha256(
            canonical_json(payload).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True, kw_only=True)
class CandidateSelection:
    """One complete legal selection for exactly one prompt instance."""

    selected_indices: tuple[int, ...]
    prompt_fingerprint: str
    candidate_id: str
    role_tags: tuple[str, ...]
    subject_references: tuple[StableEntityReference, ...]
    target_references: tuple[StableEntityReference, ...]
    source_components: tuple[ComponentReference, ...]
    semantic_effect_ids: tuple[str, ...]
    generation_reasons: tuple[str, ...]
    generation_confidence: float
    unknown_semantics: bool
    schema_version: str = CANDIDATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.prompt_fingerprint:
            raise ValueError("candidate prompt_fingerprint must not be empty")
        if not self.candidate_id:
            raise ValueError("candidate_id must not be empty")
        if any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in self.selected_indices
        ):
            raise ValueError("selected_indices must contain only integers")
        if (
            isinstance(self.generation_confidence, bool)
            or not isinstance(self.generation_confidence, (int, float))
            or not 0.0 <= float(self.generation_confidence) <= 1.0
        ):
            raise ValueError("generation_confidence must be in [0, 1]")
        object.__setattr__(
            self,
            "role_tags",
            tuple(sorted(set(self.role_tags))),
        )
        object.__setattr__(
            self,
            "source_components",
            tuple(
                sorted(
                    set(self.source_components),
                    key=lambda reference: reference.stable_id,
                )
            ),
        )
        object.__setattr__(
            self,
            "semantic_effect_ids",
            tuple(sorted(set(self.semantic_effect_ids))),
        )
        object.__setattr__(
            self,
            "generation_reasons",
            tuple(sorted(set(self.generation_reasons))),
        )
        object.__setattr__(
            self,
            "generation_confidence",
            float(self.generation_confidence),
        )


@dataclass(frozen=True, kw_only=True)
class CandidateDrop:
    candidate_id: str
    selected_indices: tuple[int, ...]
    reason: str
    role_tags: tuple[str, ...]
    unknown_semantics: bool


@dataclass(frozen=True, kw_only=True)
class CandidateRetentionReport:
    input_count: int
    retained_candidate_ids: tuple[str, ...]
    protected_candidate_ids: tuple[str, ...]
    covered_roles: tuple[str, ...]
    dropped: tuple[CandidateDrop, ...]
    requested_limit: int
    effective_count: int


@dataclass(frozen=True, kw_only=True)
class CandidateGenerationReport:
    prompt_fingerprint: str
    mode: CandidateGenerationMode
    legal_selection_count: int
    proposed_count: int
    returned_count: int
    fallback_candidate_id: str
    offline_exhaustive: bool
    dropped: tuple[CandidateDrop, ...]
    generator_version: str = CANDIDATE_GENERATOR_VERSION


@dataclass(frozen=True, kw_only=True)
class CandidateGenerationResult:
    candidates: tuple[CandidateSelection, ...]
    report: CandidateGenerationReport

    @property
    def fallback_candidate(self) -> CandidateSelection:
        return next(
            candidate
            for candidate in self.candidates
            if candidate.candidate_id == self.report.fallback_candidate_id
        )


@dataclass(frozen=True, kw_only=True)
class CandidateRecallReport:
    optimal_candidate_ids: tuple[str, ...]
    retained_optimal_ids: tuple[str, ...]
    missing_optimal_ids: tuple[str, ...]
    any_optimal_retained: bool
    optimal_fraction_retained: float


@dataclass(frozen=True, kw_only=True)
class CandidateGenerationConfig:
    """Combinatoric and audit bounds for generic generation.

    ``proposers`` are prompt-specific proposal functions (design-doc
    candidate-generation step 2): each receives the parsed observation and
    yields ``(selected_indices, reason)`` pairs.  Their proposals are seeded
    ahead of the structural filler and are exempt from the proposal limit,
    so oracle- or planner-driven selections (terminal-winning,
    forced-survival, joint discard sets) are never crowded out in bounded
    mode.  Invalid proposals are skipped by prompt validation.
    """

    exhaustive_threshold: int = 256
    proposal_limit: int = 64
    retention_limit: int | None = None
    offline_exhaustive: bool = False
    offline_exhaustive_limit: int = 100_000
    proposers: tuple[SelectionProposer, ...] = ()

    def __post_init__(self) -> None:
        for name, value in (
            ("exhaustive_threshold", self.exhaustive_threshold),
            ("proposal_limit", self.proposal_limit),
            ("offline_exhaustive_limit", self.offline_exhaustive_limit),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.retention_limit is not None and (
            isinstance(self.retention_limit, bool)
            or not isinstance(self.retention_limit, int)
            or self.retention_limit < 1
        ):
            raise ValueError(
                "retention_limit must be a positive integer or None"
            )


def prompt_fingerprint(
    value: ParsedObservation | SelectionPrompt,
) -> str:
    """Return a deterministic identity for one observable prompt instance."""

    if isinstance(value, ParsedObservation):
        prompt = value.actionable_prompt
        if prompt is None:
            raise CandidateGenerationError(
                "candidate generation requires an actionable prompt"
            )
        payload = {
            "schema": CANDIDATE_SCHEMA_VERSION,
            "observation": value.raw,
            "prompt": prompt.raw,
            "protocol_schema": prompt.protocol_schema_version,
            "protocol_fingerprint": prompt.protocol_fingerprint,
            "definition_links": {
                "catalog": value.definition_links.catalog_fingerprint,
                "links": value.definition_links.link_fingerprint,
                "definitions": value.definition_links.definition_fingerprint,
            },
        }
    else:
        prompt = value
        if not prompt.is_actionable:
            raise CandidateGenerationError(
                "candidate generation requires an actionable prompt"
            )
        payload = {
            "schema": CANDIDATE_SCHEMA_VERSION,
            "prompt": prompt.raw,
            "protocol_schema": prompt.protocol_schema_version,
            "protocol_fingerprint": prompt.protocol_fingerprint,
        }
    return hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()


def candidate_id(
    prompt_identity: str,
    selected_indices: Sequence[int],
) -> str:
    """Build a stable trace identity without canonicalizing tuple order."""

    payload = {
        "schema": CANDIDATE_SCHEMA_VERSION,
        "prompt_fingerprint": prompt_identity,
        "selected_indices": list(selected_indices),
    }
    digest = hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()
    return f"candidate:{digest}"


def deterministic_fallback_selection(
    prompt: SelectionPrompt,
) -> tuple[int, ...]:
    """Return the neutral deterministic emergency selection.

    This mirrors the public fallback behavior without importing a policy
    module.  The result is validated before it can enter a candidate set.
    """

    option_count = len(prompt.options)
    maximum = prompt.max_count
    if option_count == 0 or maximum is None or maximum <= 0:
        selected: tuple[int, ...] = ()
    else:
        minimum = max(0, prompt.min_count or 0)
        count = min(max(minimum, 1), maximum, option_count)
        selected = tuple(range(count))
    issues = prompt.validate_selection(selected)
    if issues:
        raise CandidateGenerationError(
            "deterministic fallback does not validate: "
            + ", ".join(issue.code for issue in issues)
        )
    return selected


def legal_selection_count(prompt: SelectionPrompt) -> int:
    """Count ordered, duplicate-free legal tuples without enumerating them."""

    minimum, maximum = _selection_bounds(prompt)
    option_count = len(prompt.options)
    return sum(
        math.perm(option_count, count)
        for count in range(minimum, maximum + 1)
    )


def _selection_bounds(prompt: SelectionPrompt) -> tuple[int, int]:
    if prompt.min_count is None or prompt.max_count is None:
        raise CandidateGenerationError(
            "actionable prompt is missing selection bounds"
        )
    minimum = max(0, prompt.min_count)
    maximum = min(prompt.max_count, len(prompt.options))
    if minimum > maximum:
        raise CandidateGenerationError(
            f"invalid selection bounds {minimum}..{maximum}"
        )
    return minimum, maximum


def _all_legal_selections(
    prompt: SelectionPrompt,
) -> tuple[tuple[int, ...], ...]:
    minimum, maximum = _selection_bounds(prompt)
    indexes = range(len(prompt.options))
    return tuple(
        selection
        for count in range(minimum, maximum + 1)
        for selection in itertools.permutations(indexes, count)
    )


def _bounded_selection_proposals(
    prompt: SelectionPrompt,
    *,
    fallback: tuple[int, ...],
    limit: int,
    seeded: tuple[SelectionProposal, ...] = (),
) -> tuple[
    tuple[tuple[int, ...], ...],
    Mapping[tuple[int, ...], tuple[str, ...]],
]:
    """Propose a deterministic, option-covering subset of legal tuples."""

    minimum, maximum = _selection_bounds(prompt)
    option_count = len(prompt.options)
    proposals: dict[tuple[int, ...], set[str]] = {}

    def add(
        selection: tuple[int, ...],
        reason: str,
        *,
        always: bool = False,
    ) -> None:
        if (
            not always
            and len(proposals) >= limit
            and selection not in proposals
        ):
            return
        if prompt.validate_selection(selection):
            return
        proposals.setdefault(selection, set()).add(reason)

    add(fallback, "emergency_fallback")
    # Prompt-specific proposals are deliberate and never crowded out by the
    # structural filler below.
    for selection, reason in seeded:
        add(tuple(selection), f"proposer:{reason}", always=True)
    if minimum == 0:
        add((), "optional_no_selection")

    indexes = tuple(range(option_count))
    reverse = tuple(reversed(indexes))
    for count in range(minimum, maximum + 1):
        add(indexes[:count], f"forward_prefix:{count}")
        add(reverse[:count], f"reverse_prefix:{count}")

    if maximum > 0:
        coverage_count = max(1, minimum)
        for required_index in indexes:
            fillers = tuple(
                index for index in indexes if index != required_index
            )
            selection = (required_index, *fillers[: coverage_count - 1])
            # Every option must appear in at least one candidate even on
            # very wide prompts, so unknown-semantics options past the
            # proposal limit still reach retention (which protects them).
            add(
                selection,
                f"option_coverage:{required_index}",
                always=True,
            )

    for count in range(max(1, minimum), maximum + 1):
        for offset in indexes:
            rotated = indexes[offset:] + indexes[:offset]
            add(rotated[:count], f"cyclic:{count}:{offset}")
            add(
                tuple(reversed(rotated[:count])),
                f"cyclic_reverse:{count}:{offset}",
            )

    if len(proposals) < limit:
        for count in range(minimum, maximum + 1):
            for selection in itertools.permutations(indexes, count):
                add(selection, f"lexicographic_fill:{count}")
                if len(proposals) >= limit:
                    break
            if len(proposals) >= limit:
                break

    return (
        tuple(proposals),
        {
            selection: tuple(sorted(reasons))
            for selection, reasons in proposals.items()
        },
    )


def _wire_tag(prefix: str, value: object) -> str:
    if hasattr(value, "name"):
        return f"{prefix}:{str(getattr(value, 'name')).lower()}"
    return f"{prefix}:unknown:{value}"


def _option_tags(option: ActionOption) -> tuple[str, ...]:
    return (
        _wire_tag("option", option.option_type),
        "option_class:"
        + type(option).__name__.removesuffix("Option").lower(),
    )


def _stable_reference(
    link: DefinitionLink | None,
) -> StableEntityReference | None:
    if link is None:
        return None
    runtime = link.runtime_card
    card_id = (
        runtime.card_id
        if runtime is not None and runtime.card_id is not None
        else link.definition_card_id
    )
    if card_id is None and not link.candidates:
        return None
    return StableEntityReference(
        card_id=card_id,
        serial=runtime.serial if runtime is not None else None,
        player_index=(
            int(runtime.player_index)
            if runtime is not None
            and runtime.player_index in (0, 1)
            else None
        ),
        component_references=tuple(
            candidate.reference for candidate in link.candidates
        ),
        link_status=link.status,
    )


def _link_components(
    link: DefinitionLink | None,
) -> tuple[ComponentReference, ...]:
    if link is None:
        return ()
    return tuple(candidate.reference for candidate in link.candidates)


def _link_effect_ids(link: DefinitionLink | None) -> tuple[str, ...]:
    if link is None:
        return ()
    return tuple(
        effect_id
        for candidate in link.candidates
        for effect_id in candidate.effect_ids
    )


def _semantic_source_links(
    parsed: ParsedObservation,
    selected_indices: tuple[int, ...],
) -> tuple[DefinitionLink, ...]:
    links = parsed.definition_links
    prompt_sources = tuple(
        link
        for link in (links.prompt_effect, links.prompt_context)
        if link is not None and link.candidates
    )
    if prompt_sources:
        return prompt_sources
    return tuple(
        option_link.subject
        for index in selected_indices
        for option_link in (links.options[index],)
        if option_link.subject is not None
        and option_link.subject.candidates
    )


def _profile_roles(
    deck_profile: DeckProfile | None,
) -> tuple[
    Mapping[ComponentReference, frozenset[MechanicRole]],
    frozenset[ComponentReference],
]:
    if deck_profile is None:
        return {}, frozenset()
    roles: dict[ComponentReference, set[MechanicRole]] = {}
    for evidence in deck_profile.role_evidence:
        roles.setdefault(evidence.source_component, set()).add(evidence.role)
    return (
        {
            reference: frozenset(values)
            for reference, values in roles.items()
        },
        frozenset(
            evidence.source_component
            for evidence in deck_profile.unknown_capabilities
        ),
    )


def _link_uncertainty(link: DefinitionLink | None) -> tuple[bool, float]:
    if link is None:
        return False, 1.0
    if link.status == LinkStatus.AMBIGUOUS:
        return True, 0.65
    if link.status == LinkStatus.UNRESOLVED:
        return True, 0.35
    if link.issues:
        return True, 0.5
    return False, 1.0


def _build_candidate(
    parsed: ParsedObservation,
    *,
    selected_indices: tuple[int, ...],
    prompt_identity: str,
    reasons: Iterable[str],
    deck_profile: DeckProfile | None,
) -> CandidateSelection:
    prompt = parsed.actionable_prompt
    if prompt is None:
        raise CandidateGenerationError(
            "candidate generation requires an actionable prompt"
        )
    issues = prompt.validate_selection(selected_indices)
    if issues:
        raise CandidateGenerationError(
            f"generated invalid tuple {selected_indices}: "
            + ", ".join(issue.code for issue in issues)
        )
    if len(parsed.definition_links.options) != len(prompt.options):
        raise CandidateGenerationError(
            "prompt and definition-link option counts differ"
        )

    role_map, unknown_components = _profile_roles(deck_profile)
    selected_options = tuple(
        prompt.options[index] for index in selected_indices
    )
    selected_links = tuple(
        parsed.definition_links.options[index]
        for index in selected_indices
    )
    source_links = _semantic_source_links(parsed, selected_indices)

    subject_references = tuple(
        reference
        for option_link in selected_links
        for reference in (_stable_reference(option_link.subject),)
        if reference is not None
    )
    target_references = tuple(
        reference
        for option_link in selected_links
        for reference in (_stable_reference(option_link.target),)
        if reference is not None
    )
    source_components = tuple(
        component
        for link in source_links
        for component in _link_components(link)
    )
    all_links = (
        *source_links,
        *(
            link
            for option_link in selected_links
            for link in option_link.links
        ),
    )
    all_components = tuple(
        component
        for link in all_links
        for component in _link_components(link)
    )
    semantic_effect_ids = tuple(
        effect_id
        for link in all_links
        for effect_id in _link_effect_ids(link)
    )

    role_tags: set[str] = {
        _wire_tag("context", prompt.context),
        *(
            tag
            for option in selected_options
            for tag in _option_tags(option)
        ),
    }
    for component in all_components:
        role_tags.update(
            role.value for role in role_map.get(component, ())
        )

    unknown_semantics = any(
        isinstance(option, UnknownOption) or bool(option.issues)
        for option in selected_options
    )
    confidence = 1.0
    for link in all_links:
        link_unknown, link_confidence = _link_uncertainty(link)
        unknown_semantics = unknown_semantics or link_unknown
        confidence = min(confidence, link_confidence)
    if any(component in unknown_components for component in all_components):
        unknown_semantics = True
        confidence = min(confidence, 0.5)
    if deck_profile is None and semantic_effect_ids:
        unknown_semantics = True
        confidence = min(confidence, 0.65)
    if unknown_semantics:
        role_tags.add("unknown_semantics")

    return CandidateSelection(
        selected_indices=selected_indices,
        prompt_fingerprint=prompt_identity,
        candidate_id=candidate_id(prompt_identity, selected_indices),
        role_tags=tuple(role_tags),
        subject_references=subject_references,
        target_references=target_references,
        source_components=source_components,
        semantic_effect_ids=semantic_effect_ids,
        generation_reasons=tuple(reasons),
        generation_confidence=confidence,
        unknown_semantics=unknown_semantics,
    )


def _candidate_order_key(
    candidate: CandidateSelection,
    score_by_candidate_id: Mapping[str, float],
) -> tuple[float, float, int, tuple[int, ...], str]:
    return (
        -float(score_by_candidate_id.get(candidate.candidate_id, 0.0)),
        -candidate.generation_confidence,
        len(candidate.selected_indices),
        candidate.selected_indices,
        candidate.candidate_id,
    )


def _diversity_roles(candidate: CandidateSelection) -> tuple[str, ...]:
    return tuple(
        role
        for role in candidate.role_tags
        if not role.startswith("context:")
        and role != "unknown_semantics"
    )


def retain_role_diverse(
    candidates: Sequence[CandidateSelection],
    *,
    limit: int,
    fallback_candidate_id: str,
    score_by_candidate_id: Mapping[str, float] | None = None,
    protected_candidate_ids: Iterable[str] = (),
) -> tuple[
    tuple[CandidateSelection, ...],
    CandidateRetentionReport,
]:
    """Retain safety candidates and the best representative of every role.

    `limit` is soft when safety requires more space: the fallback, explicitly
    protected candidates, and every proposed unknown-semantics candidate are
    never discarded merely to meet a numeric cap.
    """

    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("candidate retention limit must be positive")
    scores = score_by_candidate_id or {}
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("candidate IDs must be unique")
    if fallback_candidate_id not in by_id:
        raise ValueError("fallback candidate is not present")

    ranked = tuple(
        sorted(
            candidates,
            key=lambda candidate: _candidate_order_key(candidate, scores),
        )
    )
    protected = {
        fallback_candidate_id,
        *(
            candidate.candidate_id
            for candidate in candidates
            if candidate.unknown_semantics
        ),
        *protected_candidate_ids,
    }
    unknown_protected = protected.difference(by_id)
    if unknown_protected:
        raise ValueError(
            "protected candidate IDs are absent: "
            + ", ".join(sorted(unknown_protected))
        )

    retained_ids: set[str] = set(protected)
    covered_roles: set[str] = set()
    for candidate in ranked:
        roles = _diversity_roles(candidate)
        if any(role not in covered_roles for role in roles):
            retained_ids.add(candidate.candidate_id)
            covered_roles.update(roles)

    for candidate in ranked:
        if len(retained_ids) >= limit:
            break
        retained_ids.add(candidate.candidate_id)

    retained = tuple(
        candidate
        for candidate in ranked
        if candidate.candidate_id in retained_ids
    )
    drops = tuple(
        CandidateDrop(
            candidate_id=candidate.candidate_id,
            selected_indices=candidate.selected_indices,
            reason="lower_rank_after_role_diverse_retention",
            role_tags=candidate.role_tags,
            unknown_semantics=candidate.unknown_semantics,
        )
        for candidate in ranked
        if candidate.candidate_id not in retained_ids
    )
    return (
        retained,
        CandidateRetentionReport(
            input_count=len(candidates),
            retained_candidate_ids=tuple(
                candidate.candidate_id for candidate in retained
            ),
            protected_candidate_ids=tuple(sorted(protected)),
            covered_roles=tuple(sorted(covered_roles)),
            dropped=drops,
            requested_limit=limit,
            effective_count=len(retained),
        ),
    )


def generate_candidates(
    parsed: ParsedObservation,
    *,
    deck_profile: DeckProfile | None = None,
    config: CandidateGenerationConfig | None = None,
) -> CandidateGenerationResult:
    """Generate validated complete candidates for the current prompt."""

    settings = config or CandidateGenerationConfig()
    prompt = parsed.actionable_prompt
    if prompt is None:
        raise CandidateGenerationError(
            "candidate generation requires an actionable prompt"
        )
    prompt_identity = prompt_fingerprint(parsed)
    fallback = deterministic_fallback_selection(prompt)
    fallback_id = candidate_id(prompt_identity, fallback)
    legal_count = legal_selection_count(prompt)

    reasons_by_selection: dict[tuple[int, ...], tuple[str, ...]]
    if legal_count <= settings.exhaustive_threshold:
        mode = CandidateGenerationMode.EXHAUSTIVE
        selections = _all_legal_selections(prompt)
        reasons_by_selection = {
            selection: (
                "emergency_fallback",
                "exhaustive_legal_selection",
            )
            if selection == fallback
            else ("exhaustive_legal_selection",)
            for selection in selections
        }
    else:
        mode = CandidateGenerationMode.BOUNDED
        seeded: list[SelectionProposal] = []
        for proposer in settings.proposers:
            for selection, reason in proposer(parsed):
                seeded.append((tuple(selection), reason))
        selections, bounded_reasons = _bounded_selection_proposals(
            prompt,
            fallback=fallback,
            limit=settings.proposal_limit,
            seeded=tuple(seeded),
        )
        reasons_by_selection = dict(bounded_reasons)

    proposed = tuple(
        _build_candidate(
            parsed,
            selected_indices=selection,
            prompt_identity=prompt_identity,
            reasons=reasons_by_selection[selection],
            deck_profile=deck_profile,
        )
        for selection in selections
    )
    if fallback_id not in {
        candidate.candidate_id for candidate in proposed
    }:
        raise CandidateGenerationError(
            "bounded generation omitted the deterministic fallback"
        )

    drops: list[CandidateDrop] = []
    retained = proposed
    if settings.retention_limit is not None:
        retained, retention_report = retain_role_diverse(
            proposed,
            limit=settings.retention_limit,
            fallback_candidate_id=fallback_id,
        )
        drops.extend(retention_report.dropped)

    if settings.offline_exhaustive and mode == CandidateGenerationMode.BOUNDED:
        if legal_count > settings.offline_exhaustive_limit:
            raise CandidateGenerationError(
                f"offline exhaustive audit requires {legal_count} tuples, "
                f"above limit {settings.offline_exhaustive_limit}"
            )
        retained_ids = {
            candidate.candidate_id for candidate in retained
        }
        already_dropped = {drop.candidate_id for drop in drops}
        for selection in _all_legal_selections(prompt):
            identifier = candidate_id(prompt_identity, selection)
            if identifier in retained_ids or identifier in already_dropped:
                continue
            candidate = _build_candidate(
                parsed,
                selected_indices=selection,
                prompt_identity=prompt_identity,
                reasons=("offline_exhaustive_audit",),
                deck_profile=deck_profile,
            )
            drops.append(
                CandidateDrop(
                    candidate_id=candidate.candidate_id,
                    selected_indices=candidate.selected_indices,
                    reason="not_retained_by_bounded_generation",
                    role_tags=candidate.role_tags,
                    unknown_semantics=candidate.unknown_semantics,
                )
            )

    for candidate in retained:
        issues = prompt.validate_selection(candidate.selected_indices)
        if issues:
            raise CandidateGenerationError(
                f"returned candidate {candidate.candidate_id} is invalid"
            )

    return CandidateGenerationResult(
        candidates=retained,
        report=CandidateGenerationReport(
            prompt_fingerprint=prompt_identity,
            mode=mode,
            legal_selection_count=legal_count,
            proposed_count=len(proposed),
            returned_count=len(retained),
            fallback_candidate_id=fallback_id,
            offline_exhaustive=settings.offline_exhaustive,
            dropped=tuple(
                sorted(
                    drops,
                    key=lambda drop: (
                        drop.selected_indices,
                        drop.candidate_id,
                    ),
                )
            ),
        ),
    )


def measure_candidate_recall(
    result: CandidateGenerationResult,
    *,
    optimal_candidate_ids: Iterable[str],
) -> CandidateRecallReport:
    """Measure whether an externally established optimum was retained."""

    optimal = tuple(sorted(set(optimal_candidate_ids)))
    if not optimal:
        raise ValueError("at least one optimal candidate ID is required")
    retained_ids = {
        candidate.candidate_id for candidate in result.candidates
    }
    retained = tuple(
        identifier for identifier in optimal if identifier in retained_ids
    )
    missing = tuple(
        identifier for identifier in optimal if identifier not in retained_ids
    )
    return CandidateRecallReport(
        optimal_candidate_ids=optimal,
        retained_optimal_ids=retained,
        missing_optimal_ids=missing,
        any_optimal_retained=bool(retained),
        optimal_fraction_retained=len(retained) / len(optimal),
    )


def references_match(
    required: StableEntityReference,
    actual: StableEntityReference,
) -> bool:
    """Conservatively compare stable semantic/entity identity evidence."""

    if (
        required.card_id is not None
        and actual.card_id != required.card_id
    ):
        return False
    if (
        required.serial is not None
        and actual.serial != required.serial
    ):
        return False
    if (
        required.player_index is not None
        and actual.player_index != required.player_index
    ):
        return False
    return set(required.component_references).issubset(
        actual.component_references
    )


__all__ = [
    "CANDIDATE_GENERATOR_VERSION",
    "CANDIDATE_SCHEMA_VERSION",
    "CandidateDrop",
    "CandidateGenerationConfig",
    "CandidateGenerationError",
    "CandidateGenerationMode",
    "CandidateGenerationReport",
    "CandidateGenerationResult",
    "CandidateRecallReport",
    "CandidateRetentionReport",
    "CandidateSelection",
    "SelectionProposal",
    "SelectionProposer",
    "StableEntityReference",
    "candidate_id",
    "deterministic_fallback_selection",
    "generate_candidates",
    "legal_selection_count",
    "measure_candidate_recall",
    "prompt_fingerprint",
    "references_match",
    "retain_role_diverse",
]
