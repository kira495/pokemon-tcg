"""Versioned opponent-deck priors and evidence-conditioned posteriors."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import MappingProxyType

from ..decks import load_deck, validate_deck
from ..heuristics.knowledge import PublicKnowledgeState
from ..models import CardDefinition, CardReference, GameSnapshot, PlayerIndex
from .belief import (
    HiddenZoneBelief,
    build_snapshot_belief,
    known_card_counts,
    known_card_references,
)


OPPONENT_PRIOR_VERSION = "opponent-prior.v1"
BELIEF_STATE_VERSION = "belief-state.v1"
POSTERIOR_SAMPLER_VERSION = "posterior-hard-evidence.v1"


@dataclass(frozen=True, kw_only=True)
class DeckHypothesis:
    hypothesis_id: str
    deck: tuple[int, ...]
    prior_weight: float
    source: str
    label: str
    unknown_component: bool
    deck_fingerprint: str

    def __post_init__(self) -> None:
        if len(self.deck) != 60:
            raise ValueError("deck hypothesis must contain exactly 60 cards")
        if any(
            isinstance(card_id, bool) or not isinstance(card_id, int)
            for card_id in self.deck
        ):
            raise ValueError(
                "deck hypothesis card IDs must be integers, not booleans"
            )
        if not isfinite(self.prior_weight) or self.prior_weight < 0:
            raise ValueError(
                "deck-hypothesis weight must be finite and non-negative"
            )


@dataclass(frozen=True, kw_only=True)
class RejectedHypothesis:
    hypothesis_id: str
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class OpponentPrior:
    hypotheses: tuple[DeckHypothesis, ...]
    prior_version: str
    fingerprint: str

    def __post_init__(self) -> None:
        total = sum(item.prior_weight for item in self.hypotheses)
        if not self.hypotheses:
            raise ValueError("opponent prior requires at least one hypothesis")
        if not isfinite(total) or abs(total - 1.0) > 1e-9:
            raise ValueError("opponent prior weights must sum to 1")
        if len({item.hypothesis_id for item in self.hypotheses}) != len(
            self.hypotheses
        ):
            raise ValueError("opponent hypothesis IDs must be unique")
        if not any(
            item.unknown_component for item in self.hypotheses
        ):
            raise ValueError(
                "opponent prior requires a validated-list unknown component"
            )


@dataclass(frozen=True, kw_only=True)
class BeliefSummary:
    evidence_fingerprint: str
    prior_version: str
    hypothesis_count: int
    effective_hypothesis_count: float
    unknown_component_weight: float
    confidence: float
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class BeliefState:
    evidence_fingerprint: str
    prior_version: str
    opponent_list_hypotheses: tuple[DeckHypothesis, ...]
    rejected_hypotheses: tuple[RejectedHypothesis, ...]
    posterior_weights: Mapping[str, float]
    own_hidden_zone_constraints: HiddenZoneBelief | None
    opponent_hidden_zone_constraints: Mapping[str, HiddenZoneBelief]
    unsupported_evidence: tuple[str, ...]
    effective_hypothesis_count: float
    sampler_version: str
    diagnostics: tuple[str, ...]
    fingerprint: str
    version: str = BELIEF_STATE_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "posterior_weights",
            MappingProxyType(dict(sorted(self.posterior_weights.items()))),
        )
        object.__setattr__(
            self,
            "opponent_hidden_zone_constraints",
            MappingProxyType(
                dict(sorted(self.opponent_hidden_zone_constraints.items()))
            ),
        )

    @property
    def is_supported(self) -> bool:
        return bool(self.opponent_list_hypotheses) and not self.unsupported_evidence

    @property
    def summary(self) -> BeliefSummary:
        unknown_weight = sum(
            self.posterior_weights.get(item.hypothesis_id, 0.0)
            for item in self.opponent_list_hypotheses
            if item.unknown_component
        )
        confidence = (
            min(1.0, self.effective_hypothesis_count / 4.0)
            if self.is_supported
            else 0.0
        )
        return BeliefSummary(
            evidence_fingerprint=self.evidence_fingerprint,
            prior_version=self.prior_version,
            hypothesis_count=len(self.opponent_list_hypotheses),
            effective_hypothesis_count=self.effective_hypothesis_count,
            unknown_component_weight=unknown_weight,
            confidence=confidence,
            diagnostics=self.diagnostics,
        )


def _deck_fingerprint(deck: Sequence[int]) -> str:
    # A submitted deck is a multiset.  CSV row order must not create a
    # distinct opponent hypothesis or change posterior mass.
    canonical_counts = sorted(Counter(deck).items())
    return hashlib.sha256(
        json.dumps(canonical_counts, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _prior_fingerprint(
    hypotheses: Sequence[DeckHypothesis],
    *,
    version: str,
) -> str:
    payload = {
        "version": version,
        "hypotheses": [
            {
                "id": item.hypothesis_id,
                "deck": item.deck_fingerprint,
                "weight": item.prior_weight,
                "source": item.source,
                "label": item.label,
                "unknown": item.unknown_component,
            }
            for item in hypotheses
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _normalize_weighted(
    entries: Sequence[tuple[Sequence[int], float, str, str]],
    *,
    unknown_component: bool,
    total_mass: float,
) -> list[DeckHypothesis]:
    if not isfinite(total_mass) or total_mass < 0:
        raise ValueError("prior component mass must be finite and non-negative")
    grouped: dict[
        tuple[tuple[int, int], ...],
        tuple[tuple[int, ...], float, set[str], set[str]],
    ] = {}
    for deck, raw_weight, source, label in entries:
        if (
            isinstance(raw_weight, bool)
            or not isinstance(raw_weight, (int, float))
            or not isfinite(raw_weight)
            or raw_weight < 0
        ):
            raise ValueError(
                "opponent hypothesis weights must be finite and non-negative"
            )
        materialized = tuple(deck)
        # Construction validates the complete-list length even for zero-mass
        # entries, preventing malformed reservoirs from being silently hidden.
        if len(materialized) != 60:
            raise ValueError(
                "every opponent hypothesis must contain exactly 60 cards"
            )
        key = tuple(sorted(Counter(materialized).items()))
        canonical_deck = tuple(
            card_id
            for card_id, count in key
            for _ in range(count)
        )
        previous = grouped.get(key)
        if previous is None:
            grouped[key] = (
                canonical_deck,
                float(raw_weight),
                {source},
                {label},
            )
        else:
            grouped[key] = (
                previous[0],
                previous[1] + float(raw_weight),
                {*previous[2], source},
                {*previous[3], label},
            )

    positive = [
        entry
        for _, entry in sorted(grouped.items())
        if entry[1] > 0
    ]
    denominator = sum(weight for _, weight, _, _ in positive)
    if not positive or total_mass == 0:
        return []
    result: list[DeckHypothesis] = []
    for materialized, weight, sources, labels in positive:
        fingerprint = _deck_fingerprint(materialized)
        prefix = "unknown" if unknown_component else "known"
        result.append(
            DeckHypothesis(
                hypothesis_id=f"{prefix}:{fingerprint}",
                deck=materialized,
                prior_weight=total_mass * weight / denominator,
                source="|".join(sorted(sources)),
                label="|".join(sorted(labels)),
                unknown_component=unknown_component,
                deck_fingerprint=fingerprint,
            )
        )
    return result


def build_opponent_prior(
    *,
    known_hypotheses: Sequence[
        tuple[Sequence[int], float, str, str]
    ] = (),
    unknown_library: Sequence[
        tuple[Sequence[int], float, str, str]
    ],
    unknown_mass: float = 0.20,
    prior_version: str = OPPONENT_PRIOR_VERSION,
) -> OpponentPrior:
    """Build a mixture with nonzero mass on validated complete lists."""

    if not isfinite(unknown_mass) or not 0.0 < unknown_mass <= 1.0:
        raise ValueError("unknown_mass must be in (0, 1]")
    if not unknown_library:
        raise ValueError("unknown_library must contain validated decklists")
    known_mass = 1.0 - unknown_mass if known_hypotheses else 0.0
    actual_unknown_mass = 1.0 - known_mass
    hypotheses = [
        *_normalize_weighted(
            known_hypotheses,
            unknown_component=False,
            total_mass=known_mass,
        ),
        *_normalize_weighted(
            unknown_library,
            unknown_component=True,
            total_mass=actual_unknown_mass,
        ),
    ]
    if not any(item.unknown_component for item in hypotheses):
        raise ValueError(
            "unknown_library must contain a positive-weight complete decklist"
        )
    # Merge duplicate complete lists while preserving unknown mass.  A deck
    # appearing in both components remains two hypotheses because the source
    # component is meaningful posterior metadata.
    hypotheses = sorted(
        hypotheses,
        key=lambda item: (
            item.unknown_component,
            item.hypothesis_id,
            item.source,
        ),
    )
    return OpponentPrior(
        hypotheses=tuple(hypotheses),
        prior_version=prior_version,
        fingerprint=_prior_fingerprint(hypotheses, version=prior_version),
    )


def load_validated_deck_library(
    directory: str | Path,
    definitions: Mapping[int, CardDefinition],
) -> tuple[tuple[tuple[int, ...], float, str, str], ...]:
    """Load every valid CSV deck in a deterministic checked reservoir."""

    root = Path(directory)
    entries: list[tuple[tuple[int, ...], float, str, str]] = []
    for path in sorted(root.glob("*.csv")):
        deck = tuple(load_deck(path))
        errors = validate_deck(deck, definitions)
        if errors:
            continue
        entries.append((deck, 1.0, str(path), path.stem))
    return tuple(entries)


def _evidence_fingerprint(
    snapshot: GameSnapshot,
    opponent: PlayerIndex,
    public_knowledge: PublicKnowledgeState,
) -> str:
    payload = {
        "knowledge": public_knowledge.update_fingerprint,
        "opponent": int(opponent),
        # Counts alone do not distinguish a revealed hand card from the same
        # card in discard, or two different known deck positions.  The raw
        # snapshot is already redacted to the policy's observation and is the
        # canonical source for all current location constraints.
        "snapshot": _jsonable(snapshot.raw),
        "known_counts": sorted(
            known_card_counts(snapshot, opponent).items()
        ),
        "hand_count": snapshot.player(opponent).hand_count,
        "deck_count": snapshot.player(opponent).deck_count,
        "prizes": snapshot.player(opponent).prizes_left,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _jsonable(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _public_known_hidden(
    public_knowledge: PublicKnowledgeState,
    owner: PlayerIndex,
) -> tuple[Mapping[str, tuple[CardReference, ...]], tuple[str, ...]]:
    by_zone: dict[str, list[CardReference]] = {}
    diagnostics: list[str] = []
    redacted_sources = {
        source
        for (movement_owner, source, _), count
        in public_knowledge.redacted_zone_movements.items()
        if movement_owner == owner and count > 0
    }
    for location in public_knowledge.known_card_locations:
        if (
            location.owner != owner
            or location.reference.card_id is None
            or location.zone.value
            not in {"hand", "deck", "prize"}
        ):
            continue
        if location.zone in redacted_sources:
            # Without event-relative provenance, a later redacted movement
            # from this zone may have moved this very copy.  Keeping it fixed
            # would fabricate identity; dropping the exact location is the
            # conservative representation until richer relation tracking is
            # available.
            diagnostics.append(
                "known_location_uncertain_after_redacted_movement:"
                f"{int(owner)}:{location.zone.value}:"
                f"{location.reference.serial}:"
                f"{location.reference.card_id}"
            )
            continue
        # A pre-shuffle deck reference remains a valid multiset constraint,
        # but PublicKnowledgeState carries no deck position and this adapter
        # deliberately passes no positional information.  Thus a shuffle
        # preserves identity-in-deck without preserving order.
        by_zone.setdefault(location.zone.value, []).append(location.reference)
    return (
        {
            zone: tuple(cards)
            for zone, cards in sorted(by_zone.items())
        },
        tuple(diagnostics),
    )


def _hypothesis_reasons(
    hypothesis: DeckHypothesis,
    evidence_counts: Counter[int],
) -> tuple[str, ...]:
    available = Counter(hypothesis.deck)
    reasons = [
        f"revealed_copies_exceed_hypothesis:{card_id}:{count}:"
        f"{available.get(card_id, 0)}"
        for card_id, count in sorted(evidence_counts.items())
        if count > available.get(card_id, 0)
    ]
    return tuple(reasons)


def _combined_public_evidence_counts(
    snapshot: GameSnapshot,
    owner: PlayerIndex,
    public_knowledge: PublicKnowledgeState,
) -> tuple[Counter[int], tuple[str, ...]]:
    """Count the minimum distinct copies proven by current and past evidence."""

    current_references = known_card_references(snapshot, owner)
    public_references = tuple(
        location.reference
        for location in public_knowledge.known_card_locations
        if location.owner == owner
        and location.reference.card_id is not None
    )
    serial_to_card: dict[int, int] = {}
    serial_counts: Counter[int] = Counter()
    diagnostics: list[str] = []
    for reference in (*current_references, *public_references):
        card_id = reference.card_id
        if card_id is None or reference.serial is None:
            continue
        previous = serial_to_card.get(reference.serial)
        if previous is None:
            serial_to_card[reference.serial] = card_id
            serial_counts[card_id] += 1
        elif previous != card_id:
            diagnostics.append(
                f"physical_serial_card_conflict:{int(owner)}:"
                f"{reference.serial}:{previous}:{card_id}"
            )

    current_counts = Counter(
        reference.card_id
        for reference in current_references
        if reference.card_id is not None
    )
    public_counts = Counter(
        reference.card_id
        for reference in public_references
        if reference.card_id is not None
    )
    counts = Counter(
        {
            card_id: max(
                serial_counts.get(card_id, 0),
                current_counts.get(card_id, 0),
                public_counts.get(card_id, 0),
            )
            for card_id in (
                set(serial_counts)
                | set(current_counts)
                | set(public_counts)
            )
        }
    )
    return counts, tuple(diagnostics)


def condition_belief(
    *,
    snapshot: GameSnapshot,
    own_deck: Sequence[int],
    own_player: PlayerIndex,
    prior: OpponentPrior,
    public_knowledge: PublicKnowledgeState,
) -> BeliefState:
    """Hard-condition complete-list hypotheses on observed public evidence."""

    opponent = PlayerIndex(1 - own_player)
    evidence_fingerprint = _evidence_fingerprint(
        snapshot,
        opponent,
        public_knowledge,
    )
    evidence_counts, identity_diagnostics = (
        _combined_public_evidence_counts(
            snapshot,
            opponent,
            public_knowledge,
        )
    )
    accepted: list[DeckHypothesis] = []
    rejected: list[RejectedHypothesis] = []
    constraints: dict[str, HiddenZoneBelief] = {}
    opponent_known_hidden, opponent_location_diagnostics = (
        _public_known_hidden(public_knowledge, opponent)
    )
    own_known_hidden, own_location_diagnostics = _public_known_hidden(
        public_knowledge,
        own_player,
    )

    for hypothesis in prior.hypotheses:
        reasons = _hypothesis_reasons(hypothesis, evidence_counts)
        if reasons:
            rejected.append(
                RejectedHypothesis(
                    hypothesis_id=hypothesis.hypothesis_id,
                    reason_codes=reasons,
                )
            )
            continue
        constraint = build_snapshot_belief(
            hypothesis.deck,
            snapshot,
            opponent,
            known_hidden_cards=opponent_known_hidden,
            allowed_restricted_zones=("active",),
        )
        if not constraint.is_consistent:
            rejected.append(
                RejectedHypothesis(
                    hypothesis_id=hypothesis.hypothesis_id,
                    reason_codes=tuple(
                        diagnostic.code
                        for diagnostic in constraint.diagnostics
                    ),
                )
            )
            continue
        accepted.append(hypothesis)
        constraints[hypothesis.hypothesis_id] = constraint

    total = sum(item.prior_weight for item in accepted)
    posterior = (
        {
            item.hypothesis_id: item.prior_weight / total
            for item in accepted
        }
        if total > 0
        else {}
    )
    ess = (
        1.0 / sum(weight * weight for weight in posterior.values())
        if posterior
        else 0.0
    )
    own_constraint = build_snapshot_belief(
        own_deck,
        snapshot,
        own_player,
        known_hidden_cards=own_known_hidden,
    )
    unsupported: list[str] = []
    diagnostics: list[str] = []
    diagnostics.extend(opponent_location_diagnostics)
    diagnostics.extend(own_location_diagnostics)
    unsupported.extend(identity_diagnostics)
    if not accepted:
        unsupported.append("no_validated_list_supports_public_evidence")
    if not own_constraint.is_consistent:
        unsupported.append("own_hidden_constraints_inconsistent")
        diagnostics.extend(
            f"own:{diagnostic.code}"
            for diagnostic in own_constraint.diagnostics
        )
    if accepted and not any(item.unknown_component for item in accepted):
        unsupported.append(
            "unknown_component_has_no_evidence_consistent_list"
        )
    unsupported.extend(
        f"public_knowledge_contradiction:{item}"
        for item in public_knowledge.contradictions
    )
    diagnostics.extend(
        f"public_knowledge_unsupported:{item}"
        for item in public_knowledge.unsupported_evidence
    )

    payload = {
        "version": BELIEF_STATE_VERSION,
        "evidence": evidence_fingerprint,
        "prior": prior.fingerprint,
        "own_deck": _deck_fingerprint(own_deck),
        "posterior": sorted(posterior.items()),
        "rejected": [
            [item.hypothesis_id, list(item.reason_codes)]
            for item in rejected
        ],
        "unsupported": unsupported,
        "sampler": POSTERIOR_SAMPLER_VERSION,
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return BeliefState(
        evidence_fingerprint=evidence_fingerprint,
        prior_version=prior.prior_version,
        opponent_list_hypotheses=tuple(accepted),
        rejected_hypotheses=tuple(rejected),
        posterior_weights=posterior,
        own_hidden_zone_constraints=own_constraint,
        opponent_hidden_zone_constraints=constraints,
        unsupported_evidence=tuple(unsupported),
        effective_hypothesis_count=ess,
        sampler_version=POSTERIOR_SAMPLER_VERSION,
        diagnostics=tuple(diagnostics),
        fingerprint=fingerprint,
    )


__all__ = [
    "BELIEF_STATE_VERSION",
    "OPPONENT_PRIOR_VERSION",
    "POSTERIOR_SAMPLER_VERSION",
    "BeliefState",
    "BeliefSummary",
    "DeckHypothesis",
    "OpponentPrior",
    "RejectedHypothesis",
    "build_opponent_prior",
    "condition_belief",
    "load_validated_deck_library",
]
