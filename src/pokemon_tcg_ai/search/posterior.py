"""Versioned opponent-deck priors and evidence-conditioned posteriors."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite, log
from pathlib import Path
from types import MappingProxyType

from ..decks import load_deck, validate_deck
from ..heuristics.knowledge import PublicKnowledgeState
from ..models import (
    CardDefinition,
    CardReference,
    GameSnapshot,
    PlayerIndex,
    TurnPlayerSource,
)
from .belief import (
    HiddenZoneBelief,
    build_snapshot_belief,
    known_card_counts,
    known_card_references,
)
from .deck_profiles import (
    DECK_CAPABILITY_LABELS,
    CatalogProfileIndex,
    DeckVariantProfile,
    build_catalog_profile_index,
    build_deck_variant_profile,
)


OPPONENT_PRIOR_VERSION = "opponent-prior.v4"
BELIEF_STATE_VERSION = "belief-state.v9"
POSTERIOR_SAMPLER_VERSION = "posterior-hierarchical-open-world.v8"
LIKELIHOOD_MODEL_VERSION = "transparent-reveal-likelihood.v5"
OPEN_WORLD_PRIOR_MASS = 0.10

# These are deliberately sparse, named pseudo-likelihood assumptions.  A
# public reveal is selection-biased, so only copy-count evidence among already
# compatible exact lists is tempered.  Common staples remain neutral.
GENERIC_CARD_DOCUMENT_FREQUENCY = 0.65
SIGNATURE_REVEAL_COPY_TEMPER = 0.75
OPENING_ACTIVE_TEMPER = 0.20

# An out-of-catalog list can contain a genuine tech that is rare or absent in
# the submitted-list catalog.  Its positive-evidence likelihood follows the
# catalog document frequency plus a small, inspectable innovation floor.  The
# floor vanishes as a card becomes ubiquitous, leaving common staples almost
# neutral between the two prior components.
OPEN_WORLD_TECH_INNOVATION_RATE = 0.03
OPEN_WORLD_REPAIR_WITNESS_LIMIT = 4

# Repair quality affects how much open-world mass can be represented by one
# concrete witness.  The complement remains unresolved open-world mass; it is
# never renormalized onto compatible exact lists merely because repair was bad.
REPAIR_EDIT_RETENTION = 0.72
REPAIR_CORE_COPY_RETENTION = 0.55
REPAIR_ENERGY_COPY_RETENTION = 0.82
REPAIR_EVOLUTION_COPY_RETENTION = 0.70

_OPEN_WORLD_RESIDUAL_PREFIX = "unknown-residual:"
UNCLASSIFIED_FAMILY_ID = "family:unclassified"
UNCLASSIFIED_ARCHETYPE_ID = "archetype:unclassified"


DeckLibraryEntry = tuple[tuple[int, ...], float, str, str]


@dataclass(frozen=True, kw_only=True)
class SkippedDeckDiagnostic:
    """Structured reason one discovered deck CSV was not admitted."""

    path: str
    stage: str
    reason_codes: tuple[str, ...]
    messages: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.stage not in {"parse", "validation"}:
            raise ValueError("deck skip stage must be parse or validation")
        if not self.reason_codes:
            raise ValueError("deck skip requires at least one reason code")
        if len(self.reason_codes) != len(self.messages):
            raise ValueError(
                "deck skip reason codes and messages must have equal length"
            )


@dataclass(frozen=True)
class ValidatedDeckLibrary(Sequence[DeckLibraryEntry]):
    """Sequence-compatible load result with explicit rejected-file details."""

    entries: tuple[DeckLibraryEntry, ...]
    discovered_csv_count: int
    skipped: tuple[SkippedDeckDiagnostic, ...]

    def __post_init__(self) -> None:
        if self.discovered_csv_count != len(self.entries) + len(self.skipped):
            raise ValueError(
                "discovered deck count must equal loaded plus skipped counts"
            )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(
        self,
        index: int | slice,
    ) -> DeckLibraryEntry | tuple[DeckLibraryEntry, ...]:
        return self.entries[index]

    @property
    def loaded_count(self) -> int:
        return len(self.entries)

    @property
    def skipped_count(self) -> int:
        return len(self.skipped)


def _conditional_distribution_metrics(
    weights: Sequence[float],
) -> tuple[float, float, float]:
    """Return entropy, normalized entropy, and ESS conditional on mass.

    The inputs may be absolute posterior masses whose sum is below one.  This
    helper deliberately conditions on the represented component so an
    unresolved bucket cannot make a materialized effective count exceed its
    materialized hypothesis count.
    """

    positive = tuple(float(weight) for weight in weights if weight > 0)
    total = sum(positive)
    if total <= 0:
        return 0.0, 0.0, 0.0
    conditional = tuple(weight / total for weight in positive)
    entropy = -sum(
        probability * log(probability)
        for probability in conditional
    )
    normalized_entropy = (
        min(1.0, max(0.0, entropy / log(len(conditional))))
        if len(conditional) > 1
        else 0.0
    )
    raw_effective_count = 1.0 / sum(
        probability * probability
        for probability in conditional
    )
    # Floating-point accumulation can put a uniform distribution a few ulps
    # above its mathematical support size (for example, 19 equal atoms yield
    # 19.000000000000004).  The learning contract intentionally performs a
    # strict ESS <= count check, so preserve the mathematical bounds here.
    effective_count = min(
        float(len(conditional)),
        max(1.0, raw_effective_count),
    )
    return entropy, normalized_entropy, effective_count


@dataclass(frozen=True, kw_only=True)
class DeckHypothesis:
    hypothesis_id: str
    deck: tuple[int, ...]
    prior_weight: float
    source: str
    label: str
    unknown_component: bool
    deck_fingerprint: str = ""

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
        derived_fingerprint = _deck_fingerprint(self.deck)
        if not self.deck_fingerprint:
            object.__setattr__(
                self,
                "deck_fingerprint",
                derived_fingerprint,
            )
        elif self.deck_fingerprint != derived_fingerprint:
            raise ValueError(
                "deck hypothesis fingerprint does not match its deck multiset"
            )

    @property
    def is_open_world_residual(self) -> bool:
        """Whether this is a completion particle, not an inferred exact list."""

        return self.hypothesis_id.startswith(_OPEN_WORLD_RESIDUAL_PREFIX)

    @property
    def is_catalog_exact_list(self) -> bool:
        """Whether the hypothesis is a submitted exact-list atom."""

        return not self.is_open_world_residual


@dataclass(frozen=True, kw_only=True)
class RejectedHypothesis:
    hypothesis_id: str
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class OpponentPrior:
    hypotheses: tuple[DeckHypothesis, ...]
    prior_version: str
    fingerprint: str
    open_world_prior_mass: float
    catalog_profiles: CatalogProfileIndex | None = None
    definitions: Mapping[int, CardDefinition] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        total = (
            sum(item.prior_weight for item in self.hypotheses)
            + self.open_world_prior_mass
        )
        if not self.hypotheses:
            raise ValueError("opponent prior requires at least one hypothesis")
        if not isfinite(total) or abs(total - 1.0) > 1e-9:
            raise ValueError(
                "materialized and open-world opponent prior mass must sum to 1"
            )
        if (
            not isfinite(self.open_world_prior_mass)
            or not 0.0 <= self.open_world_prior_mass < 1.0
        ):
            raise ValueError("open-world prior mass must lie in [0, 1)")
        if len({item.hypothesis_id for item in self.hypotheses}) != len(
            self.hypotheses
        ):
            raise ValueError("opponent hypothesis IDs must be unique")
        if any(item.is_open_world_residual for item in self.hypotheses):
            raise ValueError(
                "open-world witnesses belong to the posterior, not the prior"
            )
        if self.catalog_profiles is not None and any(
            self.catalog_profiles.profile_for(item.deck_fingerprint) is None
            for item in self.hypotheses
        ):
            raise ValueError(
                "catalog profiles must cover every opponent hypothesis deck"
            )
        if self.definitions is not None:
            object.__setattr__(
                self,
                "definitions",
                MappingProxyType(dict(self.definitions)),
            )


@dataclass(frozen=True, kw_only=True)
class CapabilityProbability:
    """Conservative posterior interval for one static deck capability."""

    lower_probability: float
    upper_probability: float

    def __post_init__(self) -> None:
        if not (
            0.0
            <= self.lower_probability
            <= self.upper_probability
            <= 1.0 + 1e-9
        ):
            raise ValueError("capability probability bounds must lie in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class ObservableLikelihoodFactor:
    """One named, inspectable multiplier derived from public evidence."""

    name: str
    factor: float
    evidence: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("likelihood factor name must not be empty")
        if not isfinite(self.factor) or self.factor <= 0:
            raise ValueError("likelihood factor must be finite and positive")
        object.__setattr__(
            self,
            "evidence",
            tuple(sorted(set(self.evidence))),
        )


@dataclass(frozen=True, kw_only=True)
class OpenWorldRepairAssessment:
    donor_hypothesis_id: str
    repaired_deck_fingerprint: str | None
    edit_count: int
    removed_cards: tuple[tuple[int, int], ...]
    added_cards: tuple[tuple[int, int], ...]
    core_copies_removed: int
    energy_copies_removed: int
    evolution_copies_removed: int
    materialization_quality: float
    unresolved_prior_mass: float
    reason_code: str

    def __post_init__(self) -> None:
        if self.edit_count < 0:
            raise ValueError("repair edit count must be non-negative")
        if not isfinite(self.materialization_quality) or not (
            0.0 <= self.materialization_quality <= 1.0
        ):
            raise ValueError("repair quality must lie in [0, 1]")
        if (
            not isfinite(self.unresolved_prior_mass)
            or self.unresolved_prior_mass < 0
        ):
            raise ValueError("unresolved repair mass must be non-negative")
        if not self.reason_code:
            raise ValueError("repair assessment reason must not be empty")


@dataclass(frozen=True, kw_only=True)
class BeliefSummary:
    evidence_fingerprint: str
    prior_version: str
    hypothesis_count: int
    effective_hypothesis_count: float
    unknown_component_weight: float
    confidence: float
    diagnostics: tuple[str, ...] = ()
    posterior_entropy: float = 0.0
    normalized_entropy: float = 0.0
    total_component_effective_sample_size: float = 0.0
    exact_list_concentration: float = 0.0
    exact_list_entropy: float = 0.0
    exact_list_normalized_entropy: float = 0.0
    effective_exact_list_count: float = 0.0
    family_concentration: float = 0.0
    archetype_concentration: float = 0.0
    belief_health: float = 0.0
    open_world_probability: float = 0.0
    unresolved_open_world_probability: float = 0.0
    family_posterior_weights: Mapping[str, float] = field(default_factory=dict)
    archetype_posterior_weights: Mapping[str, float] = field(
        default_factory=dict
    )
    capability_probabilities: Mapping[str, CapabilityProbability] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        tolerance = 1e-9

        def numeric(name: str) -> float:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
            return float(value)

        if (
            isinstance(self.hypothesis_count, bool)
            or not isinstance(self.hypothesis_count, int)
            or self.hypothesis_count < 0
        ):
            raise ValueError("hypothesis_count must be a non-negative integer")

        effective = numeric("effective_hypothesis_count")
        total_effective = numeric("total_component_effective_sample_size")
        exact_effective = numeric("effective_exact_list_count")
        if effective < 0 or effective > self.hypothesis_count + tolerance:
            raise ValueError(
                "effective_hypothesis_count must lie within the materialized "
                "hypothesis count"
            )
        if self.hypothesis_count == 0 and effective > tolerance:
            raise ValueError(
                "an empty materialized posterior must have zero effective count"
            )
        if self.hypothesis_count > 0 and effective < 1.0 - tolerance:
            raise ValueError(
                "a non-empty materialized posterior must have effective count "
                "at least one"
            )
        if total_effective < 0 or (
            0 < total_effective < 1.0 - tolerance
        ):
            raise ValueError(
                "total_component_effective_sample_size must be zero or at "
                "least one"
            )
        if (
            exact_effective < 0
            or exact_effective > self.hypothesis_count + tolerance
            or (0 < exact_effective < 1.0 - tolerance)
        ):
            raise ValueError(
                "effective_exact_list_count must be zero or a valid "
                "materialized effective count"
            )

        probability_fields = (
            "unknown_component_weight",
            "confidence",
            "exact_list_concentration",
            "family_concentration",
            "archetype_concentration",
            "belief_health",
            "open_world_probability",
            "unresolved_open_world_probability",
        )
        probabilities = {
            name: numeric(name)
            for name in probability_fields
        }
        if any(
            value < -tolerance or value > 1.0 + tolerance
            for value in probabilities.values()
        ):
            raise ValueError("belief-summary probabilities must lie in [0, 1]")
        if (
            probabilities["unresolved_open_world_probability"]
            > probabilities["open_world_probability"] + tolerance
        ):
            raise ValueError(
                "unresolved open-world probability cannot exceed total "
                "open-world probability"
            )
        if (
            probabilities["exact_list_concentration"]
            > 1.0 - probabilities["open_world_probability"] + tolerance
        ):
            raise ValueError(
                "exact-list concentration cannot exceed absolute exact-list "
                "mass"
            )

        entropy = numeric("posterior_entropy")
        normalized_entropy = numeric("normalized_entropy")
        exact_entropy = numeric("exact_list_entropy")
        exact_normalized_entropy = numeric("exact_list_normalized_entropy")
        if entropy < 0 or exact_entropy < 0:
            raise ValueError("belief-summary entropy must be non-negative")
        if not 0.0 <= normalized_entropy <= 1.0 + tolerance or not (
            0.0 <= exact_normalized_entropy <= 1.0 + tolerance
        ):
            raise ValueError("normalized entropy must lie in [0, 1]")
        if self.hypothesis_count <= 1 and (
            entropy > tolerance or normalized_entropy > tolerance
        ):
            raise ValueError(
                "a materialized posterior with at most one atom has zero entropy"
            )
        if self.hypothesis_count > 1 and (
            entropy > log(self.hypothesis_count) + tolerance
        ):
            raise ValueError(
                "posterior_entropy exceeds the materialized support bound"
            )
        if exact_effective <= tolerance and (
            exact_entropy > tolerance
            or exact_normalized_entropy > tolerance
        ):
            raise ValueError(
                "zero exact-list mass must report zero exact-list entropy"
            )
        if probabilities["open_world_probability"] == 1.0 and (
            probabilities["confidence"] != 0.0
            or probabilities["exact_list_concentration"] != 0.0
            or exact_effective != 0.0
            or exact_entropy != 0.0
            or exact_normalized_entropy != 0.0
        ):
            raise ValueError(
                "an all-open posterior must report zero exact-list metrics"
            )

        for name in (
            "effective_hypothesis_count",
            "total_component_effective_sample_size",
            "effective_exact_list_count",
            *probability_fields,
            "posterior_entropy",
            "normalized_entropy",
            "exact_list_entropy",
            "exact_list_normalized_entropy",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))

        object.__setattr__(
            self,
            "family_posterior_weights",
            MappingProxyType(dict(sorted(self.family_posterior_weights.items()))),
        )
        object.__setattr__(
            self,
            "archetype_posterior_weights",
            MappingProxyType(
                dict(sorted(self.archetype_posterior_weights.items()))
            ),
        )
        object.__setattr__(
            self,
            "capability_probabilities",
            MappingProxyType(dict(sorted(self.capability_probabilities.items()))),
        )
        for name in (
            "family_posterior_weights",
            "archetype_posterior_weights",
        ):
            values = getattr(self, name).values()
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0
                or value > 1.0 + tolerance
                for value in values
            ):
                raise ValueError(f"{name} must contain probability masses")
            if sum(values) > 1.0 + tolerance:
                raise ValueError(f"{name} cannot exceed total probability mass")

    @property
    def materialized_hypothesis_count(self) -> int:
        """Explicit alias for the legacy materialized atom count."""

        return self.hypothesis_count

    @property
    def materialized_effective_sample_size(self) -> float:
        """Explicit alias for conditional materialized provenance ESS."""

        return self.effective_hypothesis_count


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
    total_component_effective_sample_size: float
    sampler_version: str
    diagnostics: tuple[str, ...]
    fingerprint: str
    hypothesis_profiles: Mapping[str, DeckVariantProfile] = field(
        default_factory=dict
    )
    hypothesis_likelihood_factors: Mapping[str, float] = field(
        default_factory=dict
    )
    hypothesis_likelihood_terms: Mapping[
        str,
        tuple[ObservableLikelihoodFactor, ...],
    ] = field(default_factory=dict)
    family_posterior_weights: Mapping[str, float] = field(default_factory=dict)
    archetype_posterior_weights: Mapping[str, float] = field(
        default_factory=dict
    )
    capability_probabilities: Mapping[str, CapabilityProbability] = field(
        default_factory=dict
    )
    unresolved_open_world_probability: float = 0.0
    repair_assessments: tuple[OpenWorldRepairAssessment, ...] = ()
    open_world_likelihood_factor: float = 1.0
    open_world_likelihood_terms: tuple[ObservableLikelihoodFactor, ...] = ()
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
        for name in (
            "hypothesis_profiles",
            "hypothesis_likelihood_factors",
            "hypothesis_likelihood_terms",
            "family_posterior_weights",
            "archetype_posterior_weights",
            "capability_probabilities",
        ):
            object.__setattr__(
                self,
                name,
                MappingProxyType(dict(sorted(getattr(self, name).items()))),
            )
        if (
            not isfinite(self.unresolved_open_world_probability)
            or not 0.0 <= self.unresolved_open_world_probability <= 1.0
        ):
            raise ValueError("unresolved open-world probability is invalid")
        if any(
            not isfinite(weight) or weight < 0
            for weight in self.posterior_weights.values()
        ):
            raise ValueError("posterior weights must be finite and non-negative")
        if any(
            not isfinite(factor) or factor <= 0
            for factor in self.hypothesis_likelihood_factors.values()
        ):
            raise ValueError("likelihood factors must be finite and positive")
        if (
            not isfinite(self.open_world_likelihood_factor)
            or self.open_world_likelihood_factor <= 0
        ):
            raise ValueError(
                "open-world likelihood factor must be finite and positive"
            )
        materialized_count = sum(
            self.posterior_weights.get(item.hypothesis_id, 0.0) > 0
            for item in self.opponent_list_hypotheses
        )
        if (
            not isfinite(self.effective_hypothesis_count)
            or self.effective_hypothesis_count < 0
            or self.effective_hypothesis_count > materialized_count + 1e-9
        ):
            raise ValueError(
                "materialized effective hypothesis count is inconsistent"
            )
        if (
            not isfinite(self.total_component_effective_sample_size)
            or self.total_component_effective_sample_size < 0
            or (
                0 < self.total_component_effective_sample_size < 1.0 - 1e-9
            )
        ):
            raise ValueError("total-component effective sample size is invalid")
        total = (
            sum(self.posterior_weights.values())
            + self.unresolved_open_world_probability
        )
        if total > 0 and abs(total - 1.0) > 1e-9:
            raise ValueError(
                "materialized plus unresolved posterior mass must sum to one"
            )

    @property
    def materialized_hypothesis_count(self) -> int:
        return sum(
            self.posterior_weights.get(item.hypothesis_id, 0.0) > 0
            for item in self.opponent_list_hypotheses
        )

    @property
    def materialized_effective_sample_size(self) -> float:
        return self.effective_hypothesis_count

    @property
    def is_supported(self) -> bool:
        return bool(self.opponent_list_hypotheses) and not self.unsupported_evidence

    @property
    def summary(self) -> BeliefSummary:
        materialized_weights = tuple(
            self.posterior_weights.get(item.hypothesis_id, 0.0)
            for item in self.opponent_list_hypotheses
            if self.posterior_weights.get(item.hypothesis_id, 0.0) > 0
        )
        (
            materialized_entropy,
            materialized_normalized_entropy,
            materialized_effective_count,
        ) = _conditional_distribution_metrics(materialized_weights)
        if (
            abs(
                materialized_effective_count
                - self.effective_hypothesis_count
            )
            > 1e-9
        ):
            raise ValueError(
                "stored materialized ESS disagrees with posterior atoms"
            )

        exact_weights: Counter[str] = Counter()
        for hypothesis in self.opponent_list_hypotheses:
            if hypothesis.is_open_world_residual:
                continue
            weight = self.posterior_weights.get(hypothesis.hypothesis_id, 0.0)
            if weight > 0:
                exact_weights[hypothesis.deck_fingerprint] += weight
        (
            exact_entropy,
            exact_normalized_entropy,
            effective_exact_count,
        ) = _conditional_distribution_metrics(tuple(exact_weights.values()))
        exact_concentration = max(exact_weights.values(), default=0.0)

        unknown_weight_raw = (
            sum(
                self.posterior_weights.get(item.hypothesis_id, 0.0)
                for item in self.opponent_list_hypotheses
                if item.unknown_component
            )
            + self.unresolved_open_world_probability
        )
        known_component_mass = sum(
            self.posterior_weights.get(item.hypothesis_id, 0.0)
            for item in self.opponent_list_hypotheses
            if not item.unknown_component
        )
        open_world_weight_raw = (
            sum(
                self.posterior_weights.get(item.hypothesis_id, 0.0)
                for item in self.opponent_list_hypotheses
                if item.is_open_world_residual
            )
            + self.unresolved_open_world_probability
        )
        total_probability = (
            sum(materialized_weights) + self.unresolved_open_world_probability
        )
        unknown_weight = (
            1.0
            if total_probability > 0.0 and known_component_mass == 0.0
            else min(1.0, max(0.0, unknown_weight_raw))
        )
        open_world_weight = (
            1.0
            if total_probability > 0.0 and not exact_weights
            else min(1.0, max(0.0, open_world_weight_raw))
        )
        # Health measures posterior mass supported without a synthesized
        # completion, while list concentration answers the separate question
        # "how narrowly do we identify an exact list?"  A residual remains
        # usable but must never masquerade as exact-list certainty just because
        # it is the only surviving completion.
        belief_health = (
            max(0.0, 1.0 - open_world_weight)
            if self.is_supported
            else 0.0
        )
        # Preserve the legacy scalar for downstream callers, but give it one
        # clear meaning: top exact-list posterior mass.  Callers that care
        # about evidence health or ambiguity can now read those independently.
        confidence = exact_concentration
        return BeliefSummary(
            evidence_fingerprint=self.evidence_fingerprint,
            prior_version=self.prior_version,
            hypothesis_count=len(materialized_weights),
            effective_hypothesis_count=self.effective_hypothesis_count,
            unknown_component_weight=unknown_weight,
            confidence=confidence,
            diagnostics=self.diagnostics,
            posterior_entropy=materialized_entropy,
            normalized_entropy=materialized_normalized_entropy,
            total_component_effective_sample_size=(
                self.total_component_effective_sample_size
            ),
            exact_list_concentration=exact_concentration,
            exact_list_entropy=exact_entropy,
            exact_list_normalized_entropy=exact_normalized_entropy,
            effective_exact_list_count=effective_exact_count,
            family_concentration=max(
                (
                    weight
                    for family_id, weight
                    in self.family_posterior_weights.items()
                    if family_id != UNCLASSIFIED_FAMILY_ID
                ),
                default=0.0,
            ),
            archetype_concentration=max(
                (
                    weight
                    for archetype_id, weight
                    in self.archetype_posterior_weights.items()
                    if archetype_id != UNCLASSIFIED_ARCHETYPE_ID
                ),
                default=0.0,
            ),
            belief_health=belief_health,
            open_world_probability=open_world_weight,
            unresolved_open_world_probability=(
                self.unresolved_open_world_probability
            ),
            family_posterior_weights=self.family_posterior_weights,
            archetype_posterior_weights=self.archetype_posterior_weights,
            capability_probabilities=self.capability_probabilities,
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
    catalog_fingerprint: str | None = None,
    open_world_prior_mass: float = 0.0,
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
        "catalog": catalog_fingerprint,
        "open_world_prior_mass": open_world_prior_mass,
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
    hypothesis_prefix: str,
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
        result.append(
            DeckHypothesis(
                hypothesis_id=f"{hypothesis_prefix}:{fingerprint}",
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
    open_world_prior_mass: float = OPEN_WORLD_PRIOR_MASS,
    prior_version: str = OPPONENT_PRIOR_VERSION,
    definitions: Mapping[int, CardDefinition] | None = None,
) -> OpponentPrior:
    """Build exact catalog atoms plus an explicit out-of-catalog reserve.

    ``unknown_mass`` is retained as the public knob that divides explicitly
    supplied known lists from the general catalog reservoir.  Both are exact
    catalog-list atoms.  Only ``open_world_prior_mass`` owns out-of-catalog
    probability; contradicted catalog atoms can never donate mass to it.
    """

    if not isfinite(unknown_mass) or not 0.0 < unknown_mass <= 1.0:
        raise ValueError("unknown_mass must be in (0, 1]")
    if not unknown_library:
        raise ValueError("unknown_library must contain validated decklists")
    if (
        not isfinite(open_world_prior_mass)
        or not 0.0 <= open_world_prior_mass < 1.0
    ):
        raise ValueError("open_world_prior_mass must lie in [0, 1)")
    catalog_mass = 1.0 - open_world_prior_mass
    known_fraction = 1.0 - unknown_mass if known_hypotheses else 0.0
    unknown_fraction = 1.0 - known_fraction
    known_mass = catalog_mass * known_fraction
    actual_unknown_mass = catalog_mass * unknown_fraction
    hypotheses = [
        *_normalize_weighted(
            known_hypotheses,
            unknown_component=False,
            hypothesis_prefix="known",
            total_mass=known_mass,
        ),
        *_normalize_weighted(
            unknown_library,
            unknown_component=False,
            hypothesis_prefix="catalog",
            total_mass=actual_unknown_mass,
        ),
    ]
    if not hypotheses:
        raise ValueError(
            "catalog inputs must contain a positive-weight complete decklist"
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
    catalog_profiles = (
        build_catalog_profile_index(
            {
                item.deck_fingerprint: item.deck
                for item in hypotheses
            },
            definitions,
        )
        if definitions is not None
        else None
    )
    return OpponentPrior(
        hypotheses=tuple(hypotheses),
        prior_version=prior_version,
        fingerprint=_prior_fingerprint(
            hypotheses,
            version=prior_version,
            catalog_fingerprint=(
                None
                if catalog_profiles is None
                else catalog_profiles.fingerprint
            ),
            open_world_prior_mass=open_world_prior_mass,
        ),
        catalog_profiles=catalog_profiles,
        open_world_prior_mass=open_world_prior_mass,
        definitions=definitions,
    )


def load_validated_deck_library(
    directory: str | Path,
    definitions: Mapping[int, CardDefinition],
) -> ValidatedDeckLibrary:
    """Load valid CSV decks and report every rejected file deterministically."""

    root = Path(directory)
    paths = tuple(sorted(root.glob("*.csv")))
    entries: list[DeckLibraryEntry] = []
    skipped: list[SkippedDeckDiagnostic] = []
    for path in paths:
        try:
            deck = tuple(load_deck(path))
        except (OSError, UnicodeError, ValueError) as exc:
            skipped.append(
                SkippedDeckDiagnostic(
                    path=str(path),
                    stage="parse",
                    reason_codes=("deck_csv_parse_error",),
                    messages=(f"{type(exc).__name__}: {exc}",),
                )
            )
            continue
        errors = validate_deck(deck, definitions)
        if errors:
            skipped.append(
                SkippedDeckDiagnostic(
                    path=str(path),
                    stage="validation",
                    reason_codes=tuple(
                        _deck_validation_reason_code(error)
                        for error in errors
                    ),
                    messages=tuple(errors),
                )
            )
            continue
        entries.append((deck, 1.0, str(path), path.stem))
    return ValidatedDeckLibrary(
        entries=tuple(entries),
        discovered_csv_count=len(paths),
        skipped=tuple(skipped),
    )


def _deck_validation_reason_code(message: str) -> str:
    if message.startswith("deck has "):
        return "wrong_card_count"
    if message.startswith("card ids missing from card database:"):
        return "missing_card_definition"
    if message.endswith(" copies; max is 4"):
        return "copy_limit_exceeded"
    return "deck_validation_error"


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


def _repair_deck_for_public_evidence(
    deck: Sequence[int],
    evidence_counts: Counter[int],
    *,
    profile: DeckVariantProfile | None,
) -> tuple[
    tuple[int, ...],
    int,
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
] | None:
    """Return the nearest deterministic 60-card completion of public facts.

    This is not an inferred exact list.  It is an explicitly degraded
    open-world particle used only when every stored residual-list hypothesis
    is contradicted by public evidence.  The construction preserves as much
    of one plausible donor list as possible, adds only copies proven by
    evidence, never removes a proven copy, and prefers non-core cards over
    evolution pieces or Energy when a lightweight donor profile is available.
    """

    if sum(evidence_counts.values()) > 60:
        return None
    counts = Counter(deck)
    deficits = Counter(
        {
            card_id: required - counts.get(card_id, 0)
            for card_id, required in evidence_counts.items()
            if required > counts.get(card_id, 0)
        }
    )
    edits = sum(deficits.values())
    if edits == 0:
        return tuple(deck), 0, (), ()

    core_ids = frozenset(() if profile is None else profile.core_card_ids)
    energy_ids = frozenset(() if profile is None else profile.energy_card_ids)
    evolution_ids = frozenset(
        () if profile is None else profile.evolution_card_ids
    )
    removable = sorted(
        (
            (counts[card_id] - evidence_counts.get(card_id, 0), card_id)
            for card_id in counts
            if counts[card_id] > evidence_counts.get(card_id, 0)
        ),
        key=lambda item: (
            item[1] in core_ids,
            item[1] in evolution_ids,
            item[1] in energy_ids,
            -item[0],
            item[1],
        ),
    )
    remaining = edits
    removed_counts: Counter[int] = Counter()
    for available, card_id in removable:
        removed = min(available, remaining)
        counts[card_id] -= removed
        removed_counts[card_id] += removed
        remaining -= removed
        if remaining == 0:
            break
    if remaining:
        return None
    counts.update(deficits)
    repaired = tuple(
        card_id
        for card_id, count in sorted(counts.items())
        for _ in range(count)
    )
    if len(repaired) != 60:
        return None
    return (
        repaired,
        edits,
        tuple(sorted(removed_counts.items())),
        tuple(sorted(deficits.items())),
    )


def _repair_assessment(
    *,
    donor: DeckHypothesis,
    component_weight: float,
    repaired_fingerprint: str | None,
    edits: int,
    removed_cards: tuple[tuple[int, int], ...],
    added_cards: tuple[tuple[int, int], ...],
    profile: DeckVariantProfile | None,
    reason_code: str,
) -> OpenWorldRepairAssessment:
    removed = Counter(dict(removed_cards))
    core_removed = (
        sum(removed[card_id] for card_id in profile.core_card_ids)
        if profile is not None
        else 0
    )
    energy_removed = (
        sum(removed[card_id] for card_id in profile.energy_card_ids)
        if profile is not None
        else 0
    )
    evolution_removed = (
        sum(removed[card_id] for card_id in profile.evolution_card_ids)
        if profile is not None
        else 0
    )
    quality = (
        REPAIR_EDIT_RETENTION**edits
        * REPAIR_CORE_COPY_RETENTION**core_removed
        * REPAIR_ENERGY_COPY_RETENTION**energy_removed
        * REPAIR_EVOLUTION_COPY_RETENTION**evolution_removed
    )
    if repaired_fingerprint is None or reason_code != "materialized":
        quality = 0.0
    quality = max(0.0, min(1.0, quality))
    return OpenWorldRepairAssessment(
        donor_hypothesis_id=donor.hypothesis_id,
        repaired_deck_fingerprint=repaired_fingerprint,
        edit_count=edits,
        removed_cards=removed_cards,
        added_cards=added_cards,
        core_copies_removed=core_removed,
        energy_copies_removed=energy_removed,
        evolution_copies_removed=evolution_removed,
        materialization_quality=quality,
        unresolved_prior_mass=component_weight * (1.0 - quality),
        reason_code=reason_code,
    )


def _open_world_residuals(
    *,
    donors: Sequence[DeckHypothesis],
    component_mass: float,
    evidence_counts: Counter[int],
    snapshot: GameSnapshot,
    opponent: PlayerIndex,
    known_hidden_cards: Mapping[str, tuple[CardReference, ...]],
    catalog_profiles: CatalogProfileIndex | None,
    definitions: Mapping[int, CardDefinition] | None,
) -> tuple[
    tuple[
        tuple[DeckHypothesis, HiddenZoneBelief, DeckVariantProfile | None],
        ...,
    ],
    tuple[OpenWorldRepairAssessment, ...],
    Mapping[tuple[str | None, str | None], float],
]:
    """Materialize bounded witnesses owned by the open-world component.

    Catalog lists are templates only.  Their rejected (or accepted) exact-list
    weights never become open-world probability.  The caller supplies the
    complete raw component mass, which is divided among a few best repairs;
    repair quality decides only how much can be represented concretely.
    """

    if component_mass <= 0:
        return (), (), {}

    grouped: dict[
        tuple[str, str | None, str | None, str | None],
        tuple[
            tuple[int, ...],
            float,
            set[str],
            set[str],
            DeckVariantProfile | None,
        ],
    ] = {}
    candidates: list[
        tuple[
            DeckHypothesis,
            DeckVariantProfile | None,
            tuple[int, ...],
            int,
            tuple[tuple[int, int], ...],
            tuple[tuple[int, int], ...],
            str,
            HiddenZoneBelief,
            float,
        ]
    ] = []
    failures: list[
        tuple[
            DeckHypothesis,
            DeckVariantProfile | None,
            int,
            tuple[tuple[int, int], ...],
            tuple[tuple[int, int], ...],
            str,
        ]
    ] = []
    unresolved: Counter[tuple[str | None, str | None]] = Counter()
    catalog_fingerprints = frozenset(
        hypothesis.deck_fingerprint for hypothesis in donors
    )
    for hypothesis in donors:
        donor_profile = (
            None
            if catalog_profiles is None
            else catalog_profiles.profile_for(hypothesis.deck_fingerprint)
        )
        repaired = _repair_deck_for_public_evidence(
            hypothesis.deck,
            evidence_counts,
            profile=donor_profile,
        )
        if repaired is None:
            failures.append(
                (
                    hypothesis,
                    donor_profile,
                    60,
                    (),
                    (),
                    "repair_unavailable",
                )
            )
            continue
        deck, edits, removed_cards, added_cards = repaired
        fingerprint = _deck_fingerprint(deck)
        if fingerprint in catalog_fingerprints:
            failures.append(
                (
                    hypothesis,
                    donor_profile,
                    edits,
                    removed_cards,
                    added_cards,
                    "catalog_exact_proxy_not_materialized",
                )
            )
            continue
        constraint = build_snapshot_belief(
            deck,
            snapshot,
            opponent,
            known_hidden_cards=known_hidden_cards,
            allowed_restricted_zones=("active",),
        )
        provisional = _repair_assessment(
            donor=hypothesis,
            component_weight=1.0,
            repaired_fingerprint=(fingerprint if constraint.is_consistent else None),
            edits=edits,
            removed_cards=removed_cards,
            added_cards=added_cards,
            profile=donor_profile,
            reason_code=(
                "materialized"
                if constraint.is_consistent
                else "hidden_constraint_inconsistent"
            ),
        )
        if provisional.materialization_quality <= 0:
            failures.append(
                (
                    hypothesis,
                    donor_profile,
                    edits,
                    removed_cards,
                    added_cards,
                    provisional.reason_code,
                )
            )
            continue
        candidates.append(
            (
                hypothesis,
                donor_profile,
                deck,
                edits,
                removed_cards,
                added_cards,
                fingerprint,
                constraint,
                provisional.materialization_quality,
            )
        )

    candidate_groups = defaultdict(list)
    for candidate in candidates:
        candidate_groups[candidate[6]].append(candidate)
    ranked_fingerprints = tuple(
        fingerprint
        for fingerprint, members in sorted(
            candidate_groups.items(),
            key=lambda item: (
                -sum(
                    member[0].prior_weight * member[8]
                    for member in item[1]
                ),
                min(member[3] for member in item[1]),
                item[0],
            ),
        )[:OPEN_WORLD_REPAIR_WITNESS_LIMIT]
    )
    selected_fingerprints = frozenset(ranked_fingerprints)
    selected = [
        candidate
        for candidate in candidates
        if candidate[6] in selected_fingerprints
    ]
    if not selected:
        unresolved[(None, None)] += component_mass
        if not donors:
            return (), (), dict(unresolved)
        failure = min(
            failures,
            key=lambda item: (item[5], item[0].hypothesis_id),
        )
        assessment = _repair_assessment(
            donor=failure[0],
            component_weight=component_mass,
            repaired_fingerprint=None,
            edits=failure[2],
            removed_cards=failure[3],
            added_cards=failure[4],
            profile=failure[1],
            reason_code=failure[5],
        )
        return (), (assessment,), dict(unresolved)

    donor_weight = sum(item.prior_weight for item in donors)
    selected_weight = sum(item[0].prior_weight for item in selected)
    if donor_weight <= 0:
        unresolved[(None, None)] += component_mass
        return (), (), dict(unresolved)
    unresolved[(None, None)] += component_mass * (
        1.0 - selected_weight / donor_weight
    )
    assessments: list[OpenWorldRepairAssessment] = []
    for (
        hypothesis,
        donor_profile,
        deck,
        edits,
        removed_cards,
        added_cards,
        fingerprint,
        constraint,
        _quality,
    ) in selected:
        allocated_weight = (
            component_mass * hypothesis.prior_weight / donor_weight
        )
        assessment = _repair_assessment(
            donor=hypothesis,
            component_weight=allocated_weight,
            repaired_fingerprint=fingerprint,
            edits=edits,
            removed_cards=removed_cards,
            added_cards=added_cards,
            profile=donor_profile,
            reason_code="materialized",
        )
        assessments.append(assessment)
        unresolved[(None, None)] += assessment.unresolved_prior_mass
        represented_weight = (
            allocated_weight * assessment.materialization_quality
        )
        if represented_weight <= 0:
            continue

        # The donor profile is used only to preserve important cards while
        # repairing.  Hierarchy metadata is always rebuilt from repaired
        # contents; without definitions the witness remains unclassified.
        repaired_profile: DeckVariantProfile | None = None
        if definitions is not None:
            try:
                repaired_profile = build_deck_variant_profile(
                    deck,
                    definitions,
                    deck_fingerprint=fingerprint,
                )
            except ValueError:
                repaired_profile = None
        hierarchy_key = (
            None if repaired_profile is None else repaired_profile.family_id,
            None if repaired_profile is None else repaired_profile.archetype_id,
        )
        group_key = (
            fingerprint,
            *hierarchy_key,
            None if repaired_profile is None else repaired_profile.fingerprint,
        )
        previous = grouped.get(group_key)
        if previous is None:
            grouped[group_key] = (
                deck,
                represented_weight,
                {hypothesis.source},
                {hypothesis.label},
                repaired_profile,
            )
        else:
            grouped[group_key] = (
                previous[0],
                previous[1] + represented_weight,
                {*previous[2], hypothesis.source},
                {*previous[3], hypothesis.label},
                previous[4],
            )

    residuals: list[
        tuple[DeckHypothesis, HiddenZoneBelief, DeckVariantProfile | None]
    ] = []
    for (fingerprint, family_id, archetype_id, profile_fingerprint), (
        deck,
        weight,
        sources,
        labels,
        profile,
    ) in sorted(grouped.items(), key=lambda item: repr(item[0])):
        constraint = build_snapshot_belief(
            deck,
            snapshot,
            opponent,
            known_hidden_cards=known_hidden_cards,
            allowed_restricted_zones=("active",),
        )
        if not constraint.is_consistent:
            unresolved[(None, None)] += weight
            continue
        hierarchy_digest = hashlib.sha256(
            (
                f"{family_id}:{archetype_id}:{profile_fingerprint}"
            ).encode("utf-8")
        ).hexdigest()[:10]
        hypothesis = DeckHypothesis(
            hypothesis_id=(
                f"{_OPEN_WORLD_RESIDUAL_PREFIX}{fingerprint}:"
                f"{hierarchy_digest}"
            ),
            deck=deck,
            prior_weight=weight,
            source="open-world-residual:" + "|".join(sorted(sources)),
            label="open-world completion from " + "|".join(sorted(labels)),
            unknown_component=True,
            deck_fingerprint=fingerprint,
        )
        residuals.append((hypothesis, constraint, profile))
    return tuple(residuals), tuple(assessments), dict(unresolved)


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


def _observable_likelihood_factor(
    hypothesis: DeckHypothesis,
    *,
    evidence_counts: Counter[int],
    snapshot: GameSnapshot,
    opponent: PlayerIndex,
    catalog_profiles: CatalogProfileIndex | None,
) -> tuple[float, tuple[ObservableLikelihoodFactor, ...]]:
    """Return a tempered factor from observable, non-duplicated evidence.

    Exact membership is handled by the hard-consistency pass.  This function
    only distinguishes compatible lists by excess printed copies of uncommon
    revealed cards and, during a provable setup snapshot, by the share of Basic
    starters matching the observed Active.  It intentionally does not infer
    unobserved actions, abilities, or expected-but-absent behavior.
    """

    if catalog_profiles is None:
        return 1.0, ()
    counts = Counter(hypothesis.deck)
    factor = 1.0
    terms: list[ObservableLikelihoodFactor] = []
    for card_id, observed in sorted(evidence_counts.items()):
        document_frequency = catalog_profiles.card_document_frequency.get(
            card_id,
            0,
        ) / max(1, catalog_profiles.deck_count)
        if document_frequency >= GENERIC_CARD_DOCUMENT_FREQUENCY:
            terms.append(
                ObservableLikelihoodFactor(
                    name="generic_reveal_neutral",
                    factor=1.0,
                    evidence=(
                        ("card_id", str(card_id)),
                        ("document_frequency", f"{document_frequency:.12f}"),
                        ("observed_copies", str(observed)),
                        ("printed_copies", str(counts.get(card_id, 0))),
                    ),
                )
            )
            continue
        excess_copies = max(0, counts.get(card_id, 0) - observed)
        rarity = 1.0 - document_frequency
        term_factor = 1.0 + (
            SIGNATURE_REVEAL_COPY_TEMPER
            * rarity
            * min(3, excess_copies)
            / 3.0
        )
        terms.append(
            ObservableLikelihoodFactor(
                name="signature_reveal_copy_count",
                factor=term_factor,
                evidence=(
                    ("card_id", str(card_id)),
                    ("document_frequency", f"{document_frequency:.12f}"),
                    ("observed_copies", str(observed)),
                    ("printed_copies", str(counts.get(card_id, 0))),
                    ("temper", f"{SIGNATURE_REVEAL_COPY_TEMPER:.12f}"),
                ),
            )
        )
        factor *= term_factor

    profile = catalog_profiles.profile_for(hypothesis.deck_fingerprint)
    active = snapshot.player(opponent).active
    if (
        profile is not None
        and active is not None
        and snapshot.turn_player_source == TurnPlayerSource.SETUP
        and active.card_id in profile.basic_pokemon_ids
    ):
        basic_count = sum(counts[card_id] for card_id in profile.basic_pokemon_ids)
        if basic_count > 0:
            matching_share = counts[active.card_id] / basic_count
            term_factor = (
                1.0 - OPENING_ACTIVE_TEMPER
                + OPENING_ACTIVE_TEMPER * matching_share
            )
            terms.append(
                ObservableLikelihoodFactor(
                    name="setup_active_basic_share",
                    factor=term_factor,
                    evidence=(
                        ("active_card_id", str(active.card_id)),
                        ("basic_copies", str(basic_count)),
                        (
                            "matching_copies",
                            str(counts[active.card_id]),
                        ),
                        ("temper", f"{OPENING_ACTIVE_TEMPER:.12f}"),
                    ),
                )
            )
            factor *= term_factor
    return factor, tuple(terms)


def _open_world_likelihood_factor(
    *,
    evidence_counts: Counter[int],
    catalog_profiles: CatalogProfileIndex | None,
) -> tuple[float, tuple[ObservableLikelihoodFactor, ...]]:
    """Approximate positive-evidence likelihood for out-of-catalog decks.

    Each signature card uses catalog document frequency blended with a fixed
    tech-innovation rate.  The component uses the strongest single signature
    rather than multiplying correlated cards as if they were independent.
    It never reads rejected catalog weights, reasons from absence, or pretends
    to be a generative deck builder.
    """

    if not evidence_counts or catalog_profiles is None:
        return 1.0, ()
    signature_factors: list[float] = []
    terms: list[ObservableLikelihoodFactor] = []
    for card_id, observed_copies in sorted(evidence_counts.items()):
        document_frequency = (
            catalog_profiles.card_document_frequency.get(card_id, 0)
            / max(1, catalog_profiles.deck_count)
        )
        if document_frequency >= GENERIC_CARD_DOCUMENT_FREQUENCY:
            terms.append(
                ObservableLikelihoodFactor(
                    name="open_world_generic_card_neutral",
                    factor=1.0,
                    evidence=(
                        ("card_id", str(card_id)),
                        (
                            "document_frequency",
                            f"{document_frequency:.12f}",
                        ),
                        ("observed_copies", str(observed_copies)),
                    ),
                )
            )
            continue
        card_factor = document_frequency + (
            OPEN_WORLD_TECH_INNOVATION_RATE
            * (1.0 - document_frequency)
        )
        terms.append(
            ObservableLikelihoodFactor(
                name="open_world_card_document_frequency",
                factor=card_factor,
                evidence=(
                    ("card_id", str(card_id)),
                    ("document_frequency", f"{document_frequency:.12f}"),
                    (
                        "tech_innovation_rate",
                        f"{OPEN_WORLD_TECH_INNOVATION_RATE:.12f}",
                    ),
                    ("observed_copies", str(observed_copies)),
                ),
            )
        )
        signature_factors.append(card_factor)
    return min(signature_factors, default=1.0), tuple(terms)


def _posterior_hierarchy(
    hypotheses: Sequence[DeckHypothesis],
    posterior: Mapping[str, float],
    profiles: Mapping[str, DeckVariantProfile],
    unresolved_by_hierarchy: Mapping[
        tuple[str | None, str | None],
        float,
    ],
) -> tuple[
    Mapping[str, float],
    Mapping[str, float],
    Mapping[str, CapabilityProbability],
]:
    families: Counter[str] = Counter()
    archetypes: Counter[str] = Counter()
    exact_capabilities: Counter[str] = Counter()
    all_capabilities: set[str] = set()
    open_world_mass = sum(unresolved_by_hierarchy.values())

    for hypothesis in hypotheses:
        weight = posterior.get(hypothesis.hypothesis_id, 0.0)
        if hypothesis.is_open_world_residual:
            open_world_mass += weight
        profile = profiles.get(hypothesis.hypothesis_id)
        if profile is None:
            families[UNCLASSIFIED_FAMILY_ID] += weight
            archetypes[UNCLASSIFIED_ARCHETYPE_ID] += weight
            continue
        families[profile.family_id] += weight
        archetypes[profile.archetype_id] += weight
        all_capabilities.update(profile.role_capabilities)
        if hypothesis.is_open_world_residual:
            continue
        for capability in profile.role_capabilities:
            exact_capabilities[capability] += weight

    if open_world_mass > 0:
        all_capabilities.update(DECK_CAPABILITY_LABELS)

    for (family_id, archetype_id), weight in unresolved_by_hierarchy.items():
        families[
            UNCLASSIFIED_FAMILY_ID if family_id is None else family_id
        ] += weight
        archetypes[
            UNCLASSIFIED_ARCHETYPE_ID
            if archetype_id is None
            else archetype_id
        ] += weight

    capabilities = {
        capability: CapabilityProbability(
            lower_probability=min(1.0, exact_capabilities[capability]),
            upper_probability=min(
                1.0,
                exact_capabilities[capability] + open_world_mass,
            ),
        )
        for capability in sorted(all_capabilities)
    }
    return dict(families), dict(archetypes), capabilities


def condition_belief(
    *,
    snapshot: GameSnapshot,
    own_deck: Sequence[int],
    own_player: PlayerIndex,
    prior: OpponentPrior,
    public_knowledge: PublicKnowledgeState,
) -> BeliefState:
    """Condition complete lists and retain a degraded open-world fallback."""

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
    residual_diagnostics: list[str] = []
    raw_weights: dict[str, float] = {}
    likelihood_factors: dict[str, float] = {}
    likelihood_terms: dict[str, tuple[ObservableLikelihoodFactor, ...]] = {}
    hypothesis_profiles: dict[str, DeckVariantProfile] = {}
    repair_assessments: tuple[OpenWorldRepairAssessment, ...] = ()
    unresolved_raw: Counter[tuple[str | None, str | None]] = Counter()
    open_world_likelihood, open_world_likelihood_terms = (
        _open_world_likelihood_factor(
            evidence_counts=evidence_counts,
            catalog_profiles=prior.catalog_profiles,
        )
    )
    open_world_raw_mass = (
        prior.open_world_prior_mass * open_world_likelihood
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
        factor, terms = _observable_likelihood_factor(
            hypothesis,
            evidence_counts=evidence_counts,
            snapshot=snapshot,
            opponent=opponent,
            catalog_profiles=prior.catalog_profiles,
        )
        likelihood_factors[hypothesis.hypothesis_id] = factor
        likelihood_terms[hypothesis.hypothesis_id] = terms
        raw_weights[hypothesis.hypothesis_id] = hypothesis.prior_weight * factor
        if prior.catalog_profiles is not None:
            profile = prior.catalog_profiles.profile_for(
                hypothesis.deck_fingerprint
            )
            if profile is not None:
                hypothesis_profiles[hypothesis.hypothesis_id] = profile

    # Observable evidence may redistribute probability among compatible exact
    # catalog lists, but it must not manufacture or destroy catalog-component
    # mass relative to the independently scored open-world reserve.  Without
    # this normalization, several correlated signature reveals compound into
    # an accidental prior-component transfer.
    accepted_catalog = tuple(
        hypothesis
        for hypothesis in accepted
        if hypothesis.is_catalog_exact_list
    )
    surviving_catalog_mass = sum(
        hypothesis.prior_weight for hypothesis in accepted_catalog
    )
    tempered_catalog_mass = sum(
        raw_weights[hypothesis.hypothesis_id]
        for hypothesis in accepted_catalog
    )
    catalog_tempering_scale: float | None = None
    if surviving_catalog_mass > 0 and tempered_catalog_mass > 0:
        catalog_tempering_scale = (
            surviving_catalog_mass / tempered_catalog_mass
        )
        for hypothesis in accepted_catalog:
            raw_weights[hypothesis.hypothesis_id] *= catalog_tempering_scale

    # Exact catalog hypotheses are never probability donors.  When ordinary
    # evidence already has exact-list support, the separate open-world reserve
    # remains unresolved rather than masquerading as an unchanged catalog
    # deck.  Repairs are attempted only when every exact list is contradicted.
    if open_world_raw_mass > 0:
        has_exact_support = any(
            hypothesis.is_catalog_exact_list for hypothesis in accepted
        )
        if has_exact_support:
            residuals = ()
            residual_unresolved_raw = {(None, None): open_world_raw_mass}
            residual_diagnostics.append(
                "open_world_unresolved_with_catalog_support"
            )
        else:
            (
                residuals,
                repair_assessments,
                residual_unresolved_raw,
            ) = _open_world_residuals(
                donors=prior.hypotheses,
                component_mass=open_world_raw_mass,
                evidence_counts=evidence_counts,
                snapshot=snapshot,
                opponent=opponent,
                known_hidden_cards=opponent_known_hidden,
                catalog_profiles=prior.catalog_profiles,
                definitions=prior.definitions,
            )
        unresolved_raw.update(residual_unresolved_raw)
        for hypothesis, constraint, profile in residuals:
            accepted.append(hypothesis)
            constraints[hypothesis.hypothesis_id] = constraint
            raw_weights[hypothesis.hypothesis_id] = hypothesis.prior_weight
            likelihood_factors[hypothesis.hypothesis_id] = 1.0
            likelihood_terms[hypothesis.hypothesis_id] = ()
            if profile is not None:
                hypothesis_profiles[hypothesis.hypothesis_id] = profile
        if residuals:
            materialized = tuple(
                item
                for item in repair_assessments
                if item.materialization_quality > 0
            )
            minimum_edits = min(
                (item.edit_count for item in materialized),
                default=0,
            )
            residual_diagnostics.append(
                "open_world_residual_synthesized:"
                f"variants={len(residuals)}:minimum_edits={minimum_edits}"
            )
        unresolved_prior = sum(unresolved_raw.values())
        if unresolved_prior > 0:
            residual_diagnostics.append(
                "open_world_unresolved_raw_mass:"
                f"{unresolved_prior:.12f}"
            )
        residual_diagnostics.append(
            "open_world_component_likelihood:"
            f"prior={prior.open_world_prior_mass:.12f}:"
            f"factor={open_world_likelihood:.12f}:"
            f"raw={open_world_raw_mass:.12f}"
        )

    total = sum(raw_weights.values()) + sum(unresolved_raw.values())
    posterior = (
        {
            item.hypothesis_id: raw_weights[item.hypothesis_id] / total
            for item in accepted
        }
        if total > 0
        else {}
    )
    unresolved_posterior = (
        {
            hierarchy: weight / total
            for hierarchy, weight in unresolved_raw.items()
            if weight > 0
        }
        if total > 0
        else {}
    )
    unresolved_probability = sum(unresolved_posterior.values())
    _, _, materialized_ess = _conditional_distribution_metrics(
        tuple(posterior.values())
    )
    _, _, total_component_ess = _conditional_distribution_metrics(
        (
            *posterior.values(),
            *unresolved_posterior.values(),
        )
    )
    (
        family_posterior,
        archetype_posterior,
        capability_probabilities,
    ) = _posterior_hierarchy(
        accepted,
        posterior,
        hypothesis_profiles,
        unresolved_posterior,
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
    diagnostics.extend(residual_diagnostics)
    if catalog_tempering_scale is not None:
        diagnostics.append(
            "catalog_likelihood_tempering_normalized:"
            f"surviving_prior_mass={surviving_catalog_mass:.12f}:"
            f"tempered_mass={tempered_catalog_mass:.12f}:"
            f"scale={catalog_tempering_scale:.12f}"
        )
    if prior.catalog_profiles is not None:
        signature_cards = sum(
            prior.catalog_profiles.card_document_frequency.get(card_id, 0)
            / max(1, prior.catalog_profiles.deck_count)
            < GENERIC_CARD_DOCUMENT_FREQUENCY
            for card_id in evidence_counts
        )
        diagnostics.append(
            "observable_likelihood_model:"
            f"{LIKELIHOOD_MODEL_VERSION}:"
            f"signature_cards={signature_cards}:"
            f"generic_cards={len(evidence_counts) - signature_cards}:"
            "action_absence_ability_evidence=deferred:"
            "event_likelihood=deferred_no_cross_prompt_event_identity"
        )
    unsupported.extend(identity_diagnostics)
    if not accepted:
        unsupported.append("no_validated_list_supports_public_evidence")
    if not own_constraint.is_consistent:
        unsupported.append("own_hidden_constraints_inconsistent")
        diagnostics.extend(
            f"own:{diagnostic.code}"
            for diagnostic in own_constraint.diagnostics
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
        "unresolved_open_world": [
            [family, archetype, weight]
            for (family, archetype), weight
            in sorted(
                unresolved_posterior.items(),
                key=lambda item: repr(item[0]),
            )
        ],
        "likelihood": sorted(likelihood_factors.items()),
        "open_world_likelihood": open_world_likelihood,
        "open_world_likelihood_terms": [
            {
                "name": term.name,
                "factor": term.factor,
                "evidence": term.evidence,
            }
            for term in open_world_likelihood_terms
        ],
        "likelihood_terms": [
            [
                hypothesis_id,
                [
                    {
                        "name": term.name,
                        "factor": term.factor,
                        "evidence": term.evidence,
                    }
                    for term in terms
                ],
            ]
            for hypothesis_id, terms in sorted(likelihood_terms.items())
        ],
        "family": sorted(family_posterior.items()),
        "archetype": sorted(archetype_posterior.items()),
        "repair": [
            {
                "donor": item.donor_hypothesis_id,
                "deck": item.repaired_deck_fingerprint,
                "quality": item.materialization_quality,
                "unresolved": item.unresolved_prior_mass,
                "reason": item.reason_code,
            }
            for item in repair_assessments
        ],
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
        effective_hypothesis_count=materialized_ess,
        total_component_effective_sample_size=total_component_ess,
        sampler_version=POSTERIOR_SAMPLER_VERSION,
        diagnostics=tuple(diagnostics),
        fingerprint=fingerprint,
        hypothesis_profiles=hypothesis_profiles,
        hypothesis_likelihood_factors=likelihood_factors,
        hypothesis_likelihood_terms=likelihood_terms,
        family_posterior_weights=family_posterior,
        archetype_posterior_weights=archetype_posterior,
        capability_probabilities=capability_probabilities,
        unresolved_open_world_probability=unresolved_probability,
        repair_assessments=repair_assessments,
        open_world_likelihood_factor=open_world_likelihood,
        open_world_likelihood_terms=open_world_likelihood_terms,
    )


__all__ = [
    "BELIEF_STATE_VERSION",
    "GENERIC_CARD_DOCUMENT_FREQUENCY",
    "LIKELIHOOD_MODEL_VERSION",
    "OPEN_WORLD_PRIOR_MASS",
    "OPPONENT_PRIOR_VERSION",
    "OPENING_ACTIVE_TEMPER",
    "POSTERIOR_SAMPLER_VERSION",
    "REPAIR_CORE_COPY_RETENTION",
    "REPAIR_EDIT_RETENTION",
    "REPAIR_ENERGY_COPY_RETENTION",
    "REPAIR_EVOLUTION_COPY_RETENTION",
    "SIGNATURE_REVEAL_COPY_TEMPER",
    "UNCLASSIFIED_ARCHETYPE_ID",
    "UNCLASSIFIED_FAMILY_ID",
    "BeliefState",
    "BeliefSummary",
    "CapabilityProbability",
    "DeckHypothesis",
    "ObservableLikelihoodFactor",
    "OpenWorldRepairAssessment",
    "OpponentPrior",
    "RejectedHypothesis",
    "SkippedDeckDiagnostic",
    "ValidatedDeckLibrary",
    "build_opponent_prior",
    "condition_belief",
    "load_validated_deck_library",
]
