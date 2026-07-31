"""Leakage-aware held-out split contracts for generalization evaluation.

Deck identities, card identities, and mechanic labels in this module are
provenance only.  They determine which examples are withheld; they are never
turned into behavioral model features.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping

from pokemon_tcg_ai.effects.ir import canonical_json as effect_canonical_json
from pokemon_tcg_ai.heuristics.contracts import DeckProfile
from pokemon_tcg_ai.heuristics.deck_profile import (
    recompute_deck_profile_fingerprint,
)

from .contracts import (
    LearningContractError,
    canonical_fingerprint,
)


HELD_OUT_SPLIT_SCHEMA_VERSION = "held-out-split.v3"
HOLDOUT_CONTRACT_SCHEMA_VERSION = "holdout-contract.v2"
CARD_IDENTITY_VERSION = "card-definition-fingerprint.v1"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class SplitValidationError(LearningContractError):
    """Raised when split provenance is ambiguous or permits leakage."""


class GeneralizationAxis(str, Enum):
    DECK = "deck"
    CARD = "card"
    MECHANIC = "mechanic"


class SplitPartition(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


def card_definition_fingerprint(card: object) -> str:
    """Content identity for one card definition in a source profile."""

    return hashlib.sha256(
        effect_canonical_json(
            {
                "version": CARD_IDENTITY_VERSION,
                "card": card,
            }
        ).encode("utf-8")
    ).hexdigest()


def profile_inventory(
    profile: DeckProfile,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Derive conservative card/mechanic tokens from an exact profile."""

    card_ids = tuple(profile.card_counts)
    cards_by_id = {card.card_id: card for card in profile.cards}
    if (
        len(cards_by_id) != len(profile.cards)
        or set(cards_by_id) != set(card_ids)
    ):
        raise SplitValidationError(
            "deck profile cards differ from its card-count inventory"
        )
    cards = tuple(
        sorted(
            card_definition_fingerprint(cards_by_id[card_id])
            for card_id in card_ids
        )
    )
    mechanics = tuple(
        sorted({evidence.role.value for evidence in profile.role_evidence})
    )
    return cards, mechanics


@dataclass(frozen=True, kw_only=True)
class SplitUnit:
    """One atomic group of examples that must remain in one partition."""

    unit_id: str
    group_ids: tuple[str, ...]
    deck_fingerprint: str
    source_profile_fingerprint: str
    source_definition_fingerprint: str
    card_fingerprints: tuple[str, ...] = ()
    mechanic_roles: tuple[str, ...] = ()
    inventory_fingerprint: str = ""

    def __post_init__(self) -> None:
        if (
            not self.unit_id
            or not self.deck_fingerprint
            or not self.source_profile_fingerprint
            or not self.source_definition_fingerprint
        ):
            raise SplitValidationError(
                "split unit and source profile fingerprints are required"
            )
        if any(
            _SHA256_PATTERN.fullmatch(value) is None
            for value in (
                self.source_profile_fingerprint,
                self.source_definition_fingerprint,
            )
        ):
            raise SplitValidationError(
                "split source fingerprints must be lowercase SHA-256 values"
            )
        groups = tuple(sorted(set(self.group_ids)))
        cards = tuple(sorted(set(self.card_fingerprints)))
        mechanics = tuple(sorted(set(self.mechanic_roles)))
        if not groups or any(not value for value in groups):
            raise SplitValidationError(
                "a split unit requires non-empty group IDs"
            )
        if any(not value for value in (*cards, *mechanics)):
            raise SplitValidationError(
                "card fingerprints and mechanic roles must not be empty"
            )
        object.__setattr__(self, "group_ids", groups)
        object.__setattr__(self, "card_fingerprints", cards)
        object.__setattr__(self, "mechanic_roles", mechanics)
        expected_inventory = canonical_fingerprint(
            {
                "deck_fingerprint": self.deck_fingerprint,
                "source_profile_fingerprint": (
                    self.source_profile_fingerprint
                ),
                "source_definition_fingerprint": (
                    self.source_definition_fingerprint
                ),
                "card_fingerprints": list(cards),
                "mechanic_roles": list(mechanics),
            }
        )
        if (
            self.inventory_fingerprint
            and self.inventory_fingerprint != expected_inventory
        ):
            raise SplitValidationError(
                "split unit source inventory fingerprint mismatch"
            )
        object.__setattr__(
            self, "inventory_fingerprint", expected_inventory
        )

    @classmethod
    def from_deck_profile(
        cls,
        *,
        unit_id: str,
        group_ids: tuple[str, ...],
        profile: DeckProfile,
    ) -> SplitUnit:
        """Construct provenance only by deriving it from a deck profile."""

        expected_profile = recompute_deck_profile_fingerprint(profile)
        if profile.profile_fingerprint != expected_profile:
            raise SplitValidationError(
                "deck profile fingerprint differs from its exact payload"
            )
        cards, mechanics = profile_inventory(profile)
        return cls(
            unit_id=unit_id,
            group_ids=group_ids,
            deck_fingerprint=profile.deck_fingerprint,
            source_profile_fingerprint=profile.profile_fingerprint,
            source_definition_fingerprint=(
                profile.definition_fingerprint
            ),
            card_fingerprints=cards,
            mechanic_roles=mechanics,
        )

    def tokens_for(self, axis: GeneralizationAxis) -> tuple[str, ...]:
        if axis is GeneralizationAxis.DECK:
            return (self.deck_fingerprint,)
        if axis is GeneralizationAxis.CARD:
            return self.card_fingerprints
        if axis is GeneralizationAxis.MECHANIC:
            return self.mechanic_roles
        raise SplitValidationError(f"unsupported generalization axis {axis!r}")

    def to_data(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "group_ids": list(self.group_ids),
            "deck_fingerprint": self.deck_fingerprint,
            "source_profile_fingerprint": (
                self.source_profile_fingerprint
            ),
            "source_definition_fingerprint": (
                self.source_definition_fingerprint
            ),
            "card_fingerprints": list(self.card_fingerprints),
            "mechanic_roles": list(self.mechanic_roles),
            "inventory_fingerprint": self.inventory_fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> SplitUnit:
        expected = {
            "unit_id",
            "group_ids",
            "deck_fingerprint",
            "source_profile_fingerprint",
            "source_definition_fingerprint",
            "card_fingerprints",
            "mechanic_roles",
            "inventory_fingerprint",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise SplitValidationError(
                "split unit keys differ from the versioned schema"
            )
        if any(
            not isinstance(raw[name], list)
            for name in (
                "group_ids",
                "card_fingerprints",
                "mechanic_roles",
            )
        ):
            raise SplitValidationError(
                "split unit collection fields must be lists"
            )
        return cls(
            unit_id=raw["unit_id"],
            group_ids=tuple(raw["group_ids"]),
            deck_fingerprint=raw["deck_fingerprint"],
            source_profile_fingerprint=raw[
                "source_profile_fingerprint"
            ],
            source_definition_fingerprint=raw[
                "source_definition_fingerprint"
            ],
            card_fingerprints=tuple(raw["card_fingerprints"]),
            mechanic_roles=tuple(raw["mechanic_roles"]),
            inventory_fingerprint=raw["inventory_fingerprint"],
        )


def verify_split_units_against_profiles(
    units: Iterable[SplitUnit],
    source_profiles: Mapping[str, DeckProfile],
) -> None:
    """Reject any serialized inventory not derived from its exact profile."""

    for unit in units:
        profile = source_profiles.get(unit.source_profile_fingerprint)
        if profile is None:
            raise SplitValidationError(
                "authoritative source profile is missing for split unit "
                f"{unit.unit_id!r}"
            )
        if not isinstance(profile, DeckProfile):
            raise SplitValidationError(
                "source profile registry must contain DeckProfile objects"
            )
        recomputed = recompute_deck_profile_fingerprint(profile)
        if (
            profile.profile_fingerprint != recomputed
            or profile.profile_fingerprint
            != unit.source_profile_fingerprint
            or profile.deck_fingerprint != unit.deck_fingerprint
            or profile.definition_fingerprint
            != unit.source_definition_fingerprint
        ):
            raise SplitValidationError(
                f"split unit {unit.unit_id!r} source identity differs "
                "from its authoritative deck profile"
            )
        cards, mechanics = profile_inventory(profile)
        if (
            unit.card_fingerprints != cards
            or unit.mechanic_roles != mechanics
        ):
            raise SplitValidationError(
                f"split unit {unit.unit_id!r} card/mechanic inventory "
                "differs from its authoritative deck profile"
            )


@dataclass(frozen=True, kw_only=True)
class HoldoutContract:
    """Explicit tokens withheld from training for one evaluation axis."""

    axis: GeneralizationAxis
    validation_tokens: tuple[str, ...]
    test_tokens: tuple[str, ...]
    derivation_seed: str = ""
    schema_version: str = HOLDOUT_CONTRACT_SCHEMA_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != HOLDOUT_CONTRACT_SCHEMA_VERSION:
            raise SplitValidationError("unsupported holdout contract schema")
        if not isinstance(self.axis, GeneralizationAxis):
            raise SplitValidationError(
                "holdout axis must be a GeneralizationAxis"
            )
        validation = tuple(sorted(set(self.validation_tokens)))
        test = tuple(sorted(set(self.test_tokens)))
        if any(not value for value in (*validation, *test)):
            raise SplitValidationError("holdout tokens must not be empty")
        overlap = set(validation).intersection(test)
        if overlap:
            raise SplitValidationError(
                "validation and test holdouts overlap: "
                + ", ".join(sorted(overlap))
            )
        object.__setattr__(self, "validation_tokens", validation)
        object.__setattr__(self, "test_tokens", test)
        expected = canonical_fingerprint(self.fingerprint_payload())
        if self.fingerprint and self.fingerprint != expected:
            raise SplitValidationError("holdout contract fingerprint mismatch")
        object.__setattr__(self, "fingerprint", expected)

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "axis": self.axis.value,
            "validation_tokens": list(self.validation_tokens),
            "test_tokens": list(self.test_tokens),
            "derivation_seed": self.derivation_seed,
        }

    def to_data(self) -> dict[str, Any]:
        return {
            **self.fingerprint_payload(),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> HoldoutContract:
        if not isinstance(raw, Mapping):
            raise SplitValidationError("holdout contract must be an object")
        expected = {
            "schema_version",
            "axis",
            "validation_tokens",
            "test_tokens",
            "derivation_seed",
            "fingerprint",
        }
        if set(raw) != expected:
            raise SplitValidationError(
                "holdout contract keys differ from the versioned schema"
            )
        if not isinstance(raw["validation_tokens"], list) or not isinstance(
            raw["test_tokens"], list
        ):
            raise SplitValidationError("holdout token fields must be lists")
        return cls(
            schema_version=raw["schema_version"],
            axis=GeneralizationAxis(raw["axis"]),
            validation_tokens=tuple(raw["validation_tokens"]),
            test_tokens=tuple(raw["test_tokens"]),
            derivation_seed=raw["derivation_seed"],
            fingerprint=raw["fingerprint"],
        )


@dataclass(frozen=True, kw_only=True)
class SplitAssignment:
    unit_id: str
    partition: SplitPartition
    triggering_tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.unit_id:
            raise SplitValidationError("split assignment unit ID is required")
        triggers = tuple(sorted(set(self.triggering_tokens)))
        if any(not value for value in triggers):
            raise SplitValidationError("triggering tokens must not be empty")
        if self.partition is SplitPartition.TRAIN and triggers:
            raise SplitValidationError(
                "training assignments cannot have holdout triggers"
            )
        if self.partition is not SplitPartition.TRAIN and not triggers:
            raise SplitValidationError(
                "held-out assignments require at least one trigger"
            )
        object.__setattr__(self, "triggering_tokens", triggers)

    def to_data(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "partition": self.partition.value,
            "triggering_tokens": list(self.triggering_tokens),
        }

    @classmethod
    def from_data(cls, raw: object) -> SplitAssignment:
        if not isinstance(raw, Mapping) or set(raw) != {
            "unit_id",
            "partition",
            "triggering_tokens",
        }:
            raise SplitValidationError(
                "split assignment keys differ from the versioned schema"
            )
        if not isinstance(raw["triggering_tokens"], list):
            raise SplitValidationError(
                "split assignment triggers must be a list"
            )
        return cls(
            unit_id=raw["unit_id"],
            partition=SplitPartition(raw["partition"]),
            triggering_tokens=tuple(raw["triggering_tokens"]),
        )


@dataclass(frozen=True, kw_only=True)
class HeldOutSplitManifest:
    """Content-addressed record of one applied holdout contract."""

    contract: HoldoutContract
    units: tuple[SplitUnit, ...]
    assignments: tuple[SplitAssignment, ...]
    units_fingerprint: str = ""
    schema_version: str = HELD_OUT_SPLIT_SCHEMA_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != HELD_OUT_SPLIT_SCHEMA_VERSION:
            raise SplitValidationError("unsupported held-out split schema")
        assignments = tuple(
            sorted(self.assignments, key=lambda item: item.unit_id)
        )
        units = tuple(sorted(self.units, key=lambda item: item.unit_id))
        identifiers = tuple(item.unit_id for item in assignments)
        unit_identifiers = tuple(item.unit_id for item in units)
        if (
            not assignments
            or not units
            or len(set(identifiers)) != len(identifiers)
            or len(set(unit_identifiers)) != len(unit_identifiers)
        ):
            raise SplitValidationError(
                "split units/assignments must be non-empty and unique"
            )
        if set(identifiers) != set(unit_identifiers):
            raise SplitValidationError(
                "split assignments must exactly cover the frozen units"
            )
        if any(not unit.tokens_for(self.contract.axis) for unit in units):
            raise SplitValidationError(
                f"every split unit requires non-empty "
                f"{self.contract.axis.value} provenance"
            )
        profile_inventories: dict[str, str] = {}
        for unit in units:
            previous = profile_inventories.setdefault(
                unit.source_profile_fingerprint,
                unit.inventory_fingerprint,
            )
            if previous != unit.inventory_fingerprint:
                raise SplitValidationError(
                    "one source profile cannot declare different inventories"
                )
        group_sequence = tuple(
            group_id for unit in units for group_id in unit.group_ids
        )
        if len(set(group_sequence)) != len(group_sequence):
            raise SplitValidationError(
                "a provenance group cannot span multiple split units"
            )
        expected_units_fingerprint = canonical_fingerprint(
            [unit.to_data() for unit in units]
        )
        if (
            self.units_fingerprint
            and self.units_fingerprint != expected_units_fingerprint
        ):
            raise SplitValidationError("split units fingerprint mismatch")
        observed_validation: set[str] = set()
        observed_test: set[str] = set()
        allowed_validation = set(self.contract.validation_tokens)
        allowed_test = set(self.contract.test_tokens)
        unit_by_id = {unit.unit_id: unit for unit in units}
        for assignment in assignments:
            triggers = set(assignment.triggering_tokens)
            unit_tokens = set(
                unit_by_id[assignment.unit_id].tokens_for(
                    self.contract.axis
                )
            )
            validation_hits = unit_tokens.intersection(allowed_validation)
            test_hits = unit_tokens.intersection(allowed_test)
            if validation_hits and test_hits:
                raise SplitValidationError(
                    "a frozen unit mixes validation and test holdouts"
                )
            expected_partition = SplitPartition.TRAIN
            expected_triggers: set[str] = set()
            if test_hits:
                expected_partition = SplitPartition.TEST
                expected_triggers = test_hits
            elif validation_hits:
                expected_partition = SplitPartition.VALIDATION
                expected_triggers = validation_hits
            if (
                assignment.partition is not expected_partition
                or triggers != expected_triggers
            ):
                raise SplitValidationError(
                    "split assignment differs from frozen unit provenance"
                )
            if assignment.partition is SplitPartition.VALIDATION:
                if not triggers.issubset(allowed_validation):
                    raise SplitValidationError(
                        "validation assignment uses a non-validation token"
                    )
                observed_validation.update(triggers)
            elif assignment.partition is SplitPartition.TEST:
                if not triggers.issubset(allowed_test):
                    raise SplitValidationError(
                        "test assignment uses a non-test token"
                    )
                observed_test.update(triggers)
        if observed_validation != allowed_validation:
            raise SplitValidationError(
                "split assignments do not cover every validation token"
            )
        if observed_test != allowed_test:
            raise SplitValidationError(
                "split assignments do not cover every test token"
            )
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "assignments", assignments)
        object.__setattr__(
            self, "units_fingerprint", expected_units_fingerprint
        )
        expected = canonical_fingerprint(self.fingerprint_payload())
        if self.fingerprint and self.fingerprint != expected:
            raise SplitValidationError("split manifest fingerprint mismatch")
        object.__setattr__(self, "fingerprint", expected)

    @property
    def axis(self) -> GeneralizationAxis:
        return self.contract.axis

    def partition_for(self, unit_id: str) -> SplitPartition:
        for assignment in self.assignments:
            if assignment.unit_id == unit_id:
                return assignment.partition
        raise KeyError(unit_id)

    def unit(self, unit_id: str) -> SplitUnit:
        for unit in self.units:
            if unit.unit_id == unit_id:
                return unit
        raise KeyError(unit_id)

    def unit_ids(self, partition: SplitPartition) -> tuple[str, ...]:
        return tuple(
            assignment.unit_id
            for assignment in self.assignments
            if assignment.partition is partition
        )

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "contract": self.contract.to_data(),
            "units": [unit.to_data() for unit in self.units],
            "assignments": [
                assignment.to_data() for assignment in self.assignments
            ],
            "units_fingerprint": self.units_fingerprint,
        }

    def to_data(self) -> dict[str, Any]:
        return {
            **self.fingerprint_payload(),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> HeldOutSplitManifest:
        if not isinstance(raw, Mapping):
            raise SplitValidationError("split manifest must be an object")
        expected = {
            "schema_version",
            "contract",
            "units",
            "assignments",
            "units_fingerprint",
            "fingerprint",
        }
        if set(raw) != expected:
            raise SplitValidationError(
                "split manifest keys differ from the versioned schema"
            )
        if not isinstance(raw["assignments"], list) or not isinstance(
            raw["units"], list
        ):
            raise SplitValidationError(
                "split manifest units and assignments must be lists"
            )
        return cls(
            schema_version=raw["schema_version"],
            contract=HoldoutContract.from_data(raw["contract"]),
            units=tuple(
                SplitUnit.from_data(item) for item in raw["units"]
            ),
            assignments=tuple(
                SplitAssignment.from_data(item)
                for item in raw["assignments"]
            ),
            units_fingerprint=raw["units_fingerprint"],
            fingerprint=raw["fingerprint"],
        )


def derive_holdout_contract(
    *,
    axis: GeneralizationAxis,
    tokens: Iterable[str],
    validation_fraction: float,
    test_fraction: float,
    seed: str,
) -> HoldoutContract:
    """Choose holdout tokens deterministically from a stable token catalog.

    Applying the resulting contract may still reject co-occurring validation
    and test tokens.  That rejection is intentional: silently assigning such
    a unit to one side would contaminate the other holdout.
    """

    fractions = (validation_fraction, test_fraction)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in fractions
    ) or (
        not 0.0 <= validation_fraction < 1.0
        or not 0.0 <= test_fraction < 1.0
        or validation_fraction + test_fraction >= 1.0
    ):
        raise SplitValidationError(
            "holdout fractions must be non-negative and sum to less than one"
        )
    catalog = tuple(sorted(set(tokens)))
    if not catalog or any(not token for token in catalog):
        raise SplitValidationError("holdout token catalog must be non-empty")
    ordered = tuple(
        sorted(
            catalog,
            key=lambda token: canonical_fingerprint(
                {
                    "axis": axis.value,
                    "seed": seed,
                    "token": token,
                }
            ),
        )
    )

    def count(fraction: float) -> int:
        if fraction <= 0.0:
            return 0
        return max(1, int(len(ordered) * fraction))

    test_count = count(test_fraction)
    validation_count = count(validation_fraction)
    if test_count + validation_count >= len(ordered):
        raise SplitValidationError(
            "token catalog is too small for the requested non-training splits"
        )
    return HoldoutContract(
        axis=axis,
        test_tokens=tuple(ordered[:test_count]),
        validation_tokens=tuple(
            ordered[test_count : test_count + validation_count]
        ),
        derivation_seed=seed,
    )


def build_holdout_split(
    units: Iterable[SplitUnit],
    *,
    contract: HoldoutContract,
) -> HeldOutSplitManifest:
    """Apply an explicit holdout contract without leaking held-out tokens."""

    ordered = tuple(sorted(units, key=lambda item: item.unit_id))
    if not ordered:
        raise SplitValidationError("cannot split an empty unit collection")
    if len({unit.unit_id for unit in ordered}) != len(ordered):
        raise SplitValidationError("split unit IDs must be unique")
    group_owner: dict[str, str] = {}
    for unit in ordered:
        for group_id in unit.group_ids:
            previous = group_owner.setdefault(group_id, unit.unit_id)
            if previous != unit.unit_id:
                raise SplitValidationError(
                    f"group {group_id!r} spans multiple split units"
                )

    present_tokens: set[str] = set()
    assignments: list[SplitAssignment] = []
    validation_tokens = set(contract.validation_tokens)
    test_tokens = set(contract.test_tokens)
    for unit in ordered:
        tokens = set(unit.tokens_for(contract.axis))
        if not tokens:
            raise SplitValidationError(
                f"unit {unit.unit_id!r} has no {contract.axis.value} provenance"
            )
        present_tokens.update(tokens)
        validation_hits = tuple(sorted(tokens.intersection(validation_tokens)))
        test_hits = tuple(sorted(tokens.intersection(test_tokens)))
        if validation_hits and test_hits:
            raise SplitValidationError(
                f"unit {unit.unit_id!r} contains validation and test "
                f"{contract.axis.value} holdouts"
            )
        if test_hits:
            partition = SplitPartition.TEST
            triggers = test_hits
        elif validation_hits:
            partition = SplitPartition.VALIDATION
            triggers = validation_hits
        else:
            partition = SplitPartition.TRAIN
            triggers = ()
        assignments.append(
            SplitAssignment(
                unit_id=unit.unit_id,
                partition=partition,
                triggering_tokens=triggers,
            )
        )

    absent = (
        validation_tokens.union(test_tokens).difference(present_tokens)
    )
    if absent:
        raise SplitValidationError(
            "holdout contract references absent provenance: "
            + ", ".join(sorted(absent))
        )
    units_fingerprint = canonical_fingerprint(
        [unit.to_data() for unit in ordered]
    )
    return HeldOutSplitManifest(
        contract=contract,
        units=ordered,
        assignments=tuple(assignments),
        units_fingerprint=units_fingerprint,
    )


__all__ = [
    "CARD_IDENTITY_VERSION",
    "HELD_OUT_SPLIT_SCHEMA_VERSION",
    "HOLDOUT_CONTRACT_SCHEMA_VERSION",
    "GeneralizationAxis",
    "HeldOutSplitManifest",
    "HoldoutContract",
    "SplitAssignment",
    "SplitPartition",
    "SplitUnit",
    "SplitValidationError",
    "build_holdout_split",
    "card_definition_fingerprint",
    "derive_holdout_contract",
    "profile_inventory",
    "verify_split_units_against_profiles",
]
