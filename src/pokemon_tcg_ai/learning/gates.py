"""Promotion gates for empirical held-out, seat-balanced evaluations."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from pokemon_tcg_ai.heuristics.contracts import DeckProfile
from pokemon_tcg_ai.heuristics.deck_profile import (
    recompute_deck_profile_fingerprint,
)

from .contracts import LearningContractError, canonical_fingerprint
from .artifacts import (
    deserialize_model_artifact,
    serialize_model_artifact,
)
from .dataset import (
    DatasetManifest,
    parse_dataset_jsonl,
    validate_dataset_manifest,
)
from .metrics import (
    EvaluationGame,
    PairedPolicyComparison,
    compare_policy_evaluations,
)
from .splits import (
    GeneralizationAxis,
    HeldOutSplitManifest,
    SplitPartition,
    SplitUnit,
    SplitValidationError,
    verify_split_units_against_profiles,
)


GENERALIZATION_GATE_VERSION = "held-out-generalization-gate.v3"
CANDIDATE_ARTIFACT_PROVENANCE_VERSION = (
    "candidate-artifact-provenance.v3"
)
EVALUATION_SAMPLING_CONTRACT_VERSION = "evaluation-sampling-contract.v2"
TRAINING_CORPUS_FINGERPRINT_VERSION = "training-corpus.v3"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class GateValidationError(LearningContractError):
    """Raised when promotion evidence is not a valid held-out evaluation."""


def training_corpus_fingerprint(
    *,
    dataset_manifest: DatasetManifest,
    training_dataset_jsonl: str,
    training_units: Iterable[SplitUnit],
) -> str:
    """Bind examples and their card/mechanic inventory into one model input.

    Dataset manifests intentionally contain only record, group, and deck
    provenance.  Card/mechanic holdouts therefore need the frozen split-unit
    inventory to be part of the fingerprint stored in the trained artifact;
    otherwise that inventory could be rewritten after training.
    """

    if not isinstance(training_dataset_jsonl, str):
        raise GateValidationError("training dataset JSONL must be text")
    units = tuple(sorted(training_units, key=lambda item: item.unit_id))
    if not units:
        raise GateValidationError(
            "training corpus requires at least one provenance unit"
        )
    return canonical_fingerprint(
        {
            "version": TRAINING_CORPUS_FINGERPRINT_VERSION,
            "dataset_manifest": dataset_manifest.to_data(),
            "training_dataset_jsonl": training_dataset_jsonl,
            "training_units": [unit.to_data() for unit in units],
        }
    )


@dataclass(frozen=True, kw_only=True)
class EvaluationSamplingUnit:
    split_unit_id: str
    opponent_policy_id: str
    opponent_artifact_fingerprint: str
    opponent_configuration_fingerprint: str
    opponent_deck_fingerprint: str
    opponent_deck_profile_fingerprint: str
    opponent_deck_definition_fingerprint: str
    seed: int
    randomization_group: str

    def __post_init__(self) -> None:
        strings = (
            self.split_unit_id,
            self.opponent_policy_id,
            self.opponent_deck_fingerprint,
            self.randomization_group,
        )
        if any(not isinstance(value, str) or not value for value in strings):
            raise GateValidationError(
                "evaluation sampling identities must not be empty"
            )
        for value in (
            self.opponent_artifact_fingerprint,
            self.opponent_configuration_fingerprint,
            self.opponent_deck_profile_fingerprint,
            self.opponent_deck_definition_fingerprint,
        ):
            if _SHA256_PATTERN.fullmatch(value) is None:
                raise GateValidationError(
                    "opponent runtime fingerprints must be SHA-256 values"
                )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise GateValidationError("sampling seed must be an integer")

    @property
    def coordinate(self) -> tuple[object, ...]:
        return (
            self.split_unit_id,
            self.opponent_policy_id,
            self.opponent_artifact_fingerprint,
            self.opponent_configuration_fingerprint,
            self.opponent_deck_fingerprint,
            self.opponent_deck_profile_fingerprint,
            self.opponent_deck_definition_fingerprint,
            self.seed,
            self.randomization_group,
        )

    def to_data(self) -> dict[str, Any]:
        return {
            "split_unit_id": self.split_unit_id,
            "opponent_policy_id": self.opponent_policy_id,
            "opponent_artifact_fingerprint": (
                self.opponent_artifact_fingerprint
            ),
            "opponent_configuration_fingerprint": (
                self.opponent_configuration_fingerprint
            ),
            "opponent_deck_fingerprint": (
                self.opponent_deck_fingerprint
            ),
            "opponent_deck_profile_fingerprint": (
                self.opponent_deck_profile_fingerprint
            ),
            "opponent_deck_definition_fingerprint": (
                self.opponent_deck_definition_fingerprint
            ),
            "seed": self.seed,
            "randomization_group": self.randomization_group,
        }

    @classmethod
    def from_data(cls, raw: object) -> EvaluationSamplingUnit:
        expected = {
            "split_unit_id",
            "opponent_policy_id",
            "opponent_artifact_fingerprint",
            "opponent_configuration_fingerprint",
            "opponent_deck_fingerprint",
            "opponent_deck_profile_fingerprint",
            "opponent_deck_definition_fingerprint",
            "seed",
            "randomization_group",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise GateValidationError(
                "evaluation sampling unit keys differ from schema"
            )
        return cls(**raw)


@dataclass(frozen=True, kw_only=True)
class EvaluationSamplingContract:
    axis: GeneralizationAxis
    split_manifest_fingerprint: str
    baseline_policy_id: str
    baseline_artifact_fingerprint: str
    baseline_configuration_fingerprint: str
    samples: tuple[EvaluationSamplingUnit, ...]
    contract_version: str = EVALUATION_SAMPLING_CONTRACT_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.contract_version != EVALUATION_SAMPLING_CONTRACT_VERSION:
            raise GateValidationError(
                "unsupported evaluation sampling contract"
            )
        if _SHA256_PATTERN.fullmatch(
            self.split_manifest_fingerprint
        ) is None:
            raise GateValidationError(
                "sampling contract split fingerprint must be SHA-256"
            )
        if (
            not isinstance(self.baseline_policy_id, str)
            or not self.baseline_policy_id
        ):
            raise GateValidationError(
                "sampling contract baseline policy ID is required"
            )
        for value in (
            self.baseline_artifact_fingerprint,
            self.baseline_configuration_fingerprint,
        ):
            if (
                not isinstance(value, str)
                or _SHA256_PATTERN.fullmatch(value) is None
            ):
                raise GateValidationError(
                    "sampling contract baseline fingerprints must be SHA-256"
                )
        samples = tuple(sorted(self.samples, key=lambda item: item.coordinate))
        if not samples or len(
            {sample.coordinate for sample in samples}
        ) != len(samples):
            raise GateValidationError(
                "sampling coordinates must be non-empty and unique"
            )
        if len(
            {sample.randomization_group for sample in samples}
        ) != len(samples):
            raise GateValidationError(
                "sampling randomization groups must be unique"
            )
        object.__setattr__(self, "samples", samples)
        expected = canonical_fingerprint(self.fingerprint_payload())
        if self.fingerprint and self.fingerprint != expected:
            raise GateValidationError(
                "evaluation sampling contract fingerprint mismatch"
            )
        object.__setattr__(self, "fingerprint", expected)

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "axis": self.axis.value,
            "split_manifest_fingerprint": (
                self.split_manifest_fingerprint
            ),
            "baseline_policy_id": self.baseline_policy_id,
            "baseline_artifact_fingerprint": (
                self.baseline_artifact_fingerprint
            ),
            "baseline_configuration_fingerprint": (
                self.baseline_configuration_fingerprint
            ),
            "samples": [sample.to_data() for sample in self.samples],
        }

    def to_data(self) -> dict[str, Any]:
        return {
            **self.fingerprint_payload(),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> EvaluationSamplingContract:
        expected = {
            "contract_version",
            "axis",
            "split_manifest_fingerprint",
            "baseline_policy_id",
            "baseline_artifact_fingerprint",
            "baseline_configuration_fingerprint",
            "samples",
            "fingerprint",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise GateValidationError(
                "evaluation sampling contract keys differ from schema"
            )
        if not isinstance(raw["samples"], list):
            raise GateValidationError(
                "evaluation sampling samples must be a list"
            )
        return cls(
            contract_version=raw["contract_version"],
            axis=GeneralizationAxis(raw["axis"]),
            split_manifest_fingerprint=raw[
                "split_manifest_fingerprint"
            ],
            baseline_policy_id=raw["baseline_policy_id"],
            baseline_artifact_fingerprint=raw[
                "baseline_artifact_fingerprint"
            ],
            baseline_configuration_fingerprint=raw[
                "baseline_configuration_fingerprint"
            ],
            samples=tuple(
                EvaluationSamplingUnit.from_data(item)
                for item in raw["samples"]
            ),
            fingerprint=raw["fingerprint"],
        )


@dataclass(frozen=True, kw_only=True)
class CandidateArtifactProvenance:
    """Link one evaluated artifact to its frozen training provenance."""

    policy_id: str
    policy_configuration_fingerprint: str
    artifact_serialized: str
    artifact_fingerprint: str
    artifact_training_dataset_fingerprint: str
    training_dataset_manifest: DatasetManifest
    training_dataset_jsonl: str
    training_units: tuple[SplitUnit, ...]
    provenance_version: str = CANDIDATE_ARTIFACT_PROVENANCE_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.provenance_version != CANDIDATE_ARTIFACT_PROVENANCE_VERSION:
            raise GateValidationError(
                "unsupported candidate provenance version"
            )
        if not self.policy_id:
            raise GateValidationError(
                "candidate provenance policy ID is required"
            )
        if not isinstance(self.artifact_serialized, str):
            raise GateValidationError(
                "serialized candidate artifact must be text"
            )
        try:
            model = deserialize_model_artifact(self.artifact_serialized)
            canonical_artifact = serialize_model_artifact(model)
            artifact_data = json.loads(canonical_artifact)
        except LearningContractError as exc:
            raise GateValidationError(
                "candidate model artifact is invalid"
            ) from exc
        if self.artifact_serialized != canonical_artifact:
            raise GateValidationError(
                "candidate model artifact is not canonical"
            )
        if artifact_data["artifact_fingerprint"] != self.artifact_fingerprint:
            raise GateValidationError(
                "candidate artifact fingerprint differs from its payload"
            )
        if (
            artifact_data["training_dataset_fingerprint"]
            != self.artifact_training_dataset_fingerprint
        ):
            raise GateValidationError(
                "candidate artifact dataset differs from its payload"
            )
        for name, value in (
            (
                "policy configuration fingerprint",
                self.policy_configuration_fingerprint,
            ),
            ("artifact fingerprint", self.artifact_fingerprint),
            (
                "artifact training dataset fingerprint",
                self.artifact_training_dataset_fingerprint,
            ),
        ):
            if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(
                value
            ):
                raise GateValidationError(
                    f"{name} must be a lowercase SHA-256"
                )
        if self.training_dataset_manifest.record_count <= 0:
            raise GateValidationError(
                "candidate training dataset manifest is empty"
            )
        try:
            validated_manifest = DatasetManifest.from_data(
                self.training_dataset_manifest.to_data()
            )
        except LearningContractError as exc:
            raise GateValidationError(
                "candidate dataset manifest is not self-consistent"
            ) from exc
        if not isinstance(self.training_dataset_jsonl, str):
            raise GateValidationError(
                "candidate training dataset JSONL must be text"
            )
        try:
            training_dataset = parse_dataset_jsonl(
                self.training_dataset_jsonl
            )
            validate_dataset_manifest(
                training_dataset,
                validated_manifest,
                jsonl_text=self.training_dataset_jsonl,
            )
        except LearningContractError as exc:
            raise GateValidationError(
                "candidate training JSONL differs from its manifest"
            ) from exc
        units = tuple(
            sorted(self.training_units, key=lambda item: item.unit_id)
        )
        if not units or len({unit.unit_id for unit in units}) != len(units):
            raise GateValidationError(
                "candidate training units must be non-empty and unique"
            )
        profile_inventories: dict[str, str] = {}
        for unit in units:
            previous = profile_inventories.setdefault(
                unit.source_profile_fingerprint,
                unit.inventory_fingerprint,
            )
            if previous != unit.inventory_fingerprint:
                raise GateValidationError(
                    "one training source profile declares different "
                    "card/mechanic inventories"
                )
        group_sequence = tuple(
            group_id for unit in units for group_id in unit.group_ids
        )
        groups = set(group_sequence)
        if len(groups) != len(group_sequence):
            raise GateValidationError(
                "training groups cannot span multiple provenance units"
            )
        decks = {unit.deck_fingerprint for unit in units}
        if groups != set(validated_manifest.group_ids):
            raise GateValidationError(
                "training units do not exactly cover dataset groups"
            )
        if decks != set(validated_manifest.deck_fingerprints):
            raise GateValidationError(
                "training units do not exactly cover dataset decks"
            )
        unit_by_group = {
            group_id: unit
            for unit in units
            for group_id in unit.group_ids
        }
        for example in (
            *training_dataset.policy_examples,
            *training_dataset.value_examples,
        ):
            unit = unit_by_group[example.group_id]
            if unit.deck_fingerprint != example.deck_fingerprint:
                raise GateValidationError(
                    "training record deck differs from its provenance unit"
                )
        expected_training_fingerprint = training_corpus_fingerprint(
            dataset_manifest=validated_manifest,
            training_dataset_jsonl=self.training_dataset_jsonl,
            training_units=units,
        )
        if (
            self.artifact_training_dataset_fingerprint
            != expected_training_fingerprint
        ):
            raise GateValidationError(
                "artifact training fingerprint differs from the frozen "
                "dataset and card/mechanic inventory"
            )
        object.__setattr__(
            self, "training_dataset_manifest", validated_manifest
        )
        object.__setattr__(self, "training_units", units)
        expected = canonical_fingerprint(self.fingerprint_payload())
        if self.fingerprint and self.fingerprint != expected:
            raise GateValidationError(
                "candidate artifact provenance fingerprint mismatch"
            )
        object.__setattr__(self, "fingerprint", expected)

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "provenance_version": self.provenance_version,
            "policy_id": self.policy_id,
            "policy_configuration_fingerprint": (
                self.policy_configuration_fingerprint
            ),
            "artifact_serialized": self.artifact_serialized,
            "artifact_fingerprint": self.artifact_fingerprint,
            "artifact_training_dataset_fingerprint": (
                self.artifact_training_dataset_fingerprint
            ),
            "training_dataset_manifest": (
                self.training_dataset_manifest.to_data()
            ),
            "training_dataset_jsonl": self.training_dataset_jsonl,
            "training_units": [
                unit.to_data() for unit in self.training_units
            ],
        }

    def to_data(self) -> dict[str, Any]:
        return {
            **self.fingerprint_payload(),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> CandidateArtifactProvenance:
        expected = {
            "provenance_version",
            "policy_id",
            "policy_configuration_fingerprint",
            "artifact_serialized",
            "artifact_fingerprint",
            "artifact_training_dataset_fingerprint",
            "training_dataset_manifest",
            "training_dataset_jsonl",
            "training_units",
            "fingerprint",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected:
            raise GateValidationError(
                "candidate provenance keys differ from schema"
            )
        if not isinstance(raw["training_units"], list):
            raise GateValidationError(
                "candidate provenance training units must be a list"
            )
        return cls(
            provenance_version=raw["provenance_version"],
            policy_id=raw["policy_id"],
            policy_configuration_fingerprint=raw[
                "policy_configuration_fingerprint"
            ],
            artifact_serialized=raw["artifact_serialized"],
            artifact_fingerprint=raw["artifact_fingerprint"],
            artifact_training_dataset_fingerprint=raw[
                "artifact_training_dataset_fingerprint"
            ],
            training_dataset_manifest=DatasetManifest.from_data(
                raw["training_dataset_manifest"]
            ),
            training_dataset_jsonl=raw["training_dataset_jsonl"],
            training_units=tuple(
                SplitUnit.from_data(item)
                for item in raw["training_units"]
            ),
            fingerprint=raw["fingerprint"],
        )


@dataclass(frozen=True, kw_only=True)
class GeneralizationEvidence:
    """Completed candidate/baseline games for one held-out split axis."""

    axis: GeneralizationAxis
    split_manifest: HeldOutSplitManifest
    sampling_contract: EvaluationSamplingContract
    candidate_provenance: CandidateArtifactProvenance
    candidate_games: tuple[EvaluationGame, ...]
    baseline_games: tuple[EvaluationGame, ...]

    def __post_init__(self) -> None:
        if self.split_manifest.axis is not self.axis:
            raise GateValidationError(
                "evidence axis differs from its split manifest"
            )
        if (
            self.sampling_contract.axis is not self.axis
            or self.sampling_contract.split_manifest_fingerprint
            != self.split_manifest.fingerprint
        ):
            raise GateValidationError(
                "sampling contract differs from the held-out split"
            )
        games = (*self.candidate_games, *self.baseline_games)
        if not games:
            raise GateValidationError(
                "generalization evidence must contain completed games"
            )
        for game in games:
            try:
                partition = self.split_manifest.partition_for(
                    game.split_unit_id
                )
                unit = self.split_manifest.unit(game.split_unit_id)
            except KeyError as exc:
                raise GateValidationError(
                    f"game references unknown split unit "
                    f"{game.split_unit_id!r}"
                ) from exc
            if partition is not SplitPartition.TEST:
                raise GateValidationError(
                    f"game {game.game_id!r} is not from the test partition"
                )
            if game.deck_fingerprint != unit.deck_fingerprint:
                raise GateValidationError(
                    f"game {game.game_id!r} deck does not match its "
                    "frozen split provenance"
                )
            if (
                game.deck_profile_fingerprint
                != unit.source_profile_fingerprint
                or game.deck_definition_fingerprint
                != unit.source_definition_fingerprint
            ):
                raise GateValidationError(
                    f"game {game.game_id!r} deck profile/definitions do "
                    "not match frozen split provenance"
                )
        if any(
            game.policy_id != self.candidate_provenance.policy_id
            or game.policy_artifact_fingerprint
            != self.candidate_provenance.artifact_fingerprint
            or game.policy_configuration_fingerprint
            != self.candidate_provenance.policy_configuration_fingerprint
            for game in self.candidate_games
        ):
            raise GateValidationError(
                "candidate game policy/artifact differs from provenance"
            )
        if any(
            game.policy_id != self.sampling_contract.baseline_policy_id
            or game.policy_artifact_fingerprint
            != self.sampling_contract.baseline_artifact_fingerprint
            or game.policy_configuration_fingerprint
            != self.sampling_contract.baseline_configuration_fingerprint
            for game in self.baseline_games
        ):
            raise GateValidationError(
                "baseline game policy/artifact differs from its "
                "precommitted runtime"
            )
        if not self.split_manifest.contract.test_tokens:
            raise GateValidationError(
                "held-out gate evidence requires explicit test tokens"
            )
        declared = {sample.coordinate for sample in self.sampling_contract.samples}

        def observed_coordinates(
            policy_games: tuple[EvaluationGame, ...],
        ) -> set[tuple[object, ...]]:
            by_scenario: dict[str, list[EvaluationGame]] = {}
            for game in policy_games:
                by_scenario.setdefault(game.scenario_id, []).append(game)
            coordinates: set[tuple[object, ...]] = set()
            for scenario_id, members in by_scenario.items():
                if len(members) != 2 or {
                    game.policy_seat for game in members
                } != {0, 1}:
                    raise GateValidationError(
                        f"sampling scenario {scenario_id!r} is incomplete"
                    )
                game = members[0]
                coordinates.add(
                    (
                        game.split_unit_id,
                        game.opponent_policy_id,
                        game.opponent_artifact_fingerprint,
                        game.opponent_configuration_fingerprint,
                        game.opponent_deck_fingerprint,
                        game.opponent_deck_profile_fingerprint,
                        game.opponent_deck_definition_fingerprint,
                        game.seed,
                        game.randomization_group,
                    )
                )
            return coordinates

        if (
            observed_coordinates(self.candidate_games) != declared
            or observed_coordinates(self.baseline_games) != declared
        ):
            raise GateValidationError(
                "completed games differ from the precommitted sampling contract"
            )
        heldout_units = tuple(
            unit
            for unit in self.split_manifest.units
            if self.split_manifest.partition_for(unit.unit_id)
            is not SplitPartition.TRAIN
        )
        heldout_groups = {
            group_id
            for unit in heldout_units
            for group_id in unit.group_ids
        }
        training_manifest = (
            self.candidate_provenance.training_dataset_manifest
        )
        group_leakage = heldout_groups.intersection(
            training_manifest.group_ids
        )
        if group_leakage:
            raise GateValidationError(
                "candidate training data contains held-out groups: "
                + ", ".join(sorted(group_leakage))
            )
        heldout_decks = {
            unit.deck_fingerprint for unit in heldout_units
        }
        deck_leakage = heldout_decks.intersection(
            training_manifest.deck_fingerprints
        )
        if deck_leakage:
            raise GateValidationError(
                "candidate training data contains held-out decks: "
                + ", ".join(sorted(deck_leakage))
            )
        heldout_profiles = {
            unit.source_profile_fingerprint for unit in heldout_units
        }
        profile_leakage = heldout_profiles.intersection(
            unit.source_profile_fingerprint
            for unit in self.candidate_provenance.training_units
        )
        if profile_leakage:
            raise GateValidationError(
                "candidate training data contains held-out deck profiles: "
                + ", ".join(sorted(profile_leakage))
            )
        heldout_tokens = set(
            self.split_manifest.contract.validation_tokens
        ).union(self.split_manifest.contract.test_tokens)
        if self.axis is GeneralizationAxis.CARD:
            leakage = heldout_tokens.intersection(
                {
                    token
                    for unit in self.candidate_provenance.training_units
                    for token in unit.card_fingerprints
                }
            )
        elif self.axis is GeneralizationAxis.MECHANIC:
            leakage = heldout_tokens.intersection(
                {
                    token
                    for unit in self.candidate_provenance.training_units
                    for token in unit.mechanic_roles
                }
            )
        else:
            leakage = set()
        if leakage:
            raise GateValidationError(
                f"candidate training data contains held-out "
                f"{self.axis.value} tokens: "
                + ", ".join(sorted(leakage))
            )

    @property
    def evidence_fingerprint(self) -> str:
        return canonical_fingerprint(
            {
                "axis": self.axis.value,
                "split_manifest": self.split_manifest.fingerprint,
                "candidate_provenance": (
                    self.candidate_provenance.fingerprint
                ),
                "sampling_contract": self.sampling_contract.fingerprint,
                "candidate_games": [
                    game.to_data()
                    for game in sorted(
                        self.candidate_games,
                        key=lambda item: item.game_id,
                    )
                ],
                "baseline_games": [
                    game.to_data()
                    for game in sorted(
                        self.baseline_games,
                        key=lambda item: item.game_id,
                    )
                ],
            }
        )

    @property
    def test_unit_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    game.split_unit_id
                    for game in (
                        *self.candidate_games,
                        *self.baseline_games,
                    )
                }
            )
        )

    @property
    def covered_test_tokens(self) -> tuple[str, ...]:
        used = set(self.test_unit_ids)
        return tuple(
            sorted(
                {
                    token
                    for assignment in self.split_manifest.assignments
                    if assignment.unit_id in used
                    for token in assignment.triggering_tokens
                }
            )
        )


@dataclass(frozen=True, kw_only=True)
class GeneralizationGateConfig:
    required_axes: tuple[GeneralizationAxis, ...] = (
        GeneralizationAxis.DECK,
        GeneralizationAxis.CARD,
        GeneralizationAxis.MECHANIC,
    )
    minimum_pairs_per_axis: int = 50
    minimum_pairs_per_test_unit: int = 10
    minimum_test_units_per_axis: int = 1
    minimum_test_tokens_per_axis: int = 1
    require_full_test_partition_coverage: bool = True
    minimum_mean_score_delta: float = 0.0
    minimum_macro_mean_score_delta: float = 0.0
    minimum_per_unit_mean_score_delta: float = -0.05
    minimum_delta_lower_bound: float = 0.0
    confidence_level: float = 0.95
    maximum_absolute_candidate_seat_gap: float = 0.10
    maximum_absolute_delta_seat_gap: float = 0.10
    maximum_fallback_rate_increase: float = 0.0
    maximum_baseline_fallback_rate: float = 0.05
    maximum_illegal_decisions: int = 0
    minimum_hard_oracle_decisions_per_axis: int = 1
    maximum_hard_oracle_violations: int = 0
    gate_version: str = GENERALIZATION_GATE_VERSION

    def __post_init__(self) -> None:
        if self.gate_version != GENERALIZATION_GATE_VERSION:
            raise GateValidationError("unsupported generalization gate version")
        axes = tuple(sorted(set(self.required_axes), key=lambda item: item.value))
        if not axes:
            raise GateValidationError(
                "a generalization gate requires at least one axis"
            )
        if not isinstance(self.require_full_test_partition_coverage, bool):
            raise GateValidationError(
                "full test coverage flag must be boolean"
            )
        minimum_counts = (
            self.minimum_pairs_per_axis,
            self.minimum_pairs_per_test_unit,
            self.minimum_test_units_per_axis,
            self.minimum_test_tokens_per_axis,
            self.minimum_hard_oracle_decisions_per_axis,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            for value in minimum_counts
        ):
            raise GateValidationError(
                "minimum evidence counts must be positive integers"
            )
        finite_values = (
            self.minimum_mean_score_delta,
            self.minimum_macro_mean_score_delta,
            self.minimum_per_unit_mean_score_delta,
            self.minimum_delta_lower_bound,
            self.maximum_absolute_candidate_seat_gap,
            self.maximum_absolute_delta_seat_gap,
            self.maximum_fallback_rate_increase,
            self.maximum_baseline_fallback_rate,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in finite_values
        ):
            raise GateValidationError("gate thresholds must be finite numbers")
        if (
            isinstance(self.confidence_level, bool)
            or not isinstance(self.confidence_level, (int, float))
            or not math.isfinite(float(self.confidence_level))
            or not 0.0 < self.confidence_level < 1.0
        ):
            raise GateValidationError(
                "gate confidence level must be between zero and one"
            )
        maximum_counts = (
            self.maximum_illegal_decisions,
            self.maximum_hard_oracle_violations,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            for value in maximum_counts
        ):
            raise GateValidationError(
                "maximum violation counts must be integers"
            )
        if (
            self.maximum_absolute_candidate_seat_gap < 0.0
            or self.maximum_absolute_delta_seat_gap < 0.0
            or self.maximum_fallback_rate_increase < 0.0
            or self.maximum_baseline_fallback_rate < 0.0
            or self.maximum_illegal_decisions < 0
            or self.maximum_hard_oracle_violations < 0
        ):
            raise GateValidationError(
                "maximum tolerances must be non-negative"
            )
        object.__setattr__(self, "required_axes", axes)


@dataclass(frozen=True, kw_only=True)
class GateCheck:
    code: str
    passed: bool
    observed: float | int | str
    required: float | int | str
    axis: GeneralizationAxis | None = None


@dataclass(frozen=True, kw_only=True)
class GeneralizationGateReport:
    passed: bool
    checks: tuple[GateCheck, ...]
    comparisons: tuple[
        tuple[GeneralizationAxis, PairedPolicyComparison], ...
    ]
    evidence_fingerprints: tuple[tuple[GeneralizationAxis, str], ...]
    report_fingerprint: str
    gate_version: str = GENERALIZATION_GATE_VERSION


def _axis_checks(
    axis: GeneralizationAxis,
    evidence: GeneralizationEvidence,
    comparison: PairedPolicyComparison,
    config: GeneralizationGateConfig,
) -> tuple[GateCheck, ...]:
    candidate = comparison.candidate
    baseline = comparison.baseline
    candidate_by_scenario: dict[str, list[EvaluationGame]] = {}
    baseline_by_scenario: dict[str, list[EvaluationGame]] = {}
    for game in evidence.candidate_games:
        candidate_by_scenario.setdefault(game.scenario_id, []).append(game)
    for game in evidence.baseline_games:
        baseline_by_scenario.setdefault(game.scenario_id, []).append(game)
    unit_deltas: dict[str, list[float]] = {}
    for scenario_id in sorted(candidate_by_scenario):
        candidate_games = candidate_by_scenario[scenario_id]
        baseline_games = baseline_by_scenario[scenario_id]
        unit_id = candidate_games[0].split_unit_id
        candidate_score = sum(
            game.outcome.score for game in candidate_games
        ) / len(candidate_games)
        baseline_score = sum(
            game.outcome.score for game in baseline_games
        ) / len(baseline_games)
        unit_deltas.setdefault(unit_id, []).append(
            candidate_score - baseline_score
        )
    unit_means = tuple(
        sum(values) / len(values)
        for _, values in sorted(unit_deltas.items())
    )
    minimum_unit_pairs = min(
        len(values) for values in unit_deltas.values()
    )
    macro_mean_delta = sum(unit_means) / len(unit_means)
    minimum_unit_delta = min(unit_means)
    checks = [
        GateCheck(
            code="minimum_pairs_per_test_unit",
            passed=(
                minimum_unit_pairs
                >= config.minimum_pairs_per_test_unit
            ),
            observed=minimum_unit_pairs,
            required=config.minimum_pairs_per_test_unit,
            axis=axis,
        ),
        GateCheck(
            code="minimum_complete_seat_pairs",
            passed=candidate.pair_count >= config.minimum_pairs_per_axis,
            observed=candidate.pair_count,
            required=config.minimum_pairs_per_axis,
            axis=axis,
        ),
        GateCheck(
            code="minimum_distinct_test_units",
            passed=(
                len(evidence.test_unit_ids)
                >= config.minimum_test_units_per_axis
            ),
            observed=len(evidence.test_unit_ids),
            required=config.minimum_test_units_per_axis,
            axis=axis,
        ),
        GateCheck(
            code="minimum_distinct_test_tokens",
            passed=(
                len(evidence.covered_test_tokens)
                >= config.minimum_test_tokens_per_axis
            ),
            observed=len(evidence.covered_test_tokens),
            required=config.minimum_test_tokens_per_axis,
            axis=axis,
        ),
        GateCheck(
            code="minimum_mean_score_delta",
            passed=(
                comparison.mean_score_delta
                >= config.minimum_mean_score_delta
            ),
            observed=comparison.mean_score_delta,
            required=config.minimum_mean_score_delta,
            axis=axis,
        ),
        GateCheck(
            code="minimum_macro_mean_score_delta",
            passed=(
                macro_mean_delta
                >= config.minimum_macro_mean_score_delta
            ),
            observed=macro_mean_delta,
            required=config.minimum_macro_mean_score_delta,
            axis=axis,
        ),
        GateCheck(
            code="minimum_per_unit_mean_score_delta",
            passed=(
                minimum_unit_delta
                >= config.minimum_per_unit_mean_score_delta
            ),
            observed=minimum_unit_delta,
            required=config.minimum_per_unit_mean_score_delta,
            axis=axis,
        ),
        GateCheck(
            code="minimum_delta_lower_confidence_bound",
            passed=(
                comparison.delta_lower_confidence_bound
                >= config.minimum_delta_lower_bound
            ),
            observed=comparison.delta_lower_confidence_bound,
            required=config.minimum_delta_lower_bound,
            axis=axis,
        ),
        GateCheck(
            code="maximum_absolute_candidate_seat_gap",
            passed=(
                abs(candidate.seat_score_gap)
                <= config.maximum_absolute_candidate_seat_gap
            ),
            observed=abs(candidate.seat_score_gap),
            required=config.maximum_absolute_candidate_seat_gap,
            axis=axis,
        ),
        GateCheck(
            code="maximum_absolute_delta_seat_gap",
            passed=(
                abs(comparison.seat_delta_gap)
                <= config.maximum_absolute_delta_seat_gap
            ),
            observed=abs(comparison.seat_delta_gap),
            required=config.maximum_absolute_delta_seat_gap,
            axis=axis,
        ),
        GateCheck(
            code="maximum_fallback_rate_increase",
            passed=(
                comparison.fallback_rate_increase
                <= config.maximum_fallback_rate_increase
            ),
            observed=comparison.fallback_rate_increase,
            required=config.maximum_fallback_rate_increase,
            axis=axis,
        ),
        GateCheck(
            code="maximum_baseline_fallback_rate",
            passed=(
                baseline.fallback_rate
                <= config.maximum_baseline_fallback_rate
            ),
            observed=baseline.fallback_rate,
            required=config.maximum_baseline_fallback_rate,
            axis=axis,
        ),
        GateCheck(
            code="maximum_illegal_decisions",
            passed=(
                candidate.illegal_decisions
                <= config.maximum_illegal_decisions
            ),
            observed=candidate.illegal_decisions,
            required=config.maximum_illegal_decisions,
            axis=axis,
        ),
        GateCheck(
            code="maximum_baseline_illegal_decisions",
            passed=(
                baseline.illegal_decisions
                <= config.maximum_illegal_decisions
            ),
            observed=baseline.illegal_decisions,
            required=config.maximum_illegal_decisions,
            axis=axis,
        ),
        GateCheck(
            code="minimum_hard_oracle_decisions",
            passed=(
                candidate.hard_oracle_decisions
                >= config.minimum_hard_oracle_decisions_per_axis
            ),
            observed=candidate.hard_oracle_decisions,
            required=config.minimum_hard_oracle_decisions_per_axis,
            axis=axis,
        ),
        GateCheck(
            code="minimum_baseline_hard_oracle_decisions",
            passed=(
                baseline.hard_oracle_decisions
                >= config.minimum_hard_oracle_decisions_per_axis
            ),
            observed=baseline.hard_oracle_decisions,
            required=config.minimum_hard_oracle_decisions_per_axis,
            axis=axis,
        ),
        GateCheck(
            code="maximum_hard_oracle_violations",
            passed=(
                candidate.hard_oracle_violations
                <= config.maximum_hard_oracle_violations
            ),
            observed=candidate.hard_oracle_violations,
            required=config.maximum_hard_oracle_violations,
            axis=axis,
        ),
        GateCheck(
            code="maximum_baseline_hard_oracle_violations",
            passed=(
                baseline.hard_oracle_violations
                <= config.maximum_hard_oracle_violations
            ),
            observed=baseline.hard_oracle_violations,
            required=config.maximum_hard_oracle_violations,
            axis=axis,
        ),
    ]
    if config.require_full_test_partition_coverage:
        declared_units = set(
            evidence.split_manifest.unit_ids(SplitPartition.TEST)
        )
        used_units = set(evidence.test_unit_ids)
        checks.extend(
            (
                GateCheck(
                    code="full_test_unit_coverage",
                    passed=used_units == declared_units,
                    observed=len(used_units),
                    required=len(declared_units),
                    axis=axis,
                ),
                GateCheck(
                    code="full_test_token_coverage",
                    passed=(
                        set(evidence.covered_test_tokens)
                        == set(
                            evidence.split_manifest.contract.test_tokens
                        )
                    ),
                    observed=len(evidence.covered_test_tokens),
                    required=len(
                        evidence.split_manifest.contract.test_tokens
                    ),
                    axis=axis,
                ),
            )
        )
    return tuple(checks)


def run_generalization_gate(
    evidences: Iterable[GeneralizationEvidence],
    *,
    source_profiles: Iterable[DeckProfile],
    config: GeneralizationGateConfig | None = None,
) -> GeneralizationGateReport:
    """Evaluate promotion evidence against authoritative source profiles."""

    resolved = config or GeneralizationGateConfig()
    evidence_items = tuple(evidences)
    profiles = tuple(source_profiles)
    if not profiles:
        raise GateValidationError(
            "promotion requires authoritative deck source profiles"
        )
    profile_by_fingerprint: dict[str, DeckProfile] = {}
    for profile in profiles:
        if not isinstance(profile, DeckProfile):
            raise GateValidationError(
                "source profile registry must contain DeckProfile objects"
            )
        if (
            _SHA256_PATTERN.fullmatch(profile.profile_fingerprint) is None
            or _SHA256_PATTERN.fullmatch(
                profile.definition_fingerprint
            )
            is None
            or profile.profile_fingerprint
            != recompute_deck_profile_fingerprint(profile)
        ):
            raise GateValidationError(
                "source profile fingerprint differs from its exact payload"
            )
        if profile.profile_fingerprint in profile_by_fingerprint:
            raise GateValidationError(
                "source profile registry contains duplicate identities"
            )
        profile_by_fingerprint[profile.profile_fingerprint] = profile

    try:
        for evidence in evidence_items:
            verify_split_units_against_profiles(
                evidence.split_manifest.units,
                profile_by_fingerprint,
            )
            verify_split_units_against_profiles(
                evidence.candidate_provenance.training_units,
                profile_by_fingerprint,
            )
    except SplitValidationError as exc:
        raise GateValidationError(
            "promotion source inventory validation failed: " + str(exc)
        ) from exc

    by_axis: dict[GeneralizationAxis, GeneralizationEvidence] = {}
    for evidence in evidence_items:
        if evidence.axis in by_axis:
            raise GateValidationError(
                f"duplicate evidence for {evidence.axis.value!r}"
            )
        by_axis[evidence.axis] = evidence

    checks: list[GateCheck] = []
    comparisons: list[
        tuple[GeneralizationAxis, PairedPolicyComparison]
    ] = []
    evidence_fingerprints: list[tuple[GeneralizationAxis, str]] = []
    candidate_policy_ids: set[str] = set()
    baseline_policy_ids: set[str] = set()
    baseline_runtime_fingerprints: set[tuple[str, str]] = set()
    candidate_provenances: set[str] = set()
    for axis in resolved.required_axes:
        evidence = by_axis.get(axis)
        if evidence is None:
            checks.append(
                GateCheck(
                    code="required_axis_evidence_present",
                    passed=False,
                    observed="missing",
                    required="present",
                    axis=axis,
                )
            )
            continue
        comparison = compare_policy_evaluations(
            evidence.candidate_games,
            evidence.baseline_games,
            confidence_level=resolved.confidence_level,
        )
        comparisons.append((axis, comparison))
        candidate_policy_ids.add(comparison.candidate.policy_id)
        baseline_policy_ids.add(comparison.baseline.policy_id)
        baseline_runtime_fingerprints.add(
            (
                comparison.baseline.policy_artifact_fingerprint,
                comparison.baseline.policy_configuration_fingerprint,
            )
        )
        candidate_provenances.add(
            evidence.candidate_provenance.fingerprint
        )
        evidence_fingerprints.append(
            (axis, evidence.evidence_fingerprint)
        )
        checks.extend(_axis_checks(axis, evidence, comparison, resolved))

    checks.extend(
        (
            GateCheck(
                code="candidate_policy_consistent_across_axes",
                passed=len(candidate_policy_ids) == 1,
                observed=len(candidate_policy_ids),
                required=1,
            ),
            GateCheck(
                code="baseline_policy_consistent_across_axes",
                passed=len(baseline_policy_ids) == 1,
                observed=len(baseline_policy_ids),
                required=1,
            ),
            GateCheck(
                code="candidate_provenance_consistent_across_axes",
                passed=len(candidate_provenances) == 1,
                observed=len(candidate_provenances),
                required=1,
            ),
            GateCheck(
                code="baseline_runtime_consistent_across_axes",
                passed=len(baseline_runtime_fingerprints) == 1,
                observed=len(baseline_runtime_fingerprints),
                required=1,
            ),
        )
    )

    checks_tuple = tuple(checks)
    comparisons_tuple = tuple(
        sorted(comparisons, key=lambda item: item[0].value)
    )
    evidence_tuple = tuple(
        sorted(evidence_fingerprints, key=lambda item: item[0].value)
    )
    passed = bool(checks_tuple) and all(check.passed for check in checks_tuple)
    report_payload: dict[str, Any] = {
        "gate_version": resolved.gate_version,
        "config": {
            "required_axes": [
                axis.value for axis in resolved.required_axes
            ],
            "minimum_pairs_per_axis": resolved.minimum_pairs_per_axis,
            "minimum_pairs_per_test_unit": (
                resolved.minimum_pairs_per_test_unit
            ),
            "minimum_test_units_per_axis": (
                resolved.minimum_test_units_per_axis
            ),
            "minimum_test_tokens_per_axis": (
                resolved.minimum_test_tokens_per_axis
            ),
            "require_full_test_partition_coverage": (
                resolved.require_full_test_partition_coverage
            ),
            "minimum_mean_score_delta": resolved.minimum_mean_score_delta,
            "minimum_macro_mean_score_delta": (
                resolved.minimum_macro_mean_score_delta
            ),
            "minimum_per_unit_mean_score_delta": (
                resolved.minimum_per_unit_mean_score_delta
            ),
            "minimum_delta_lower_bound": (
                resolved.minimum_delta_lower_bound
            ),
            "confidence_level": resolved.confidence_level,
            "maximum_absolute_candidate_seat_gap": (
                resolved.maximum_absolute_candidate_seat_gap
            ),
            "maximum_absolute_delta_seat_gap": (
                resolved.maximum_absolute_delta_seat_gap
            ),
            "maximum_fallback_rate_increase": (
                resolved.maximum_fallback_rate_increase
            ),
            "maximum_baseline_fallback_rate": (
                resolved.maximum_baseline_fallback_rate
            ),
            "maximum_illegal_decisions": (
                resolved.maximum_illegal_decisions
            ),
            "minimum_hard_oracle_decisions_per_axis": (
                resolved.minimum_hard_oracle_decisions_per_axis
            ),
            "maximum_hard_oracle_violations": (
                resolved.maximum_hard_oracle_violations
            ),
        },
        "checks": [
            {
                "code": check.code,
                "passed": check.passed,
                "observed": check.observed,
                "required": check.required,
                "axis": check.axis.value if check.axis else None,
            }
            for check in checks_tuple
        ],
        "comparisons": [
            {
                "axis": axis.value,
                "comparison_fingerprint": comparison.comparison_fingerprint,
            }
            for axis, comparison in comparisons_tuple
        ],
        "evidence_fingerprints": [
            [axis.value, fingerprint]
            for axis, fingerprint in evidence_tuple
        ],
        "passed": passed,
    }
    return GeneralizationGateReport(
        passed=passed,
        checks=checks_tuple,
        comparisons=comparisons_tuple,
        evidence_fingerprints=evidence_tuple,
        report_fingerprint=canonical_fingerprint(report_payload),
    )


__all__ = [
    "CANDIDATE_ARTIFACT_PROVENANCE_VERSION",
    "EVALUATION_SAMPLING_CONTRACT_VERSION",
    "GENERALIZATION_GATE_VERSION",
    "TRAINING_CORPUS_FINGERPRINT_VERSION",
    "CandidateArtifactProvenance",
    "EvaluationSamplingContract",
    "EvaluationSamplingUnit",
    "GateCheck",
    "GateValidationError",
    "GeneralizationEvidence",
    "GeneralizationGateConfig",
    "GeneralizationGateReport",
    "run_generalization_gate",
    "training_corpus_fingerprint",
]
