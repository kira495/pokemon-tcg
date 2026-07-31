"""Canonical JSONL datasets and content-addressed manifests."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .contracts import (
    DATASET_MANIFEST_SCHEMA_VERSION,
    DATASET_SCHEMA_VERSION,
    FEATURE_SCHEMA_VERSION,
    LearningContractError,
    PolicyExample,
    ValueExample,
    _require_current_feature_schema_version,
    canonical_fingerprint,
    canonical_json,
)


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class DatasetValidationError(LearningContractError):
    """Raised when frozen examples or their manifest fail validation."""


@dataclass(frozen=True, kw_only=True)
class LearningDataset:
    policy_examples: tuple[PolicyExample, ...] = ()
    value_examples: tuple[ValueExample, ...] = ()
    schema_version: str = DATASET_SCHEMA_VERSION
    feature_schema_version: str = FEATURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != DATASET_SCHEMA_VERSION:
            raise DatasetValidationError("unsupported learning dataset schema")
        try:
            _require_current_feature_schema_version(
                self.feature_schema_version,
                owner="learning dataset",
            )
        except LearningContractError as exc:
            raise DatasetValidationError(str(exc)) from exc
        policy = tuple(
            sorted(self.policy_examples, key=lambda item: item.example_id)
        )
        values = tuple(
            sorted(self.value_examples, key=lambda item: item.example_id)
        )
        identifiers = [
            *(example.example_id for example in policy),
            *(example.example_id for example in values),
        ]
        if len(set(identifiers)) != len(identifiers):
            raise DatasetValidationError(
                "learning example IDs must be unique across record types"
            )
        for example in (*policy, *values):
            if example.feature_schema_version != self.feature_schema_version:
                raise DatasetValidationError(
                    "example feature schema differs from dataset schema"
                )
        object.__setattr__(self, "policy_examples", policy)
        object.__setattr__(self, "value_examples", values)

    @property
    def record_count(self) -> int:
        return len(self.policy_examples) + len(self.value_examples)

    @property
    def group_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    example.group_id
                    for example in (
                        *self.policy_examples,
                        *self.value_examples,
                    )
                }
            )
        )

    @property
    def deck_fingerprints(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    example.deck_fingerprint
                    for example in (
                        *self.policy_examples,
                        *self.value_examples,
                    )
                }
            )
        )


@dataclass(frozen=True, kw_only=True)
class DatasetManifest:
    dataset_schema_version: str
    feature_schema_version: str
    record_count: int
    policy_example_count: int
    value_example_count: int
    group_ids: tuple[str, ...]
    deck_fingerprints: tuple[str, ...]
    record_fingerprints: tuple[str, ...]
    jsonl_sha256: str
    dataset_fingerprint: str
    manifest_schema_version: str = DATASET_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.manifest_schema_version != DATASET_MANIFEST_SCHEMA_VERSION:
            raise DatasetValidationError(
                "unsupported dataset manifest schema"
            )
        if self.dataset_schema_version != DATASET_SCHEMA_VERSION:
            raise DatasetValidationError(
                "manifest references an unsupported dataset schema"
            )
        for field_name, value in (
            ("jsonl_sha256", self.jsonl_sha256),
            ("dataset_fingerprint", self.dataset_fingerprint),
        ):
            if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(
                value
            ):
                raise DatasetValidationError(
                    f"{field_name} must be a lowercase SHA-256"
                )
        if any(
            _SHA256_PATTERN.fullmatch(item) is None
            for item in self.record_fingerprints
        ):
            raise DatasetValidationError(
                "record fingerprints must be lowercase SHA-256 values"
            )
        if len(set(self.record_fingerprints)) != len(
            self.record_fingerprints
        ):
            raise DatasetValidationError(
                "manifest contains duplicate record fingerprints"
            )
        if (
            self.record_count < 0
            or self.policy_example_count < 0
            or self.value_example_count < 0
            or self.record_count
            != self.policy_example_count + self.value_example_count
            or self.record_count != len(self.record_fingerprints)
        ):
            raise DatasetValidationError(
                "dataset manifest counts are inconsistent"
            )
        object.__setattr__(self, "group_ids", tuple(sorted(set(self.group_ids))))
        object.__setattr__(
            self,
            "deck_fingerprints",
            tuple(sorted(set(self.deck_fingerprints))),
        )

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "manifest_schema_version": self.manifest_schema_version,
            "dataset_schema_version": self.dataset_schema_version,
            "feature_schema_version": self.feature_schema_version,
            "record_count": self.record_count,
            "policy_example_count": self.policy_example_count,
            "value_example_count": self.value_example_count,
            "group_ids": list(self.group_ids),
            "deck_fingerprints": list(self.deck_fingerprints),
            "record_fingerprints": list(self.record_fingerprints),
            "jsonl_sha256": self.jsonl_sha256,
        }

    def to_data(self) -> dict[str, Any]:
        return {
            **self.fingerprint_payload(),
            "dataset_fingerprint": self.dataset_fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> DatasetManifest:
        if not isinstance(raw, Mapping):
            raise DatasetValidationError("dataset manifest must be an object")
        expected = {
            "manifest_schema_version",
            "dataset_schema_version",
            "feature_schema_version",
            "record_count",
            "policy_example_count",
            "value_example_count",
            "group_ids",
            "deck_fingerprints",
            "record_fingerprints",
            "jsonl_sha256",
            "dataset_fingerprint",
        }
        if set(raw) != expected:
            raise DatasetValidationError(
                "dataset manifest keys differ from the versioned schema"
            )
        list_fields = (
            "group_ids",
            "deck_fingerprints",
            "record_fingerprints",
        )
        if any(not isinstance(raw[name], list) for name in list_fields):
            raise DatasetValidationError(
                "dataset manifest collection fields must be lists"
            )
        manifest = cls(
            manifest_schema_version=raw["manifest_schema_version"],
            dataset_schema_version=raw["dataset_schema_version"],
            feature_schema_version=raw["feature_schema_version"],
            record_count=raw["record_count"],
            policy_example_count=raw["policy_example_count"],
            value_example_count=raw["value_example_count"],
            group_ids=tuple(raw["group_ids"]),
            deck_fingerprints=tuple(raw["deck_fingerprints"]),
            record_fingerprints=tuple(raw["record_fingerprints"]),
            jsonl_sha256=raw["jsonl_sha256"],
            dataset_fingerprint=raw["dataset_fingerprint"],
        )
        expected_fingerprint = canonical_fingerprint(
            manifest.fingerprint_payload()
        )
        if manifest.dataset_fingerprint != expected_fingerprint:
            raise DatasetValidationError(
                "dataset manifest fingerprint mismatch"
            )
        return manifest


def _record(
    record_type: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    body = {
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "record_type": record_type,
        "payload": dict(payload),
    }
    return {
        **body,
        "record_fingerprint": canonical_fingerprint(body),
    }


def dataset_records(dataset: LearningDataset) -> tuple[dict[str, Any], ...]:
    records = [
        *(
            _record("policy", example.to_data())
            for example in dataset.policy_examples
        ),
        *(
            _record("value", example.to_data())
            for example in dataset.value_examples
        ),
    ]
    return tuple(
        sorted(
            records,
            key=lambda item: (
                item["record_type"],
                item["payload"]["example_id"],
            ),
        )
    )


def dataset_jsonl(dataset: LearningDataset) -> str:
    records = dataset_records(dataset)
    if not records:
        return ""
    return "".join(canonical_json(record) + "\n" for record in records)


def build_dataset_manifest(
    dataset: LearningDataset,
    *,
    jsonl_text: str | None = None,
) -> DatasetManifest:
    text = dataset_jsonl(dataset) if jsonl_text is None else jsonl_text
    records = dataset_records(dataset)
    payload = {
        "manifest_schema_version": DATASET_MANIFEST_SCHEMA_VERSION,
        "dataset_schema_version": dataset.schema_version,
        "feature_schema_version": dataset.feature_schema_version,
        "record_count": dataset.record_count,
        "policy_example_count": len(dataset.policy_examples),
        "value_example_count": len(dataset.value_examples),
        "group_ids": list(dataset.group_ids),
        "deck_fingerprints": list(dataset.deck_fingerprints),
        "record_fingerprints": [
            record["record_fingerprint"] for record in records
        ],
        "jsonl_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    return DatasetManifest(
        manifest_schema_version=payload["manifest_schema_version"],
        dataset_schema_version=payload["dataset_schema_version"],
        feature_schema_version=payload["feature_schema_version"],
        record_count=payload["record_count"],
        policy_example_count=payload["policy_example_count"],
        value_example_count=payload["value_example_count"],
        group_ids=tuple(payload["group_ids"]),
        deck_fingerprints=tuple(payload["deck_fingerprints"]),
        record_fingerprints=tuple(payload["record_fingerprints"]),
        jsonl_sha256=payload["jsonl_sha256"],
        dataset_fingerprint=canonical_fingerprint(payload),
    )


def _parse_record(raw: object) -> tuple[str, PolicyExample | ValueExample, str]:
    if not isinstance(raw, Mapping):
        raise DatasetValidationError("JSONL record must be an object")
    expected = {
        "dataset_schema_version",
        "record_type",
        "payload",
        "record_fingerprint",
    }
    if set(raw) != expected:
        raise DatasetValidationError(
            "JSONL record keys differ from the versioned schema"
        )
    if raw["dataset_schema_version"] != DATASET_SCHEMA_VERSION:
        raise DatasetValidationError("unsupported JSONL dataset schema")
    body = {
        "dataset_schema_version": raw["dataset_schema_version"],
        "record_type": raw["record_type"],
        "payload": raw["payload"],
    }
    fingerprint = canonical_fingerprint(body)
    if raw["record_fingerprint"] != fingerprint:
        raise DatasetValidationError("learning record fingerprint mismatch")
    if raw["record_type"] == "policy":
        example: PolicyExample | ValueExample = PolicyExample.from_data(
            raw["payload"]
        )
    elif raw["record_type"] == "value":
        example = ValueExample.from_data(raw["payload"])
    else:
        raise DatasetValidationError(
            f"unknown learning record type {raw['record_type']!r}"
        )
    return raw["record_type"], example, fingerprint


def parse_dataset_jsonl(text: str) -> LearningDataset:
    policy: list[PolicyExample] = []
    values: list[ValueExample] = []
    seen_ids: set[str] = set()
    seen_fingerprints: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"invalid dataset JSON on line {line_number}: {exc.msg}"
            ) from exc
        record_type, example, fingerprint = _parse_record(raw)
        if example.example_id in seen_ids:
            raise DatasetValidationError(
                f"duplicate learning example ID {example.example_id!r}"
            )
        if fingerprint in seen_fingerprints:
            raise DatasetValidationError(
                f"duplicate learning record fingerprint {fingerprint}"
            )
        seen_ids.add(example.example_id)
        seen_fingerprints.add(fingerprint)
        if record_type == "policy":
            if not isinstance(example, PolicyExample):
                raise AssertionError("record type/parser mismatch")
            policy.append(example)
        else:
            if not isinstance(example, ValueExample):
                raise AssertionError("record type/parser mismatch")
            values.append(example)
    return LearningDataset(
        policy_examples=tuple(policy),
        value_examples=tuple(values),
    )


def validate_dataset_manifest(
    dataset: LearningDataset,
    manifest: DatasetManifest,
    *,
    jsonl_text: str,
) -> None:
    actual = build_dataset_manifest(dataset, jsonl_text=jsonl_text)
    if actual != manifest:
        raise DatasetValidationError(
            "dataset content does not match its frozen manifest"
        )


def freeze_dataset(
    jsonl_path: str | Path,
    dataset: LearningDataset,
    *,
    manifest_path: str | Path | None = None,
) -> DatasetManifest:
    text = dataset_jsonl(dataset)
    manifest = build_dataset_manifest(dataset, jsonl_text=text)
    Path(jsonl_path).write_text(text, encoding="utf-8")
    if manifest_path is not None:
        Path(manifest_path).write_text(
            canonical_json(manifest.to_data()) + "\n",
            encoding="utf-8",
        )
    return manifest


def load_dataset_manifest(path: str | Path) -> DatasetManifest:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(
            f"cannot load dataset manifest: {exc}"
        ) from exc
    return DatasetManifest.from_data(raw)


def load_frozen_dataset(
    jsonl_path: str | Path,
    *,
    manifest: DatasetManifest | None = None,
    manifest_path: str | Path | None = None,
) -> LearningDataset:
    if manifest is not None and manifest_path is not None:
        raise DatasetValidationError(
            "provide a manifest object or manifest path, not both"
        )
    text = Path(jsonl_path).read_text(encoding="utf-8")
    dataset = parse_dataset_jsonl(text)
    resolved_manifest = (
        load_dataset_manifest(manifest_path)
        if manifest_path is not None
        else manifest
    )
    if resolved_manifest is not None:
        validate_dataset_manifest(
            dataset,
            resolved_manifest,
            jsonl_text=text,
        )
    return dataset


__all__ = [
    "DatasetManifest",
    "DatasetValidationError",
    "LearningDataset",
    "build_dataset_manifest",
    "dataset_jsonl",
    "dataset_records",
    "freeze_dataset",
    "load_dataset_manifest",
    "load_frozen_dataset",
    "parse_dataset_jsonl",
    "validate_dataset_manifest",
]
