"""Checked semantic fingerprints for the complete compiled effect corpus."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..card_db import build_semantic_effect_catalog, load_card_db
from .ir import (
    canonical_body_json,
    canonical_json,
    canonical_semantics_json,
)


EFFECT_SEMANTICS_MANIFEST_SCHEMA_VERSION = 1
DEFAULT_EFFECT_SEMANTICS_MANIFEST_PATH = (
    Path(__file__).resolve().parent.parent
    / "catalogs"
    / "effect_semantics_v1.json"
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_DOCUMENT_KEYS = frozenset(
    {
        "schema_version",
        "effect_ir_schema_version",
        "compiler_version",
        "effect_count",
        "manifest_fingerprint",
        "effects",
    }
)
_ENTRY_KEYS = frozenset(
    {
        "card_id",
        "status",
        "activation_sha256",
        "body_sha256",
        "semantics_sha256",
    }
)


class EffectSemanticsManifestError(ValueError):
    """Raised when a checked semantic manifest is malformed or inauthentic."""


@dataclass(frozen=True)
class EffectSemanticsDiff:
    """Semantic drift between two valid corpus manifests."""

    added_effect_ids: tuple[str, ...]
    removed_effect_ids: tuple[str, ...]
    changed_effect_ids: tuple[str, ...]
    affected_card_ids: tuple[int, ...]
    metadata_changes: tuple[str, ...]

    @property
    def has_changes(self) -> bool:
        return bool(
            self.added_effect_ids
            or self.removed_effect_ids
            or self.changed_effect_ids
            or self.metadata_changes
        )

    def to_data(self) -> dict[str, Any]:
        return {
            "added_effect_ids": list(self.added_effect_ids),
            "removed_effect_ids": list(self.removed_effect_ids),
            "changed_effect_ids": list(self.changed_effect_ids),
            "affected_card_ids": list(self.affected_card_ids),
            "metadata_changes": list(self.metadata_changes),
        }


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _fingerprint_payload(document: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": document["schema_version"],
        "effect_ir_schema_version": document["effect_ir_schema_version"],
        "compiler_version": document["compiler_version"],
        "effects": document["effects"],
    }


def effect_semantics_manifest_fingerprint(
    document: Mapping[str, Any],
) -> str:
    """Authenticate the schema/compiler identity and every semantic entry."""

    return _sha256_text(canonical_json(_fingerprint_payload(document)))


def build_effect_semantics_manifest(
    csv_path: str | Path,
) -> dict[str, Any]:
    """Compile every printed effect and return its deterministic manifest."""

    cards = load_card_db(csv_path)
    effects = sorted(
        build_semantic_effect_catalog(cards),
        key=lambda effect: effect.effect_id,
    )
    effect_ids = [effect.effect_id for effect in effects]
    if len(effect_ids) != len(set(effect_ids)):
        raise EffectSemanticsManifestError(
            "compiled effect IDs are not unique"
        )

    schema_versions = {effect.schema_version for effect in effects}
    compiler_versions = {effect.compiler_version for effect in effects}
    if len(schema_versions) != 1:
        raise EffectSemanticsManifestError(
            "compiled effects do not share one Effect IR schema version"
        )
    if len(compiler_versions) != 1:
        raise EffectSemanticsManifestError(
            "compiled effects do not share one compiler version"
        )

    entries = {
        effect.effect_id: {
            "card_id": effect.source.card_id,
            "status": (
                effect.quality.status.value
                if effect.quality is not None
                else "unclassified"
            ),
            "activation_sha256": _sha256_text(
                canonical_json(effect.activation)
            ),
            "body_sha256": _sha256_text(
                canonical_body_json(effect)
            ),
            "semantics_sha256": _sha256_text(
                canonical_semantics_json(effect)
            ),
        }
        for effect in effects
    }
    document: dict[str, Any] = {
        "schema_version": EFFECT_SEMANTICS_MANIFEST_SCHEMA_VERSION,
        "effect_ir_schema_version": next(iter(schema_versions), ""),
        "compiler_version": next(iter(compiler_versions), ""),
        "effect_count": len(entries),
        "manifest_fingerprint": "",
        "effects": entries,
    }
    document["manifest_fingerprint"] = (
        effect_semantics_manifest_fingerprint(document)
    )
    return document


def validate_effect_semantics_manifest(
    document: Any,
) -> Mapping[str, Any]:
    """Validate shape, ordering-independent content, and fingerprint."""

    if not isinstance(document, Mapping):
        raise EffectSemanticsManifestError(
            "effect semantic manifest must be an object"
        )
    keys = frozenset(document)
    if keys != _DOCUMENT_KEYS:
        unknown = sorted(keys - _DOCUMENT_KEYS)
        missing = sorted(_DOCUMENT_KEYS - keys)
        raise EffectSemanticsManifestError(
            "effect semantic manifest keys disagree: "
            f"unknown={unknown}, missing={missing}"
        )
    if (
        isinstance(document["schema_version"], bool)
        or document["schema_version"]
        != EFFECT_SEMANTICS_MANIFEST_SCHEMA_VERSION
    ):
        raise EffectSemanticsManifestError(
            "unsupported effect semantic manifest schema version"
        )
    for key in ("effect_ir_schema_version", "compiler_version"):
        if not isinstance(document[key], str) or not document[key]:
            raise EffectSemanticsManifestError(
                f"{key} must be a non-empty string"
            )
    effects = document["effects"]
    if not isinstance(effects, Mapping):
        raise EffectSemanticsManifestError("effects must be an object")
    if (
        isinstance(document["effect_count"], bool)
        or not isinstance(document["effect_count"], int)
        or document["effect_count"] != len(effects)
    ):
        raise EffectSemanticsManifestError(
            "effect_count does not match effects"
        )

    for effect_id, entry in effects.items():
        if not isinstance(effect_id, str) or not effect_id:
            raise EffectSemanticsManifestError(
                "effect IDs must be non-empty strings"
            )
        if not isinstance(entry, Mapping):
            raise EffectSemanticsManifestError(
                f"{effect_id} entry must be an object"
            )
        entry_keys = frozenset(entry)
        if entry_keys != _ENTRY_KEYS:
            raise EffectSemanticsManifestError(
                f"{effect_id} entry keys disagree"
            )
        card_id = entry["card_id"]
        if (
            isinstance(card_id, bool)
            or not isinstance(card_id, int)
            or card_id <= 0
        ):
            raise EffectSemanticsManifestError(
                f"{effect_id} card_id must be a positive integer"
            )
        if not isinstance(entry["status"], str) or not entry["status"]:
            raise EffectSemanticsManifestError(
                f"{effect_id} status must be a non-empty string"
            )
        for key in (
            "activation_sha256",
            "body_sha256",
            "semantics_sha256",
        ):
            value = entry[key]
            if (
                not isinstance(value, str)
                or _SHA256_PATTERN.fullmatch(value) is None
            ):
                raise EffectSemanticsManifestError(
                    f"{effect_id} {key} must be a lowercase SHA-256"
                )

    fingerprint = document["manifest_fingerprint"]
    if (
        not isinstance(fingerprint, str)
        or _SHA256_PATTERN.fullmatch(fingerprint) is None
    ):
        raise EffectSemanticsManifestError(
            "manifest_fingerprint must be a lowercase SHA-256"
        )
    computed = effect_semantics_manifest_fingerprint(document)
    if fingerprint != computed:
        raise EffectSemanticsManifestError(
            "effect semantic manifest fingerprint mismatch"
        )
    return document


def load_effect_semantics_manifest(
    path: str | Path = DEFAULT_EFFECT_SEMANTICS_MANIFEST_PATH,
) -> Mapping[str, Any]:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EffectSemanticsManifestError(
            f"cannot load effect semantic manifest: {exc}"
        ) from exc
    return validate_effect_semantics_manifest(document)


def write_effect_semantics_manifest(
    document: Mapping[str, Any],
    path: str | Path = DEFAULT_EFFECT_SEMANTICS_MANIFEST_PATH,
) -> None:
    validate_effect_semantics_manifest(document)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            document,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def compare_effect_semantics_manifests(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
) -> EffectSemanticsDiff:
    """Return exact effect identities and card IDs affected by drift."""

    validate_effect_semantics_manifest(previous)
    validate_effect_semantics_manifest(current)
    previous_effects = previous["effects"]
    current_effects = current["effects"]
    previous_ids = set(previous_effects)
    current_ids = set(current_effects)
    added = tuple(sorted(current_ids - previous_ids))
    removed = tuple(sorted(previous_ids - current_ids))
    changed = tuple(
        sorted(
            effect_id
            for effect_id in previous_ids & current_ids
            if previous_effects[effect_id] != current_effects[effect_id]
        )
    )
    affected_card_ids = {
        current_effects[effect_id]["card_id"] for effect_id in added
    }
    affected_card_ids.update(
        previous_effects[effect_id]["card_id"] for effect_id in removed
    )
    for effect_id in changed:
        affected_card_ids.add(previous_effects[effect_id]["card_id"])
        affected_card_ids.add(current_effects[effect_id]["card_id"])
    metadata_changes = tuple(
        key
        for key in (
            "schema_version",
            "effect_ir_schema_version",
            "compiler_version",
        )
        if previous[key] != current[key]
    )
    return EffectSemanticsDiff(
        added_effect_ids=added,
        removed_effect_ids=removed,
        changed_effect_ids=changed,
        affected_card_ids=tuple(sorted(affected_card_ids)),
        metadata_changes=metadata_changes,
    )


__all__ = [
    "DEFAULT_EFFECT_SEMANTICS_MANIFEST_PATH",
    "EFFECT_SEMANTICS_MANIFEST_SCHEMA_VERSION",
    "EffectSemanticsDiff",
    "EffectSemanticsManifestError",
    "build_effect_semantics_manifest",
    "compare_effect_semantics_manifests",
    "effect_semantics_manifest_fingerprint",
    "load_effect_semantics_manifest",
    "validate_effect_semantics_manifest",
    "write_effect_semantics_manifest",
]
