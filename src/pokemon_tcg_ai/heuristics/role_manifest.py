"""Checked corpus snapshot for versioned mechanic-role extraction."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..card_db import build_semantic_effect_catalog
from ..effects.ir import canonical_json
from ..models import CardDefinition
from .roles import MECHANIC_ONTOLOGY_VERSION, extract_card_roles


ROLE_MANIFEST_SCHEMA_VERSION = 1
DEFAULT_ROLE_MANIFEST_PATH = (
    Path(__file__).resolve().parent.parent
    / "catalogs"
    / "mechanic_roles_v3.json"
)
_DOCUMENT_KEYS = frozenset(
    {
        "schema_version",
        "ontology_version",
        "card_count",
        "effect_count",
        "component_count",
        "evidence_count",
        "unknown_effect_count",
        "semantic_status_counts",
        "role_counts",
        "component_role_fingerprint",
        "manifest_fingerprint",
    }
)


class RoleManifestError(ValueError):
    """Raised when a checked mechanic-role manifest is invalid."""


def _sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def role_manifest_fingerprint(document: Mapping[str, Any]) -> str:
    return _sha256(
        {
            key: document[key]
            for key in sorted(document)
            if key != "manifest_fingerprint"
        }
    )


def build_role_manifest(
    cards: Mapping[int, CardDefinition],
) -> dict[str, Any]:
    """Extract every card role and summarize deterministic corpus behavior."""

    evidence = tuple(
        item
        for card_id in sorted(cards)
        for item in extract_card_roles(cards[card_id])
    )
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in evidence:
        grouped[item.source_component.stable_id].append(
            {
                "role": item.role.value,
                "effect_ids": list(item.effect_ids),
                "semantic_status": item.semantic_status.value,
                "confidence": item.confidence,
                "polarity": item.polarity.value,
                "parameters": [list(pair) for pair in item.parameters],
                "unresolved_parameters": list(item.unresolved_parameters),
            }
        )
    component_roles = {
        component_id: sorted(
            entries,
            key=canonical_json,
        )
        for component_id, entries in sorted(grouped.items())
    }
    role_counts = Counter(item.role.value for item in evidence)
    status_counts = Counter(
        item.semantic_status.value for item in evidence
    )
    document: dict[str, Any] = {
        "schema_version": ROLE_MANIFEST_SCHEMA_VERSION,
        "ontology_version": MECHANIC_ONTOLOGY_VERSION,
        "card_count": len(cards),
        "effect_count": len(build_semantic_effect_catalog(cards)),
        "component_count": len(component_roles),
        "evidence_count": len(evidence),
        "unknown_effect_count": role_counts.get("unknown_effect", 0),
        "semantic_status_counts": dict(sorted(status_counts.items())),
        "role_counts": dict(sorted(role_counts.items())),
        "component_role_fingerprint": _sha256(component_roles),
        "manifest_fingerprint": "",
    }
    document["manifest_fingerprint"] = role_manifest_fingerprint(document)
    return document


def validate_role_manifest(document: Any) -> Mapping[str, Any]:
    if not isinstance(document, Mapping):
        raise RoleManifestError("role manifest must be an object")
    if frozenset(document) != _DOCUMENT_KEYS:
        raise RoleManifestError("role manifest keys disagree")
    if document["schema_version"] != ROLE_MANIFEST_SCHEMA_VERSION:
        raise RoleManifestError("unsupported role manifest schema version")
    if document["ontology_version"] != MECHANIC_ONTOLOGY_VERSION:
        raise RoleManifestError("role manifest ontology version disagrees")
    for key in (
        "card_count",
        "effect_count",
        "component_count",
        "evidence_count",
        "unknown_effect_count",
    ):
        if (
            isinstance(document[key], bool)
            or not isinstance(document[key], int)
            or document[key] < 0
        ):
            raise RoleManifestError(f"{key} must be a nonnegative integer")
    for key in ("semantic_status_counts", "role_counts"):
        counts = document[key]
        if not isinstance(counts, Mapping):
            raise RoleManifestError(f"{key} must be an object")
        if any(
            not isinstance(label, str)
            or not label
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
            for label, count in counts.items()
        ):
            raise RoleManifestError(f"{key} contains an invalid count")
        if sum(counts.values()) != document["evidence_count"]:
            raise RoleManifestError(
                f"{key} does not sum to evidence_count"
            )
    if (
        document["unknown_effect_count"]
        != document["role_counts"].get("unknown_effect", 0)
    ):
        raise RoleManifestError(
            "unknown_effect_count disagrees with role_counts"
        )
    for key in ("component_role_fingerprint", "manifest_fingerprint"):
        value = document[key]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise RoleManifestError(f"{key} must be a SHA-256 hex digest")
    expected = role_manifest_fingerprint(document)
    if document["manifest_fingerprint"] != expected:
        raise RoleManifestError("role manifest fingerprint mismatch")
    return document


def load_role_manifest(
    path: str | Path = DEFAULT_ROLE_MANIFEST_PATH,
) -> Mapping[str, Any]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_role_manifest(document)


__all__ = [
    "DEFAULT_ROLE_MANIFEST_PATH",
    "ROLE_MANIFEST_SCHEMA_VERSION",
    "RoleManifestError",
    "build_role_manifest",
    "load_role_manifest",
    "role_manifest_fingerprint",
    "validate_role_manifest",
]
