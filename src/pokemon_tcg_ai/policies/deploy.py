"""Deployment manifests: routing configuration for hybrid policies.

Three-file separation (Amendment A2): the *model artifact* is immutable
weights; the *deployment manifest* (this module) says how to route decisions
— which contexts are routing-eligible for the learned head, which fall back
intentionally, and exactly which frozen-v1 behavior the fallback reproduces;
*experiment/status records* hold evaluations and lifecycle. All references
are immutable SHA-256 hashes.

The v1 behavior fingerprint covers the COMPLETE fallback behavior surface —
every module whose code determines what frozen v1 does, both v1 feature
lists, and the tie mode — hashed as a canonical mapping of relative path to
file SHA-256 (final safeguard #1).
"""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEPLOY_SCHEMA_VERSION = 1
FALLBACK_TIE_MODE = "cabt_index"

# Modules whose source determines frozen-v1 behavior (dotted names under
# pokemon_tcg_ai). Resolved to files via importlib so the fingerprint works
# both in the repo and inside a Kaggle bundle.
V1_BEHAVIOR_MODULES = (
    "pokemon_tcg_ai.policy",
    "pokemon_tcg_ai.policies.lexicographic",
    "pokemon_tcg_ai.policies.selection",
    "pokemon_tcg_ai.policies.base",
    "pokemon_tcg_ai.policies.encoding",
    "pokemon_tcg_ai.features",
    "pokemon_tcg_ai.features_registry",
    "pokemon_tcg_ai.actions",
    "pokemon_tcg_ai.state",
    "pokemon_tcg_ai.card_db",
    "pokemon_tcg_ai.effects",
    "pokemon_tcg_ai.models",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def v1_behavior_fingerprint(
    v1_state_list: str | Path,
    v1_action_list: str | Path,
) -> dict[str, Any]:
    """Fingerprint of the complete frozen-v1 behavior surface.

    Returns ``{"files": {relpath: sha256}, "tie_mode": ..., "fingerprint": sha}``
    where ``fingerprint`` is the SHA-256 of the canonical JSON of the mapping
    plus the tie mode.
    """
    files: dict[str, str] = {}
    package_root = Path(importlib.import_module("pokemon_tcg_ai").__file__).parent.parent
    for module_name in V1_BEHAVIOR_MODULES:
        module = importlib.import_module(module_name)
        path = Path(module.__file__)
        relpath = str(path.relative_to(package_root))
        files[relpath] = file_sha256(path)
    files["configs/features/v1_state.txt"] = file_sha256(v1_state_list)
    files["configs/features/v1_action.txt"] = file_sha256(v1_action_list)

    canonical = json.dumps(
        {"files": files, "tie_mode": FALLBACK_TIE_MODE},
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "files": files,
        "tie_mode": FALLBACK_TIE_MODE,
        "fingerprint": _sha256_bytes(canonical.encode("utf-8")),
    }


@dataclass(frozen=True)
class DeployManifest:
    model_artifact: str                       # path relative to the manifest
    model_artifact_sha256: str
    eligible_contexts: frozenset[str]
    intentional_fallback: Mapping[str, str]   # context -> reason
    fallback_policy: Mapping[str, Any]        # name/version/tie_mode/fingerprint
    eligibility: Mapping[str, Any] = field(default_factory=dict)  # evidence summary
    schema_version: int = DEPLOY_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_artifact": self.model_artifact,
            "model_artifact_sha256": self.model_artifact_sha256,
            "eligible_contexts": sorted(self.eligible_contexts),
            "intentional_fallback": dict(self.intentional_fallback),
            "fallback_policy": dict(self.fallback_policy),
            "eligibility": dict(self.eligibility),
        }


def save_deploy_manifest(path: str | Path, manifest: DeployManifest) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_deploy_manifest(path: str | Path) -> tuple[DeployManifest, Path]:
    """Load + validate. Returns (manifest, resolved artifact path).

    Hard failures: schema mismatch, missing artifact, artifact hash mismatch
    (artifacts are immutable — a changed hash means a different model),
    eligible/intentional overlap, and 'other' listed as eligible (the
    aggregate catch-all is never routing-eligible, Amendment A4).
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if int(data.get("schema_version", -1)) != DEPLOY_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported deploy schema {data.get('schema_version')!r}")

    eligible = frozenset(data.get("eligible_contexts") or ())
    intentional = dict(data.get("intentional_fallback") or {})
    overlap = eligible & set(intentional)
    if overlap:
        raise ValueError(f"{path}: contexts both eligible and intentional-fallback: {sorted(overlap)}")
    if "other" in eligible:
        raise ValueError(f"{path}: 'other' is an aggregate catch-all and never routing-eligible")

    artifact_path = (path.parent / data["model_artifact"]).resolve()
    if not artifact_path.exists():
        raise FileNotFoundError(f"{path}: model artifact not found at {artifact_path}")
    actual = file_sha256(artifact_path)
    if actual != data["model_artifact_sha256"]:
        raise ValueError(
            f"{path}: artifact hash mismatch (manifest {data['model_artifact_sha256'][:12]}…, "
            f"actual {actual[:12]}…) — artifacts are immutable; regenerate the manifest "
            f"for a new artifact instead of editing either"
        )

    manifest = DeployManifest(
        model_artifact=data["model_artifact"],
        model_artifact_sha256=data["model_artifact_sha256"],
        eligible_contexts=eligible,
        intentional_fallback=intentional,
        fallback_policy=dict(data.get("fallback_policy") or {}),
        eligibility=dict(data.get("eligibility") or {}),
    )
    return manifest, artifact_path


__all__ = [
    "DEPLOY_SCHEMA_VERSION",
    "DeployManifest",
    "FALLBACK_TIE_MODE",
    "V1_BEHAVIOR_MODULES",
    "file_sha256",
    "load_deploy_manifest",
    "save_deploy_manifest",
    "v1_behavior_fingerprint",
]
