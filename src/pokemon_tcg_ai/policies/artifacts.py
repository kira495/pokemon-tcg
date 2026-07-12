"""Policy artifact serialization: JSON only, never pickle (ADR-0007).

An artifact is a JSON envelope::

    {
      "schema_version": 1,
      "policy_type": "lexicographic_v1" | "linear" | ...,
      "name": "...", "version": "...",
      "feature_set_id": "..." | null,
      "params": {...},                 # policy-type specific
      "training": {...}                # provenance: dataset_id, label_scheme,
                                       # git_sha, offline_metrics
    }

Loaders are registered per ``policy_type``; loading an unknown type or a
malformed envelope hard-fails.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .base import ScoringPolicy
from .lexicographic import LexicographicScoringPolicy


ARTIFACT_SCHEMA_VERSION = 1

_REQUIRED_FIELDS = ("schema_version", "policy_type", "name", "version")


@dataclass(frozen=True)
class PolicyArtifact:
    policy_type: str
    name: str
    version: str
    feature_set_id: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    training: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = ARTIFACT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "policy_type": self.policy_type,
            "name": self.name,
            "version": self.version,
            "feature_set_id": self.feature_set_id,
            "params": dict(self.params),
            "training": dict(self.training),
        }


PolicyLoader = Callable[[PolicyArtifact], ScoringPolicy]

_LOADERS: dict[str, PolicyLoader] = {}


def register_policy_loader(policy_type: str, loader: PolicyLoader) -> None:
    if policy_type in _LOADERS:
        raise ValueError(f"policy loader already registered for {policy_type!r}")
    _LOADERS[policy_type] = loader


def registered_policy_types() -> tuple[str, ...]:
    return tuple(sorted(_LOADERS))


def save_policy_artifact(path: str | Path, artifact: PolicyArtifact) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(artifact.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_policy_artifact(path: str | Path) -> PolicyArtifact:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: artifact must be a JSON object")
    missing = [name for name in _REQUIRED_FIELDS if name not in data]
    if missing:
        raise ValueError(f"{path}: artifact missing fields: {', '.join(missing)}")
    if int(data["schema_version"]) != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: unsupported artifact schema_version {data['schema_version']!r}"
        )
    return PolicyArtifact(
        policy_type=str(data["policy_type"]),
        name=str(data["name"]),
        version=str(data["version"]),
        feature_set_id=data.get("feature_set_id"),
        params=data.get("params") or {},
        training=data.get("training") or {},
        schema_version=int(data["schema_version"]),
    )


def load_policy(path: str | Path) -> ScoringPolicy:
    artifact = load_policy_artifact(path)
    loader = _LOADERS.get(artifact.policy_type)
    if loader is None:
        known = ", ".join(registered_policy_types()) or "(none)"
        raise ValueError(
            f"{path}: no loader for policy_type {artifact.policy_type!r}; known: {known}"
        )
    return loader(artifact)


def _load_lexicographic(artifact: PolicyArtifact) -> ScoringPolicy:
    return LexicographicScoringPolicy()


def _load_linear(artifact: PolicyArtifact) -> ScoringPolicy:
    from .linear import load_linear_policy

    return load_linear_policy(artifact)


def _load_mlp(artifact: PolicyArtifact) -> ScoringPolicy:
    from .mlp import load_mlp_policy

    return load_mlp_policy(artifact)


register_policy_loader("lexicographic_v1", _load_lexicographic)
register_policy_loader("linear", _load_linear)
register_policy_loader("mlp", _load_mlp)


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "PolicyArtifact",
    "load_policy",
    "load_policy_artifact",
    "register_policy_loader",
    "registered_policy_types",
    "save_policy_artifact",
]
