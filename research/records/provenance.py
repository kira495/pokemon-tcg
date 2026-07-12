"""Evaluation provenance (Amendment A9 / remediation C3).

Collects the immutable identities a valid baseline comparison depends on:
card DB hash, exact deck file hashes, opponent implementation (source-tree)
hashes, the frozen-v1 fallback behavior fingerprint, docker image ID (the
immutable identity, not a mutable tag), and environment versions.

``evaluation_compat_hash_v2`` hashes the evaluation-relevant subset; two runs
are comparable only when their v2 hashes match. Runs without provenance
(pre-R2) can only support interim-phase comparisons, never promotions.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def tree_sha256(root: str | Path) -> str:
    """Canonical hash of a source tree: {relpath: sha256} mapping, hashed."""
    root = Path(root)
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_dir() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        files[str(path.relative_to(root))] = file_sha256(path)
    return _sha256_bytes(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def docker_image_id(image: str) -> str | None:
    """Immutable image ID (sha256) for a tag; None when docker is unavailable."""
    completed = subprocess.run(
        ["docker", "inspect", "--format", "{{.Id}}", image],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() or None if completed.returncode == 0 else None


def kaggle_environments_version() -> str | None:
    try:
        import kaggle_environments  # type: ignore

        return getattr(kaggle_environments, "__version__", "unknown")
    except ImportError:
        return None


def collect_provenance(
    root: Path,
    opponent_ids: list[str],
    deck_paths: list[str],
    docker_image: str = "pokemon-cabt-dev:latest",
    model_artifact: str | Path | None = None,
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "card_db_sha256": file_sha256(root / "data" / "EN_Card_Data.csv"),
        "decks": {},
        "opponent_bundles": {},
        "docker_image": docker_image,
        "docker_image_id": docker_image_id(docker_image),
        "kaggle_environments_version": kaggle_environments_version(),
    }
    for deck in deck_paths:
        deck_path = Path(deck) if Path(deck).is_absolute() else root / deck
        if deck_path.exists():
            provenance["decks"][str(deck)] = file_sha256(deck_path)
    for opponent in opponent_ids:
        bundle = root / "kaggle_agents" / opponent
        if bundle.exists():
            provenance["opponent_bundles"][opponent] = tree_sha256(bundle)
    if model_artifact is not None:
        artifact_path = Path(model_artifact)
        if not artifact_path.is_absolute():
            artifact_path = root / artifact_path
        if artifact_path.exists():
            provenance["model_artifact_sha256"] = file_sha256(artifact_path)
    try:
        from pokemon_tcg_ai.policies import v1_behavior_fingerprint

        provenance["v1_behavior_fingerprint"] = v1_behavior_fingerprint(
            root / "configs/features/v1_state.txt",
            root / "configs/features/v1_action.txt",
        )["fingerprint"]
    except Exception:
        provenance["v1_behavior_fingerprint"] = None
    return provenance


_COMPAT_V2_KEYS = (
    "card_db_sha256",
    "decks",
    "opponent_bundles",
    "docker_image_id",
    "kaggle_environments_version",
    "v1_behavior_fingerprint",
)


def evaluation_compat_hash_v2(manifest: Mapping[str, Any]) -> str | None:
    """Hash over the evaluation-relevant provenance + schedule fields.

    Returns None when the manifest has no provenance section (pre-R2 runs):
    such baselines support interim comparisons only.
    """
    provenance = manifest.get("provenance")
    if not isinstance(provenance, Mapping):
        return None
    experiment = manifest.get("experiment_config") or {}
    payload = {
        "provenance": {key: provenance.get(key) for key in _COMPAT_V2_KEYS},
        "seeds": experiment.get("seeds"),
        "games_per_matchup": experiment.get("games_per_matchup"),
        "both_seats": experiment.get("both_seats"),
        "opponent_config": experiment.get("opponent_config"),
        "schedule_size": len(manifest.get("schedule") or []),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return _sha256_bytes(canonical.encode("utf-8"))[:16]


__all__ = [
    "collect_provenance",
    "docker_image_id",
    "evaluation_compat_hash_v2",
    "file_sha256",
    "kaggle_environments_version",
    "tree_sha256",
]
