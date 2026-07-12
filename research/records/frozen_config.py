"""Hash-stamped frozen config artifacts (ADR-0013).

Preregistered thresholds (eligibility gates, exposure floors, falsifier
rules, the primary-opponent set) are frozen as JSON artifacts carrying a
``content_hash`` over their canonical content. Loading verifies the hash, so
silently editing a frozen threshold is a hard failure — changing one means
writing a NEW versioned artifact and invalidating downstream artifacts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


HASH_FIELD = "content_hash"


def compute_content_hash(payload: dict[str, Any]) -> str:
    stripped = {k: v for k, v in payload.items() if k != HASH_FIELD}
    data = json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def write_frozen_config(path: str | Path, payload: dict[str, Any]) -> str:
    """Stamp ``content_hash`` and write; refuses to overwrite a frozen file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"{path} already exists — frozen configs are immutable; write a "
            f"new versioned artifact instead"
        )
    payload = dict(payload)
    payload[HASH_FIELD] = compute_content_hash(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload[HASH_FIELD]


def load_frozen_config(path: str | Path) -> dict[str, Any]:
    """Load and hash-verify a frozen config; tampering is a hard failure."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded = payload.get(HASH_FIELD)
    actual = compute_content_hash(payload)
    if recorded != actual:
        raise ValueError(
            f"{path}: content_hash mismatch (recorded {str(recorded)[:12]}…, "
            f"actual {actual[:12]}…) — frozen configs are immutable; a "
            f"changed threshold requires a new versioned artifact"
        )
    return payload


__all__ = [
    "HASH_FIELD",
    "compute_content_hash",
    "load_frozen_config",
    "write_frozen_config",
]
