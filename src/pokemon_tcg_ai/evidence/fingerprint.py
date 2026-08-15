"""Deterministic fingerprinting for evidence contracts.

This intentionally duplicates ``learning.contracts.canonical_json`` rather than
importing it.  ``pokemon_tcg_ai.learning.__init__`` eagerly imports the shared
advisors, which pulls in the whole heuristics/search stack including the native
engine loader.  Evidence contracts must stay importable by cheap consumers -- a
CI check, a triage script, a review tool -- that have no business loading a
simulator.

Byte-for-byte agreement with the learning implementation is not left to trust:
``tests/evidence/test_fingerprint.py`` imports both and asserts they produce
identical output over a shared corpus of shapes.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Mapping


def _json_data(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {
            str(key): _json_data(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_json_data(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_data(item) for item in value), key=repr)
    return value


def canonical_json(value: Any) -> str:
    """Serialize JSON-shaped evidence data deterministically."""

    return json.dumps(
        _json_data(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_fingerprint(value: Any) -> str:
    """Return a lowercase SHA-256 over :func:`canonical_json`."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


__all__ = ["canonical_fingerprint", "canonical_json"]
