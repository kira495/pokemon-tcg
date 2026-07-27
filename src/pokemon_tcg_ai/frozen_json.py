"""Recursive immutable copies for retained wire and diagnostic payloads."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any


class FrozenList(tuple):
    """Immutable JSON list preserving value equality with ordinary lists."""

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (list, tuple)):
            return tuple(self) == tuple(other)
        return NotImplemented

    __hash__ = tuple.__hash__


def freeze_json(value: Any) -> Any:
    """Return a recursively immutable copy of a JSON-shaped value.

    CABT payloads are retained beside typed values for diagnostics and forward
    compatibility.  A shallow ``dict`` copy is insufficient because nested
    dictionaries and lists would still alias caller-owned input.
    """

    if isinstance(value, Mapping):
        return MappingProxyType(
            {
                key: freeze_json(item)
                for key, item in value.items()
            }
        )
    if isinstance(value, list):
        return FrozenList(freeze_json(item) for item in value)
    if isinstance(value, tuple):
        return tuple(freeze_json(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze_json(item) for item in value)
    return value


__all__ = ["FrozenList", "freeze_json"]
