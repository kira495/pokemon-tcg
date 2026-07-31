"""Explicit, fingerprinted precedence for exact Effect IR grammar rules."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable


ClauseParser = Callable[..., Any]


@dataclass(frozen=True)
class ClauseParserSpec:
    """One parser stage and the context its call signature requires."""

    name: str
    parser: ClauseParser
    pass_source: bool = False
    pass_recursive_parser: bool = False

    def parse(
        self,
        text: str,
        source: Any,
        recursive_parser: ClauseParser,
    ) -> Any:
        if self.pass_recursive_parser:
            return self.parser(text, source, recursive_parser)
        if self.pass_source:
            return self.parser(text, source)
        return self.parser(text)

    def manifest(self, priority: int) -> dict[str, Any]:
        return {
            "priority": priority,
            "name": self.name,
            "parser": f"{self.parser.__module__}.{self.parser.__qualname__}",
            "pass_source": self.pass_source,
            "pass_recursive_parser": self.pass_recursive_parser,
        }


def validate_parser_registry(
    registry: tuple[ClauseParserSpec, ...],
) -> None:
    names = [spec.name for spec in registry]
    if not names:
        raise RuntimeError("effect parser registry cannot be empty")
    if any(not name for name in names):
        raise RuntimeError("effect parser registry names cannot be empty")
    if len(names) != len(set(names)):
        raise RuntimeError("effect parser registry names must be unique")
    if any(
        spec.pass_recursive_parser and not spec.pass_source
        for spec in registry
    ):
        raise RuntimeError(
            "recursive parser stages must also receive source provenance"
        )


def parser_registry_manifest(
    registry: tuple[ClauseParserSpec, ...],
) -> tuple[dict[str, Any], ...]:
    validate_parser_registry(registry)
    return tuple(
        spec.manifest(priority)
        for priority, spec in enumerate(registry)
    )


def parser_registry_fingerprint(
    registry: tuple[ClauseParserSpec, ...],
) -> str:
    canonical = json.dumps(
        parser_registry_manifest(registry),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def callable_registry_manifest(
    registry: tuple[ClauseParser, ...],
) -> tuple[dict[str, Any], ...]:
    """Describe a same-signature parser chain without executing it."""

    names = [parser.__name__ for parser in registry]
    if not names:
        raise RuntimeError("effect parser registry cannot be empty")
    if any(not name for name in names):
        raise RuntimeError("effect parser registry names cannot be empty")
    if len(names) != len(set(names)):
        raise RuntimeError("effect parser registry names must be unique")
    return tuple(
        {"priority": priority, "name": name}
        for priority, name in enumerate(names)
    )


def callable_registry_fingerprint(
    registry: tuple[ClauseParser, ...],
) -> str:
    canonical = json.dumps(
        callable_registry_manifest(registry),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = [
    "ClauseParserSpec",
    "callable_registry_fingerprint",
    "callable_registry_manifest",
    "parser_registry_fingerprint",
    "parser_registry_manifest",
    "validate_parser_registry",
]
