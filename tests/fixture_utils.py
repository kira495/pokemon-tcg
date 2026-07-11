"""Helpers for reading the committed decision fixtures."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterator


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "decisions"


def fixture_paths() -> list[Path]:
    return sorted(FIXTURES_DIR.glob("*.jsonl.gz"))


def iter_fixture_decisions(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if "fixture_header" in record:
                continue
            yield record


def all_fixture_decisions() -> Iterator[tuple[str, dict[str, Any]]]:
    for path in fixture_paths():
        for record in iter_fixture_decisions(path):
            yield (path.stem, record)
