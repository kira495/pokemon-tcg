from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pokemon_tcg_ai.card_db import (
    build_card_definition_index,
    build_semantic_effect_catalog,
    load_card_db_with_audit,
)
from pokemon_tcg_ai.effects.ir import opaque_fragment_count
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.query_vocabulary import (
    QUERY_VOCABULARY,
    collect_query_tokens,
)


def _non_empty_effect_rows(card_csv: Path) -> int:
    with card_csv.open(newline="", encoding="utf-8-sig") as f:
        return sum(
            1
            for row in csv.DictReader(f)
            if (row.get("Effect Explanation") or "").strip() not in {"", "n/a"}
        )


def _deck_ids(path: Path) -> list[int]:
    ids: list[int] = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            for cell in row:
                value = cell.strip()
                if value.isdigit():
                    ids.append(int(value))
    return ids


def _walk_card_ids(value: Any) -> Iterable[int]:
    if isinstance(value, dict):
        card_id = value.get("id")
        if isinstance(card_id, int):
            yield card_id
        for child in value.values():
            yield from _walk_card_ids(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_card_ids(child)


def _resolve_globs(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(".").glob(pattern))
    return sorted(path for path in paths if path.is_file())


def _validate_decks(deck_paths: list[Path], known_ids: set[int]) -> int:
    missing = 0
    for path in deck_paths:
        ids = _deck_ids(path)
        unknown = sorted({card_id for card_id in ids if card_id not in known_ids})
        if unknown:
            missing += len(unknown)
            print(f"deck FAIL {path}: unknown ids {unknown}")
        else:
            print(f"deck ok   {path}: {len(ids)} cards, {len(set(ids))} unique")
    return missing


def _validate_steps(step_paths: list[Path], known_ids: set[int]) -> int:
    missing = 0
    observed = 0
    for path in step_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        ids = set(_walk_card_ids(data))
        observed += len(ids)
        unknown = sorted(card_id for card_id in ids if card_id not in known_ids)
        if unknown:
            missing += len(unknown)
            print(f"steps FAIL {path}: unknown ids {unknown[:20]}")
        else:
            print(f"steps ok   {path}: {len(ids)} observed card ids")
    print(f"runtime observed id references: {observed}")
    return missing


def _validate_trainer_kinds(cards: dict[int, Any]) -> int:
    expected = {
        "Item": "item",
        "Supporter": "supporter",
        "Stadium": "stadium",
        "Pokémon Tool": "tool",
        "Pokemon Tool": "tool",
    }
    label_counts = Counter(card.stage_label for card in cards.values())
    failures = 0

    for label, expected_kind in expected.items():
        matches = [card for card in cards.values() if card.stage_label == label]
        bad = [card for card in matches if card.trainer_kind.value != expected_kind]
        if bad:
            failures += len(bad)
            ids = ", ".join(str(card.card_id) for card in bad[:10])
            print(f"trainer kind FAIL {label}: expected {expected_kind}, bad ids {ids}")
        elif matches:
            print(f"trainer kind ok   {label}: {len(matches)} cards")

    tool_cards = [card for card in cards.values() if card.stage_label in {"Pokémon Tool", "Pokemon Tool"}]
    tool_as_item = [card for card in tool_cards if card.is_item or not card.is_tool]
    if tool_as_item:
        failures += len(tool_as_item)
        ids = ", ".join(str(card.card_id) for card in tool_as_item[:10])
        print(f"trainer kind FAIL Pokemon Tool cards must be tool, not item: {ids}")

    trainer_labels = {
        label
        for label, count in label_counts.items()
        if count and any(card.stage_label == label and card.is_trainer for card in cards.values())
    }
    unknown_trainer_labels = sorted(trainer_labels - set(expected))
    if unknown_trainer_labels:
        failures += len(unknown_trainer_labels)
        print(f"trainer kind FAIL unknown trainer labels: {unknown_trainer_labels}")

    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate domain models against CSV, decks, and saved CABT steps.")
    parser.add_argument("--cards", type=Path, default=Path("data/EN_Card_Data.csv"))
    parser.add_argument(
        "--deck-glob",
        action="append",
        default=None,
        help="Glob of deck CSV files to validate. Can be provided multiple times.",
    )
    parser.add_argument(
        "--steps-glob",
        action="append",
        default=None,
        help="Optional glob of saved CABT step files to validate. Can be provided multiple times.",
    )
    parser.add_argument("--skip-steps", action="store_true")
    args = parser.parse_args()
    deck_globs = args.deck_glob or ["configs/decks/*.csv"]
    step_globs = args.steps_glob or []

    cards, catalog_audit = load_card_db_with_audit(args.cards)
    known_ids = set(cards)
    effects = build_semantic_effect_catalog(cards)
    definition_index = build_card_definition_index(cards)
    graph = definition_index.evolution_graph
    definition_links = build_definition_link_index(definition_index)
    query_tokens = collect_query_tokens(effects)
    effect_rows = _non_empty_effect_rows(args.cards)

    print(
        "card db ok: "
        f"{len(cards)} definitions, "
        f"{catalog_audit.attacks} attacks, "
        f"{catalog_audit.skills} skills"
    )
    print(
        "CABT identity: "
        f"{catalog_audit.cabt_identity_fingerprint}, "
        f"source catalog {catalog_audit.source_catalog_fingerprint}"
    )
    print(f"effects: {len(effects)} definitions from {effect_rows} non-empty CSV effect rows")
    print(
        "effects with unresolved semantic fragments: "
        f"{sum(1 for effect in effects if opaque_fragment_count(effect) > 0)}"
    )
    print(f"evolution parent names: {len(graph.children_by_parent_name)}")
    print(
        "definition links: "
        f"{sum(len(items) for items in definition_links.components_by_card.values())} "
        f"components, {definition_links.effect_count} effects, "
        f"topology {definition_links.link_fingerprint}, "
        f"content {definition_links.definition_fingerprint}"
    )
    print(
        f"query vocabulary: {len(query_tokens)} emitted tokens, "
        f"{len(QUERY_VOCABULARY)} registered resolvers"
    )

    failures = 0
    if len(effects) != effect_rows:
        print("effects FAIL: effect definition count does not match CSV effect row count")
        failures += 1
    missing_query_tokens = sorted(query_tokens - QUERY_VOCABULARY.keys())
    if missing_query_tokens:
        print(
            "query vocabulary FAIL: unregistered tokens "
            f"{missing_query_tokens}"
        )
        failures += len(missing_query_tokens)
    failures += _validate_trainer_kinds(cards)

    deck_paths = _resolve_globs(deck_globs)
    if deck_paths:
        failures += _validate_decks(deck_paths, known_ids)
    else:
        print("deck WARN: no deck files matched")

    if not args.skip_steps and step_globs:
        step_paths = _resolve_globs(step_globs)
        if step_paths:
            failures += _validate_steps(step_paths, known_ids)
        else:
            print("steps WARN: no saved step files matched")
    elif not args.skip_steps:
        print("steps skipped: pass --steps-glob to validate saved CABT observations")

    if failures:
        raise SystemExit(1)
    print("domain validation ok")


if __name__ == "__main__":
    main()
