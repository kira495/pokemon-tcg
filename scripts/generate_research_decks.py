from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pokemon_tcg_ai.card_db import best_damage, load_card_db
from pokemon_tcg_ai.decks import BASIC_ENERGY_IDS, load_deck, validate_deck, write_deck
from pokemon_tcg_ai.models import CardDefinition


SCHEMA_VERSION = "research.deck.v1"
CARD_DB = ROOT / "data" / "EN_Card_Data.csv"
OUT_ROOT = ROOT / "research" / "configs" / "decks"
GENERATED_ROOT = OUT_ROOT / "generated"
INDEX_PATH = OUT_ROOT / "index.yaml"
REPORT_PATH = OUT_ROOT / "coverage_report.md"

TYPE_ORDER = ("{G}", "{R}", "{W}", "{L}", "{P}", "{F}", "{D}", "{M}", "{C}", "竜")
TYPE_SLUG = {
    "{G}": "grass",
    "{R}": "fire",
    "{W}": "water",
    "{L}": "lightning",
    "{P}": "psychic",
    "{F}": "fighting",
    "{D}": "darkness",
    "{M}": "metal",
    "{C}": "colorless",
    "竜": "dragon",
}
SYMBOL_TO_CARD_TYPE = {
    "G": "{G}",
    "R": "{R}",
    "W": "{W}",
    "L": "{L}",
    "P": "{P}",
    "F": "{F}",
    "D": "{D}",
    "M": "{M}",
}
BASIC_ENERGY_BY_TYPE = {
    "{G}": 1,
    "{R}": 2,
    "{W}": 3,
    "{L}": 4,
    "{P}": 5,
    "{F}": 6,
    "{D}": 7,
    "{M}": 8,
}
COLORLESS_SPECIAL_ENERGY = (9, 11, 13)
ANY_SPECIAL_ENERGY = (10, 12, 16)


@dataclass(frozen=True)
class DeckRecord:
    deck_id: str
    bucket: str
    path: Path
    metadata_path: Path
    metadata: dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or validate static research deck corpora.")
    parser.add_argument("--check", action="store_true", help="Validate existing generated decks without writing.")
    parser.add_argument("--quality-count", type=int, default=30)
    args = parser.parse_args()

    cards = load_card_db(CARD_DB)
    if args.check:
        result = check_generated_corpus(cards)
    else:
        result = generate_corpus(cards, quality_count=args.quality_count)
    print_summary(result)
    if result["invalid_decks"] or result["uncovered_cards"]:
        raise SystemExit(1)


def generate_corpus(cards: dict[int, CardDefinition], *, quality_count: int) -> dict:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (GENERATED_ROOT / "quality").mkdir(parents=True, exist_ok=True)
    (GENERATED_ROOT / "coverage").mkdir(parents=True, exist_ok=True)

    records: list[DeckRecord] = []
    quality_records = generate_quality_decks(cards, quality_count=quality_count)
    records.extend(write_records(cards, quality_records))

    covered = covered_card_ids(records)
    coverage_records = generate_coverage_decks(cards, covered)
    records.extend(write_records(cards, coverage_records))

    index = build_index(cards, records)
    INDEX_PATH.write_text(yaml.safe_dump(index, sort_keys=False, allow_unicode=False), encoding="utf-8")
    REPORT_PATH.write_text(build_coverage_report(cards, records), encoding="utf-8")
    return summarize_records(cards, records)


def check_generated_corpus(cards: dict[int, CardDefinition]) -> dict:
    if not INDEX_PATH.exists():
        raise SystemExit(f"missing deck index: {INDEX_PATH}")
    data = yaml.safe_load(INDEX_PATH.read_text(encoding="utf-8")) or {}
    records: list[DeckRecord] = []
    for item in data.get("decks") or []:
        path = ROOT / item["path"]
        metadata_path = ROOT / item["metadata_path"]
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        deck = load_deck(path)
        metadata = dict(metadata)
        metadata["validation_errors"] = validation_errors(deck, cards)
        records.append(
            DeckRecord(
                deck_id=item["deck_id"],
                bucket=item["bucket"],
                path=path,
                metadata_path=metadata_path,
                metadata=metadata,
            )
        )
    return summarize_records(cards, records)


def generate_quality_decks(cards: dict[int, CardDefinition], *, quality_count: int) -> list[dict]:
    specs: list[tuple[str, CardDefinition, str]] = []
    by_type = pokemon_by_type(cards)
    for card_type in TYPE_ORDER:
        pool = by_type.get(card_type, [])
        if not pool:
            continue
        role_filters = (
            ("basic_ex", lambda card: card.is_basic_pokemon and card.is_ex),
            ("stage1_attacker", lambda card: card.is_stage1),
            ("stage2_candy", lambda card: card.is_stage2),
        )
        for role, predicate in role_filters:
            candidates = [card for card in pool if predicate(card)]
            if not candidates and role == "basic_ex":
                candidates = [card for card in pool if card.is_basic_pokemon]
            if not candidates:
                candidates = pool
            main = sorted(candidates, key=quality_score, reverse=True)[0]
            specs.append((card_type, main, role))

    deck_specs: list[dict] = []
    for ordinal, (card_type, main, role) in enumerate(specs[:quality_count], start=1):
        type_slug = TYPE_SLUG.get(card_type, slugify(card_type))
        deck_id = f"quality_{ordinal:02d}_{type_slug}_{slugify(main.name)}_{role}"
        deck, notes = build_coherent_deck(
            cards,
            deck_id=deck_id,
            bucket="quality",
            primary_type=card_type,
            main_card=main,
            role=role,
            coverage_cards=[],
        )
        deck_specs.append(
            {
                "deck_id": deck_id,
                "bucket": "quality",
                "primary_type": card_type,
                "secondary_types": secondary_types_for_deck(deck, cards, card_type),
                "strategy_tags": strategy_tags(main, role),
                "deck": deck,
                "coherence_notes": notes,
            }
        )
    if len(deck_specs) != quality_count:
        raise SystemExit(f"generated {len(deck_specs)} quality decks, expected {quality_count}")
    return deck_specs


def generate_coverage_decks(cards: dict[int, CardDefinition], covered: set[int]) -> list[dict]:
    deck_specs: list[dict] = []
    uncovered_pokemon = {card_id for card_id, card in cards.items() if card.is_pokemon and card_id not in covered}
    uncovered_trainers = {card_id for card_id, card in cards.items() if card.is_trainer and card_id not in covered}
    uncovered_energy = {card_id for card_id, card in cards.items() if card.is_energy and card_id not in covered}
    by_type = pokemon_by_type(cards)
    ordinal = 1

    while uncovered_pokemon:
        primary_type = max(TYPE_ORDER, key=lambda card_type: sum(1 for card in by_type.get(card_type, []) if card.card_id in uncovered_pokemon))
        if not any(card.card_id in uncovered_pokemon for card in by_type.get(primary_type, [])):
            primary_type = sorted(cards[card_id].card_type for card_id in uncovered_pokemon)[0]
        selected = select_coverage_pokemon(cards, primary_type, uncovered_pokemon, limit=16)
        if not selected:
            selected = [cards[min(uncovered_pokemon)]]
        main = sorted(selected, key=quality_score, reverse=True)[0]
        trainer_slots = select_coverage_trainers(cards, uncovered_trainers, target=18)
        energy_slots = select_coverage_energy(cards, uncovered_energy, primary_type, target=2)
        type_slug = TYPE_SLUG.get(primary_type, slugify(primary_type))
        deck_id = f"coverage_{ordinal:03d}_{type_slug}_{slugify(main.name)}"
        deck, notes = build_coherent_deck(
            cards,
            deck_id=deck_id,
            bucket="coverage",
            primary_type=primary_type,
            main_card=main,
            role="coverage_shell",
            coverage_cards=[card.card_id for card in selected] + trainer_slots + energy_slots,
        )
        deck_specs.append(
            {
                "deck_id": deck_id,
                "bucket": "coverage",
                "primary_type": primary_type,
                "secondary_types": secondary_types_for_deck(deck, cards, primary_type),
                "strategy_tags": ["coverage", "coherent_shell", *strategy_tags(main, "coverage_shell")],
                "deck": deck,
                "coherence_notes": notes,
            }
        )
        covered_now = set(deck)
        uncovered_pokemon -= covered_now
        uncovered_trainers -= covered_now
        uncovered_energy -= covered_now
        ordinal += 1

    while uncovered_trainers or uncovered_energy:
        primary_type = TYPE_ORDER[(ordinal - 1) % len(TYPE_ORDER)]
        main = top_basic_for_type(cards, primary_type)
        trainer_slots = select_coverage_trainers(cards, uncovered_trainers, target=24)
        energy_slots = select_coverage_energy(cards, uncovered_energy, primary_type, target=4)
        deck_id = f"coverage_{ordinal:03d}_{TYPE_SLUG.get(primary_type, slugify(primary_type))}_trainer_energy"
        deck, notes = build_coherent_deck(
            cards,
            deck_id=deck_id,
            bucket="coverage",
            primary_type=primary_type,
            main_card=main,
            role="coverage_shell",
            coverage_cards=trainer_slots + energy_slots,
        )
        deck_specs.append(
            {
                "deck_id": deck_id,
                "bucket": "coverage",
                "primary_type": primary_type,
                "secondary_types": secondary_types_for_deck(deck, cards, primary_type),
                "strategy_tags": ["coverage", "trainer_energy_coverage", *strategy_tags(main, "coverage_shell")],
                "deck": deck,
                "coherence_notes": notes,
            }
        )
        covered_now = set(deck)
        uncovered_trainers -= covered_now
        uncovered_energy -= covered_now
        ordinal += 1

    return deck_specs


def build_coherent_deck(
    cards: dict[int, CardDefinition],
    *,
    deck_id: str,
    bucket: str,
    primary_type: str,
    main_card: CardDefinition,
    role: str,
    coverage_cards: list[int],
) -> tuple[list[int], list[str]]:
    deck: list[int] = []
    notes: list[str] = []

    add_main_line(deck, cards, main_card, role)
    for card_id in coverage_cards:
        if len(pokemon_ids(deck, cards)) >= 20 and cards[card_id].is_pokemon:
            continue
        if cards[card_id].is_pokemon:
            add_pokemon_with_parents(deck, cards, cards[card_id], copies=1)

    fill_support_pokemon(deck, cards, primary_type, target=16)
    trim_pokemon(deck, cards, target=20)

    target_trainers = 33 if bucket == "quality" else 32
    for card_id in coverage_cards:
        if cards[card_id].is_trainer and trainer_count(deck, cards) < target_trainers:
            add_limited(deck, cards, card_id, 1)
    add_trainer_engine(deck, cards, target=target_trainers, stage2=any(cards[card_id].is_stage2 for card_id in deck if cards[card_id].is_pokemon))

    target_energy = 11 if bucket == "quality" else 10
    for card_id in coverage_cards:
        if cards[card_id].is_energy and energy_count(deck, cards) < target_energy:
            add_limited(deck, cards, card_id, 1)
    add_energy_package(deck, cards, primary_type, target=target_energy)

    while len(deck) < 60:
        added = add_extra_trainer(deck, cards)
        if not added:
            add_energy_package(deck, cards, primary_type, target=energy_count(deck, cards) + 1)
    if len(deck) > 60:
        deck = trim_to_sixty(deck, cards)

    if bucket == "coverage":
        notes.append("Coverage deck uses a coherent attacker shell plus rotating one-of coverage cards.")
    if any(card_id in coverage_cards for card_id in deck):
        notes.append("Some cards are included primarily to ensure local DB coverage.")
    return deck, notes


def add_main_line(deck: list[int], cards: dict[int, CardDefinition], main_card: CardDefinition, role: str) -> None:
    if main_card.is_stage2:
        line = evolution_line(cards, main_card)
        if len(line) >= 3:
            add_limited(deck, cards, line[0].card_id, 4)
            add_limited(deck, cards, line[1].card_id, 2)
            add_limited(deck, cards, main_card.card_id, 3 if role != "coverage_shell" else 2)
        else:
            add_pokemon_with_parents(deck, cards, main_card, copies=2)
    elif main_card.is_stage1:
        line = evolution_line(cards, main_card)
        if len(line) >= 2:
            add_limited(deck, cards, line[0].card_id, 4)
            add_limited(deck, cards, main_card.card_id, 3 if role != "coverage_shell" else 2)
        else:
            add_limited(deck, cards, main_card.card_id, 2)
    else:
        add_limited(deck, cards, main_card.card_id, 3 if role != "coverage_shell" else 2)


def add_pokemon_with_parents(deck: list[int], cards: dict[int, CardDefinition], card: CardDefinition, *, copies: int) -> None:
    for line_card in evolution_line(cards, card):
        add_limited(deck, cards, line_card.card_id, copies if line_card.card_id == card.card_id else 1)


def fill_support_pokemon(deck: list[int], cards: dict[int, CardDefinition], primary_type: str, *, target: int) -> None:
    if not any(cards[card_id].is_basic_pokemon for card_id in deck if cards[card_id].is_pokemon):
        add_limited(deck, cards, top_basic_for_type(cards, primary_type).card_id, 1)
    pool = sorted(pokemon_by_type(cards).get(primary_type, []), key=quality_score, reverse=True)
    fallback = sorted((card for card in cards.values() if card.is_pokemon), key=quality_score, reverse=True)
    for card in [*pool, *fallback]:
        if len(pokemon_ids(deck, cards)) >= target:
            break
        if card.is_stage2:
            continue
        add_pokemon_with_parents(deck, cards, card, copies=1)


def trim_pokemon(deck: list[int], cards: dict[int, CardDefinition], *, target: int) -> None:
    while len(pokemon_ids(deck, cards)) > target:
        for index in range(len(deck) - 1, -1, -1):
            card = cards[deck[index]]
            if card.is_pokemon and not card.is_basic_pokemon:
                del deck[index]
                break
        else:
            del deck[next(index for index, card_id in enumerate(deck) if cards[card_id].is_pokemon)]


def add_trainer_engine(deck: list[int], cards: dict[int, CardDefinition], *, target: int, stage2: bool) -> None:
    if stage2:
        add_by_name(deck, cards, "Rare Candy", 4)
    engine = [
        ("Ultra Ball", 4),
        ("Buddy-Buddy Poffin", 4),
        ("Boss's Orders", 2),
        ("Boss's Orders", 2),
        ("Lillie's Determination", 4),
        ("Brock's Scouting", 2),
        ("Night Stretcher", 2),
        ("Switch", 2),
        ("Energy Search", 1),
        ("Energy Retrieval", 1),
        ("Energy Recycler", 1),
        ("Poké Pad", 1),
    ]
    for name, copies in engine:
        if trainer_count(deck, cards) >= target:
            break
        add_by_name(deck, cards, name, min(copies, target - trainer_count(deck, cards)))
    while trainer_count(deck, cards) < target:
        if not add_extra_trainer(deck, cards):
            break


def add_extra_trainer(deck: list[int], cards: dict[int, CardDefinition]) -> bool:
    pool = sorted((card for card in cards.values() if card.is_trainer), key=trainer_score, reverse=True)
    for card in pool:
        if add_limited(deck, cards, card.card_id, 1):
            return True
    return False


def add_energy_package(deck: list[int], cards: dict[int, CardDefinition], primary_type: str, *, target: int) -> None:
    selected_pokemon = [cards[card_id] for card_id in deck if cards[card_id].is_pokemon]
    needed_types = typed_energy_types(selected_pokemon)
    if primary_type in BASIC_ENERGY_BY_TYPE:
        needed_types.insert(0, primary_type)
    if primary_type == "{C}" and not needed_types:
        for special_id in COLORLESS_SPECIAL_ENERGY:
            while energy_count(deck, cards) < target and deck.count(special_id) < 4:
                add_limited(deck, cards, special_id, 1)
    if not needed_types:
        needed_types = ["{R}"]
    index = 0
    while energy_count(deck, cards) < target:
        card_type = needed_types[index % len(needed_types)]
        energy_id = BASIC_ENERGY_BY_TYPE.get(card_type)
        if energy_id is None:
            energy_id = ANY_SPECIAL_ENERGY[index % len(ANY_SPECIAL_ENERGY)]
        add_limited(deck, cards, energy_id, 1)
        index += 1


def trim_to_sixty(deck: list[int], cards: dict[int, CardDefinition]) -> list[int]:
    deck = list(deck)
    removable_kinds = ("trainer", "energy", "pokemon")
    for kind in removable_kinds:
        while len(deck) > 60:
            removed = False
            counts = Counter(deck)
            for index in range(len(deck) - 1, -1, -1):
                card = cards[deck[index]]
                if card.kind.value != kind:
                    continue
                if card.is_basic_pokemon and sum(1 for card_id in deck if cards[card_id].is_basic_pokemon) <= 1:
                    continue
                if counts[deck[index]] <= 1 and kind == "pokemon":
                    continue
                del deck[index]
                removed = True
                break
            if not removed:
                break
    return deck[:60]


def select_coverage_pokemon(
    cards: dict[int, CardDefinition],
    primary_type: str,
    uncovered: set[int],
    *,
    limit: int,
) -> list[CardDefinition]:
    pool = [card for card in pokemon_by_type(cards).get(primary_type, []) if card.card_id in uncovered]
    pool = sorted(pool, key=lambda card: (card.stage_level or 0, -quality_score(card), card.card_id))
    selected: list[CardDefinition] = []
    selected_ids: set[int] = set()
    for card in pool:
        line = evolution_line(cards, card)
        if len(selected_ids | {line_card.card_id for line_card in line}) > limit:
            continue
        for line_card in line:
            if line_card.card_id not in selected_ids:
                selected.append(line_card)
                selected_ids.add(line_card.card_id)
        if len(selected_ids) >= limit:
            break
    if len(selected_ids) < 10:
        for card in pool:
            if card.card_id not in selected_ids and len(selected_ids) < limit:
                selected.append(card)
                selected_ids.add(card.card_id)
    return selected


def select_coverage_trainers(cards: dict[int, CardDefinition], uncovered: set[int], *, target: int) -> list[int]:
    trainers = sorted((cards[card_id] for card_id in uncovered if cards[card_id].is_trainer), key=lambda card: (trainer_score(card), -card.card_id), reverse=True)
    return [card.card_id for card in trainers[:target]]


def select_coverage_energy(cards: dict[int, CardDefinition], uncovered: set[int], primary_type: str, *, target: int) -> list[int]:
    compatible: list[int] = []
    for card_id in sorted(uncovered):
        card = cards[card_id]
        if not card.is_energy:
            continue
        if card.is_basic_energy and card.card_type != primary_type and primary_type != "{C}":
            continue
        compatible.append(card_id)
    if len(compatible) < target:
        compatible.extend(card_id for card_id in sorted(uncovered) if cards[card_id].is_energy and card_id not in compatible)
    return compatible[:target]


def write_records(cards: dict[int, CardDefinition], deck_specs: list[dict]) -> list[DeckRecord]:
    records: list[DeckRecord] = []
    for spec in deck_specs:
        bucket = spec["bucket"]
        deck_id = spec["deck_id"]
        deck = spec["deck"]
        path = GENERATED_ROOT / bucket / f"{deck_id}.csv"
        metadata_path = GENERATED_ROOT / bucket / f"{deck_id}.json"
        metadata = build_metadata(cards, spec)
        write_deck(path, deck)
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        records.append(DeckRecord(deck_id, bucket, path, metadata_path, metadata))
    return records


def build_metadata(cards: dict[int, CardDefinition], spec: dict) -> dict:
    deck = spec["deck"]
    return {
        "schema_version": SCHEMA_VERSION,
        "deck_id": spec["deck_id"],
        "bucket": spec["bucket"],
        "primary_type": spec["primary_type"],
        "secondary_types": spec["secondary_types"],
        "strategy_tags": spec["strategy_tags"],
        "card_counts": card_counts(deck, cards),
        "pokemon_mix": pokemon_mix(deck, cards),
        "trainer_mix": trainer_mix(deck, cards),
        "energy_mix": energy_mix(deck, cards),
        "covered_card_ids": sorted(set(deck)),
        "validation_errors": validation_errors(deck, cards),
        "coherence_notes": spec["coherence_notes"],
    }


def build_index(cards: dict[int, CardDefinition], records: list[DeckRecord]) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_from": str(CARD_DB.relative_to(ROOT)),
        "quality_decks": sum(1 for record in records if record.bucket == "quality"),
        "coverage_decks": sum(1 for record in records if record.bucket == "coverage"),
        "total_cards_in_db": len(cards),
        "covered_cards": len(covered_card_ids(records)),
        "uncovered_cards": sorted(set(cards) - covered_card_ids(records)),
        "decks": [
            {
                "deck_id": record.deck_id,
                "bucket": record.bucket,
                "path": str(record.path.relative_to(ROOT)),
                "metadata_path": str(record.metadata_path.relative_to(ROOT)),
                "primary_type": record.metadata["primary_type"],
                "secondary_types": record.metadata["secondary_types"],
                "strategy_tags": record.metadata["strategy_tags"],
                "validation_status": "valid" if not record.metadata["validation_errors"] else "invalid",
            }
            for record in records
        ],
    }


def build_coverage_report(cards: dict[int, CardDefinition], records: list[DeckRecord]) -> str:
    covered = covered_card_ids(records)
    quality_covered = covered_card_ids([record for record in records if record.bucket == "quality"])
    coverage_only = sorted(covered - quality_covered)
    invalid = [record for record in records if record.metadata["validation_errors"]]
    lines = [
        "# Research Deck Coverage Report",
        "",
        f"- schema_version: {SCHEMA_VERSION}",
        f"- total_cards_in_db: {len(cards)}",
        f"- covered_cards: {len(covered)}",
        f"- uncovered_cards: {len(set(cards) - covered)}",
        f"- quality_decks: {sum(1 for record in records if record.bucket == 'quality')}",
        f"- coverage_decks: {sum(1 for record in records if record.bucket == 'coverage')}",
        f"- invalid_decks: {len(invalid)}",
        "",
        "## Pokemon Type Coverage",
        "",
    ]
    for card_type in TYPE_ORDER:
        total = sum(1 for card in cards.values() if card.is_pokemon and card.card_type == card_type)
        seen = sum(1 for card in cards.values() if card.is_pokemon and card.card_type == card_type and card.card_id in covered)
        lines.append(f"- {TYPE_SLUG.get(card_type, card_type)}: {seen}/{total}")
    lines.extend(["", "## Trainer Subtype Coverage", ""])
    for label in ("Item", "Supporter", "Pokémon Tool", "Stadium"):
        total = sum(1 for card in cards.values() if card.stage_label == label)
        seen = sum(1 for card in cards.values() if card.stage_label == label and card.card_id in covered)
        lines.append(f"- {label}: {seen}/{total}")
    lines.extend(["", "## Energy Coverage", ""])
    for label in ("Basic Energy", "Special Energy"):
        total = sum(1 for card in cards.values() if card.stage_label == label)
        seen = sum(1 for card in cards.values() if card.stage_label == label and card.card_id in covered)
        lines.append(f"- {label}: {seen}/{total}")
    lines.extend(
        [
            "",
            "## Coverage-Only Cards",
            "",
            f"- cards covered only by coverage decks: {len(coverage_only)}",
            "",
            "## Coherence Warnings",
            "",
        ]
    )
    warnings = []
    for record in records:
        for note in record.metadata.get("coherence_notes") or []:
            lowered = note.lower()
            if "warning" in lowered or "low-coherence" in lowered:
                warnings.append(f"- {record.deck_id}: {note}")
    lines.extend(warnings or ["- none"])
    lines.append("")
    return "\n".join(lines)


def summarize_records(cards: dict[int, CardDefinition], records: list[DeckRecord]) -> dict:
    covered = covered_card_ids(records)
    invalid = [record for record in records if record.metadata["validation_errors"]]
    return {
        "quality_decks": sum(1 for record in records if record.bucket == "quality"),
        "coverage_decks": sum(1 for record in records if record.bucket == "coverage"),
        "total_cards_in_db": len(cards),
        "covered_cards": len(covered),
        "uncovered_cards": len(set(cards) - covered),
        "invalid_decks": len(invalid),
        "invalid_deck_ids": [record.deck_id for record in invalid],
    }


def print_summary(result: dict) -> None:
    for key in ("quality_decks", "coverage_decks", "total_cards_in_db", "covered_cards", "uncovered_cards", "invalid_decks"):
        print(f"{key}: {result[key]}")
    if result.get("invalid_deck_ids"):
        print("invalid_deck_ids:")
        for deck_id in result["invalid_deck_ids"]:
            print(f"- {deck_id}")


def validation_errors(deck: list[int], cards: dict[int, CardDefinition]) -> list[str]:
    errors = validate_deck(deck, cards)
    if not any(cards[card_id].is_basic_pokemon for card_id in deck if card_id in cards):
        errors.append("deck has no Basic Pokemon")
    counts = card_counts(deck, cards)
    if not 14 <= counts["pokemon"] <= 20:
        errors.append(f"deck has {counts['pokemon']} Pokemon, expected 14-20")
    if not 30 <= counts["trainer"] <= 38:
        errors.append(f"deck has {counts['trainer']} Trainers, expected 30-38")
    if not 7 <= counts["energy"] <= 13:
        errors.append(f"deck has {counts['energy']} Energy, expected 7-13")
    names_in_deck = {cards[card_id].name for card_id in deck if card_id in cards}
    names_in_db = {card.name for card in cards.values() if card.is_pokemon}
    for card_id in sorted(set(deck)):
        card = cards.get(card_id)
        if not card or not card.is_pokemon or not card.previous_stage:
            continue
        if card.previous_stage in names_in_db and card.previous_stage not in names_in_deck:
            errors.append(f"{card.name} ({card_id}) is missing previous stage {card.previous_stage}")
    needed = typed_energy_types([cards[card_id] for card_id in deck if card_id in cards and cards[card_id].is_pokemon])
    present = {cards[card_id].card_type for card_id in deck if card_id in cards and cards[card_id].is_basic_energy}
    if needed and not any(card_type in present for card_type in needed):
        has_any = any(card_id in deck for card_id in ANY_SPECIAL_ENERGY)
        if not has_any:
            errors.append(f"deck lacks matching basic energy for typed costs: {sorted(set(needed))}")
    return errors


def card_counts(deck: list[int], cards: dict[int, CardDefinition]) -> dict[str, int]:
    counts = Counter(cards[card_id].kind.value for card_id in deck if card_id in cards)
    return {
        "total": len(deck),
        "pokemon": counts.get("pokemon", 0),
        "trainer": counts.get("trainer", 0),
        "energy": counts.get("energy", 0),
        "unknown": counts.get("unknown", 0),
        "unique": len(set(deck)),
    }


def pokemon_mix(deck: list[int], cards: dict[int, CardDefinition]) -> dict[str, int]:
    mix = Counter(cards[card_id].pokemon_stage.value for card_id in deck if card_id in cards and cards[card_id].is_pokemon)
    mix["ex"] = sum(1 for card_id in deck if card_id in cards and cards[card_id].is_pokemon and cards[card_id].is_ex)
    return dict(sorted(mix.items()))


def trainer_mix(deck: list[int], cards: dict[int, CardDefinition]) -> dict[str, int]:
    return dict(sorted(Counter(cards[card_id].trainer_kind.value for card_id in deck if card_id in cards and cards[card_id].is_trainer).items()))


def energy_mix(deck: list[int], cards: dict[int, CardDefinition]) -> dict[str, int]:
    return dict(sorted(Counter(cards[card_id].card_type for card_id in deck if card_id in cards and cards[card_id].is_energy).items()))


def covered_card_ids(records: Iterable[DeckRecord]) -> set[int]:
    covered: set[int] = set()
    for record in records:
        covered.update(int(card_id) for card_id in record.metadata["covered_card_ids"])
    return covered


def pokemon_by_type(cards: dict[int, CardDefinition]) -> dict[str, list[CardDefinition]]:
    by_type: dict[str, list[CardDefinition]] = defaultdict(list)
    for card in cards.values():
        if card.is_pokemon:
            by_type[card.card_type].append(card)
    for card_type in by_type:
        by_type[card_type].sort(key=lambda card: (card.stage_level or 0, -quality_score(card), card.card_id))
    return by_type


def quality_score(card: CardDefinition) -> int:
    return (
        best_damage(card) * 4
        + (card.hp or 0)
        + (90 if card.is_ex else 0)
        + (35 if card.has_ability else 0)
        + (20 if card.is_basic_pokemon else 0)
    )


def trainer_score(card: CardDefinition) -> int:
    text = card.all_effect_text
    score = 0
    for needle, value in (
        ("search", 40),
        ("draw", 35),
        ("switch", 28),
        ("shuffle", 18),
        ("energy", 18),
        ("discard", 14),
        ("heal", 10),
        ("damage", 10),
    ):
        if needle in text:
            score += value
    if card.is_item:
        score += 10
    if card.is_supporter:
        score += 8
    return score


def evolution_line(cards: dict[int, CardDefinition], card: CardDefinition) -> list[CardDefinition]:
    if not card.is_pokemon:
        return []
    line = [card]
    current = card
    while current.previous_stage:
        parents = [candidate for candidate in cards.values() if candidate.is_pokemon and candidate.name == current.previous_stage]
        if not parents:
            break
        parent = sorted(parents, key=quality_score, reverse=True)[0]
        line.insert(0, parent)
        current = parent
    return line


def top_basic_for_type(cards: dict[int, CardDefinition], card_type: str) -> CardDefinition:
    candidates = [card for card in cards.values() if card.is_basic_pokemon and card.card_type == card_type]
    if not candidates:
        candidates = [card for card in cards.values() if card.is_basic_pokemon]
    return sorted(candidates, key=quality_score, reverse=True)[0]


def typed_energy_types(pokemon: Iterable[CardDefinition]) -> list[str]:
    counts: Counter[str] = Counter()
    for card in pokemon:
        attacks = sorted(card.attacks, key=lambda attack: best_damage(card), reverse=True)
        for attack in attacks[:1]:
            for symbol in attack.cost_symbols:
                card_type = SYMBOL_TO_CARD_TYPE.get(symbol)
                if card_type:
                    counts[card_type] += 1
    return [card_type for card_type, _ in counts.most_common()]


def secondary_types_for_deck(deck: list[int], cards: dict[int, CardDefinition], primary_type: str) -> list[str]:
    return sorted(
        {
            cards[card_id].card_type
            for card_id in deck
            if card_id in cards and cards[card_id].is_pokemon and cards[card_id].card_type != primary_type
        }
    )


def strategy_tags(main_card: CardDefinition, role: str) -> list[str]:
    tags = [role]
    if main_card.is_ex:
        tags.append("ex_attacker")
    if main_card.is_stage2:
        tags.extend(["stage2", "rare_candy"])
    elif main_card.is_stage1:
        tags.append("stage1")
    elif main_card.is_basic_pokemon:
        tags.append("basic")
    if main_card.has_ability:
        tags.append("ability")
    return tags


def add_by_name(deck: list[int], cards: dict[int, CardDefinition], name: str, copies: int) -> bool:
    normalized = ascii_apostrophe(name).lower()
    candidates = [card for card in cards.values() if ascii_apostrophe(card.name).lower() == normalized]
    if not candidates:
        return False
    return add_limited(deck, cards, candidates[0].card_id, copies)


def add_limited(deck: list[int], cards: dict[int, CardDefinition], card_id: int, copies: int) -> bool:
    added = False
    for _ in range(copies):
        if card_id not in cards:
            continue
        if card_id not in BASIC_ENERGY_IDS and deck.count(card_id) >= 4:
            continue
        deck.append(card_id)
        added = True
    return added


def pokemon_ids(deck: list[int], cards: dict[int, CardDefinition]) -> list[int]:
    return [card_id for card_id in deck if card_id in cards and cards[card_id].is_pokemon]


def trainer_count(deck: list[int], cards: dict[int, CardDefinition]) -> int:
    return sum(1 for card_id in deck if card_id in cards and cards[card_id].is_trainer)


def energy_count(deck: list[int], cards: dict[int, CardDefinition]) -> int:
    return sum(1 for card_id in deck if card_id in cards and cards[card_id].is_energy)


def slugify(value: str) -> str:
    value = ascii_apostrophe(value).lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_") or "deck"


def ascii_apostrophe(value: str) -> str:
    return value.replace("’", "'").replace("`", "'")


if __name__ == "__main__":
    main()
