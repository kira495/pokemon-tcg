"""Card database parsing and generic card heuristics."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

from .models import AttackInfo, CardInfo


def _clean(value: str | None) -> str:
    value = (value or "").strip()
    return "" if value == "n/a" else value


def _parse_int(value: str | None) -> int | None:
    value = _clean(value)
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def load_card_db(csv_path: str | Path) -> dict[int, CardInfo]:
    """Load Kaggle's row-per-attack CSV into one CardInfo per card id."""
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            grouped[int(row["Card ID"])].append(row)

    cards: dict[int, CardInfo] = {}
    for card_id, rows in grouped.items():
        first = rows[0]
        attacks = []
        for row in rows:
            name = _clean(row.get("Move Name"))
            cost = _clean(row.get("Cost"))
            damage = _clean(row.get("Damage"))
            effect = _clean(row.get("Effect Explanation"))
            if name or damage or effect:
                attacks.append(AttackInfo(name=name, cost=cost, damage=damage, effect=effect))

        cards[card_id] = CardInfo(
            card_id=card_id,
            name=_clean(first.get("Card Name")),
            stage=_clean(first.get("Stage (Pokémon)/Type (Energy and Trainer)")),
            rule=_clean(first.get("Rule")),
            category=_clean(first.get("Category")),
            previous_stage=_clean(first.get("Previous stage")),
            hp=_parse_int(first.get("HP")),
            card_type=_clean(first.get("Type")),
            weakness=_clean(first.get("Weakness")),
            retreat=_parse_int(first.get("Retreat")),
            attacks=tuple(attacks),
        )
    return cards


def parse_damage(damage: str) -> int:
    """Return a conservative numeric damage estimate from values like 120, 30x, 90+."""
    if not damage or damage == "n/a":
        return 0
    match = re.search(r"\d+", damage)
    return int(match.group()) if match else 0


def best_damage(card: CardInfo | None) -> int:
    if not card:
        return 0
    return max((parse_damage(attack.damage) for attack in card.attacks), default=0)


def attack_cost_count(cost: str) -> int:
    """Count energy symbols in CABT costs like {R}{R}● or ●●."""
    if not cost or cost == "n/a":
        return 0
    typed = re.findall(r"\{[^}]+\}", cost)
    colorless = cost.count("●")
    return len(typed) + colorless


def cheapest_attack_cost(card: CardInfo | None) -> int | None:
    if not card or not card.attacks:
        return None
    costs = [attack_cost_count(attack.cost) for attack in card.attacks if attack.cost]
    return min(costs) if costs else None


def has_ability(card: CardInfo | None) -> bool:
    return bool(card and any(attack.name.startswith("[Ability]") for attack in card.attacks))


def effect_contains(card: CardInfo | None, *needles: str) -> bool:
    if not card:
        return False
    text = card.all_effect_text
    return any(needle.lower() in text for needle in needles)


def evolution_children(cards: dict[int, CardInfo]) -> dict[str, list[CardInfo]]:
    by_previous: dict[str, list[CardInfo]] = defaultdict(list)
    for card in cards.values():
        if card.previous_stage:
            by_previous[card.previous_stage].append(card)
    return dict(by_previous)
