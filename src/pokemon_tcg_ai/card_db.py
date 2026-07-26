"""Card database parsing and generic card-definition helpers."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

from .effect_schema import RawEffectRecord, compile_effect
from .models import (
    AttackDefinition,
    CardDefinition,
    EnergyCardDefinition,
    EvolutionGraph,
    EvolutionLink,
    PokemonCardDefinition,
    TrainerCardDefinition,
)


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


def _cost_symbols(cost: str) -> tuple[str, ...]:
    """Normalize CABT costs like ``{R}{R}●`` into simple symbols."""
    if not cost:
        return ()
    typed = tuple(symbol.strip("{}") for symbol in re.findall(r"\{[^}]+\}", cost))
    colorless = tuple("C" for _ in range(cost.count("●")))
    return typed + colorless


def _base_kwargs(card_id: int, rows: list[dict[str, str]]) -> dict:
    first = rows[0]
    return {
        "card_id": card_id,
        "name": _clean(first.get("Card Name")),
        "expansion": _clean(first.get("Expansion")),
        "collection_no": _clean(first.get("Collection No.")),
        "stage_label": _clean(first.get("Stage (Pokémon)/Type (Energy and Trainer)")),
        "rule": _clean(first.get("Rule")),
        "category": _clean(first.get("Category")),
        "previous_stage": _clean(first.get("Previous stage")),
        "hp": _parse_int(first.get("HP")),
        "card_type": _clean(first.get("Type")),
        "weakness": _clean(first.get("Weakness")),
        "resistance": _clean(first.get("Resistance (Type)")),
        "retreat": _parse_int(first.get("Retreat")),
    }


def _semantic_effect_from_row(
    card_id: int,
    card_name: str,
    source_kind: str,
    component_name: str,
    component_index: int,
    row: dict[str, str],
):
    effect = _clean(row.get("Effect Explanation"))
    if not effect:
        return None
    record = RawEffectRecord(
        row_number=int(row.get("__row_number") or 0),
        card_id=card_id,
        card_name=card_name,
        source_kind=source_kind,
        component_name=component_name,
        component_index=component_index,
        raw_text=effect,
        raw_damage=_clean(row.get("Damage")),
        raw_cost=_clean(row.get("Cost")),
    )
    return compile_effect(record).effect


def _attack_from_row(
    card_id: int,
    card_name: str,
    row: dict[str, str],
    component_index: int,
) -> AttackDefinition | None:
    name = _clean(row.get("Move Name"))
    cost = _clean(row.get("Cost"))
    damage = _clean(row.get("Damage"))
    effect = _clean(row.get("Effect Explanation"))
    if not (name or damage or effect):
        return None

    semantic_effects = ()
    if effect:
        source_kind = "ability" if name.startswith("[Ability]") else "attack"
        component_name = (
            name.removeprefix("[Ability]").strip()
            if source_kind == "ability"
            else name
        )
        semantic_effect = _semantic_effect_from_row(
            card_id,
            card_name,
            source_kind,
            component_name,
            component_index,
            row,
        )
        semantic_effects = (semantic_effect,) if semantic_effect is not None else ()
    return AttackDefinition(
        name=name,
        cost=cost,
        damage=damage,
        effect=effect,
        cost_symbols=_cost_symbols(cost),
        semantic_effects=semantic_effects,
    )


def _definition_class(stage_label: str):
    if "Pokémon" in stage_label or "Pokemon" in stage_label:
        return PokemonCardDefinition
    if "Energy" in stage_label:
        return EnergyCardDefinition
    if stage_label in {"Item", "Supporter", "Stadium", "Pokémon Tool", "Pokemon Tool"}:
        return TrainerCardDefinition
    return CardDefinition


def load_card_db(csv_path: str | Path) -> dict[int, CardDefinition]:
    """Load Kaggle's row-per-move CSV into immutable card definitions."""
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as f:
        for row_number, row in enumerate(csv.DictReader(f), start=2):
            row["__row_number"] = str(row_number)
            grouped[int(row["Card ID"])].append(row)

    cards: dict[int, CardDefinition] = {}
    for card_id, rows in grouped.items():
        kwargs = _base_kwargs(card_id, rows)
        card_name = kwargs["name"]
        definition_cls = _definition_class(kwargs["stage_label"])

        attacks: list[AttackDefinition] = []
        semantic_effects = []
        component_counts: defaultdict[str, int] = defaultdict(int)
        for row in rows:
            if definition_cls is PokemonCardDefinition:
                move_name = _clean(row.get("Move Name"))
                if move_name == "[Tera]":
                    component_index = component_counts["tera_rule"]
                    component_counts["tera_rule"] += 1
                    semantic_effect = _semantic_effect_from_row(
                        card_id,
                        card_name,
                        "tera_rule",
                        "Tera",
                        component_index,
                        row,
                    )
                    if semantic_effect is not None:
                        semantic_effects.append(semantic_effect)
                else:
                    source_kind = (
                        "ability" if move_name.startswith("[Ability]") else "attack"
                    )
                    component_index = component_counts[source_kind]
                    if _clean(row.get("Effect Explanation")):
                        component_counts[source_kind] += 1
                    attack = _attack_from_row(
                        card_id,
                        card_name,
                        row,
                        component_index,
                    )
                    if attack is not None:
                        attacks.append(attack)
            else:
                source_kind = kwargs["stage_label"]
                component_index = component_counts[source_kind]
                if _clean(row.get("Effect Explanation")):
                    component_counts[source_kind] += 1
                semantic_effect = _semantic_effect_from_row(
                    card_id,
                    card_name,
                    source_kind,
                    source_kind or "card_effect",
                    component_index,
                    row,
                )
                if semantic_effect is not None:
                    semantic_effects.append(semantic_effect)

        cards[card_id] = definition_cls(
            **kwargs,
            attacks=tuple(attacks),
            semantic_effects=tuple(semantic_effects),
        )
    return cards


load_card_definitions = load_card_db


def build_semantic_effect_catalog(cards) -> tuple:
    effects = []
    for card in cards.values():
        effects.extend(card.semantic_effects)
        for attack in card.attacks:
            effects.extend(attack.semantic_effects)
    return tuple(effects)


def parse_damage(damage: str) -> int:
    """Return a conservative numeric damage estimate from values like 120, 30x, 90+."""
    if not damage or damage == "n/a":
        return 0
    match = re.search(r"\d+", damage)
    return int(match.group()) if match else 0


def best_damage(card: CardDefinition | None) -> int:
    if not card:
        return 0
    return max((parse_damage(attack.damage) for attack in card.attacks), default=0)


def attack_cost_count(cost: str) -> int:
    return len(_cost_symbols(cost))


def cheapest_attack_cost(card: CardDefinition | None) -> int | None:
    if not card or not card.attacks:
        return None
    costs = [attack.energy_cost.total for attack in card.attacks if attack.cost]
    return min(costs) if costs else None


def has_ability(card: CardDefinition | None) -> bool:
    return bool(card and card.has_ability)


def effect_contains(card: CardDefinition | None, *needles: str) -> bool:
    if not card:
        return False
    text = card.all_effect_text
    return any(needle.lower() in text for needle in needles)


def build_evolution_graph(cards: dict[int, CardDefinition]) -> EvolutionGraph:
    by_name: dict[str, list[CardDefinition]] = defaultdict(list)
    for card in cards.values():
        if card.is_pokemon:
            by_name[card.name].append(card)

    children_by_parent_name: dict[str, list[EvolutionLink]] = defaultdict(list)
    children_by_parent_card_id: dict[int, list[EvolutionLink]] = defaultdict(list)
    for card in cards.values():
        if not card.is_pokemon or not card.previous_stage:
            continue

        parent_candidates = tuple(parent.card_id for parent in by_name.get(card.previous_stage, ()))
        link = EvolutionLink(
            parent_name=card.previous_stage,
            child_card_id=card.card_id,
            child_name=card.name,
            child_stage=card.pokemon_stage,
            parent_card_ids=parent_candidates,
        )
        children_by_parent_name[card.previous_stage].append(link)
        for parent_id in parent_candidates:
            children_by_parent_card_id[parent_id].append(link)

    return EvolutionGraph(
        children_by_parent_name={
            name: tuple(links)
            for name, links in children_by_parent_name.items()
        },
        children_by_parent_card_id={
            card_id: tuple(links)
            for card_id, links in children_by_parent_card_id.items()
        },
    )


def evolution_children(cards: dict[int, CardDefinition]) -> dict[str, list[CardDefinition]]:
    """Compatibility helper keyed by previous-stage name."""
    by_previous: dict[str, list[CardDefinition]] = defaultdict(list)
    for card in cards.values():
        if card.previous_stage:
            by_previous[card.previous_stage].append(card)
    return dict(by_previous)
