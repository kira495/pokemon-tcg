"""Build the canonical card database from printed CSV and CABT identities."""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .cabt_identity import (
    DEFAULT_CABT_IDENTITY_PATH,
    CabtIdentity,
    load_cabt_identity,
)
from .effects.schema import CompilationResult, RawEffectRecord, compile_effect
from .models import (
    AttackDefinition,
    CardDefinition,
    CardDefinitionIndex,
    CardKind,
    CardTrait,
    ComponentKind,
    EnergyKind,
    EnergyType,
    EvolutionGraph,
    EvolutionLink,
    OwnerGroup,
    PokemonStage,
    PrintedDamage,
    PrintedDamageKind,
    SkillDefinition,
    TrainerKind,
)


_ENERGY_TYPE_OVERRIDES = {
    # The printed type is a named Special Energy; its effect supplies P or D.
    15: EnergyType.PSYCHIC_DARKNESS,
}
_RULE_TRAITS: Mapping[str, frozenset[CardTrait]] = MappingProxyType(
    {
        "pokémon ex": frozenset({CardTrait.EX}),
        "pokemon ex": frozenset({CardTrait.EX}),
        "mega pokémon ex": frozenset({CardTrait.MEGA_EX}),
        "mega pokemon ex": frozenset({CardTrait.MEGA_EX}),
        "ace spec": frozenset({CardTrait.ACE_SPEC}),
    }
)
_IDENTITY_TRAITS: Mapping[str, CardTrait] = MappingProxyType(
    {
        "ex": CardTrait.EX,
        "mega_ex": CardTrait.MEGA_EX,
        "tera": CardTrait.TERA,
        "ace_spec": CardTrait.ACE_SPEC,
        "pokemon_item": CardTrait.POKEMON_ITEM,
        "ancient": CardTrait.ANCIENT,
        "future": CardTrait.FUTURE,
    }
)
_OWNER_PREFIXES: Mapping[str, OwnerGroup] = MappingProxyType(
    {
        "hop's ": OwnerGroup.HOP,
        "lillie's ": OwnerGroup.LILLIE,
        "iono's ": OwnerGroup.IONO,
        "n's ": OwnerGroup.N,
        "ethan's ": OwnerGroup.ETHAN,
        "cynthia's ": OwnerGroup.CYNTHIA,
        "misty's ": OwnerGroup.MISTY,
        "arven's ": OwnerGroup.ARVEN,
        "steven's ": OwnerGroup.STEVEN,
        "marnie's ": OwnerGroup.MARNIE,
        "erika's ": OwnerGroup.ERIKA,
        "larry's ": OwnerGroup.LARRY,
        "team rocket's ": OwnerGroup.TEAM_ROCKET,
    }
)
_APOSTROPHE_TRANSLATION = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u02bc": "'"}
)
_TEXT_OVERRIDES = {
    (480, ComponentKind.ATTACK, 0): (
        "Flip a coin. If heads, your opponent’s Active Pokémon is now "
        "Paralyzed."
    ),
    (481, ComponentKind.ABILITY, 0): (
        "Attacks used by your Pokémon do 20 more damage to your opponent’s "
        "Active Pokémon (before applying Weakness and Resistance)."
    ),
    (481, ComponentKind.ATTACK, 0): (
        "You may search your deck for up to 3 cards and put them into your "
        "hand. Then, shuffle your deck."
    ),
}


class CardDatabaseMergeError(ValueError):
    def __init__(self, issues: tuple[CardDatabaseIssue, ...]):
        self.issues = issues
        preview = "; ".join(
            f"{issue.code}@{issue.path}" for issue in issues[:8]
        )
        suffix = "" if len(issues) <= 8 else f"; +{len(issues) - 8} more"
        super().__init__(f"card database merge failed: {preview}{suffix}")


@dataclass(frozen=True)
class CardDatabaseIssue:
    code: str
    message: str
    path: tuple[str | int, ...]


@dataclass(frozen=True)
class CardDatabaseAudit:
    csv_cards: int
    identity_cards: int
    merged_cards: int
    attacks: int
    skills: int
    semantic_effects: int
    cabt_identity_fingerprint: str
    source_catalog_fingerprint: str
    issues: tuple[CardDatabaseIssue, ...]
    compilation_results: Mapping[str, CompilationResult]

    @property
    def errors(self) -> tuple[CardDatabaseIssue, ...]:
        return self.issues


@dataclass(frozen=True)
class _CsvSkillCandidate:
    row: dict[str, str]
    source_index: int
    kind: ComponentKind
    name: str
    text: str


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


def _energy_tokens(value: str) -> tuple[EnergyType | str, ...]:
    clean = _clean(value)
    if not clean:
        return ()
    tokens = re.findall(r"\{([^}]+)\}", clean)
    if not tokens:
        tokens = [clean]
    parsed: list[EnergyType | str] = []
    for token in tokens:
        energy = EnergyType.from_symbol(token)
        parsed.append(token if energy == EnergyType.UNKNOWN else energy)
    return tuple(parsed)


def _cost_types(cost: str) -> tuple[EnergyType, ...]:
    clean = _clean(cost)
    if not clean or clean == "No cost":
        return ()
    units: list[EnergyType] = []
    for token in re.findall(r"\{([^}]+)\}", clean):
        energy = EnergyType.from_symbol(token)
        if energy == EnergyType.UNKNOWN:
            raise ValueError(f"unknown printed attack energy token {token!r}")
        units.append(energy)
    units.extend(EnergyType.COLORLESS for _ in range(clean.count("●")))
    return tuple(units)


def _printed_damage(raw_damage: str) -> PrintedDamage:
    raw = _clean(raw_damage)
    if not raw:
        return PrintedDamage(raw=raw)
    match = re.search(r"\d+", raw)
    amount = int(match.group()) if match else None
    if "×" in raw or "x" in raw.casefold():
        kind = PrintedDamageKind.MULTIPLIER
    elif "+" in raw:
        kind = PrintedDamageKind.PLUS
    elif amount is not None and "-" in raw[match.end() :]:
        kind = PrintedDamageKind.MINUS
    elif amount is not None and raw.isdigit():
        kind = PrintedDamageKind.FIXED
    else:
        kind = PrintedDamageKind.UNKNOWN
    return PrintedDamage(raw=raw, amount=amount, kind=kind)


def _is_tera_component(move_name: str) -> bool:
    return move_name.strip("[] ").casefold() == "tera"


def _canonical_text(
    card_id: int,
    kind: ComponentKind,
    component_index: int,
    printed_text: str,
) -> str:
    return _TEXT_OVERRIDES.get(
        (card_id, kind, component_index),
        printed_text,
    )


def _semantic_effect(
    *,
    card_id: int,
    card_name: str,
    source_kind: ComponentKind,
    component_name: str,
    component_index: int,
    row: dict[str, str],
    canonical_text: str,
    compilation_results: dict[str, CompilationResult],
    attack_id: int | None = None,
):
    if not canonical_text:
        return None
    card_type_label = _clean(
        row.get("Stage (Pokémon)/Type (Energy and Trainer)")
    )
    activation_source = source_kind.value
    if source_kind in {
        ComponentKind.PLAY_EFFECT,
        ComponentKind.ATTACH_EFFECT,
    }:
        activation_source = card_type_label or activation_source
    record = RawEffectRecord(
        row_number=int(row.get("__row_number") or 0),
        card_id=card_id,
        card_name=card_name,
        source_kind=activation_source,
        component_name=component_name,
        component_index=component_index,
        raw_text=canonical_text,
        raw_damage=_clean(row.get("Damage")),
        raw_cost=_clean(row.get("Cost")),
        attack_id=attack_id,
        card_type_label=card_type_label,
        definition_component_kind=source_kind.value,
        definition_component_name=component_name,
        definition_component_index=component_index,
    )
    result = compile_effect(record)
    effect_id = result.effect.effect_id
    if effect_id in compilation_results:
        raise ValueError(f"duplicate compiled effect identity {effect_id}")
    compilation_results[effect_id] = result
    return result.effect


def _traits(rule: str, category: str) -> frozenset[CardTrait]:
    normalized_rule = " ".join(_clean(rule).casefold().split())
    normalized_category = " ".join(_clean(category).casefold().split())
    traits = set(_RULE_TRAITS.get(normalized_rule, ()))
    if re.fullmatch(r"tera\([^)]+\)", normalized_category):
        traits.add(CardTrait.TERA)
    if normalized_category == "fossil":
        traits.add(CardTrait.POKEMON_ITEM)
    if normalized_category == "ancient":
        traits.add(CardTrait.ANCIENT)
    if normalized_category == "future":
        traits.add(CardTrait.FUTURE)
    return frozenset(traits)


def _owner_group(name: str) -> OwnerGroup | None:
    normalized = unicodedata.normalize("NFKC", _clean(name))
    normalized = normalized.translate(_APOSTROPHE_TRANSLATION).casefold()
    return next(
        (
            owner_group
            for prefix, owner_group in _OWNER_PREFIXES.items()
            if normalized.startswith(prefix)
        ),
        None,
    )


def _expected_csv_kind(stage_label: str) -> CardKind:
    if PokemonStage.from_label(stage_label) != PokemonStage.NOT_POKEMON:
        return CardKind.POKEMON
    if "Energy" in stage_label:
        return CardKind.ENERGY
    if TrainerKind.from_label(stage_label) != TrainerKind.NOT_TRAINER:
        return CardKind.TRAINER
    return CardKind.UNKNOWN


def _base_fields(
    card_id: int,
    rows: list[dict[str, str]],
) -> dict[str, Any]:
    first = rows[0]
    stage_label = _clean(
        first.get("Stage (Pokémon)/Type (Energy and Trainer)")
    )
    card_kind = _expected_csv_kind(stage_label)
    pokemon_stage = PokemonStage.from_label(stage_label)
    trainer_kind = TrainerKind.from_label(stage_label)
    energy_kind = EnergyKind.from_label(stage_label)
    card_type = _clean(first.get("Type"))
    printed_types = _energy_tokens(card_type)
    energy_type = (
        _ENERGY_TYPE_OVERRIDES.get(
            card_id,
            printed_types[0] if printed_types else EnergyType.UNKNOWN,
        )
        if card_kind != CardKind.TRAINER
        else EnergyType.UNKNOWN
    )
    weakness_types = _energy_tokens(_clean(first.get("Weakness")))
    resistance_types = _energy_tokens(
        _clean(first.get("Resistance (Type)"))
    )
    category = _clean(first.get("Category"))
    rule = _clean(first.get("Rule"))
    name = _clean(first.get("Card Name"))
    previous_stage = _clean(first.get("Previous stage"))
    retreat_text = _clean(first.get("Retreat"))
    retreat = _parse_int(retreat_text)
    if card_kind == CardKind.POKEMON and not retreat_text:
        retreat = 0

    return {
        "card_id": card_id,
        "name": name,
        "expansion": _clean(first.get("Expansion")),
        "collection_no": _clean(first.get("Collection No.")),
        "stage_label": stage_label,
        "rule": rule,
        "category": category,
        "previous_stage": previous_stage,
        "evolves_from": (
            previous_stage if card_kind == CardKind.POKEMON else ""
        ),
        "hp": _parse_int(first.get("HP")),
        "card_type": card_type,
        "weakness": _clean(first.get("Weakness")),
        "resistance": _clean(first.get("Resistance (Type)")),
        "retreat": retreat,
        "card_kind": card_kind,
        "pokemon_stage_value": pokemon_stage,
        "trainer_kind_value": trainer_kind,
        "energy_kind_value": energy_kind,
        "energy_type_value": energy_type,
        "weakness_type": (
            weakness_types[0] if weakness_types else None
        ),
        "resistance_type": (
            resistance_types[0] if resistance_types else None
        ),
        "traits": _traits(rule, category),
        "owner_group": _owner_group(name),
    }


def _identity_traits(
    identity: CabtIdentity,
    card_id: int,
) -> frozenset[CardTrait]:
    return frozenset(
        trait
        for key, trait in _IDENTITY_TRAITS.items()
        if card_id in identity.trait_card_ids[key]
    )


def _identity_energy_kind(
    identity: CabtIdentity,
    card_id: int,
) -> EnergyKind:
    if card_id in identity.energy_kind_card_ids["basic"]:
        return EnergyKind.BASIC
    if card_id in identity.energy_kind_card_ids["special"]:
        return EnergyKind.SPECIAL
    return EnergyKind.NOT_ENERGY


def _attack_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    for row in rows:
        move_name = _clean(row.get("Move Name"))
        if (
            move_name
            and not _is_tera_component(move_name)
            and not move_name.startswith("[Ability]")
        ):
            found.append(row)
    return found


def _skill_candidates(
    rows: list[dict[str, str]],
    card_name: str,
    card_kind: CardKind,
) -> list[_CsvSkillCandidate]:
    candidates: list[_CsvSkillCandidate] = []
    for row in rows:
        text = _clean(row.get("Effect Explanation"))
        if not text:
            continue
        move_name = _clean(row.get("Move Name"))
        if _is_tera_component(move_name):
            continue
        if move_name.startswith("[Ability]"):
            candidates.append(
                _CsvSkillCandidate(
                    row=row,
                    source_index=len(candidates),
                    kind=ComponentKind.ABILITY,
                    name=move_name.removeprefix("[Ability]").strip(),
                    text=text,
                )
            )
        elif not move_name:
            candidates.append(
                _CsvSkillCandidate(
                    row=row,
                    source_index=len(candidates),
                    kind=(
                        ComponentKind.ATTACH_EFFECT
                        if card_kind == CardKind.ENERGY
                        else ComponentKind.PLAY_EFFECT
                    ),
                    name=card_name,
                    text=text,
                )
            )
    return candidates


def _build_skills(
    *,
    card_id: int,
    card_name: str,
    rows: list[dict[str, str]],
    card_kind: CardKind,
    compilation_results: dict[str, CompilationResult],
) -> tuple[SkillDefinition, ...]:
    candidates = _skill_candidates(rows, card_name, card_kind)
    candidates.sort(
        key=lambda candidate: (
            0 if candidate.kind == ComponentKind.ABILITY else 1,
            candidate.source_index,
        )
    )
    skills: list[SkillDefinition] = []
    for component_index, candidate in enumerate(candidates):
        text = _canonical_text(
            card_id,
            candidate.kind,
            component_index,
            candidate.text,
        )
        semantic = _semantic_effect(
            card_id=card_id,
            card_name=card_name,
            source_kind=candidate.kind,
            component_name=candidate.name,
            component_index=component_index,
            row=candidate.row,
            canonical_text=text,
            compilation_results=compilation_results,
        )
        skills.append(
            SkillDefinition(
                card_id=card_id,
                component_index=component_index,
                name=candidate.name,
                text=text,
                kind=candidate.kind,
                semantic_effects=(semantic,) if semantic is not None else (),
            )
        )
    return tuple(skills)


def _build_attacks(
    *,
    card_id: int,
    card_name: str,
    rows: list[dict[str, str]],
    identity: CabtIdentity,
    compilation_results: dict[str, CompilationResult],
) -> tuple[AttackDefinition, ...]:
    printed_rows = _attack_rows(rows)
    attack_ids = identity.attack_ids_by_card.get(card_id, ())
    attacks: list[AttackDefinition] = []
    for attack_index, (row, attack_id) in enumerate(
        zip(printed_rows, attack_ids)
    ):
        name = _clean(row.get("Move Name"))
        effect = _canonical_text(
            card_id,
            ComponentKind.ATTACK,
            attack_index,
            _clean(row.get("Effect Explanation")),
        )
        cost = _clean(row.get("Cost"))
        printed_damage = _printed_damage(_clean(row.get("Damage")))
        base_damage = (
            0
            if printed_damage.kind in {
                PrintedDamageKind.NONE,
                PrintedDamageKind.MULTIPLIER,
            }
            else printed_damage.amount or 0
        )
        semantic = _semantic_effect(
            card_id=card_id,
            card_name=card_name,
            source_kind=ComponentKind.ATTACK,
            component_name=name,
            component_index=attack_index,
            row=row,
            canonical_text=effect,
            compilation_results=compilation_results,
            attack_id=attack_id,
        )
        attacks.append(
            AttackDefinition(
                attack_id=attack_id,
                card_id=card_id,
                component_index=attack_index,
                name=name,
                cost=cost,
                cost_types=_cost_types(cost),
                damage=printed_damage.raw,
                printed_damage=printed_damage,
                base_damage=base_damage,
                effect=effect,
                semantic_effects=(semantic,) if semantic is not None else (),
            )
        )
    return tuple(attacks)


def _card_rule_effects(
    *,
    card_id: int,
    card_name: str,
    rows: list[dict[str, str]],
    compilation_results: dict[str, CompilationResult],
) -> tuple:
    effects = []
    rule_index = 0
    for row in rows:
        move_name = _clean(row.get("Move Name"))
        text = _clean(row.get("Effect Explanation"))
        if not text or not _is_tera_component(move_name):
            continue
        semantic = _semantic_effect(
            card_id=card_id,
            card_name=card_name,
            source_kind=ComponentKind.TERA_RULE,
            component_name="Tera",
            component_index=rule_index,
            row=row,
            canonical_text=text,
            compilation_results=compilation_results,
        )
        rule_index += 1
        if semantic is not None:
            effects.append(semantic)
    return tuple(effects)


def load_card_db_with_audit(
    csv_path: str | Path,
    *,
    cabt_identity_path: str | Path = DEFAULT_CABT_IDENTITY_PATH,
    strict: bool = True,
) -> tuple[dict[int, CardDefinition], CardDatabaseAudit]:
    """Load CSV definitions and reconcile compact CABT identities."""

    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            row["__row_number"] = str(row_number)
            grouped[int(row["Card ID"])].append(row)

    identity = load_cabt_identity(cabt_identity_path)
    issues: list[CardDatabaseIssue] = []
    compilation_results: dict[str, CompilationResult] = {}
    csv_ids = set(grouped)
    identity_ids = set(identity.attack_ids_by_card)
    for card_id in sorted(csv_ids - identity_ids):
        issues.append(
            CardDatabaseIssue(
                code="card_missing_from_cabt_identity",
                message="CSV card has no CABT identity record",
                path=("cards", card_id),
            )
        )
    for card_id in sorted(identity_ids - csv_ids):
        issues.append(
            CardDatabaseIssue(
                code="card_missing_from_csv",
                message="CABT identity has no CSV definition",
                path=("cards", card_id),
            )
        )
    for card_id in sorted(csv_ids & identity_ids):
        printed_attack_count = len(_attack_rows(grouped[card_id]))
        identity_attack_count = len(identity.attack_ids_by_card[card_id])
        if printed_attack_count != identity_attack_count:
            issues.append(
                CardDatabaseIssue(
                    code="attack_count_mismatch",
                    message=(
                        "CSV attack rows and CABT attack identities disagree"
                    ),
                    path=("cards", card_id, "attacks"),
                )
            )

    cards: dict[int, CardDefinition] = {}
    for card_id in sorted(csv_ids & identity_ids):
        rows = grouped[card_id]
        base = _base_fields(card_id, rows)
        csv_traits = base["traits"]
        identity_traits = _identity_traits(identity, card_id)
        if csv_traits != identity_traits:
            issues.append(
                CardDatabaseIssue(
                    code="trait_identity_mismatch",
                    message=(
                        "CSV and CABT trait identities disagree: "
                        f"CSV={sorted(trait.value for trait in csv_traits)}, "
                        "CABT="
                        f"{sorted(trait.value for trait in identity_traits)}"
                    ),
                    path=("cards", card_id, "traits"),
                )
            )
        base["traits"] = identity_traits

        csv_energy_kind = base["energy_kind_value"]
        identity_energy_kind = _identity_energy_kind(identity, card_id)
        if csv_energy_kind != identity_energy_kind:
            issues.append(
                CardDatabaseIssue(
                    code="energy_kind_identity_mismatch",
                    message=(
                        "CSV and CABT energy kinds disagree: "
                        f"CSV={csv_energy_kind.value}, "
                        f"CABT={identity_energy_kind.value}"
                    ),
                    path=("cards", card_id, "energy_kind"),
                )
            )
            # A non-strict audit must not manufacture a structurally invalid
            # CardDefinition merely to mirror a known-bad identity fixture.
            # Strict loading still rejects the mismatch below.

        csv_owner_group = base["owner_group"]
        expected_owner_groups = frozenset(
            {csv_owner_group}
            if (
                base["card_kind"] == CardKind.POKEMON
                and csv_owner_group is not None
            )
            else ()
        )
        identity_owner_groups = frozenset(
            owner_group
            for owner_group in OwnerGroup
            if card_id in identity.owner_group_card_ids[owner_group.value]
        )
        if expected_owner_groups != identity_owner_groups:
            issues.append(
                CardDatabaseIssue(
                    code="owner_group_identity_mismatch",
                    message=(
                        "printed Pokémon owner group and CABT owner identity "
                        "disagree: CSV="
                        f"{sorted(group.value for group in expected_owner_groups)}, "
                        "CABT="
                        f"{sorted(group.value for group in identity_owner_groups)}"
                    ),
                    path=("cards", card_id, "owner_group"),
                )
            )

        attacks = _build_attacks(
            card_id=card_id,
            card_name=base["name"],
            rows=rows,
            identity=identity,
            compilation_results=compilation_results,
        )
        skills = _build_skills(
            card_id=card_id,
            card_name=base["name"],
            rows=rows,
            card_kind=base["card_kind"],
            compilation_results=compilation_results,
        )
        semantic_effects = _card_rule_effects(
            card_id=card_id,
            card_name=base["name"],
            rows=rows,
            compilation_results=compilation_results,
        )
        cards[card_id] = CardDefinition(
            **base,
            attacks=attacks,
            skills=skills,
            semantic_effects=semantic_effects,
            cabt_identity_fingerprint=identity.fingerprint,
        )

    semantic_effect_count = len(build_semantic_effect_catalog(cards))
    audit = CardDatabaseAudit(
        csv_cards=len(csv_ids),
        identity_cards=len(identity_ids),
        merged_cards=len(cards),
        attacks=sum(len(card.attacks) for card in cards.values()),
        skills=sum(len(card.skills) for card in cards.values()),
        semantic_effects=semantic_effect_count,
        cabt_identity_fingerprint=identity.fingerprint,
        source_catalog_fingerprint=identity.source_catalog_fingerprint,
        issues=tuple(issues),
        compilation_results=MappingProxyType(
            dict(compilation_results)
        ),
    )
    if strict and audit.errors:
        raise CardDatabaseMergeError(audit.errors)
    return cards, audit


def load_card_db(
    csv_path: str | Path,
    *,
    cabt_identity_path: str | Path = DEFAULT_CABT_IDENTITY_PATH,
    strict: bool = True,
) -> dict[int, CardDefinition]:
    cards, _ = load_card_db_with_audit(
        csv_path,
        cabt_identity_path=cabt_identity_path,
        strict=strict,
    )
    return cards


def build_semantic_effect_catalog(cards) -> tuple:
    effects = []
    for card in cards.values():
        effects.extend(card.semantic_effects)
        for skill in card.skills:
            effects.extend(skill.semantic_effects)
        for attack in card.attacks:
            effects.extend(attack.semantic_effects)
    return tuple(effects)


def build_evolution_graph(
    cards: Mapping[int, CardDefinition],
) -> EvolutionGraph:
    by_name: dict[str, list[CardDefinition]] = defaultdict(list)
    for card in cards.values():
        if card.is_pokemon:
            by_name[card.name].append(card)

    children_by_parent_name: dict[str, list[EvolutionLink]] = defaultdict(list)
    children_by_parent_card_id: dict[int, list[EvolutionLink]] = defaultdict(list)
    for card in cards.values():
        if not card.is_pokemon or not card.evolves_from:
            continue

        parent_candidates = tuple(
            parent.card_id
            for parent in by_name.get(card.evolves_from, ())
        )
        link = EvolutionLink(
            parent_name=card.evolves_from,
            child_card_id=card.card_id,
            child_name=card.name,
            child_stage=card.pokemon_stage,
            parent_card_ids=parent_candidates,
        )
        children_by_parent_name[card.evolves_from].append(link)
        for parent_id in parent_candidates:
            children_by_parent_card_id[parent_id].append(link)

    return EvolutionGraph(
        children_by_parent_name=MappingProxyType(
            {
                name: tuple(links)
                for name, links in children_by_parent_name.items()
            }
        ),
        children_by_parent_card_id=MappingProxyType(
            {
                card_id: tuple(links)
                for card_id, links in children_by_parent_card_id.items()
            }
        ),
    )


def build_card_definition_index(
    cards: Mapping[int, CardDefinition],
) -> CardDefinitionIndex:
    """Build one immutable source for card-level static lookups."""

    canonical_cards: dict[int, CardDefinition] = {}
    cards_by_name: dict[str, list[CardDefinition]] = defaultdict(list)
    cards_by_trait: dict[CardTrait, list[CardDefinition]] = {
        trait: [] for trait in CardTrait
    }
    cards_by_owner_group: dict[OwnerGroup, list[CardDefinition]] = {
        owner_group: [] for owner_group in OwnerGroup
    }
    for card_id, card in sorted(cards.items()):
        if card_id != card.card_id:
            raise ValueError(
                "card definition mapping key does not match definition ID: "
                f"{card_id} != {card.card_id}"
            )
        canonical_cards[card_id] = card
        cards_by_name[card.name].append(card)
        for trait in card.traits:
            cards_by_trait[trait].append(card)
        if card.owner_group is not None:
            cards_by_owner_group[card.owner_group].append(card)

    return CardDefinitionIndex(
        cards=MappingProxyType(canonical_cards),
        cards_by_name=MappingProxyType(
            {
                name: tuple(grouped_cards)
                for name, grouped_cards in cards_by_name.items()
            }
        ),
        cards_by_trait=MappingProxyType(
            {
                trait: tuple(grouped_cards)
                for trait, grouped_cards in cards_by_trait.items()
            }
        ),
        cards_by_owner_group=MappingProxyType(
            {
                owner_group: tuple(grouped_cards)
                for owner_group, grouped_cards
                in cards_by_owner_group.items()
            }
        ),
        evolution_graph=build_evolution_graph(canonical_cards),
    )


__all__ = [
    "CardDatabaseAudit",
    "CardDatabaseIssue",
    "CardDatabaseMergeError",
    "build_card_definition_index",
    "build_evolution_graph",
    "build_semantic_effect_catalog",
    "load_card_db",
    "load_card_db_with_audit",
]
