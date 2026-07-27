"""Strictly merge printed CSV definitions with CABT's static engine catalog."""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .effect_schema import RawEffectRecord, compile_effect
from .engine_catalog import (
    DEFAULT_ENGINE_CATALOG_PATH,
    EngineCardRecord,
    EngineCardType,
    EngineCatalog,
    EngineEvolutionType,
    EnginePokemonType,
    EngineSkillRecord,
    load_engine_catalog,
)
from .models import (
    AttackDefinition,
    CardDefinition,
    CardKind,
    CardTrait,
    ComponentKind,
    DefinitionIssue,
    DefinitionIssueSeverity,
    DefinitionSource,
    EnergyCost,
    EnergyType,
    EvolutionGraph,
    EvolutionLink,
    PokemonStage,
    PrintedDamage,
    PrintedDamageKind,
    SkillDefinition,
    TrainerKind,
    WireEnergyType,
)


_ACKNOWLEDGED_ATTACK_NAME_ANOMALIES = {
    (979, 0, "Orichalcum Fang", "Tera"),
    (979, 1, "Impact Blow", "Orichalcum Fang"),
}
_ACKNOWLEDGED_SHIFTED_ATTACK_TEXT = {(979, 0), (979, 1)}
_ACKNOWLEDGED_NON_ENGLISH_TEXT_CARDS = {480, 481}
_ENGINE_ENERGY_TYPE_OVERRIDES = {
    # ApiAllCard deliberately flattens Psychic|Darkness to Colorless.
    15: EnergyType.PSYCHIC_DARKNESS,
}


class CardDatabaseMergeError(ValueError):
    def __init__(self, issues: tuple[DefinitionIssue, ...]):
        self.issues = issues
        preview = "; ".join(
            f"{issue.code}@{issue.path}" for issue in issues[:8]
        )
        suffix = "" if len(issues) <= 8 else f"; +{len(issues) - 8} more"
        super().__init__(f"card database merge failed: {preview}{suffix}")


@dataclass(frozen=True)
class CardDatabaseAudit:
    csv_cards: int
    engine_cards: int
    merged_cards: int
    attacks: int
    skills: int
    semantic_effects: int
    engine_catalog_fingerprint: str
    issues: tuple[DefinitionIssue, ...]

    @property
    def errors(self) -> tuple[DefinitionIssue, ...]:
        return tuple(
            issue
            for issue in self.issues
            if issue.severity == DefinitionIssueSeverity.ERROR
        )

    @property
    def warnings(self) -> tuple[DefinitionIssue, ...]:
        return tuple(
            issue
            for issue in self.issues
            if issue.severity == DefinitionIssueSeverity.WARNING
        )


@dataclass(frozen=True)
class _CsvSkillCandidate:
    row: dict[str, str]
    printed_component_index: int
    kind: ComponentKind
    name: str
    text: str


def _clean(value: str | None) -> str:
    value = (value or "").strip()
    return "" if value == "n/a" else value


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    normalized = (
        normalized.replace("Pokémon", "Pokemon")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("\xa0", " ")
    )
    return re.sub(r"\s+", " ", normalized).strip().casefold()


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


def _issue(
    issues: list[DefinitionIssue],
    *,
    code: str,
    message: str,
    path: tuple[str | int, ...],
    severity: DefinitionIssueSeverity,
    csv_value: Any = None,
    engine_value: Any = None,
    acknowledged: bool = False,
) -> DefinitionIssue:
    issue = DefinitionIssue(
        code=code,
        message=message,
        path=path,
        severity=severity,
        csv_value=csv_value,
        engine_value=engine_value,
        acknowledged=acknowledged,
    )
    issues.append(issue)
    return issue


def _semantic_effect(
    *,
    card_id: int,
    card_name: str,
    source_kind: ComponentKind,
    component_name: str,
    component_index: int,
    row: dict[str, str],
    canonical_text: str,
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
    return compile_effect(record).effect


def _card_kind(engine: EngineCardRecord) -> CardKind:
    if engine.card_type == EngineCardType.POKEMON:
        return CardKind.POKEMON
    if engine.card_type in {
        EngineCardType.BASIC_ENERGY,
        EngineCardType.SPECIAL_ENERGY,
    }:
        return CardKind.ENERGY
    return CardKind.TRAINER


def _trainer_kind(engine: EngineCardRecord) -> TrainerKind:
    return {
        EngineCardType.ITEM: TrainerKind.ITEM,
        EngineCardType.TOOL: TrainerKind.TOOL,
        EngineCardType.SUPPORTER: TrainerKind.SUPPORTER,
        EngineCardType.STADIUM: TrainerKind.STADIUM,
    }.get(engine.card_type, TrainerKind.NOT_TRAINER)


def _pokemon_stage(engine: EngineCardRecord) -> PokemonStage:
    if engine.card_type != EngineCardType.POKEMON:
        return PokemonStage.NOT_POKEMON
    return {
        EngineEvolutionType.BASIC: PokemonStage.BASIC,
        EngineEvolutionType.STAGE_1: PokemonStage.STAGE_1,
        EngineEvolutionType.STAGE_2: PokemonStage.STAGE_2,
    }.get(engine.evolution_type, PokemonStage.NOT_POKEMON)


def _traits(engine: EngineCardRecord) -> frozenset[CardTrait]:
    traits: set[CardTrait] = set()
    if engine.ex:
        traits.add(CardTrait.EX)
    if engine.mega_ex:
        traits.add(CardTrait.MEGA_EX)
    if engine.tera:
        traits.add(CardTrait.TERA)
    if engine.ace_spec:
        traits.add(CardTrait.ACE_SPEC)
    if engine.pokemon_type == EnginePokemonType.POKEMON_ITEM:
        traits.add(CardTrait.POKEMON_ITEM)
    return frozenset(traits)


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
    engine: EngineCardRecord,
    issues: list[DefinitionIssue],
) -> dict[str, Any]:
    first = rows[0]
    path = ("cards", card_id)
    printed_name = _clean(first.get("Card Name"))
    if _normalize_text(printed_name) != _normalize_text(engine.name):
        _issue(
            issues,
            code="card_name_mismatch",
            message="CSV and engine card names disagree",
            path=(*path, "name"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=printed_name,
            engine_value=engine.name,
        )

    stage_label = _clean(
        first.get("Stage (Pokémon)/Type (Energy and Trainer)")
    )
    expected_kind = _expected_csv_kind(stage_label)
    actual_kind = _card_kind(engine)
    if expected_kind != actual_kind:
        _issue(
            issues,
            code="card_kind_mismatch",
            message="CSV and engine card kinds disagree",
            path=(*path, "kind"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=expected_kind.value,
            engine_value=actual_kind.value,
        )

    csv_hp = _parse_int(first.get("HP"))
    if csv_hp is not None and csv_hp != engine.hp:
        _issue(
            issues,
            code="hp_mismatch",
            message="CSV and engine HP disagree",
            path=(*path, "hp"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=csv_hp,
            engine_value=engine.hp,
        )
    csv_retreat = _parse_int(first.get("Retreat"))
    if csv_retreat is not None and csv_retreat != engine.retreat_cost:
        _issue(
            issues,
            code="retreat_cost_mismatch",
            message="CSV and engine retreat costs disagree",
            path=(*path, "retreat"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=csv_retreat,
            engine_value=engine.retreat_cost,
        )

    printed_weakness = _energy_tokens(_clean(first.get("Weakness")))
    if (
        printed_weakness
        and printed_weakness[0] != engine.weakness
    ):
        _issue(
            issues,
            code="weakness_mismatch",
            message="CSV and engine weakness disagree",
            path=(*path, "weakness"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=printed_weakness,
            engine_value=engine.weakness,
        )
    printed_resistance = _energy_tokens(
        _clean(first.get("Resistance (Type)"))
    )
    if (
        printed_resistance
        and printed_resistance[0] != engine.resistance
    ):
        _issue(
            issues,
            code="resistance_mismatch",
            message="CSV and engine resistance disagree",
            path=(*path, "resistance"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=printed_resistance,
            engine_value=engine.resistance,
        )

    printed_types = _energy_tokens(_clean(first.get("Type")))
    canonical_energy_type = (
        _ENGINE_ENERGY_TYPE_OVERRIDES.get(card_id, engine.energy_type)
        if actual_kind != CardKind.TRAINER
        else EnergyType.UNKNOWN
    )
    if card_id in _ENGINE_ENERGY_TYPE_OVERRIDES:
        _issue(
            issues,
            code="engine_dual_energy_type_flattened",
            message=(
                "ApiAllCard flattens Psychic|Darkness to Colorless; "
                "the canonical override restores the engine source value"
            ),
            path=(*path, "energy_type"),
            severity=DefinitionIssueSeverity.WARNING,
            csv_value=printed_types,
            engine_value=engine.energy_type,
            acknowledged=True,
        )
    elif (
        actual_kind == CardKind.POKEMON
        and printed_types
        and printed_types[0] != canonical_energy_type
    ):
        _issue(
            issues,
            code="energy_type_mismatch",
            message="CSV and engine card energy types disagree",
            path=(*path, "energy_type"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=printed_types,
            engine_value=canonical_energy_type,
        )

    traits = _traits(engine)
    category = _clean(first.get("Category"))
    rule = _clean(first.get("Rule"))
    csv_tera = "tera" in category.casefold()
    csv_mega = "mega" in rule.casefold() and "ex" in rule.casefold()
    csv_ex = "ex" in rule.casefold() and not csv_mega
    csv_ace = "ace spec" in rule.casefold()
    comparisons = (
        ("tera", csv_tera, CardTrait.TERA in traits),
        ("mega_ex", csv_mega, CardTrait.MEGA_EX in traits),
        ("ex", csv_ex, CardTrait.EX in traits),
        ("ace_spec", csv_ace, CardTrait.ACE_SPEC in traits),
    )
    for field_name, csv_value, engine_value in comparisons:
        if csv_value != engine_value:
            _issue(
                issues,
                code=f"{field_name}_mismatch",
                message=f"CSV and engine {field_name} flags disagree",
                path=(*path, "traits", field_name),
                severity=DefinitionIssueSeverity.ERROR,
                csv_value=csv_value,
                engine_value=engine_value,
            )

    return {
        "card_id": card_id,
        "name": engine.name,
        "expansion": _clean(first.get("Expansion")),
        "collection_no": _clean(first.get("Collection No.")),
        "stage_label": stage_label,
        "rule": rule,
        "category": category,
        "previous_stage": _clean(first.get("Previous stage")),
        "evolves_from": engine.evolves_from or "",
        "hp": engine.hp or csv_hp,
        "card_type": _clean(first.get("Type")),
        "weakness": _clean(first.get("Weakness")),
        "resistance": _clean(first.get("Resistance (Type)")),
        "retreat": (
            engine.retreat_cost
            if actual_kind == CardKind.POKEMON
            else csv_retreat
        ),
        "card_kind": actual_kind,
        "pokemon_stage_value": _pokemon_stage(engine),
        "trainer_kind_value": _trainer_kind(engine),
        "energy_type_value": canonical_energy_type,
        "engine_energy_type_value": engine.energy_type,
        "energy_type_source": (
            DefinitionSource.ENGINE_SOURCE_OVERRIDE
            if card_id in _ENGINE_ENERGY_TYPE_OVERRIDES
            else DefinitionSource.ENGINE_CATALOG
        ),
        "printed_energy_types": printed_types,
        "weakness_type": engine.weakness,
        "resistance_type": engine.resistance,
        "traits": traits,
    }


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
                    printed_component_index=len(candidates),
                    kind=ComponentKind.ABILITY,
                    name=move_name.removeprefix("[Ability]").strip(),
                    text=text,
                )
            )
        elif not move_name:
            candidates.append(
                _CsvSkillCandidate(
                    row=row,
                    printed_component_index=len(candidates),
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


def _skill_match_score(
    engine: EngineSkillRecord,
    candidate: _CsvSkillCandidate,
) -> int:
    score = 0
    if _normalize_text(engine.name) == _normalize_text(candidate.name):
        score += 8
    if _normalize_text(engine.text) == _normalize_text(candidate.text):
        score += 16
    return score


def _merge_skills(
    *,
    card_id: int,
    card_name: str,
    rows: list[dict[str, str]],
    engine: EngineCardRecord,
    card_kind: CardKind,
    issues: list[DefinitionIssue],
) -> tuple[SkillDefinition, ...]:
    candidates = _skill_candidates(rows, card_name, card_kind)
    if len(candidates) != len(engine.skills):
        _issue(
            issues,
            code="skill_count_mismatch",
            message="CSV effect components and engine skills[] disagree",
            path=("cards", card_id, "skills"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=len(candidates),
            engine_value=len(engine.skills),
        )

    unused = set(range(len(candidates)))
    merged: list[SkillDefinition] = []
    for component_index, engine_skill in enumerate(engine.skills):
        ranked = sorted(
            (
                (_skill_match_score(engine_skill, candidates[index]), index)
                for index in unused
            ),
            reverse=True,
        )
        if not ranked or ranked[0][0] == 0:
            _issue(
                issues,
                code="unmatched_engine_skill",
                message="engine skill could not be reconciled to a CSV component",
                path=("cards", card_id, "skills", component_index),
                severity=DefinitionIssueSeverity.ERROR,
                engine_value={
                    "name": engine_skill.name,
                    "text": engine_skill.text,
                },
            )
            continue
        best_score, candidate_index = ranked[0]
        if len(ranked) > 1 and ranked[1][0] == best_score:
            _issue(
                issues,
                code="ambiguous_engine_skill",
                message="engine skill matches multiple CSV components equally",
                path=("cards", card_id, "skills", component_index),
                severity=DefinitionIssueSeverity.ERROR,
                engine_value=engine_skill.name,
            )
            continue
        unused.remove(candidate_index)
        candidate = candidates[candidate_index]
        skill_issues: list[DefinitionIssue] = []
        if _normalize_text(engine_skill.name) != _normalize_text(
            candidate.name
        ):
            skill_issues.append(
                _issue(
                    issues,
                    code="skill_name_mismatch",
                    message="CSV and engine skill names differ",
                    path=("cards", card_id, "skills", component_index, "name"),
                    severity=DefinitionIssueSeverity.WARNING,
                    csv_value=candidate.name,
                    engine_value=engine_skill.name,
                    acknowledged=True,
                )
            )
        if _normalize_text(engine_skill.text) != _normalize_text(
            candidate.text
        ):
            acknowledged = card_id in _ACKNOWLEDGED_NON_ENGLISH_TEXT_CARDS
            skill_issues.append(
                _issue(
                    issues,
                    code="skill_text_mismatch",
                    message="CSV and engine skill text differ",
                    path=("cards", card_id, "skills", component_index, "text"),
                    severity=(
                        DefinitionIssueSeverity.WARNING
                        if acknowledged
                        else DefinitionIssueSeverity.ERROR
                    ),
                    csv_value=candidate.text,
                    engine_value=engine_skill.text,
                    acknowledged=acknowledged,
                )
            )
        semantic = _semantic_effect(
            card_id=card_id,
            card_name=card_name,
            source_kind=candidate.kind,
            component_name=engine_skill.name,
            component_index=component_index,
            row=candidate.row,
            canonical_text=engine_skill.text,
        )
        merged.append(
            SkillDefinition(
                card_id=card_id,
                component_index=component_index,
                name=engine_skill.name,
                text=engine_skill.text,
                kind=candidate.kind,
                printed_name=candidate.name,
                printed_text=candidate.text,
                printed_component_index=candidate.printed_component_index,
                semantic_effects=(semantic,) if semantic is not None else (),
                issues=tuple(skill_issues),
            )
        )
    for candidate_index in sorted(unused):
        _issue(
            issues,
            code="unmatched_csv_skill",
            message="CSV effect component has no engine skills[] entry",
            path=("cards", card_id, "skills"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=candidates[candidate_index].name,
        )
    return tuple(merged)


def _merge_attacks(
    *,
    card_id: int,
    card_name: str,
    rows: list[dict[str, str]],
    engine: EngineCardRecord,
    catalog: EngineCatalog,
    issues: list[DefinitionIssue],
) -> tuple[AttackDefinition, ...]:
    printed_rows = _attack_rows(rows)
    if len(printed_rows) != len(engine.attack_ids):
        _issue(
            issues,
            code="attack_count_mismatch",
            message="CSV attack rows and engine card attack ownership disagree",
            path=("cards", card_id, "attacks"),
            severity=DefinitionIssueSeverity.ERROR,
            csv_value=len(printed_rows),
            engine_value=len(engine.attack_ids),
        )

    merged: list[AttackDefinition] = []
    for attack_index, (row, attack_id) in enumerate(
        zip(printed_rows, engine.attack_ids)
    ):
        engine_attack = catalog.attacks[attack_id]
        printed_name = _clean(row.get("Move Name"))
        printed_effect = _clean(row.get("Effect Explanation"))
        printed_cost = _clean(row.get("Cost"))
        printed_cost_types = _cost_types(printed_cost)
        printed = _printed_damage(_clean(row.get("Damage")))
        attack_issues: list[DefinitionIssue] = []

        if tuple(printed_cost_types) != engine_attack.energies:
            attack_issues.append(
                _issue(
                    issues,
                    code="attack_cost_mismatch",
                    message="CSV and engine attack costs disagree",
                    path=(
                        "cards",
                        card_id,
                        "attacks",
                        attack_index,
                        "cost",
                    ),
                    severity=DefinitionIssueSeverity.ERROR,
                    csv_value=printed_cost_types,
                    engine_value=engine_attack.energies,
                )
            )

        if (
            printed.kind in {
                PrintedDamageKind.FIXED,
                PrintedDamageKind.NONE,
            }
            and (printed.amount or 0) != engine_attack.damage
        ):
            attack_issues.append(
                _issue(
                    issues,
                    code="attack_base_damage_mismatch",
                    message="CSV and engine attack base damage disagree",
                    path=(
                        "cards",
                        card_id,
                        "attacks",
                        attack_index,
                        "damage",
                    ),
                    severity=DefinitionIssueSeverity.ERROR,
                    csv_value=printed,
                    engine_value=engine_attack.damage,
                )
            )
        elif (
            printed.kind == PrintedDamageKind.MULTIPLIER
            and engine_attack.damage == 0
        ):
            attack_issues.append(
                _issue(
                    issues,
                    code="dynamic_printed_damage_engine_zero",
                    message=(
                        "CABT stores multiplier attacks with executable base 0; "
                        "the printed multiplier amount is retained separately"
                    ),
                    path=(
                        "cards",
                        card_id,
                        "attacks",
                        attack_index,
                        "damage",
                    ),
                    severity=DefinitionIssueSeverity.WARNING,
                    csv_value=printed,
                    engine_value=engine_attack.damage,
                    acknowledged=True,
                )
            )

        if _normalize_text(printed_name) != _normalize_text(
            engine_attack.name
        ):
            known = (
                card_id,
                attack_index,
                printed_name,
                engine_attack.name,
            ) in _ACKNOWLEDGED_ATTACK_NAME_ANOMALIES
            attack_issues.append(
                _issue(
                    issues,
                    code="attack_name_mismatch",
                    message="CSV and engine attack names disagree",
                    path=(
                        "cards",
                        card_id,
                        "attacks",
                        attack_index,
                        "name",
                    ),
                    severity=(
                        DefinitionIssueSeverity.WARNING
                        if known
                        else DefinitionIssueSeverity.ERROR
                    ),
                    csv_value=printed_name,
                    engine_value=engine_attack.name,
                    acknowledged=known,
                )
            )

        if _normalize_text(printed_effect) != _normalize_text(
            engine_attack.text
        ):
            shifted = (
                card_id,
                attack_index,
            ) in _ACKNOWLEDGED_SHIFTED_ATTACK_TEXT
            acknowledged = (
                shifted
                or card_id in _ACKNOWLEDGED_NON_ENGLISH_TEXT_CARDS
            )
            attack_issues.append(
                _issue(
                    issues,
                    code="attack_text_mismatch",
                    message=(
                        "CABT attack text is attached to the preceding "
                        "component"
                        if shifted
                        else "CSV and engine attack text differ"
                    ),
                    path=(
                        "cards",
                        card_id,
                        "attacks",
                        attack_index,
                        "effect",
                    ),
                    severity=(
                        DefinitionIssueSeverity.WARNING
                        if acknowledged
                        else DefinitionIssueSeverity.ERROR
                    ),
                    csv_value=printed_effect,
                    engine_value=engine_attack.text,
                    acknowledged=acknowledged,
                )
            )

        shifted_text = (
            card_id,
            attack_index,
        ) in _ACKNOWLEDGED_SHIFTED_ATTACK_TEXT
        canonical_effect = (
            printed_effect if shifted_text else engine_attack.text
        )
        semantic = _semantic_effect(
            card_id=card_id,
            card_name=card_name,
            source_kind=ComponentKind.ATTACK,
            component_name=printed_name,
            component_index=attack_index,
            row=row,
            canonical_text=canonical_effect,
            attack_id=attack_id,
        )
        merged.append(
            AttackDefinition(
                attack_id=attack_id,
                card_id=card_id,
                component_index=attack_index,
                name=printed_name,
                engine_name=engine_attack.name,
                cost=printed_cost,
                cost_types=engine_attack.energies,
                damage=printed.raw,
                printed_damage=printed,
                base_damage=engine_attack.damage,
                effect=canonical_effect,
                printed_effect=printed_effect,
                engine_effect=engine_attack.text,
                effect_source=(
                    DefinitionSource.PRINTED_CSV_OVERRIDE
                    if shifted_text
                    else DefinitionSource.ENGINE_CATALOG
                ),
                semantic_effects=(semantic,) if semantic is not None else (),
                issues=tuple(attack_issues),
            )
        )
    return tuple(merged)


def _card_rule_effects(
    *,
    card_id: int,
    card_name: str,
    rows: list[dict[str, str]],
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
        )
        rule_index += 1
        if semantic is not None:
            effects.append(semantic)
    return tuple(effects)


def load_card_db_with_audit(
    csv_path: str | Path,
    *,
    engine_catalog_path: str | Path = DEFAULT_ENGINE_CATALOG_PATH,
    strict: bool = True,
) -> tuple[dict[int, CardDefinition], CardDatabaseAudit]:
    """Load definitions, requiring an exact engine-backed merge by default."""

    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            row["__row_number"] = str(row_number)
            grouped[int(row["Card ID"])].append(row)

    catalog = load_engine_catalog(engine_catalog_path)
    issues: list[DefinitionIssue] = []
    csv_ids = set(grouped)
    engine_ids = set(catalog.cards)
    for card_id in sorted(csv_ids - engine_ids):
        _issue(
            issues,
            code="card_missing_from_engine",
            message="CSV card has no engine catalog record",
            path=("cards", card_id),
            severity=DefinitionIssueSeverity.ERROR,
        )
    for card_id in sorted(engine_ids - csv_ids):
        _issue(
            issues,
            code="card_missing_from_csv",
            message="engine card has no CSV definition",
            path=("cards", card_id),
            severity=DefinitionIssueSeverity.ERROR,
        )

    cards: dict[int, CardDefinition] = {}
    for card_id in sorted(csv_ids & engine_ids):
        rows = grouped[card_id]
        engine = catalog.cards[card_id]
        issue_start = len(issues)
        base = _base_fields(card_id, rows, engine, issues)
        attacks = _merge_attacks(
            card_id=card_id,
            card_name=base["name"],
            rows=rows,
            engine=engine,
            catalog=catalog,
            issues=issues,
        )
        skills = _merge_skills(
            card_id=card_id,
            card_name=base["name"],
            rows=rows,
            engine=engine,
            card_kind=base["card_kind"],
            issues=issues,
        )
        semantic_effects = _card_rule_effects(
            card_id=card_id,
            card_name=base["name"],
            rows=rows,
        )
        cards[card_id] = CardDefinition(
            **base,
            attacks=attacks,
            skills=skills,
            semantic_effects=semantic_effects,
            catalog_issues=tuple(issues[issue_start:]),
            engine_catalog_fingerprint=catalog.fingerprint,
        )

    semantic_effect_count = len(build_semantic_effect_catalog(cards))
    audit = CardDatabaseAudit(
        csv_cards=len(csv_ids),
        engine_cards=len(engine_ids),
        merged_cards=len(cards),
        attacks=sum(len(card.attacks) for card in cards.values()),
        skills=sum(len(card.skills) for card in cards.values()),
        semantic_effects=semantic_effect_count,
        engine_catalog_fingerprint=catalog.fingerprint,
        issues=tuple(issues),
    )
    if strict and audit.errors:
        raise CardDatabaseMergeError(audit.errors)
    return cards, audit


def load_card_db(
    csv_path: str | Path,
    *,
    engine_catalog_path: str | Path = DEFAULT_ENGINE_CATALOG_PATH,
    strict: bool = True,
) -> dict[int, CardDefinition]:
    cards, _ = load_card_db_with_audit(
        csv_path,
        engine_catalog_path=engine_catalog_path,
        strict=strict,
    )
    return cards


load_card_definitions = load_card_db


def build_semantic_effect_catalog(cards) -> tuple:
    effects = []
    for card in cards.values():
        effects.extend(card.semantic_effects)
        for skill in card.skills:
            effects.extend(skill.semantic_effects)
        for attack in card.attacks:
            effects.extend(attack.semantic_effects)
    return tuple(effects)


def parse_damage(damage: str) -> int:
    """Return the printed coefficient/base from values like 120 or 30×."""

    if not damage or damage == "n/a":
        return 0
    match = re.search(r"\d+", damage)
    return int(match.group()) if match else 0


def best_damage(card: CardDefinition | None) -> int:
    if not card:
        return 0
    return max(
        (
            attack.printed_damage.amount or attack.base_damage
            for attack in card.attacks
        ),
        default=0,
    )


def attack_cost_count(cost: str) -> int:
    return EnergyCost(_cost_types(cost)).total


def cheapest_attack_cost(card: CardDefinition | None) -> int | None:
    if not card or not card.attacks:
        return None
    return min(attack.energy_cost.total for attack in card.attacks)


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
        children_by_parent_name={
            name: tuple(links)
            for name, links in children_by_parent_name.items()
        },
        children_by_parent_card_id={
            card_id: tuple(links)
            for card_id, links in children_by_parent_card_id.items()
        },
    )


def evolution_children(
    cards: dict[int, CardDefinition],
) -> dict[str, list[CardDefinition]]:
    """Compatibility helper keyed by canonical previous-stage name."""

    by_previous: dict[str, list[CardDefinition]] = defaultdict(list)
    for card in cards.values():
        if card.evolves_from:
            by_previous[card.evolves_from].append(card)
    return dict(by_previous)


__all__ = [
    "CardDatabaseAudit",
    "CardDatabaseMergeError",
    "attack_cost_count",
    "best_damage",
    "build_evolution_graph",
    "build_semantic_effect_catalog",
    "cheapest_attack_cost",
    "effect_contains",
    "evolution_children",
    "has_ability",
    "load_card_db",
    "load_card_db_with_audit",
    "load_card_definitions",
    "parse_damage",
]
