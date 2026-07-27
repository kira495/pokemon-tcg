"""Corpus loading, diagnostics, and reports for compiled card effects.

The compiler deliberately has no dependency on this module.  Audit workflows
consume production card definitions and compilation results without becoming
part of the runtime compilation path.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .effect_ir import (
    EffectSource,
    canonical_body_json,
    iter_opaque_fragments,
    opaque_fragment_count,
    opaque_node_count,
    to_data,
)
from .effect_schema import (
    CompilationResult,
    CompilationStatus,
    PARSER_VERSION,
    RawEffectRecord,
    contains_non_english_script,
    normalize_effect_text,
    normalized_template,
    reviewed_translation,
    split_effect_sentences,
)
from .effect_source import source_semantic_families


def load_raw_effect_records(
    csv_path: str | Path,
    *,
    cards: Any = None,
) -> tuple[tuple[RawEffectRecord, ...], dict[str, int]]:
    """Load printed text with identities aligned to canonical definitions.

    Reusing the production definitions preserves canonical skill ordering,
    CABT attack ownership, reviewed text overrides, and identical effect
    identities across audit and runtime consumers.
    """

    if cards is None:
        from .card_db import load_card_db

        cards = load_card_db(csv_path)
    sources_by_row: dict[int, EffectSource] = {}
    for card in cards.values():
        effects = list(card.semantic_effects)
        for skill in card.skills:
            effects.extend(skill.semantic_effects)
        for attack in card.attacks:
            effects.extend(attack.semantic_effects)
        for effect in effects:
            source_row = effect.source.source_row
            if source_row is None:
                raise ValueError(
                    f"{effect.effect_id} has no printed source row"
                )
            if source_row in sources_by_row:
                raise ValueError(
                    f"multiple effects link to CSV row {source_row}"
                )
            sources_by_row[source_row] = effect.source

    records: list[RawEffectRecord] = []
    card_ids: set[int] = set()
    attack_rows = 0
    card_rule_rows = 0
    effect_rows = 0
    consumed_source_rows: set[int] = set()
    component_counts: Counter[tuple[int, str]] = Counter()
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            card_id = int(row["Card ID"])
            card_ids.add(card_id)
            move_name = (row.get("Move Name") or "").strip()
            effect_text = (row.get("Effect Explanation") or "").strip()
            stage = (row.get("Stage (Pokémon)/Type (Energy and Trainer)") or "").strip()
            is_tera = move_name.strip("[] ").casefold() == "tera"
            if is_tera:
                card_rule_rows += 1
            elif move_name and move_name != "n/a":
                attack_rows += 1
            if not effect_text or effect_text == "n/a":
                continue
            effect_rows += 1
            source = sources_by_row.get(row_number)
            if source is None:
                raise ValueError(
                    f"CSV effect row {row_number} has no strict definition link"
                )
            consumed_source_rows.add(row_number)
            if is_tera:
                source_kind = "tera_rule"
                component_name = "Tera"
            elif move_name.startswith("[Ability]"):
                source_kind = "ability"
                component_name = move_name.removeprefix("[Ability]").strip()
            elif move_name and move_name != "n/a":
                source_kind = "attack"
                component_name = move_name
            else:
                source_kind = stage or "card"
                component_name = stage or "card_effect"
            count_key = (card_id, source_kind)
            component_index = component_counts[count_key]
            component_counts[count_key] += 1
            records.append(
                RawEffectRecord(
                    row_number=row_number,
                    card_id=card_id,
                    card_name=source.card_name,
                    source_kind=source_kind,
                    component_name=component_name,
                    component_index=component_index,
                    raw_text=effect_text,
                    raw_damage=(row.get("Damage") or "").strip(),
                    raw_cost=(row.get("Cost") or "").strip(),
                    attack_id=source.attack_id,
                    card_type_label=stage,
                    definition_component_kind=source.component_kind,
                    definition_component_name=source.component_name,
                    definition_component_index=source.component_index,
                )
            )
    unconsumed = set(sources_by_row) - consumed_source_rows
    if unconsumed:
        raise ValueError(
            "strict definitions contain effects without printed rows: "
            f"{sorted(unconsumed)[:8]}"
        )
    return tuple(records), {
        "cards_total": len(card_ids),
        "all_card_ids": sorted(card_ids),
        "attack_or_ability_rows_total": attack_rows,
        "card_rule_rows_total": card_rule_rows,
        "effect_text_rows_total": effect_rows,
    }


def _result_detail(result: CompilationResult) -> dict[str, Any]:
    if result.status == CompilationStatus.EXACT:
        gap_category = None
    elif result.status == CompilationStatus.SCHEMA_ERROR:
        gap_category = "schema_validation_error"
    elif contains_non_english_script(result.record.raw_text):
        gap_category = "manual_translation_or_override_required"
    elif result.status == CompilationStatus.PARTIAL:
        gap_category = "structured_with_opaque_clause_remaining"
    else:
        gap_category = "source_parse_missing"
    fragments = list(
        iter_opaque_fragments(result.effect.activation, "activation")
    ) + list(iter_opaque_fragments(result.effect.body, "body"))
    return {
        "effect_id": result.effect.effect_id,
        "row_number": result.record.row_number,
        "card_id": result.record.card_id,
        "card_name": result.record.card_name,
        "source_kind": result.record.source_kind,
        "component_name": result.record.component_name,
        "status": result.status.value,
        "gap_category": gap_category,
        "matched_rules": list(result.matched_rules),
        "opaque_nodes": opaque_node_count(result.effect.body),
        "opaque_fragments": (
            opaque_fragment_count(result.effect.activation)
            + opaque_fragment_count(result.effect.body)
        ),
        "unresolved_fragments": [
            {
                "path": path,
                "fragment_type": fragment.__class__.__name__,
            }
            for path, fragment in fragments
        ],
        "source_semantic_families": list(
            source_semantic_families(result.record.raw_text)
        ),
        "unmatched_spans": [to_data(span) for span in result.extraction.unmatched_spans],
        "warnings": list(result.extraction.warnings),
        "schema_issues": [to_data(issue) for issue in result.schema_issues],
        "raw_text": result.record.raw_text,
        "canonical_body_sha256": hashlib.sha256(
            canonical_body_json(result.effect).encode("utf-8")
        ).hexdigest(),
    }


def load_deck_card_inventory(paths: Iterable[str | Path]) -> dict[str, Any]:
    """Read every simple card-id deck CSV below the supplied files/directories."""

    deck_files: set[Path] = set()
    missing_paths: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_file():
            deck_files.add(path)
        elif path.is_dir():
            deck_files.update(path.rglob("*.csv"))
        else:
            missing_paths.append(str(path))

    card_ids: set[int] = set()
    card_slots = 0
    invalid_rows: list[dict[str, Any]] = []
    for path in sorted(deck_files):
        for line_number, raw_line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(),
            start=1,
        ):
            value = raw_line.strip()
            if not value:
                continue
            try:
                card_id = int(value)
            except ValueError:
                invalid_rows.append(
                    {
                        "path": str(path),
                        "line_number": line_number,
                        "value": value,
                    }
                )
                continue
            card_ids.add(card_id)
            card_slots += 1
    return {
        "deck_files": len(deck_files),
        "card_slots": card_slots,
        "unique_card_ids": len(card_ids),
        "card_ids": sorted(card_ids),
        "missing_paths": missing_paths,
        "invalid_rows": invalid_rows,
    }


def audit_effect_corpus(
    csv_path: str | Path,
    *,
    deck_paths: Iterable[str | Path] = (),
) -> dict[str, Any]:
    from .card_db import load_card_db_with_audit

    cards, card_audit = load_card_db_with_audit(csv_path)
    records, inventory = load_raw_effect_records(csv_path, cards=cards)
    all_card_ids = set(inventory.pop("all_card_ids"))
    results = tuple(
        card_audit.compilation_results[record.source.stable_id]
        for record in records
    )
    deck_inventory = load_deck_card_inventory(deck_paths)
    deck_card_ids = frozenset(deck_inventory["card_ids"])
    status_counts = Counter(result.status.value for result in results)
    unresolved_type_counts: Counter[str] = Counter()
    unresolved_field_counts: Counter[str] = Counter()
    for result in results:
        fragments = list(
            iter_opaque_fragments(result.effect.activation, "activation")
        ) + list(iter_opaque_fragments(result.effect.body, "body"))
        for path, fragment in fragments:
            unresolved_type_counts[fragment.__class__.__name__] += 1
            field = "other"
            for candidate in (
                "prerequisites",
                "termination_condition",
                "predicate",
                "constraints",
                "reference",
                "destination",
                "source",
                "target",
                "amount",
                "value",
                "parameters",
            ):
                if candidate in path:
                    field = candidate
                    break
            unresolved_field_counts[field] += 1
    parser_rule_counts = Counter(rule for result in results for rule in result.matched_rules)
    source_family_counts: Counter[str] = Counter()
    source_family_sets: list[tuple[str, ...]] = []
    cross_clause_references = 0
    cost_or_failure_semantics = 0
    multiple_trigger_windows = 0
    for record in records:
        analysis_text = reviewed_translation(record.raw_text) or record.raw_text
        families = source_semantic_families(analysis_text)
        source_family_sets.append(families)
        source_family_counts.update(families)
        normalized_source = normalize_effect_text(analysis_text).lower()
        if re.search(
            r"\bif you do\b|\bin this way\b|\bthat card\b|\bthose cards\b|"
            r"\bthe other\b|\bfor each of those\b",
            normalized_source,
        ):
            cross_clause_references += 1
        if re.search(
            r"\byou can use this card only\b|\bif you can't\b|\bin order to\b|"
            r"\bdiscard .* if you do\b|\bif you don't\b",
            normalized_source,
        ):
            cost_or_failure_semantics += 1
        trigger_markers = sum(
            marker in normalized_source
            for marker in (
                "once during",
                "when ",
                "whenever ",
                "during pokemon checkup",
                "at the end of",
                "as long as",
            )
        )
        if trigger_markers > 1:
            multiple_trigger_windows += 1
    gap_reason_counts = Counter(
        detail["gap_category"]
        for result in results
        if (detail := _result_detail(result))["gap_category"] is not None
    )

    issue_rows: list[dict[str, Any]] = []
    cards_not_fit: set[int] = set()
    cards_with_effects = {result.record.card_id for result in results}
    for result in results:
        if result.status != CompilationStatus.EXACT:
            cards_not_fit.add(result.record.card_id)
            issue_rows.append(
                {
                    "severity": "warning" if result.status != CompilationStatus.SCHEMA_ERROR else "error",
                    "category": "effect_not_exact",
                    **_result_detail(result),
                }
            )
        for warning in result.extraction.warnings:
            issue_rows.append(
                {
                    "severity": "warning",
                    "category": "extraction_warning",
                    "effect_id": result.effect.effect_id,
                    "card_id": result.record.card_id,
                    "card_name": result.record.card_name,
                    "message": warning,
                }
            )
        for issue in result.schema_issues:
            issue_rows.append(
                {
                    "severity": issue.severity.value,
                    "category": "schema_validation",
                    "effect_id": result.effect.effect_id,
                    "card_id": result.record.card_id,
                    "card_name": result.record.card_name,
                    "code": issue.code,
                    "path": issue.path,
                    "message": issue.message,
                }
            )

    by_text: defaultdict[str, list[CompilationResult]] = defaultdict(list)
    by_body: defaultdict[str, list[CompilationResult]] = defaultdict(list)
    by_effect_id: defaultdict[str, list[CompilationResult]] = defaultdict(list)
    for result in results:
        by_text[normalize_effect_text(result.record.raw_text).lower()].append(result)
        by_body[canonical_body_json(result.effect)].append(result)
        by_effect_id[result.effect.effect_id].append(result)

    duplicate_text_groups = {text: group for text, group in by_text.items() if len(group) > 1}
    conflicting_duplicate_texts = []
    consistent_duplicate_texts = []
    for text, group in duplicate_text_groups.items():
        bodies = {canonical_body_json(item.effect) for item in group}
        payload = {
            "normalized_text": text,
            "occurrences": len(group),
            "card_ids": sorted({item.record.card_id for item in group}),
            "canonical_body_count": len(bodies),
        }
        if len(bodies) == 1:
            consistent_duplicate_texts.append(payload)
            issue_rows.append(
                {
                    "severity": "info",
                    "category": "consistent_duplicate_text",
                    **payload,
                }
            )
        else:
            conflicting_duplicate_texts.append(payload)
            issue_rows.append(
                {
                    "severity": "error",
                    "category": "duplicate_text_conflict",
                    **payload,
                }
            )

    canonical_collisions = []
    for body, group in by_body.items():
        texts = {normalize_effect_text(item.record.raw_text).lower() for item in group}
        if len(texts) <= 1:
            continue
        payload = {
            "canonical_body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "different_text_count": len(texts),
            "effect_count": len(group),
            "texts": sorted(texts),
            "card_ids": sorted({item.record.card_id for item in group}),
        }
        canonical_collisions.append(payload)
        issue_rows.append(
            {
                "severity": "info",
                "category": "different_text_same_canonical_body",
                **payload,
            }
        )

    duplicate_effect_ids = []
    for effect_id, group in by_effect_id.items():
        if len(group) > 1:
            payload = {
                "effect_id": effect_id,
                "occurrences": len(group),
                "rows": [item.record.row_number for item in group],
            }
            duplicate_effect_ids.append(payload)
            issue_rows.append(
                {"severity": "error", "category": "duplicate_effect_id", **payload}
            )

    severity_counts = Counter(row["severity"] for row in issue_rows)
    unsupported_language = sum(
        contains_non_english_script(result.record.raw_text) for result in results
    )
    suspicious_exact = sum(
        result.status == CompilationStatus.EXACT
        and (
            (
                opaque_fragment_count(result.effect.activation)
                + opaque_fragment_count(result.effect.body)
            )
            > 0
            or bool(result.extraction.unmatched_spans)
        )
        for result in results
    )

    corpus_card_ids = {result.record.card_id for result in results}
    missing_deck_card_ids = deck_card_ids - all_card_ids
    deck_inventory["card_ids_missing_from_card_corpus"] = sorted(missing_deck_card_ids)
    deck_inventory["cards_with_effect_text"] = len(deck_card_ids & corpus_card_ids)
    deck_inventory["cards_without_effect_text"] = len(
        deck_card_ids - corpus_card_ids - missing_deck_card_ids
    )

    report = {
        "schema_version": results[0].effect.schema_version if results else "",
        "parser_version": PARSER_VERSION,
        "input": str(Path(csv_path)),
        "inventory": {
            **inventory,
            "cards_with_effect_text": len(cards_with_effects),
            "cards_without_effect_text": inventory["cards_total"] - len(cards_with_effects),
            "unique_exact_effect_texts": len(by_text),
            "unique_normalized_templates": len(
                {normalized_template(result.record.raw_text) for result in results}
            ),
        },
        "coverage": {
            "status_counts": dict(sorted(status_counts.items())),
            "exact_effects": status_counts[CompilationStatus.EXACT.value],
            "partial_effects": status_counts[CompilationStatus.PARTIAL.value],
            "fully_opaque_effects": status_counts[CompilationStatus.OPAQUE.value],
            "effects_with_unresolved_fragments": sum(
                (
                    opaque_fragment_count(result.effect.activation)
                    + opaque_fragment_count(result.effect.body)
                )
                > 0
                for result in results
            ),
            "unresolved_fragments_total": sum(unresolved_type_counts.values()),
            "unresolved_fragment_counts_by_type": dict(
                sorted(unresolved_type_counts.items())
            ),
            "unresolved_fragment_counts_by_field": dict(
                sorted(unresolved_field_counts.items())
            ),
            "effects_not_exact": len(results) - status_counts[CompilationStatus.EXACT.value],
            "cards_with_nonexact_effects": len(cards_not_fit),
            "parser_rule_counts": dict(sorted(parser_rule_counts.items())),
            "source_complexity": {
                "semantic_family_counts": dict(sorted(source_family_counts.items())),
                "multi_family_effects": sum(
                    len(families) > 1 for families in source_family_sets
                ),
                "multi_clause_effects": sum(
                    len(split_effect_sentences(record.raw_text)) > 1
                    for record in records
                ),
                "cross_clause_reference_candidates": cross_clause_references,
                "cost_or_failure_semantics_candidates": cost_or_failure_semantics,
                "multiple_trigger_window_candidates": multiple_trigger_windows,
            },
            "gap_reason_counts": dict(sorted(gap_reason_counts.items())),
            "nonexact_normalized_templates": len(
                {
                    normalized_template(result.record.raw_text)
                    for result in results
                    if result.status != CompilationStatus.EXACT
                }
            ),
            "unsupported_language_effects": unsupported_language,
            "suspicious_exact_effects": suspicious_exact,
        },
        "deck_inventory": deck_inventory,
        "duplicates": {
            "consistent_duplicate_text_groups": len(consistent_duplicate_texts),
            "conflicting_duplicate_text_groups": len(conflicting_duplicate_texts),
            "different_text_same_canonical_body_groups": len(canonical_collisions),
            "duplicate_effect_id_groups": len(duplicate_effect_ids),
            "consistent_duplicate_text_details": consistent_duplicate_texts,
            "conflicting_duplicate_text_details": conflicting_duplicate_texts,
            "canonical_collision_details": canonical_collisions,
            "duplicate_effect_id_details": duplicate_effect_ids,
        },
        "issues": {
            "counts_by_severity": dict(sorted(severity_counts.items())),
            "counts_by_category": dict(
                sorted(Counter(row["category"] for row in issue_rows).items())
            ),
            "distinct_effect_ids": len(
                {row["effect_id"] for row in issue_rows if "effect_id" in row}
            ),
            "distinct_card_ids": len(
                {row["card_id"] for row in issue_rows if "card_id" in row}
            ),
            "total": len(issue_rows),
            "details": issue_rows,
        },
        "effects": [_result_detail(result) for result in results],
    }
    return report


def write_audit_report(report: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


__all__ = [
    "audit_effect_corpus",
    "load_deck_card_inventory",
    "load_raw_effect_records",
    "write_audit_report",
]
