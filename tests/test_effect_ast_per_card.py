"""One independently reported semantic audit test per effect-bearing card row."""

from __future__ import annotations

import re
import unittest
from functools import lru_cache
from pathlib import Path

from pokemon_tcg_ai.effect_ir import iter_opaque_fragments
from pokemon_tcg_ai.effect_schema import (
    CompilationStatus,
    RawEffectRecord,
    compile_effect,
)
from pokemon_tcg_ai.effect_audit import load_raw_effect_records

from tests.effect_ast_audit import (
    ERROR,
    audit_source_coverage,
    audit_source_fingerprint,
    lint_effect,
)
from tests.effect_ast_deep_audit import audit_operation_alignment


ROOT = Path(__file__).resolve().parents[1]
CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"
EFFECT_RECORDS, _ = load_raw_effect_records(CARD_DATA)


@lru_cache(maxsize=None)
def _compile(record: RawEffectRecord):
    return compile_effect(record)


def _test_name(record: RawEffectRecord) -> str:
    component = re.sub(r"[^a-z0-9]+", "_", record.component_name.lower()).strip("_")
    source = re.sub(r"[^a-z0-9]+", "_", record.source_kind.lower()).strip("_")
    return (
        f"test_card_{record.card_id:04d}_{source}_{record.component_index:02d}_"
        f"{component[:48]}_row_{record.row_number}"
    )


def _failure_message(record: RawEffectRecord, result, findings) -> str:
    lines = [
        f"{result.effect.effect_id}",
        f"status={result.status.value}",
        f"source={record.raw_text}",
    ]
    for finding in findings:
        paths = f" paths={finding.paths}" if finding.paths else ""
        lines.append(f"{finding.code}: {finding.message}{paths}")
    return "\n".join(lines)


def _make_effect_test(record: RawEffectRecord):
    def test(self: "PerEffectAstAuditTest") -> None:
        try:
            result = _compile(record)
        except Exception as exc:
            self.fail(
                f"parser raised {type(exc).__name__}: {exc}\n"
                f"card={record.card_id} component={record.component_name}\n"
                f"source={record.raw_text}"
            )
        if result.status != CompilationStatus.EXACT:
            fragments = tuple(
                list(iter_opaque_fragments(result.effect.activation, "activation"))
                + list(iter_opaque_fragments(result.effect.body, "body"))
            )
            detail = ", ".join(
                f"{path}:{type(fragment).__name__}" for path, fragment in fragments
            )
            self.fail(
                f"{result.effect.effect_id} is {result.status.value}; "
                f"unresolved=[{detail}]\nsource={record.raw_text}"
            )

        findings = (
            audit_source_fingerprint(result.effect)
            + lint_effect(result.effect)
            + audit_source_coverage(result)
            + audit_operation_alignment(result.effect)
        )
        errors = tuple(item for item in findings if item.severity == ERROR)
        self.assertEqual(
            errors,
            (),
            _failure_message(record, result, errors),
        )

    test.__name__ = _test_name(record)
    test.__qualname__ = f"PerEffectAstAuditTest.{test.__name__}"
    test.__doc__ = (
        f"Audit card {record.card_id} {record.source_kind} "
        f"{record.component_name!r} (CSV row {record.row_number})."
    )
    return test


class PerEffectAstAuditTest(unittest.TestCase):
    """Generated below: one test method for every non-empty effect row."""

    def test_generated_test_inventory_matches_effect_corpus(self) -> None:
        generated = sum(
            name.startswith("test_card_")
            for name in dir(type(self))
        )
        self.assertEqual(generated, len(EFFECT_RECORDS))


_seen_names: set[str] = set()
for _record in EFFECT_RECORDS:
    _name = _test_name(_record)
    if _name in _seen_names:
        raise RuntimeError(f"duplicate generated AST test name: {_name}")
    _seen_names.add(_name)
    setattr(PerEffectAstAuditTest, _name, _make_effect_test(_record))


if __name__ == "__main__":
    unittest.main()
