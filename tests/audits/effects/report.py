"""Generate the complete test-only AST audit report.

The report combines parser coverage, independent fingerprints, deep
source-to-operation association, semantic lints, provenance checks, and
reviewed golden contracts.  Parser exceptions are recorded per effect instead
of aborting the corpus run.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from pokemon_tcg_ai.effects.schema import (
    CompilationStatus,
    compile_effect,
)
from pokemon_tcg_ai.effects.audit import load_raw_effect_records

from tests.effects.support.audit import (
    ERROR,
    DEFAULT_CARD_DATA,
    AuditFinding,
    audit_source_coverage,
    audit_source_fingerprint,
    audit_metamorphic_probes,
    high_risk_row,
    lint_effect,
)
from tests.effects.cases.adversarial import (
    ADVERSARIAL_CASES,
    ADVERSARIAL_PAIRS,
    adversarial_coverage,
    audit_adversarial_case,
    compile_adversarial_case,
)
from tests.effects.cases.adversarial_v2 import (
    ADVERSARIAL_V2_CASES,
    adversarial_v2_coverage,
)
from tests.effects.cases.adversarial_v3 import (
    ADVERSARIAL_V3_CASES,
    adversarial_v3_coverage,
    audit_adversarial_v3_case,
)
from tests.effects.support.deep_audit import (
    GOLDEN_CONTRACTS,
    audit_golden_contract,
    audit_operation_alignment,
    contract_coverage,
    find_contract_result,
)


def build_full_report(card_data: str | Path = DEFAULT_CARD_DATA) -> dict[str, Any]:
    records, inventory = load_raw_effect_records(card_data)
    results = []
    effect_rows: list[dict[str, Any]] = []
    all_findings: list[AuditFinding] = []
    parser_exceptions: list[dict[str, Any]] = []

    for record in records:
        try:
            result = compile_effect(record)
        except Exception as exc:  # the audit must survive a broken parser rule
            parser_exceptions.append(
                {
                    "card_id": record.card_id,
                    "card_name": record.card_name,
                    "source_kind": record.source_kind,
                    "component_name": record.component_name,
                    "row_number": record.row_number,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "source_text": record.raw_text,
                }
            )
            continue

        results.append(result)
        findings: tuple[AuditFinding, ...] = ()
        if result.status == CompilationStatus.EXACT:
            findings = (
                audit_source_fingerprint(result.effect)
                + lint_effect(result.effect)
                + audit_source_coverage(result)
                + audit_operation_alignment(result.effect)
            )
            all_findings.extend(findings)
        row = high_risk_row(result)
        effect_rows.append(
            {
                "effect_id": result.effect.effect_id,
                "card_id": record.card_id,
                "card_name": record.card_name,
                "source_kind": record.source_kind,
                "component_name": record.component_name,
                "row_number": record.row_number,
                "status": result.status.value,
                "error_count": sum(item.severity == ERROR for item in findings),
                "warning_count": sum(item.severity != ERROR for item in findings),
                "findings": [item.to_dict() for item in findings],
                "high_risk": row.to_dict() if row is not None else None,
                "source_text": record.raw_text,
            }
        )

    golden_rows = []
    golden_findings: list[AuditFinding] = []
    golden_phenomena: dict[str, dict[str, int]] = {}
    for contract in GOLDEN_CONTRACTS:
        result = find_contract_result(results, contract)
        findings = audit_golden_contract(result, contract)
        golden_findings.extend(findings)
        passed = not findings
        for phenomenon in contract.phenomena:
            counts = golden_phenomena.setdefault(
                phenomenon,
                {"total": 0, "passing": 0, "failing": 0},
            )
            counts["total"] += 1
            counts["passing" if passed else "failing"] += 1
        golden_rows.append(
            {
                "card_id": contract.card_id,
                "source_kind": contract.source_kind,
                "component_name": contract.component_name,
                "description": contract.description,
                "phenomena": list(contract.phenomena),
                "passed": passed,
                "findings": [item.to_dict() for item in findings],
            }
        )

    all_findings.extend(golden_findings)
    adversarial_rows = []
    for index, case in enumerate(ADVERSARIAL_CASES):
        result = compile_adversarial_case(case, index)
        errors = audit_adversarial_case(result, case)
        adversarial_rows.append(
            {
                "name": case.name,
                "risk_class": case.risk_class,
                "source_kind": case.source_kind,
                "source_text": case.text,
                "status": result.status.value,
                "passed": not errors,
                "errors": list(errors),
            }
        )
    adversarial_pair_rows = []
    for pair in ADVERSARIAL_PAIRS:
        findings = tuple(
            item
            for item in audit_metamorphic_probes((pair,))
            if item.severity == ERROR
        )
        adversarial_pair_rows.append(
            {
                "name": pair.name,
                "dimension": pair.dimension,
                "passed": not findings,
                "findings": [item.to_dict() for item in findings],
            }
        )
    adversarial_v2_rows = []
    for index, case in enumerate(ADVERSARIAL_V2_CASES):
        result = compile_adversarial_case(case, 1_000 + index)
        errors = audit_adversarial_case(result, case)
        adversarial_v2_rows.append(
            {
                "name": case.name,
                "risk_class": case.risk_class,
                "source_kind": case.source_kind,
                "source_text": case.text,
                "status": result.status.value,
                "passed": not errors,
                "errors": list(errors),
            }
        )
    adversarial_v3_rows = []
    for index, case in enumerate(ADVERSARIAL_V3_CASES):
        result = compile_adversarial_case(case, 2_000 + index)
        errors = audit_adversarial_v3_case(result, case)
        adversarial_v3_rows.append(
            {
                "name": case.name,
                "risk_class": case.risk_class,
                "source_kind": case.source_kind,
                "source_text": case.text,
                "status": result.status.value,
                "passed": not errors,
                "errors": list(errors),
            }
        )

    status_counts = Counter(row["status"] for row in effect_rows)
    error_effect_ids = {
        item.effect_id
        for item in all_findings
        if item.severity == ERROR and not item.code.startswith("golden_")
    }
    summary = {
        "effects_total": len(records),
        "compiled_effects": len(results),
        "parser_exceptions": len(parser_exceptions),
        "status_counts": dict(sorted(status_counts.items())),
        "exact_effects_with_audit_errors": len(error_effect_ids),
        "per_effect_tests_passing": (
            status_counts.get(CompilationStatus.EXACT.value, 0)
            - len(error_effect_ids)
        ),
        "per_effect_tests_failing": (
            len(records)
            - status_counts.get(CompilationStatus.EXACT.value, 0)
            + len(error_effect_ids)
        ),
        "audit_error_findings": sum(
            item.severity == ERROR for item in all_findings
        ),
        "audit_warning_findings": sum(
            item.severity != ERROR for item in all_findings
        ),
        "golden_contracts": len(GOLDEN_CONTRACTS),
        "golden_contracts_failed": sum(not row["passed"] for row in golden_rows),
        "adversarial_cases": len(adversarial_rows),
        "adversarial_cases_failed": sum(
            not row["passed"] for row in adversarial_rows
        ),
        "adversarial_pairs": len(adversarial_pair_rows),
        "adversarial_pairs_failed": sum(
            not row["passed"] for row in adversarial_pair_rows
        ),
        "adversarial_v2_cases": len(adversarial_v2_rows),
        "adversarial_v2_cases_failed": sum(
            not row["passed"] for row in adversarial_v2_rows
        ),
        "adversarial_v3_cases": len(adversarial_v3_rows),
        "adversarial_v3_cases_failed": sum(
            not row["passed"] for row in adversarial_v3_rows
        ),
        "finding_codes": dict(
            sorted(Counter(item.code for item in all_findings).items())
        ),
    }
    return {
        "summary": summary,
        "inventory": inventory,
        "contract_coverage": contract_coverage(),
        "golden_phenomena": dict(sorted(golden_phenomena.items())),
        "parser_exceptions": parser_exceptions,
        "effects": effect_rows,
        "golden_contracts": golden_rows,
        "adversarial": {
            "coverage": adversarial_coverage(),
            "cases": adversarial_rows,
            "pairs": adversarial_pair_rows,
            "v2_coverage": adversarial_v2_coverage(),
            "v2_cases": adversarial_v2_rows,
            "v3_coverage": adversarial_v3_coverage(),
            "v3_cases": adversarial_v3_rows,
        },
    }


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card-data", type=Path, default=DEFAULT_CARD_DATA)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args(argv)

    report = build_full_report(args.card_data)
    args.json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], sort_keys=True))
    summary = report["summary"]
    has_errors = (
        summary["parser_exceptions"]
        or summary["exact_effects_with_audit_errors"]
        or summary["golden_contracts_failed"]
        or summary["adversarial_cases_failed"]
        or summary["adversarial_pairs_failed"]
        or summary["adversarial_v2_cases_failed"]
        or summary["adversarial_v3_cases_failed"]
        or summary["status_counts"].get("exact", 0) != summary["effects_total"]
    )
    return 1 if args.fail_on_error and has_errors else 0


if __name__ == "__main__":
    raise SystemExit(_main())
