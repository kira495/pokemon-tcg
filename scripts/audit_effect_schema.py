#!/usr/bin/env python3
"""Compile every card effect and emit a lossless coverage/error report."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from pokemon_tcg_ai.effect_schema import audit_effect_corpus, write_audit_report


def run_unit_tests() -> dict:
    completed = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-v"],
        text=True,
        capture_output=True,
        check=False,
    )
    output = (completed.stdout or "") + (completed.stderr or "")
    ran = re.search(r"Ran\s+(\d+)\s+tests?", output)
    failed = re.search(r"FAILED\s+\(([^)]*)\)", output)
    counts = {"failures": 0, "errors": 0, "skipped": 0, "expected_failures": 0}
    if failed:
        for key, value in re.findall(r"([a-z_]+)=(\d+)", failed.group(1)):
            counts[key] = int(value)
    skipped = re.search(r"OK\s+\(skipped=(\d+)\)", output)
    if skipped:
        counts["skipped"] = int(skipped.group(1))
    return {
        "tests_run": int(ran.group(1)) if ran else 0,
        **counts,
        "return_code": completed.returncode,
        "passed": completed.returncode == 0,
        "output": output,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compile the full card-effect corpus into effect-ir.v1 and report "
            "all opaque effects, validation failures, duplicates, collisions, "
            "warnings, and optional unit-test failures."
        )
    )
    parser.add_argument(
        "--cards",
        default="data/EN_Card_Data.csv",
        help="card CSV to audit (default: data/EN_Card_Data.csv)",
    )
    parser.add_argument(
        "--output",
        help="write the complete JSON report to this path",
    )
    parser.add_argument(
        "--decks",
        nargs="*",
        default=["configs/decks"],
        help=(
            "deck CSV files or directories to compare with the full card corpus "
            "(default: configs/decks)"
        ),
    )
    parser.add_argument(
        "--run-unit-tests",
        action="store_true",
        help="run the complete unittest suite and include its output/counts",
    )
    parser.add_argument(
        "--fail-on",
        choices=("none", "schema", "opaque", "warning"),
        default="schema",
        help="select which findings make the command exit nonzero",
    )
    parser.add_argument(
        "--summary-json",
        action="store_true",
        help="print the compact summary as JSON",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = audit_effect_corpus(
        args.cards,
        deck_paths=args.decks,
    )
    if args.run_unit_tests:
        report["unit_tests"] = run_unit_tests()

    if args.output:
        write_audit_report(report, args.output)

    compact = {
        "inventory": report["inventory"],
        "coverage": report["coverage"],
        "deck_inventory": {
            key: value
            for key, value in report["deck_inventory"].items()
            if key != "card_ids"
        },
        "duplicate_counts": {
            key: value
            for key, value in report["duplicates"].items()
            if key.endswith("_groups")
        },
        "issue_counts": report["issues"]["counts_by_severity"],
        "issue_category_counts": report["issues"]["counts_by_category"],
        "distinct_effects_with_issues": report["issues"]["distinct_effect_ids"],
        "distinct_cards_with_issues": report["issues"]["distinct_card_ids"],
        "issues_total": report["issues"]["total"],
        "unit_tests": {
            key: value
            for key, value in report.get("unit_tests", {}).items()
            if key != "output"
        },
        "report_path": str(Path(args.output).resolve()) if args.output else None,
    }
    if args.summary_json:
        print(json.dumps(compact, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print("Effect schema audit")
        print(json.dumps(compact, ensure_ascii=False, indent=2, sort_keys=True))

    schema_errors = report["coverage"]["status_counts"].get("schema_error", 0)
    nonexact = report["coverage"]["effects_not_exact"]
    test_failures = 0
    if "unit_tests" in report:
        tests = report["unit_tests"]
        test_failures = tests["failures"] + tests["errors"]

    if test_failures:
        return 1
    if args.fail_on == "warning" and (
        report["issues"]["counts_by_severity"].get("warning", 0)
    ):
        return 1
    if args.fail_on == "opaque" and nonexact:
        return 1
    if args.fail_on == "schema" and schema_errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
