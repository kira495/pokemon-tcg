#!/usr/bin/env python3
"""Review every notebook split without executing untrusted notebook code.

This is deliberately a promotion audit, not an automatic converter.  It
deduplicates source/deck packages, checks syntax and decks, records policy
complexity signals, and overlays the small set of manually reviewed sources
that have canonical ports in ``pokemon_tcg_ai.policies``.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from typing import Any

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import validate_deck
from pokemon_tcg_ai.policies.registry import PROMOTED_POLICIES


AGENT_RE = re.compile(r"(?m)^def\s+agent\s*\(")
CONTEXT_RE = re.compile(r"\bSelectContext\.([A-Z][A-Z0-9_]*)")
OPTION_RE = re.compile(r"\bOptionType\.([A-Z][A-Z0-9_]*)")
SCORE_RE = re.compile(
    r"\b(?:score|priority|rank|evaluate|utility|value|plan|strategy)\w*\b",
    re.IGNORECASE,
)
RANDOM_RE = re.compile(r"\brandom\.(?:sample|choice|choices|randint)\b")
FIRST_RE = re.compile(
    r"return\s+(?:list\(\s*range\(|\[\s*0\s*\]|\(\s*0\s*,?\s*\))"
)
SEARCH_RE = re.compile(r"\b(?:mcts|pimc|minimax|uct|rollout|search)\b", re.I)

PROMOTION_NOTES = {
    "generic": (
        "Deck-agnostic scoring baseline; readable and useful across archetypes."
    ),
    "lucario": (
        "Distinct attack-plan/prize-race logic and a matching valid deck."
    ),
    "dragapult": (
        "Clean, class-based tempo policy with broad prompt coverage."
    ),
    "archaludon": (
        "Coherent acceleration/disruption plan and a reproducible deck."
    ),
    "alakazam": (
        "Sophisticated hand-size and damage planning; valuable distinct matchup."
    ),
    "crustle": (
        "Coherent wall strategy and a useful denial regression opponent."
    ),
    "garchomp": (
        "Readable evolution/bench-development plan and a reproducible deck."
    ),
    "library_out": (
        "Distinct deck-out/control objective that stresses non-damage play."
    ),
}


class _LiteralNormalizer(ast.NodeTransformer):
    """Make a structural hash that ignores literal tuning differences."""

    def visit_Constant(self, node: ast.Constant) -> ast.AST:  # noqa: N802
        kind = type(node.value).__name__
        return ast.copy_location(ast.Constant(value=f"<{kind}>"), node)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def _metadata(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(_read(path / "metadata.json"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _source(path: Path) -> Path:
    generated = path / "generated" / "main.py"
    return generated if generated.exists() else path / "code.py"


def _deck(path: Path) -> tuple[list[int], str | None]:
    deck_path = path / "generated" / "deck.csv"
    if not deck_path.exists():
        return [], None
    values: list[int] = []
    for line_number, line in enumerate(
        _read(deck_path).splitlines(),
        start=1,
    ):
        clean = line.strip()
        if not clean:
            continue
        try:
            values.append(int(clean))
        except ValueError:
            return [], f"line {line_number} is not an integer: {clean!r}"
    return values, None


def _ast_metrics(text: str) -> tuple[dict[str, Any], ast.AST | None]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return {
            "syntax_valid": False,
            "syntax_error": f"line {exc.lineno}: {exc.msg}",
            "agent_entrypoint": bool(AGENT_RE.search(text)),
            "function_count": 0,
            "class_count": 0,
            "global_statement_count": 0,
            "broad_except_count": 0,
        }, None
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    broad_except = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler)
        and (
            node.type is None
            or (
                isinstance(node.type, ast.Name)
                and node.type.id in {"BaseException", "Exception"}
            )
        )
    ]
    return {
        "syntax_valid": True,
        "syntax_error": None,
        "agent_entrypoint": any(node.name == "agent" for node in functions),
        "function_count": len(functions),
        "class_count": sum(
            isinstance(node, ast.ClassDef) for node in ast.walk(tree)
        ),
        "global_statement_count": sum(
            isinstance(node, ast.Global) for node in ast.walk(tree)
        ),
        "broad_except_count": len(broad_except),
    }, tree


def inspect_split(
    path: Path,
    *,
    root: Path,
    cards: dict[int, Any],
) -> dict[str, Any]:
    source_path = _source(path)
    text = _read(source_path)
    metrics, tree = _ast_metrics(text)
    metadata = _metadata(path)
    deck, deck_parse_error = _deck(path)
    deck_errors = (
        [deck_parse_error]
        if deck_parse_error is not None
        else validate_deck(deck, cards)
        if deck
        else []
    )
    structural_hash = None
    if tree is not None:
        normalized = _LiteralNormalizer().visit(ast.parse(text))
        structural_hash = _digest(
            ast.dump(normalized, annotate_fields=True, include_attributes=False)
        )
    contexts = sorted(set(CONTEXT_RE.findall(text)))
    option_types = sorted(set(OPTION_RE.findall(text)))
    source_hash = _digest(text) if text else None
    deck_hash = (
        _digest("\n".join(str(card_id) for card_id in deck) + "\n")
        if deck
        else None
    )
    package_hash = (
        _digest(f"{source_hash}:{deck_hash}")
        if source_hash is not None
        else None
    )
    has_scoring = bool(SCORE_RE.search(text))
    candidate_gate = bool(
        metrics["syntax_valid"]
        and metrics["agent_entrypoint"]
        and (len(deck) == 60 or path.name in {
            "maximim-ptcg-generic-heuristic-baseline-agent"
        })
        and not deck_errors
        and len(contexts) >= 6
        and len(option_types) >= 8
        and len(text.splitlines()) >= 200
        and has_scoring
    )
    return {
        "slug": path.name,
        "title": metadata.get("title", path.name),
        "source": (
            str(source_path.relative_to(root.parent))
            if source_path.exists()
            else None
        ),
        "source_kind": (
            "generated_main"
            if source_path.name == "main.py" and source_path.exists()
            else "combined_notebook_code"
            if source_path.exists()
            else "missing"
        ),
        "line_count": len(text.splitlines()),
        **metrics,
        "context_count": len(contexts),
        "contexts": contexts,
        "option_type_count": len(option_types),
        "option_types": option_types,
        "has_scoring_or_planning": has_scoring,
        "uses_random": bool(RANDOM_RE.search(text)),
        "looks_first_option": bool(FIRST_RE.search(text)),
        "mentions_search": bool(SEARCH_RE.search(text)),
        "reads_logs": bool(
            re.search(r"\b(?:obs\.)?logs\b|[\"']logs[\"']", text)
        ),
        "imports_cg_api": bool(
            re.search(r"(?:from\s+cg\.api\s+import|import\s+cg\.api)", text)
        ),
        "deck_card_count": len(deck),
        "deck_valid": bool(deck) and not deck_errors,
        "deck_errors": deck_errors,
        "source_hash": source_hash,
        "structural_hash": structural_hash,
        "deck_hash": deck_hash,
        "package_hash": package_hash,
        "candidate_gate": candidate_gate,
        "verdict": None,
        "reason": None,
        "duplicate_of": None,
        "promoted_as": None,
        "review_level": "static",
    }


def _assign_families(entries: list[dict[str, Any]]) -> None:
    source_groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    structure_groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    package_groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        if entry["source_hash"]:
            source_groups[entry["source_hash"]].append(entry)
        if entry["structural_hash"]:
            structure_groups[entry["structural_hash"]].append(entry)
        if entry["package_hash"]:
            package_groups[entry["package_hash"]].append(entry)

    for prefix, groups, field in (
        ("src", source_groups, "source_family"),
        ("ast", structure_groups, "structural_family"),
        ("pkg", package_groups, "package_family"),
    ):
        for index, digest in enumerate(sorted(groups), start=1):
            label = f"{prefix}-{index:03d}"
            members = groups[digest]
            for entry in members:
                entry[field] = label
                entry[f"{field}_size"] = len(members)


def _apply_verdicts(entries: list[dict[str, Any]]) -> None:
    promoted_by_slug = {
        registration.source.removeprefix("notebook_splits/"): (
            key,
            registration,
        )
        for key, registration in PROMOTED_POLICIES.items()
    }
    by_package: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        if entry["package_hash"]:
            by_package[entry["package_hash"]].append(entry)

    representatives: dict[str, str] = {}
    for package_hash, members in by_package.items():
        promoted = [
            entry
            for entry in members
            if entry["slug"] in promoted_by_slug
        ]
        representatives[package_hash] = (
            promoted[0]["slug"]
            if promoted
            else sorted(entry["slug"] for entry in members)[0]
        )

    for entry in entries:
        promoted = promoted_by_slug.get(entry["slug"])
        if promoted is not None:
            key, registration = promoted
            entry.update(
                verdict="promoted",
                reason=PROMOTION_NOTES[key],
                promoted_as=key,
                review_level="manual_and_live_gate",
                port_fidelity=registration.fidelity,
            )
            continue
        if entry["source"] is None or entry["line_count"] == 0:
            entry.update(verdict="reject", reason="No reviewable Python source.")
            continue
        if not entry["syntax_valid"]:
            entry.update(
                verdict="reject",
                reason=f"Source does not parse: {entry['syntax_error']}",
            )
            continue
        if not entry["agent_entrypoint"]:
            entry.update(
                verdict="reject",
                reason="No callable agent(observation, configuration) policy.",
            )
            continue
        if entry["deck_card_count"] and not entry["deck_valid"]:
            entry.update(
                verdict="reject",
                reason="Generated deck fails engine deck validation.",
            )
            continue
        representative = representatives.get(entry["package_hash"])
        if representative is not None and representative != entry["slug"]:
            entry.update(
                verdict="duplicate",
                reason="Exact source and deck package already represented.",
                duplicate_of=representative,
            )
            continue
        if (
            (entry["uses_random"] or entry["looks_first_option"])
            and entry["context_count"] < 4
            and entry["line_count"] < 200
        ):
            entry.update(
                verdict="reject",
                reason="Simple random/first-option callback, not a real policy.",
            )
            continue
        if entry["candidate_gate"]:
            entry.update(
                verdict="hold",
                reason=(
                    "Substantial policy, but redundant with a promoted archetype "
                    "or lacks enough independent evidence to expand the trusted "
                    "package."
                ),
            )
            continue
        if entry["deck_card_count"] == 0:
            entry.update(
                verdict="hold",
                reason="Policy is not packaged with a reproducible 60-card deck.",
            )
            continue
        entry.update(
            verdict="hold",
            reason=(
                "Callable policy, but prompt coverage/strategy depth is below "
                "the current promotion gate."
            ),
        )


def review(root: Path, cards_path: Path) -> dict[str, Any]:
    cards = load_card_db(cards_path)
    entries = [
        inspect_split(path, root=root, cards=cards)
        for path in sorted(root.iterdir())
        if path.is_dir()
    ]
    _assign_families(entries)
    _apply_verdicts(entries)
    verdicts = Counter(entry["verdict"] for entry in entries)
    agent_entries = [
        entry for entry in entries if entry["agent_entrypoint"]
    ]
    candidate_entries = [
        entry for entry in entries if entry["candidate_gate"]
    ]
    return {
        "schema_version": 2,
        "method": (
            "Static AST/text/deck review of all splits; legacy code was never "
            "executed. Promoted entries additionally received manual source "
            "review and must pass the live strict-policy gate."
        ),
        "root": str(root),
        "split_count": len(entries),
        "agent_entrypoint_count": len(agent_entries),
        "exact_source_family_count": len(
            {
                entry["source_family"]
                for entry in agent_entries
                if entry.get("source_family") is not None
            }
        ),
        "structural_family_count": len(
            {
                entry["structural_family"]
                for entry in agent_entries
                if entry.get("structural_family") is not None
            }
        ),
        "candidate_gate_count": sum(
            entry["candidate_gate"] for entry in entries
        ),
        "candidate_structural_family_count": len(
            {
                entry["structural_family"]
                for entry in candidate_entries
                if entry.get("structural_family") is not None
            }
        ),
        "verdicts": dict(sorted(verdicts.items())),
        "entries": entries,
    }


CSV_FIELDS = (
    "slug",
    "title",
    "verdict",
    "reason",
    "promoted_as",
    "port_fidelity",
    "duplicate_of",
    "review_level",
    "source",
    "source_kind",
    "syntax_valid",
    "agent_entrypoint",
    "deck_card_count",
    "deck_valid",
    "line_count",
    "context_count",
    "option_type_count",
    "candidate_gate",
    "uses_random",
    "mentions_search",
    "uses_module_global_state",
    "broad_except_count",
    "reads_logs",
    "source_family",
    "source_family_size",
    "structural_family",
    "structural_family_size",
    "package_family",
    "package_family_size",
)


def _csv(report: dict[str, Any]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for entry in report["entries"]:
        row = {
            **entry,
            "uses_module_global_state": bool(
                entry["global_statement_count"]
            ),
        }
        writer.writerow({field: row.get(field) for field in CSV_FIELDS})
    return output.getvalue()


def _markdown(report: dict[str, Any]) -> str:
    entries = report["entries"]
    promoted = [entry for entry in entries if entry["verdict"] == "promoted"]
    holds = [entry for entry in entries if entry["verdict"] == "hold"]
    lines = [
        "# Notebook policy review",
        "",
        "This ledger reviews every split statically without importing or "
        "executing legacy code. The machine-readable row for every split is in "
        "[`notebook_policy_review.csv`](notebook_policy_review.csv).",
        "",
        "Promotion requires a callable policy, valid/reproducible deck (except "
        "the explicitly deck-agnostic generic policy), coherent multi-context "
        "logic, a distinct evaluation role, a canonical port with provenance, "
        "and a clean strict live-match gate. Claimed notebook leaderboard "
        "scores are context, not proof.",
        "",
        "## Corpus result",
        "",
        f"- Splits reviewed: **{report['split_count']}**",
        f"- Agent entrypoints: **{report['agent_entrypoint_count']}**",
        f"- Exact agent source families: "
        f"**{report['exact_source_family_count']}**",
        f"- Structural agent families: "
        f"**{report['structural_family_count']}**",
        f"- Strong automatic candidate rows: "
        f"**{report['candidate_gate_count']}**",
        f"- Distinct candidate structures: "
        f"**{report['candidate_structural_family_count']}**",
        *[
            f"- {verdict.title()}: **{count}**"
            for verdict, count in report["verdicts"].items()
        ],
        "",
        "## Promoted policies",
        "",
        "| Key | Source | Port fidelity | Why it belongs |",
        "|---|---|---|---|",
    ]
    for entry in promoted:
        lines.append(
            f"| `{entry['promoted_as']}` | `{entry['slug']}` | "
            f"`{entry.get('port_fidelity', '')}` | {entry['reason']} |"
        )
    lines.extend(
        [
            "",
            "`full_canonical_port` preserves the source policy's decision "
            "structure in the canonical API. `reviewed_strategy_port` preserves "
            "the source's archetype, priorities, and tactical identity through "
            "the shared typed scoring engine; it is not represented as a "
            "line-for-line translation.",
            "",
            "## Held substantial families",
            "",
            "These passed the automatic depth gate but were not promoted. They "
            "remain useful research material, especially if later evaluation "
            "shows the promoted set lacks their matchup or strategic behavior.",
            "",
            "| Source | Exact family | Reason |",
            "|---|---|---|",
        ]
    )
    for entry in holds:
        if entry["candidate_gate"]:
            lines.append(
                f"| `{entry['slug']}` | `{entry['source_family']}` | "
                f"{entry['reason']} |"
            )
    lines.extend(
        [
            "",
            "## Reading the verdicts",
            "",
            "- **Promoted:** trusted canonical package plus live gate.",
            "- **Hold:** real policy-shaped code worth retaining, but not yet "
            "distinct or evidenced enough to enlarge the trusted API.",
            "- **Duplicate:** exact source and exact deck package is already "
            "represented by another split.",
            "- **Reject:** not an agent, syntactically broken, invalidly "
            "packaged, or only a trivial callback.",
            "",
            "The CSV includes every verdict, reason, syntax/deck result, source "
            "and structural family, prompt coverage signals, global/broad-catch "
            "counts, and duplicate representative.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("notebook_splits"),
    )
    parser.add_argument(
        "--cards",
        type=Path,
        default=Path("data/EN_Card_Data.csv"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--csv-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    report = review(args.root, args.cards)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    for destination, content in (
        (args.out, rendered + "\n"),
        (args.csv_out, _csv(report)),
        (args.markdown_out, _markdown(report)),
    ):
        if destination is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "split_count",
                    "agent_entrypoint_count",
                    "exact_source_family_count",
                    "structural_family_count",
                    "candidate_gate_count",
                    "candidate_structural_family_count",
                    "verdicts",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
