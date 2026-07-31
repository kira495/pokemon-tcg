#!/usr/bin/env python3
"""Split Kaggle notebooks into code, narrative strategy, and generated artifacts.

The extractor only parses notebook JSON and Python syntax. It never imports or
executes notebook code. This matters because downloaded notebooks are untrusted.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import shlex
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


WRITEFILE_RE = re.compile(
    r"^\s*%%writefile(?:\s+(?P<append>-a|--append))?\s+(?P<path>.+?)\s*$"
)
IPYTHON_LINE_RE = re.compile(r"^(?P<indent>\s*)(?P<command>[!%].*)$")
AGENT_ENTRY_RE = re.compile(
    r"^\s*(?:async\s+)?def\s+(agent|agent_fn|main)\s*\(|^\s*class\s+(\w*Agent\w*)\b",
    re.MULTILINE | re.IGNORECASE,
)
PY_CELL_MARKER_RE = re.compile(
    r"^\s*#\s*%%(?:\s*\[(?P<kind>markdown|code|raw)\])?.*$",
    re.IGNORECASE,
)


def parse_ast(source: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


@dataclass
class GeneratedArtifact:
    relative_path: str
    content: str
    source_cells: list[int] = field(default_factory=list)
    extraction_methods: list[str] = field(default_factory=list)


def normalize_source(value: Any) -> str:
    if isinstance(value, str):
        return repair_mojibake(value)
    if isinstance(value, list):
        return repair_mojibake("".join(str(item) for item in value))
    return ""


def repair_mojibake(text: str) -> str:
    """Conservatively repair UTF-8 bytes that were decoded as Windows-1252."""
    if not re.search(r"(?:Ã|â€|â†|ðŸ|Â)", text):
        return text

    def repair_run(match: re.Match[str]) -> str:
        value = match.group(0)
        try:
            return value.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return value

    return re.sub(r"[^\x00-\x7f]+", repair_run, text)


def uncomment_markdown(source: str) -> str:
    lines: list[str] = []
    for line in source.splitlines():
        match = re.match(r"^\s*#(?:\s?)(.*)$", line)
        lines.append(match.group(1) if match else line)
    text = "\n".join(lines).strip()
    if (
        len(text) >= 6
        and text[:3] in {'"""', "'''"}
        and text[-3:] == text[:3]
    ):
        text = text[3:-3].strip()
    return text


def python_export_to_notebook(path: Path) -> dict[str, Any]:
    """Convert a Jupytext/nbconvert-style .py export into notebook-like cells."""
    source = repair_mojibake(path.read_text(encoding="utf-8"))
    lines = source.splitlines(keepends=True)
    marker_indexes = [
        index for index, line in enumerate(lines) if PY_CELL_MARKER_RE.match(line)
    ]
    cells: list[dict[str, Any]] = []

    if marker_indexes:
        starts = [0, *marker_indexes]
        for position, start in enumerate(starts):
            if start == 0:
                end = marker_indexes[0]
                chunk = "".join(lines[:end]).strip()
                if chunk:
                    cells.append(
                        {
                            "cell_type": "markdown",
                            "source": uncomment_markdown(chunk),
                        }
                    )
                continue
            end = starts[position + 1] if position + 1 < len(starts) else len(lines)
            marker = PY_CELL_MARKER_RE.match(lines[start])
            kind = (marker.group("kind") if marker else None) or "code"
            chunk = "".join(lines[start + 1 : end])
            if kind.lower() in {"markdown", "raw"}:
                chunk = uncomment_markdown(chunk)
                cell_type = "markdown"
            else:
                cell_type = "code"
            cells.append({"cell_type": cell_type, "source": chunk})
    else:
        nonblank = [line for line in lines if line.strip()]
        comment_ratio = (
            sum(line.lstrip().startswith("#") for line in nonblank) / len(nonblank)
            if nonblank
            else 0.0
        )
        try:
            tree = parse_ast(source)
            module_docstring = ast.get_docstring(tree, clean=True)
        except SyntaxError:
            module_docstring = None
        if comment_ratio >= 0.8:
            cells.append(
                {
                    "cell_type": "markdown",
                    "source": uncomment_markdown(source),
                }
            )
            executable = "\n".join(
                line
                for line in source.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
            if executable.strip():
                cells.append({"cell_type": "code", "source": executable})
        else:
            if module_docstring:
                cells.append({"cell_type": "markdown", "source": module_docstring})
            cells.append({"cell_type": "code", "source": source})

    return {
        "cells": cells,
        "metadata": {"source_format": "python_notebook_export"},
        "nbformat": None,
        "nbformat_minor": None,
    }


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "notebook"


def unique_slug(stem: str, used: set[str]) -> str:
    base = slugify(stem)
    candidate = base
    counter = 2
    while candidate in used:
        candidate = f"{base}-{counter}"
        counter += 1
    used.add(candidate)
    return candidate


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_artifact_name(raw_path: str) -> str | None:
    """Map a notebook-created path to a safe filename below generated/."""
    try:
        pieces = shlex.split(raw_path)
    except ValueError:
        pieces = [raw_path.strip().strip("'\"")]
    if not pieces:
        return None
    name = Path(pieces[-1]).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    if not name or name in {".", ".."}:
        return None
    return name


def sanitize_code_cell(source: str) -> tuple[str, list[str]]:
    """Make common IPython syntax harmless while retaining it as comments."""
    warnings: list[str] = []
    lines = source.splitlines()
    if not lines:
        return "", warnings

    if lines[0].lstrip().startswith("%%"):
        warnings.append(f"cell magic retained as comment: {lines[0].strip()}")
        lines[0] = f"# [IPython cell magic] {lines[0].strip()}"

    converted: list[str] = []
    for line in lines:
        match = IPYTHON_LINE_RE.match(line)
        if match and not line.lstrip().startswith("#"):
            converted.append(
                f"{match.group('indent')}# [IPython command] {match.group('command')}"
            )
            warnings.append(f"IPython command retained as comment: {match.group('command')}")
        else:
            converted.append(line)
    return "\n".join(converted), warnings


def eval_static_text(node: ast.AST, literals: dict[str, Any]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        value = literals.get(node.id)
        return value if isinstance(value, str) else None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"strip", "lstrip", "rstrip"}
        and not node.args
    ):
        value = eval_static_text(node.func.value, literals)
        if value is None:
            return None
        return getattr(value, node.func.attr)()
    return None


def merge_artifact(
    artifacts: dict[str, GeneratedArtifact],
    name: str,
    content: str,
    cell_number: int,
    method: str,
    append: bool = False,
) -> None:
    existing = artifacts.get(name)
    if existing is None:
        artifacts[name] = GeneratedArtifact(
            relative_path=name,
            content=content,
            source_cells=[cell_number],
            extraction_methods=[method],
        )
        return
    existing.content = existing.content + content if append else content
    if cell_number not in existing.source_cells:
        existing.source_cells.append(cell_number)
    if method not in existing.extraction_methods:
        existing.extraction_methods.append(method)


def extract_writefile(
    source: str,
    cell_number: int,
    artifacts: dict[str, GeneratedArtifact],
) -> None:
    lines = source.splitlines(keepends=True)
    if not lines:
        return
    match = WRITEFILE_RE.match(lines[0].rstrip("\r\n"))
    if not match:
        return
    name = safe_artifact_name(match.group("path"))
    if not name:
        return
    merge_artifact(
        artifacts,
        name,
        "".join(lines[1:]),
        cell_number,
        "ipython_writefile",
        append=bool(match.group("append")),
    )


def extract_static_open_writes(
    source: str,
    cell_number: int,
    artifacts: dict[str, GeneratedArtifact],
) -> None:
    """Recover literal strings written with open(...).write(...) without running."""
    try:
        tree = parse_ast(source)
    except SyntaxError:
        return

    literals: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in targets:
                if isinstance(target, ast.Name):
                    literals[target.id] = value

    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            call = item.context_expr
            alias = item.optional_vars
            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.func.id != "open"
                or not call.args
                or not isinstance(alias, ast.Name)
            ):
                continue
            raw_path = eval_static_text(call.args[0], literals)
            if raw_path is None:
                continue
            mode = "r"
            if len(call.args) > 1:
                mode = eval_static_text(call.args[1], literals) or mode
            for keyword in call.keywords:
                if keyword.arg == "mode":
                    mode = eval_static_text(keyword.value, literals) or mode
            if not any(marker in mode for marker in ("w", "a", "x")):
                continue
            name = safe_artifact_name(raw_path)
            if not name:
                continue
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and isinstance(child.func.value, ast.Name)
                    and child.func.value.id == alias.id
                    and child.func.attr == "write"
                    and child.args
                ):
                    content = eval_static_text(child.args[0], literals)
                    if content is not None:
                        merge_artifact(
                            artifacts,
                            name,
                            content,
                            cell_number,
                            "static_open_write",
                            append="a" in mode,
                        )


def extract_imports(source: str) -> set[str]:
    sanitized, _ = sanitize_code_cell(source)
    try:
        tree = parse_ast(sanitized)
    except SyntaxError:
        return set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def is_mislabeled_narrative(source: str) -> bool:
    """Detect Kaggle cells explicitly labeled as Markdown but typed as code."""
    return bool(
        re.search(
            r"Cell Reference:\s*(?:Markup|Markdown) Cell",
            source[:500],
            re.IGNORECASE,
        )
    )


def extract_code_annotations(
    code_cells: list[tuple[int, str]],
) -> list[tuple[int, str]]:
    """Recover comments/docstrings when a notebook has no Markdown cells."""
    recovered: list[tuple[int, str]] = []
    for cell_number, source in code_cells:
        notes: list[str] = []
        comment_block: list[str] = []
        for line in source.splitlines():
            match = re.match(r"^\s*#\s?(.*)$", line)
            if match:
                value = match.group(1).rstrip()
                if value:
                    comment_block.append(value)
            elif comment_block:
                notes.append("\n".join(comment_block))
                comment_block = []
        if comment_block:
            notes.append("\n".join(comment_block))

        try:
            tree = parse_ast(source)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(
                    node,
                    (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                ):
                    docstring = ast.get_docstring(node, clean=True)
                    if docstring:
                        notes.append(docstring)
        unique_notes = list(dict.fromkeys(note for note in notes if note.strip()))
        if unique_notes:
            recovered.append((cell_number, "\n\n".join(unique_notes)))
    return recovered


def python_syntax_status(path: Path) -> dict[str, Any]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
    except SyntaxError as error:
        return {
            "valid": False,
            "line": error.lineno,
            "message": error.msg,
        }
    return {"valid": True}


def write_strategy(
    destination: Path,
    title: str,
    source_name: str,
    markdown_cells: list[tuple[int, str]],
    annotations: list[tuple[int, str]],
) -> None:
    lines = [
        f"# {title}",
        "",
        f"> Extracted from `{source_name}`. Notebook outputs and executable code are excluded.",
        "",
    ]
    if not markdown_cells:
        if annotations:
            lines.extend(
                [
                    "_This notebook contains no Markdown narrative cells. The material below was "
                    "recovered from code comments and docstrings._",
                    "",
                    "## Recovered code annotations",
                    "",
                ]
            )
            for cell_number, content in annotations:
                lines.extend(
                    [
                        f"### Code cell {cell_number}",
                        "",
                        content.rstrip(),
                        "",
                    ]
                )
        else:
            lines.extend(
                [
                    "_This notebook contains no Markdown narrative cells or recoverable code "
                    "annotations._",
                    "",
                ]
            )
    else:
        for cell_number, content in markdown_cells:
            lines.extend(
                [
                    f"<!-- notebook cell {cell_number} -->",
                    "",
                    content.rstrip(),
                    "",
                ]
            )
    destination.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_code(
    destination: Path,
    source_name: str,
    code_cells: list[tuple[int, str]],
) -> list[str]:
    warnings: list[str] = []
    chunks = [
        f"# Extracted from {source_name}",
        "# WARNING: Untrusted third-party code. Review before running.",
        "# Notebook outputs were intentionally omitted.",
        "",
    ]
    if not code_cells:
        chunks.extend(["# This notebook contains no executable code cells.", ""])
    for cell_number, source in code_cells:
        sanitized, cell_warnings = sanitize_code_cell(source)
        warnings.extend(f"cell {cell_number}: {warning}" for warning in cell_warnings)
        chunks.extend(
            [
                f"# %% [notebook cell {cell_number}]",
                sanitized.rstrip(),
                "",
            ]
        )
    destination.write_text("\n".join(chunks).rstrip() + "\n", encoding="utf-8")
    return list(dict.fromkeys(warnings))


def notebook_title(path: Path, markdown_cells: list[tuple[int, str]]) -> str:
    for _, content in markdown_cells:
        for line in content.splitlines():
            match = re.match(r"^\s*#\s+(.+?)\s*$", line)
            if match:
                return match.group(1)
    return path.stem.replace("-", " ").replace("_", " ").strip().title()


def process_notebook(
    source_path: Path,
    output_root: Path,
    slug: str,
) -> dict[str, Any]:
    if source_path.suffix.lower() == ".py":
        notebook = python_export_to_notebook(source_path)
    else:
        notebook = json.loads(source_path.read_text(encoding="utf-8"))
    cells = notebook.get("cells", [])
    if not isinstance(cells, list):
        raise ValueError("notebook cells must be a list")

    code_cells: list[tuple[int, str]] = []
    markdown_cells: list[tuple[int, str]] = []
    recovered_narrative_cells: list[int] = []
    artifacts: dict[str, GeneratedArtifact] = {}
    imports: set[str] = set()
    entrypoints: set[str] = set()

    for index, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict):
            continue
        source = normalize_source(cell.get("source"))
        cell_type = cell.get("cell_type")
        if cell_type == "code":
            if is_mislabeled_narrative(source):
                markdown_cells.append(
                    (
                        index,
                        "> Recovered from a notebook cell that was typed as code but labeled "
                        "itself as Markdown.\n\n" + source,
                    )
                )
                recovered_narrative_cells.append(index)
                continue
            code_cells.append((index, source))
            extract_writefile(source, index, artifacts)
            extract_static_open_writes(source, index, artifacts)
            imports.update(extract_imports(source))
            for match in AGENT_ENTRY_RE.finditer(source):
                entrypoints.add(match.group(1) or match.group(2))
        elif cell_type in {"markdown", "raw"}:
            markdown_cells.append((index, source))

    destination = output_root / slug
    destination.mkdir(parents=True, exist_ok=False)
    title = notebook_title(source_path, markdown_cells)
    warnings = write_code(destination / "code.py", source_path.name, code_cells)
    annotations = extract_code_annotations(code_cells) if not markdown_cells else []
    write_strategy(
        destination / "strategy.md",
        title,
        source_path.name,
        markdown_cells,
        annotations,
    )
    code_syntax = python_syntax_status(destination / "code.py")
    if not code_syntax["valid"]:
        warnings.append(
            "combined code.py has a syntax error at line "
            f"{code_syntax.get('line')}: {code_syntax.get('message')}"
        )

    generated_dir = destination / "generated"
    if artifacts:
        generated_dir.mkdir()
        for artifact in artifacts.values():
            artifact_path = generated_dir / artifact.relative_path
            artifact_path.write_text(
                artifact.content,
                encoding="utf-8",
            )

    third_party_imports = sorted(
        module
        for module in imports
        if module not in sys.stdlib_module_names and module not in {"cg"}
    )
    dependency_lines = [
        "# Statically detected top-level third-party imports.",
        "# Versions were not available in the notebook.",
        *third_party_imports,
    ]
    (destination / "dependencies.txt").write_text(
        "\n".join(dependency_lines).rstrip() + "\n",
        encoding="utf-8",
    )

    kaggle_metadata = notebook.get("metadata", {}).get("kaggle", {})
    metadata = {
        "slug": slug,
        "title": title,
        "source_notebook": str(source_path.resolve()),
        "source_sha256": sha256(source_path),
        "notebook_format": {
            "source_type": (
                "python_notebook_export"
                if source_path.suffix.lower() == ".py"
                else "jupyter_notebook"
            ),
            "nbformat": notebook.get("nbformat"),
            "nbformat_minor": notebook.get("nbformat_minor"),
        },
        "cells": {
            "total": len(cells),
            "code": len(code_cells),
            "strategy": len(markdown_cells),
            "recovered_mislabeled_narrative": len(recovered_narrative_cells),
        },
        "code_lines": sum(len(source.splitlines()) for _, source in code_cells),
        "strategy_characters": sum(len(source) for _, source in markdown_cells),
        "imports": sorted(imports),
        "third_party_imports": third_party_imports,
        "agent_entrypoints": sorted(entrypoints),
        "combined_code_syntax": code_syntax,
        "generated_artifacts": [
            {
                "path": f"generated/{artifact.relative_path}",
                "source_cells": artifact.source_cells,
                "methods": artifact.extraction_methods,
                "characters": len(artifact.content),
                "python_syntax": (
                    python_syntax_status(generated_dir / artifact.relative_path)
                    if artifact.relative_path.endswith(".py")
                    else None
                ),
            }
            for artifact in artifacts.values()
        ],
        "conversion_warnings": warnings,
        "kaggle_metadata": kaggle_metadata if isinstance(kaggle_metadata, dict) else {},
        "safety": "Untrusted code was parsed but never executed.",
    }
    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def discover_notebooks(inputs: Iterable[Path]) -> list[Path]:
    discovered: set[Path] = set()
    for input_path in inputs:
        if input_path.is_dir():
            discovered.update(path.resolve() for path in input_path.glob("*.ipynb"))
            discovered.update(path.resolve() for path in input_path.glob("*.py"))
        elif input_path.is_file() and input_path.suffix.lower() in {".ipynb", ".py"}:
            discovered.add(input_path.resolve())
        else:
            raise FileNotFoundError(f"not a notebook export or directory: {input_path}")
    return sorted(discovered, key=lambda path: path.name.lower())


def write_manifest(output_root: Path, records: list[dict[str, Any]]) -> None:
    payload = {
        "notebooks": records,
        "summary": {
            "notebook_count": len(records),
            "code_cells": sum(record["cells"]["code"] for record in records),
            "strategy_cells": sum(record["cells"]["strategy"] for record in records),
            "generated_artifacts": sum(
                len(record["generated_artifacts"]) for record in records
            ),
            "notebooks_with_agent_entrypoint": sum(
                bool(record["agent_entrypoints"]) for record in records
            ),
        },
        "safety": "Notebook code was not executed.",
    }
    (output_root / "manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    columns = [
        "slug",
        "title",
        "source_notebook",
        "code_cells",
        "strategy_cells",
        "code_lines",
        "strategy_characters",
        "agent_entrypoints",
        "generated_artifacts",
        "third_party_imports",
        "warnings",
    ]
    with (output_root / "manifest.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "slug": record["slug"],
                    "title": record["title"],
                    "source_notebook": record["source_notebook"],
                    "code_cells": record["cells"]["code"],
                    "strategy_cells": record["cells"]["strategy"],
                    "code_lines": record["code_lines"],
                    "strategy_characters": record["strategy_characters"],
                    "agent_entrypoints": "; ".join(record["agent_entrypoints"]),
                    "generated_artifacts": "; ".join(
                        item["path"] for item in record["generated_artifacts"]
                    ),
                    "third_party_imports": "; ".join(record["third_party_imports"]),
                    "warnings": len(record["conversion_warnings"]),
                }
            )

    readme = """# Split Kaggle notebooks

Each notebook has its own directory:

- `code.py`: all code cells, in notebook order, with cell markers;
- `strategy.md`: Markdown/raw narrative cells only;
- `generated/`: statically recovered files such as `main.py` and `deck.csv`;
- `dependencies.txt`: statically detected third-party imports;
- `metadata.json`: provenance, cell counts, entrypoints, and conversion warnings.

`manifest.csv` is convenient for filtering. `manifest.json` contains the full
machine-readable index.

## Safety

The extractor did not execute any notebook code. Treat every `code.py` and
generated artifact as untrusted. Review and run agents in an isolated
environment with network access disabled.
"""
    (output_root / "README.md").write_text(readme, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Notebook .ipynb/.py files, or directories containing top-level notebook exports.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("notebook_splits"),
        help="New output directory (default: notebook_splits).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    notebooks = discover_notebooks(args.inputs)
    if not notebooks:
        raise SystemExit("No .ipynb notebooks found.")
    output_root = args.output_dir.resolve()
    if output_root.exists():
        raise SystemExit(
            f"Output directory already exists: {output_root}. "
            "Choose a new directory to avoid overwriting prior results."
        )
    output_root.mkdir(parents=True)

    records: list[dict[str, Any]] = []
    used_slugs: set[str] = set()
    failures: list[tuple[Path, str]] = []
    for notebook_path in notebooks:
        slug = unique_slug(notebook_path.stem, used_slugs)
        try:
            records.append(process_notebook(notebook_path, output_root, slug))
        except (OSError, ValueError, json.JSONDecodeError, SyntaxError) as error:
            failures.append((notebook_path, str(error)))

    write_manifest(output_root, records)
    print(f"Split {len(records)} notebook(s) into {output_root}")
    print(
        f"Code cells: {sum(record['cells']['code'] for record in records)}; "
        f"strategy cells: {sum(record['cells']['strategy'] for record in records)}; "
        f"generated artifacts: "
        f"{sum(len(record['generated_artifacts']) for record in records)}"
    )
    if failures:
        print(f"Failed notebooks: {len(failures)}", file=sys.stderr)
        for path, reason in failures:
            print(f"- {path}: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
