from __future__ import annotations

import ast
from pathlib import Path


PLANNERS = (
    Path(__file__).parents[2]
    / "src"
    / "pokemon_tcg_ai"
    / "heuristics"
    / "planners"
)


def test_planners_do_not_redispatch_raw_cabt_semantics() -> None:
    violations: list[str] = []
    for path in sorted(PLANNERS.glob("*.py")):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                if node.module.endswith(("actions", "cabt_protocol")):
                    violations.append(f"{path.name}:{node.lineno}:raw import")
            if (
                isinstance(node, ast.Attribute)
                and node.attr in {"selected_options", "selected_option_links"}
            ):
                violations.append(
                    f"{path.name}:{node.lineno}:raw option accessor"
                )
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "isinstance"
                and len(node.args) >= 2
                and any(
                    isinstance(candidate, ast.Name)
                    and candidate.id.endswith("Option")
                    for candidate in ast.walk(node.args[1])
                )
            ):
                violations.append(
                    f"{path.name}:{node.lineno}:option-type dispatch"
                )
    assert not violations, "planner semantics bypass TransitionSurface: " + ", ".join(
        violations
    )
