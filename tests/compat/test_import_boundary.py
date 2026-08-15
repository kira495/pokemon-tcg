"""Guards that keep the vendored branch code inert and unmodified.

Two failure modes this catches:

* someone "fixes" a vendored module, which silently invalidates the parity
  evidence the comparison rests on;
* the vendored code and the live code start reaching into each other, at which
  point the comparator stops being an independent agent and the head-to-head
  measures nothing.
"""

from __future__ import annotations

import ast
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
COMPAT = ROOT / "src" / "pokemon_tcg_ai" / "compat"
V1 = COMPAT / "v1"

#: Files written for this repo rather than copied from branch ``v1``.  Branch
#: ``v1``'s own ``policies/__init__`` eagerly imports its learned-model stack,
#: which is deliberately not vendored.
NOT_VENDORED = {"__init__.py"}

#: Live packages the vendored code must never reach into.
LIVE_PACKAGES = {
    "arena",
    "effects",
    "heuristics",
    "learning",
    "observation",
    "policies",
    "replays",
    "search",
}


def vendored_files() -> list[Path]:
    return sorted(
        path
        for path in V1.rglob("*.py")
        if path.name not in NOT_VENDORED
    )


class VendoredBlobsTest(unittest.TestCase):
    def test_every_vendored_file_matches_branch_v1_exactly(self) -> None:
        for path in vendored_files():
            relative = path.relative_to(V1)
            # `policies/encoding.py` keeps a function-local import of
            # `feature_schema`, which is not vendored. It is unreachable on
            # this path and stays verbatim rather than being edited away.
            origin = f"v1:src/pokemon_tcg_ai/{relative.as_posix()}"
            with self.subTest(str(relative)):
                blob = subprocess.run(
                    ["git", "show", origin],
                    cwd=ROOT,
                    capture_output=True,
                    check=True,
                ).stdout
                self.assertEqual(
                    path.read_bytes(),
                    blob,
                    f"{relative} diverged from {origin}; the parity evidence "
                    f"no longer describes this code",
                )

    def test_vendor_set_is_the_predictor_import_closure(self) -> None:
        names = {path.relative_to(V1).as_posix() for path in vendored_files()}
        self.assertEqual(
            names,
            {
                "actions.py",
                "card_db.py",
                "effects.py",
                "features.py",
                "features_registry.py",
                "models.py",
                "payability.py",
                "policy.py",
                "special_energy.py",
                "state.py",
                "policies/base.py",
                "policies/encoding.py",
                "policies/lexicographic.py",
                "policies/selection.py",
            },
        )


class ImportBoundaryTest(unittest.TestCase):
    def _module_imports(self, path: Path) -> set[str]:
        """Absolute dotted names imported by ``path``.

        Relative imports are resolved against the file's own package, because
        the whole point of vendoring is that ``from .effects import ...``
        inside ``compat/v1`` means the vendored sibling, not the live module
        of the same name.
        """

        source = ROOT / "src"
        package = path.relative_to(source).parent.as_posix().replace("/", ".")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if not node.level:
                    if node.module:
                        found.add(node.module)
                    continue
                parts = package.split(".")
                base = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                found.add(".".join([*base, node.module] if node.module else base))
        return found

    def test_vendored_code_never_imports_live_packages(self) -> None:
        for path in COMPAT.rglob("*.py"):
            with self.subTest(str(path.relative_to(COMPAT))):
                for module in self._module_imports(path):
                    if not module.startswith("pokemon_tcg_ai"):
                        continue
                    self.assertTrue(
                        module.startswith("pokemon_tcg_ai.compat"),
                        f"{path.name} reaches out of compat into {module!r}",
                    )
                    tail = module[len("pokemon_tcg_ai.compat.") :]
                    self.assertNotIn(
                        tail.split(".")[0],
                        LIVE_PACKAGES,
                        f"{path.name} imports live package {module!r}",
                    )

    def test_only_the_adapter_imports_compat(self) -> None:
        allowed = {
            Path("policies/v1_lexicographic.py"),
        }
        source = ROOT / "src" / "pokemon_tcg_ai"
        offenders = []
        for path in source.rglob("*.py"):
            relative = path.relative_to(source)
            if relative.parts and relative.parts[0] == "compat":
                continue
            if relative in allowed:
                continue
            if any(
                module.lstrip(".").split(".")[0] == "compat"
                or ".compat." in module
                or module.endswith(".compat")
                for module in self._module_imports(path)
            ):
                offenders.append(relative.as_posix())
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
