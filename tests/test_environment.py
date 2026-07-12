"""Environment contract tests: the declared Python floor is the tested floor,
and core inference stays stdlib-only (the Kaggle bundle ships pure Python)."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DECLARED_FLOOR = (3, 13)


class PythonFloorTest(unittest.TestCase):
    def test_interpreter_meets_declared_floor(self) -> None:
        self.assertGreaterEqual(sys.version_info[:2], DECLARED_FLOOR)

    def test_pyproject_declares_the_same_floor(self) -> None:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'requires-python\s*=\s*">=(\d+)\.(\d+)"', text)
        self.assertIsNotNone(match, "requires-python missing from pyproject.toml")
        self.assertEqual((int(match.group(1)), int(match.group(2))), DECLARED_FLOOR)


class BoundaryTest(unittest.TestCase):
    def test_core_package_never_imports_research_or_third_party(self) -> None:
        """src/ must stay importable with stdlib only and never reach into
        research/ (the Kaggle bundle ships src/ without research/)."""
        forbidden = re.compile(
            r"^\s*(from|import)\s+(research|numpy|yaml|pandas|torch|sklearn)\b",
            re.MULTILINE,
        )
        offenders = []
        for path in sorted((ROOT / "src").rglob("*.py")):
            if forbidden.search(path.read_text(encoding="utf-8")):
                offenders.append(str(path.relative_to(ROOT)))
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
