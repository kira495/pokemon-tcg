from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


from tests import ROOT


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


class ValidationCliTest(unittest.TestCase):
    def test_validate_deck_success_and_failure_exit_codes(self) -> None:
        valid = _run(
            "scripts/validation/validate_deck.py",
            "configs/decks/fire_test.csv",
        )
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertIn("Deck is valid.", valid.stdout)

        with tempfile.TemporaryDirectory() as directory:
            invalid_path = Path(directory) / "invalid.csv"
            invalid_path.write_text("1\n24\n", encoding="utf-8")
            invalid = _run(
                "scripts/validation/validate_deck.py",
                str(invalid_path),
            )
        self.assertEqual(invalid.returncode, 1, invalid.stderr)
        self.assertIn("deck has 2 cards, expected 60", invalid.stdout)

    def test_validate_domain_runs_the_complete_static_pipeline(self) -> None:
        result = _run(
            "scripts/validation/validate_domain.py",
            "--skip-steps",
            "--deck-glob",
            "configs/decks/fire_test.csv",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("card db ok: 1267 definitions", result.stdout)
        self.assertIn("effects: 1481 definitions", result.stdout)
        self.assertIn("domain validation ok", result.stdout)

    def test_effect_semantic_snapshot_cli_is_discoverable(self) -> None:
        result = _run(
            "scripts/maintenance/snapshot_effect_semantics.py",
            "--help",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--check", result.stdout)


if __name__ == "__main__":
    unittest.main()
